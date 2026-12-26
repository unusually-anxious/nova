"""Small, dependency-free JSON-Schema-style validation for tool arguments.

v1.1 requirement: structured tool arguments are validated against a declared
schema (types, required fields, additionalProperties, enums, ranges, string
lengths, patterns, nested objects/arrays) before approval or execution.
``inspect.signature.bind`` alone is never relied on for safety.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from fractions import Fraction
from decimal import Decimal, InvalidOperation
from typing import Any


class SchemaError(ValueError):
    """Raised when arguments (or a schema itself) fail validation."""


class _NodeBudgetExceeded(SchemaError):
    """Validation node budget exhausted; never swallowed by combiners."""


_TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}
MAX_SCHEMA_DEPTH = 32
MAX_VALUE_DEPTH = 64
# Total _validate node visits per validate_args call. Combiner breadth
# (nested allOf/anyOf/oneOf) otherwise gives exponential work within the
# depth cap (doubling per level); this budget bounds it.
MAX_VALIDATION_NODES = 50_000
MAX_PATTERN_CHARS = 256
MAX_PATTERN_INPUT_CHARS = 10_000
_ALLOWED_KEYWORDS = {
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "const", "allOf", "anyOf", "oneOf", "minimum", "maximum",
    "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
    "maxLength", "pattern", "minItems", "maxItems", "uniqueItems",
    "minProperties", "maxProperties",
    # Pure annotations (no validation semantics to silently skip):
    "title", "description", "default", "examples",
}
# Heuristic ReDoS guard (documented, not a proof): Python re has no timeout,
# so dangerous pattern shapes are rejected at registration/validation time.
_DANGEROUS_PATTERNS = (
    re.compile(r"\\[1-9]"),                       # backreference
    re.compile(r"\(\?P="),                        # named backreference
    re.compile(r"\([^)]*[+*][^)]*\)\s*(?:[+*]|\{)"),   # nested quantifier (a+)+
    re.compile(r"\([^)]*\|[^)]*\)\s*(?:[+*]|\{)"),    # quantified alternation (a|aa)+
    re.compile(r"(?:[+*]|\{\d+,?\d*\})\s*(?:[+*]|\{)"),  # stacked quantifiers
    re.compile(r"\(\.\*\)|\(\.\+\)"),       # (.*) / (.+) groups
)

_DIGITS = frozenset("0123456789")
_WORD = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_SPACE = frozenset(" \t\n\r\f\v")
_ESCAPE_CLASSES = {"d": _DIGITS, "w": _WORD, "s": _SPACE}
# Charset sentinel: None means "matches (almost) anything" (. / negated
# classes), which overlaps every other atom.


def _class_charset(body: str, fold: bool):
    """Approximate charset of a [...] body; None if negated/unparseable."""
    if body.startswith("^"):
        return None
    chars: set[str] = set()
    i = 0
    prev: str | None = None
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in _ESCAPE_CLASSES:
                chars |= _ESCAPE_CLASSES[nxt]
                prev = None
            elif nxt in "DWS":
                return None
            else:
                chars.add(nxt)
                prev = nxt
            i += 2
            continue
        if c == "-" and prev is not None and i + 1 < len(body) \
                and body[i + 1] != "]":
            hi = body[i + 1]
            if ord(hi) - ord(prev) > 512:
                return None
            chars.update(chr(o) for o in range(ord(prev), ord(hi) + 1))
            prev = None
            i += 2
            continue
        if c != "-":
            chars.add(c)
            prev = c
        i += 1
    if fold:
        chars = {c.casefold() for c in chars}
    return frozenset(chars)


def _first_charset(body: str, fold: bool):
    """Approximate set of characters a group body can start with
    (union over top-level alternation branches); None = anything."""
    branches, depth, in_class, start = [], 0, False, 0
    i = 0
    while i < len(body):
        c = body[i]
        if c == "\\":
            i += 2
            continue
        if in_class:
            if c == "]":
                in_class = False
        elif c == "[":
            in_class = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "|" and depth == 0:
            branches.append(body[start:i])
            start = i + 1
        i += 1
    branches.append(body[start:])
    out: set[str] = set()
    for branch in branches:
        branch = branch.lstrip("^")
        if not branch:
            continue
        c = branch[0]
        if c == ".":
            return None
        if c == "\\" and len(branch) > 1:
            nxt = branch[1]
            if nxt in _ESCAPE_CLASSES:
                out |= _ESCAPE_CLASSES[nxt]
            elif nxt in "DWS":
                return None
            else:
                out.add(nxt.casefold() if fold else nxt)
        elif c == "[":
            end = branch.find("]", 2 if branch[1:2] == "^" else 1)
            if end == -1:
                return None
            cs = _class_charset(branch[1:end], fold)
            if cs is None:
                return None
            out |= cs
        elif c == "(":
            return None
        else:
            out.add(c.casefold() if fold else c)
    return frozenset(out) if out else None


def _adjacent_overlapping_quantifiers(pattern: str) -> bool:
    """True for ``a*a*a*a*a*b``-style shapes: two or more adjacent
    repeat-quantified atoms whose charsets overlap, so a failing input
    backtracks through every split of the run between them (polynomial
    of degree = run length, effectively a hang at input-length scale).
    Non-overlapping neighbours (``a*b*``, ``\\d+-\\d+``) and a single
    quantified atom (``[A-Za-z0-9._-]*``) are fine. Heuristic, like the
    rest of the ReDoS guard: unparseable patterns return False and are
    left to re.compile to reject.
    """
    fold = "(?i" in pattern
    # Tokenise into (charset, repeat_quantified) atoms; zero-width
    # assertions/anchors are dropped, alternation resets adjacency.
    atoms: list[tuple[frozenset | None, bool] | None] = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c == "|":
            atoms.append(None)
            i += 1
            continue
        if c in "^$":
            i += 1
            continue
        charset: frozenset | None
        inner_repeat = False
        if c == "\\" and i + 1 < n:
            nxt = pattern[i + 1]
            if nxt in "bBAZz":
                i += 2
                continue  # zero-width
            charset = _ESCAPE_CLASSES.get(nxt)
            if nxt not in _ESCAPE_CLASSES and nxt not in "DWS":
                charset = frozenset({nxt.casefold() if fold else nxt})
            i += 2
        elif c == "[":
            end = i + 1
            if end < n and pattern[end] == "^":
                end += 1
            if end < n and pattern[end] == "]":
                end += 1
            while end < n and pattern[end] != "]":
                end += 2 if pattern[end] == "\\" else 1
            if end >= n:
                return False
            charset = _class_charset(pattern[i + 1:end], fold)
            i = end + 1
        elif c == "(":
            # Group atom: charset approximated by its contents; nested
            # dangerous shapes are rejected by _DANGEROUS_PATTERNS and by
            # recursing into the group body.
            depth, end = 1, i + 1
            while end < n and depth:
                if pattern[end] == "\\":
                    end += 1
                elif pattern[end] == "(":
                    depth += 1
                elif pattern[end] == ")":
                    depth -= 1
                end += 1
            if depth:
                return False
            body = pattern[i + 1:end - 1]
            body = re.sub(r"^\?(?::|P<[^>]*>|[a-zA-Z-]+:)", "", body)
            if body.startswith("?"):  # lookaround / flag group: zero-width
                i = end
                continue
            if _adjacent_overlapping_quantifiers(body):
                return True
            # An unquantified group whose body repeats ((?:a*)(?:a*))
            # is itself a variable-length atom for adjacency purposes.
            stripped = re.sub(r"\[(?:\\.|[^\]])*\]", "", body)
            inner_repeat = bool(re.search(
                r"(?<!\\)(?:[*+]|\{\d*,(?:\d*[2-9]|\d{2,})?\})",
                stripped))
            charset = _first_charset(body, fold)
            i = end
        elif c == ".":
            charset = None
            i += 1
        elif c in "*+?{":
            return False  # quantifier without atom: let re.compile judge
        else:
            charset = frozenset({c.casefold() if fold else c})
            i += 1
        # Optional quantifier.
        repeat = False
        if i < n and pattern[i] in "*+":
            repeat = True
            i += 1
        elif i < n and pattern[i] == "?":
            i += 1  # bounded 0/1: not a backtracking run by itself
        elif i < n and pattern[i] == "{":
            m = re.match(r"\{(\d*)(?:,(\d*))?\}", pattern[i:])
            if m:
                hi = m.group(2)
                # {m,} / {m,n>1} repeat; {m} and {0,1} do not.
                repeat = hi is not None and (hi == "" or int(hi) > 1)
                i += m.end()
        if i < n and pattern[i] == "?":  # lazy marker
            i += 1
        atoms.append((charset, repeat or inner_repeat))
    run: list[frozenset | None] = []
    for atom in atoms:
        if atom is None or not atom[1]:
            run = []
            continue
        charset = atom[0]
        for prev in run:
            if prev is None or charset is None or prev & charset:
                return True
        run.append(charset)
    return False


@lru_cache(maxsize=128)
def _compiled_pattern(pattern: str):
    """Bounded compile cache: at most 128 patterns retained, however
    many distinct schemas are validated (re's own cache is also
    bounded, but this makes the bound explicit and local)."""
    return re.compile(pattern)


def _check_pattern(pattern, path):
    if not isinstance(pattern, str):
        raise SchemaError(f"{path}.pattern: must be a string")
    if len(pattern) > MAX_PATTERN_CHARS:
        raise SchemaError(f"{path}.pattern: exceeds {MAX_PATTERN_CHARS} characters")
    for rx in _DANGEROUS_PATTERNS:
        if rx.search(pattern):
            raise SchemaError(
                f"{path}.pattern: rejected as potentially catastrophic "
                "(nested/quantified groups or backreferences are not allowed)")
    if _adjacent_overlapping_quantifiers(pattern):
        raise SchemaError(
            f"{path}.pattern: rejected as potentially catastrophic "
            "(adjacent overlapping quantifiers are not allowed)")
    try:
        return _compiled_pattern(pattern)
    except re.error as exc:
        raise SchemaError(f"{path}.pattern: invalid regex: {exc}") from exc


def _short(value: object, limit: int = 120) -> str:
    """Truncated repr for error messages (huge ints/strings/enums must
    not produce megabyte errors or trip int->str digit limits)."""
    try:
        text = repr(value)
    except Exception:  # noqa: BLE001
        text = f"<{type(value).__name__}>"
    return text if len(text) <= limit else text[:limit] + "...<truncated>"

def _strict_equal(a, b, depth=0):
    """JSON equality where bool is never equal to int (True != 1)."""
    if depth > MAX_VALUE_DEPTH:
        raise SchemaError("value nesting too deep")
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # float(huge_int) raises OverflowError; compare without converting
        # when either side is an int (int/float == is exact in Python).
        if isinstance(a, float) and not math.isfinite(a):
            return False
        if isinstance(b, float) and not math.isfinite(b):
            return False
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(
            _strict_equal(a[k], b[k], depth + 1) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(
            _strict_equal(x, y, depth + 1) for x, y in zip(a, b))
    return a == b


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        try:
            return math.isfinite(float(value))
        except OverflowError:
            return False  # huge int: out of supported numeric range
    if expected == "null":
        return value is None
    return False


def _is_multiple(value: float, divisor: float) -> bool:
    """multipleOf via Decimal on the decimal spellings: no quotient
    overflow for tiny divisors and no absolute-tolerance misjudgement at
    large magnitudes."""
    try:
        dv, dd = Decimal(str(value)), Decimal(str(divisor))
        remainder = dv % dd
    except InvalidOperation as exc:
        raise SchemaError(
            "multipleOf check is out of the supported numeric range") from exc
    tolerance = dd * Decimal("1e-9")
    return remainder <= tolerance or (dd - remainder) <= tolerance


def validate_schema(schema: Any, path: str = "$schema", _depth: int = 0) -> None:
    """Validate that a declared schema is itself well-formed (bounded subset)."""
    if schema is None:
        return
    if _depth > MAX_SCHEMA_DEPTH:
        raise SchemaError(f"{path}: schema nesting exceeds {MAX_SCHEMA_DEPTH}")
    if not isinstance(schema, dict):
        raise SchemaError(f"{path}: schema must be an object")
    unknown = set(schema) - _ALLOWED_KEYWORDS
    if unknown:
        # Fail closed: an unenforced keyword (not/$ref/format/if/...) must
        # never silently widen what arguments are accepted.
        raise SchemaError(
            f"{path}: unsupported schema keyword(s) "
            f"{_short(sorted(map(str, unknown)))}")
    stype = schema.get("type")
    if stype is not None:
        types = stype if isinstance(stype, list) else [stype]
        if not types:
            raise SchemaError(f"{path}: type list must not be empty")
        for t in types:
            if t not in _TYPES:
                raise SchemaError(f"{path}: unknown schema type {t!r}")
    for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if key in schema and not _type_ok(schema[key], "number"):
            raise SchemaError(f"{path}.{key}: must be a finite number")
    for key in ("minLength", "maxLength", "minItems", "maxItems", "minProperties",
                "maxProperties"):
        if key in schema and (not _type_ok(schema[key], "integer")
                              or not 0 <= schema[key] <= 100_000_000):
            raise SchemaError(f"{path}.{key}: must be a non-negative integer")
    if "pattern" in schema:
        _check_pattern(schema["pattern"], path)
    if "multipleOf" in schema and (
            not _type_ok(schema["multipleOf"], "number")
            or schema["multipleOf"] <= 0):
        raise SchemaError(f"{path}.multipleOf: must be a positive number")
    if "uniqueItems" in schema and not isinstance(schema["uniqueItems"], bool):
        raise SchemaError(f"{path}.uniqueItems: must be a boolean")
    if "additionalProperties" in schema and not isinstance(
            schema["additionalProperties"], (bool, dict)):
        raise SchemaError(f"{path}.additionalProperties: must be boolean or schema")
    if "items" in schema and not isinstance(schema["items"], dict):
        raise SchemaError(f"{path}.items: must be a schema object "
                          "(tuple/boolean items are unsupported)")
    if "enum" in schema:
        if not isinstance(schema["enum"], list) or not schema["enum"]:
            raise SchemaError(f"{path}.enum: must be a non-empty array")
        if len(schema["enum"]) > 1000:
            raise SchemaError(f"{path}.enum: too many values")
        for v in schema["enum"]:
            _validate_json_safe(v, f"{path}.enum")
    if "const" in schema:
        _validate_json_safe(schema["const"], f"{path}.const")
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, dict):
            raise SchemaError(f"{path}.properties: must be an object")
        for name, sub in props.items():
            if not isinstance(name, str):
                raise SchemaError(f"{path}.properties: keys must be strings")
            validate_schema(sub, f"{path}.properties.{name}", _depth + 1)
    if "items" in schema:
        validate_schema(schema["items"], f"{path}.items", _depth + 1)
    additional = schema.get("additionalProperties")
    if isinstance(additional, dict):
        validate_schema(additional, f"{path}.additionalProperties", _depth + 1)
    required = schema.get("required")
    if required is not None and not (
        isinstance(required, list) and all(isinstance(r, str) for r in required)
    ):
        raise SchemaError(f"{path}.required: must be an array of strings")
    for combiner in ("anyOf", "oneOf", "allOf"):
        if combiner in schema:
            subs = schema[combiner]
            if not isinstance(subs, list) or not subs:
                raise SchemaError(f"{path}.{combiner}: must be a non-empty array")
            for i, sub in enumerate(subs):
                validate_schema(sub, f"{path}.{combiner}[{i}]", _depth + 1)


def validate_args(args: Any, schema: dict | None, path: str = "$") -> None:
    """Validate ``args`` against ``schema``; raise SchemaError on any violation."""
    if schema is None:
        # No declared schema: still require a JSON object of JSON-safe values.
        if not isinstance(args, dict):
            raise SchemaError(f"{path}: arguments must be an object")
        _validate_json_safe(args, path)
        return
    _validate(args, schema, path, _budget=[MAX_VALIDATION_NODES])


def _validate_json_safe(value: Any, path: str, _depth: int = 0) -> None:
    if _depth > MAX_VALUE_DEPTH:
        raise SchemaError(f"{path}: value nesting exceeds {MAX_VALUE_DEPTH}")
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        if value.bit_length() > 1024:
            # Beyond float range; also keeps json.dumps/idempotency
            # hashing away from int->str digit-limit ValueErrors.
            raise SchemaError(f"{path}: integer out of supported range")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SchemaError(f"{path}: non-finite numbers are not allowed")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _validate_json_safe(item, f"{path}[{i}]", _depth + 1)
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise SchemaError(f"{path}: object keys must be strings")
            _validate_json_safe(v, f"{path}.{k}", _depth + 1)
        return
    raise SchemaError(f"{path}: value of type {type(value).__name__} is not JSON-safe")


def _check_keyword_shapes(schema: dict, path: str) -> None:
    """Re-validate keyword *shapes* at validation time.

    validate_schema() runs at tool registration, but _validate must be
    safe even for a schema that bypassed it (stored/reloaded/mutated):
    previously {"minimum": "10"}, {"minLength": None},
    {"type": [123]}, {"enum": None} etc. leaked raw TypeErrors, and
    {"required": "abc"}, {"properties": []}, {"enum": "abc"},
    {"additionalProperties": "no"} were silently misinterpreted.
    Every malformed keyword is a SchemaError here.
    """
    stype = schema.get("type")
    if stype is not None:
        types = stype if isinstance(stype, list) else [stype]
        if not types or any(t not in _TYPES for t in types):
            raise SchemaError(f"{path}: unknown schema type {_short(stype)}")
    for key in ("minimum", "maximum", "exclusiveMinimum",
                "exclusiveMaximum", "multipleOf"):
        if key in schema and not _type_ok(schema[key], "number"):
            raise SchemaError(f"{path}.{key}: must be a finite number")
    if "multipleOf" in schema and schema["multipleOf"] <= 0:
        raise SchemaError(f"{path}.multipleOf: must be a positive number")
    for key in ("minLength", "maxLength", "minItems", "maxItems",
                "minProperties", "maxProperties"):
        if key in schema and (not _type_ok(schema[key], "integer")
                              or not 0 <= schema[key] <= 100_000_000):
            raise SchemaError(
                f"{path}.{key}: must be a non-negative integer")
    if "uniqueItems" in schema and not isinstance(schema["uniqueItems"], bool):
        raise SchemaError(f"{path}.uniqueItems: must be a boolean")
    if "required" in schema and not (
            isinstance(schema["required"], list)
            and all(isinstance(r, str) for r in schema["required"])):
        raise SchemaError(f"{path}.required: must be an array of strings")
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict) or not all(
                isinstance(k, str) and isinstance(v, dict)
                for k, v in props.items()):
            raise SchemaError(
                f"{path}.properties: must be an object of schemas")
    if "items" in schema and not isinstance(schema["items"], dict):
        raise SchemaError(f"{path}.items: must be a schema object")
    if "additionalProperties" in schema and not isinstance(
            schema["additionalProperties"], (bool, dict)):
        raise SchemaError(
            f"{path}.additionalProperties: must be boolean or schema")
    if "enum" in schema and (not isinstance(schema["enum"], list)
                             or not schema["enum"]
                             or len(schema["enum"]) > 1000):
        raise SchemaError(f"{path}.enum: must be a non-empty array")
    for combiner in ("anyOf", "oneOf", "allOf"):
        if combiner in schema and (not isinstance(schema[combiner], list)
                                   or not schema[combiner]
                                   or not all(isinstance(x, dict)
                                              for x in schema[combiner])):
            raise SchemaError(
                f"{path}.{combiner}: must be a non-empty array of schemas")


def _canonical_key(value: Any, depth: int = 0):
    """Hashable canonical form with _strict_equal semantics.

    bool is distinct from int; int/float compare by exact value
    (1 == 1.0, via Fraction, no float conversion of huge ints);
    dict key order is irrelevant. Lets uniqueItems run in O(total
    size) instead of O(N^2) pairwise comparisons.
    """
    if depth > MAX_VALUE_DEPTH:
        raise SchemaError("value nesting too deep")
    if value is None or isinstance(value, (str, bool)):
        return (type(value).__name__, value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise SchemaError("non-finite numbers are not allowed")
        return ("number", Fraction(value))
    if isinstance(value, list):
        return ("array", tuple(_canonical_key(v, depth + 1) for v in value))
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            if not isinstance(k, str):
                raise SchemaError("object keys must be strings")
            items.append((k, _canonical_key(v, depth + 1)))
        return ("object", tuple(sorted(items)))
    raise SchemaError(
        f"value of type {type(value).__name__} is not JSON-safe")


def _validate(value: Any, schema: dict, path: str, _depth: int = 0,
              _budget: list | None = None) -> None:
    if _budget is None:
        _budget = [MAX_VALIDATION_NODES]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise _NodeBudgetExceeded(
            f"{path}: validation node budget ({MAX_VALIDATION_NODES}) "
            "exceeded; schema combiners are too broad")
    if _depth > MAX_VALUE_DEPTH:
        raise SchemaError(f"{path}: value/schema nesting exceeds {MAX_VALUE_DEPTH}")
    if not isinstance(schema, dict):
        raise SchemaError(f"{path}: schema must be an object")
    unknown = set(schema) - _ALLOWED_KEYWORDS
    if unknown:
        raise SchemaError(
            f"{path}: unsupported schema keyword(s) "
            f"{_short(sorted(map(str, unknown)))}")
    _check_keyword_shapes(schema, path)
    if "const" in schema and not _strict_equal(value, schema["const"]):
        raise SchemaError(f"{path}: must equal {_short(schema['const'])}")
    if "enum" in schema and not any(
            _strict_equal(value, option) for option in schema["enum"]):
        raise SchemaError(
            f"{path}: {_short(value)} is not one of {_short(schema['enum'])}")
    for combiner in ("allOf",):
        for sub in schema.get(combiner, []):
            _validate(value, sub, path, _depth + 1, _budget)
    if "anyOf" in schema:
        errors = []
        for sub in schema["anyOf"]:
            try:
                _validate(value, sub, path, _depth + 1, _budget)
                break
            except _NodeBudgetExceeded:
                raise
            except SchemaError as exc:
                errors.append(str(exc))
        else:
            raise SchemaError(f"{path}: does not match any allowed schema ({'; '.join(errors)})")
    if "oneOf" in schema:
        matches = 0
        for sub in schema["oneOf"]:
            try:
                _validate(value, sub, path, _depth + 1, _budget)
                matches += 1
            except _NodeBudgetExceeded:
                raise
            except SchemaError:
                pass
        if matches != 1:
            raise SchemaError(f"{path}: must match exactly one schema, matched {matches}")

    stype = schema.get("type")
    if stype is not None:
        types = stype if isinstance(stype, list) else [stype]
        if not any(_type_ok(value, t) for t in types):
            raise SchemaError(
                f"{path}: expected {' or '.join(types)}, got {type(value).__name__}"
            )

    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for req in schema.get("required") or []:
            if req not in value:
                raise SchemaError(f"{path}: missing required property {req!r}")
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            raise SchemaError(f"{path}: too few properties")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            raise SchemaError(f"{path}: too many properties")
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            if not isinstance(key, str):
                raise SchemaError(f"{path}: object keys must be strings")
            if key in props:
                _validate(item, props[key], f"{path}.{key}", _depth + 1, _budget)
            elif additional is False:
                raise SchemaError(f"{path}: unexpected property {key!r}")
            elif isinstance(additional, dict):
                _validate(item, additional, f"{path}.{key}", _depth + 1, _budget)
            else:
                _validate_json_safe(item, f"{path}.{key}")
    elif isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise SchemaError(f"{path}: too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaError(f"{path}: too many items")
        if schema.get("uniqueItems") and len(value) > 1000:
            raise SchemaError(f"{path}: too many items for uniqueItems check")
        if schema.get("uniqueItems"):
            seen = set()
            for item in value:
                key = _canonical_key(item)
                if key in seen:
                    raise SchemaError(f"{path}: items must be unique")
                seen.add(key)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                _validate(item, item_schema, f"{path}[{i}]", _depth + 1, _budget)
        else:
            _validate_json_safe(value, path)
    elif isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise SchemaError(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaError(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema:
            compiled = _check_pattern(schema["pattern"], path)
            if len(value) > MAX_PATTERN_INPUT_CHARS:
                raise SchemaError(f"{path}: too long for pattern check")
            if not compiled.search(value):
                raise SchemaError(
                    f"{path}: does not match pattern {schema['pattern']!r}")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            finite = math.isfinite(float(value))
        except OverflowError:
            finite = False
        if not finite:
            raise SchemaError(
                f"{path}: non-finite or out-of-range numbers are not allowed")
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(f"{path}: {_short(value)} is below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{path}: {_short(value)} exceeds maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise SchemaError(f"{path}: {value} must be > {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            raise SchemaError(f"{path}: {value} must be < {schema['exclusiveMaximum']}")
        if "multipleOf" in schema:
            divisor = schema["multipleOf"]
            # Re-validate here too: _validate must be safe even if the
            # schema bypassed validate_schema (0/negative/non-finite
            # divisors were silently skipped or overflowed).
            if not _type_ok(divisor, "number") or divisor <= 0:
                raise SchemaError(
                    f"{path}: multipleOf must be a positive finite number")
            if not _is_multiple(value, divisor):
                raise SchemaError(f"{path}: {value} is not a multiple of {divisor}")
