"""Small, dependency-free JSON-Schema-style validation for tool arguments.

v1.1 requirement: structured tool arguments are validated against a declared
schema (types, required fields, additionalProperties, enums, ranges, string
lengths, patterns, nested objects/arrays) before approval or execution.
``inspect.signature.bind`` alone is never relied on for safety.
"""

from __future__ import annotations

import math
import re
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
    try:
        re.compile(pattern)
    except re.error as exc:
        raise SchemaError(f"{path}.pattern: invalid regex: {exc}") from exc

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
            f"{path}: unsupported schema keyword(s) {sorted(unknown)!r}")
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
        if key in schema and (not _type_ok(schema[key], "integer") or schema[key] < 0):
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
        raise SchemaError(f"{path}: unsupported schema keyword(s) {sorted(unknown)!r}")
    if "const" in schema and not _strict_equal(value, schema["const"]):
        raise SchemaError(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and not any(
            _strict_equal(value, option) for option in schema["enum"]):
        raise SchemaError(f"{path}: {value!r} is not one of {schema['enum']!r}")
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
        if schema.get("uniqueItems") and any(
                _strict_equal(value[i], value[j])
                for i in range(len(value)) for j in range(i + 1, len(value))):
            raise SchemaError(f"{path}: items must be unique")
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
            _check_pattern(schema["pattern"], path)
            if len(value) > MAX_PATTERN_INPUT_CHARS:
                raise SchemaError(f"{path}: too long for pattern check")
            if not re.search(schema["pattern"], value):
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
            raise SchemaError(f"{path}: {value} is below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{path}: {value} exceeds maximum {schema['maximum']}")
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
