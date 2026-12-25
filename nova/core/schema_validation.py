"""Small, dependency-free JSON-Schema-style validation for tool arguments.

v1.1 requirement: structured tool arguments are validated against a declared
schema (types, required fields, additionalProperties, enums, ranges, string
lengths, patterns, nested objects/arrays) before approval or execution.
``inspect.signature.bind`` alone is never relied on for safety.
"""

from __future__ import annotations

import math
import re
from typing import Any


class SchemaError(ValueError):
    """Raised when arguments (or a schema itself) fail validation."""


_TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}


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
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected == "null":
        return value is None
    return False


def validate_schema(schema: Any, path: str = "$schema") -> None:
    """Validate that a declared schema is itself well-formed (bounded subset)."""
    if schema is None:
        return
    if not isinstance(schema, dict):
        raise SchemaError(f"{path}: schema must be an object")
    stype = schema.get("type")
    if stype is not None:
        types = stype if isinstance(stype, list) else [stype]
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
        try:
            re.compile(str(schema["pattern"]))
        except re.error as exc:
            raise SchemaError(f"{path}.pattern: invalid regex: {exc}") from exc
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise SchemaError(f"{path}.enum: must be an array")
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, dict):
            raise SchemaError(f"{path}.properties: must be an object")
        for name, sub in props.items():
            validate_schema(sub, f"{path}.properties.{name}")
    if "items" in schema:
        validate_schema(schema["items"], f"{path}.items")
    additional = schema.get("additionalProperties")
    if isinstance(additional, dict):
        validate_schema(additional, f"{path}.additionalProperties")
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
                validate_schema(sub, f"{path}.{combiner}[{i}]")


def validate_args(args: Any, schema: dict | None, path: str = "$") -> None:
    """Validate ``args`` against ``schema``; raise SchemaError on any violation."""
    if schema is None:
        # No declared schema: still require a JSON object of JSON-safe values.
        if not isinstance(args, dict):
            raise SchemaError(f"{path}: arguments must be an object")
        _validate_json_safe(args, path)
        return
    _validate(args, schema, path)


def _validate_json_safe(value: Any, path: str) -> None:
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
            _validate_json_safe(item, f"{path}[{i}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise SchemaError(f"{path}: object keys must be strings")
            _validate_json_safe(v, f"{path}.{k}")
        return
    raise SchemaError(f"{path}: value of type {type(value).__name__} is not JSON-safe")


def _validate(value: Any, schema: dict, path: str) -> None:
    if "const" in schema and value != schema["const"]:
        raise SchemaError(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{path}: {value!r} is not one of {schema['enum']!r}")
    for combiner in ("allOf",):
        for sub in schema.get(combiner, []):
            _validate(value, sub, path)
    if "anyOf" in schema:
        errors = []
        for sub in schema["anyOf"]:
            try:
                _validate(value, sub, path)
                break
            except SchemaError as exc:
                errors.append(str(exc))
        else:
            raise SchemaError(f"{path}: does not match any allowed schema ({'; '.join(errors)})")
    if "oneOf" in schema:
        matches = 0
        for sub in schema["oneOf"]:
            try:
                _validate(value, sub, path)
                matches += 1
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
                _validate(item, props[key], f"{path}.{key}")
            elif additional is False:
                raise SchemaError(f"{path}: unexpected property {key!r}")
            elif isinstance(additional, dict):
                _validate(item, additional, f"{path}.{key}")
            else:
                _validate_json_safe(item, f"{path}.{key}")
    elif isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise SchemaError(f"{path}: too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaError(f"{path}: too many items")
        if schema.get("uniqueItems") and len({repr(v) for v in value}) != len(value):
            raise SchemaError(f"{path}: items must be unique")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                _validate(item, item_schema, f"{path}[{i}]")
        else:
            _validate_json_safe(value, path)
    elif isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise SchemaError(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaError(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(str(schema["pattern"]), value):
            raise SchemaError(f"{path}: does not match pattern {schema['pattern']!r}")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise SchemaError(f"{path}: non-finite numbers are not allowed")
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
            if divisor and abs(value / divisor - round(value / divisor)) > 1e-9:
                raise SchemaError(f"{path}: {value} is not a multiple of {divisor}")
