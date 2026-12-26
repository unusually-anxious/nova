"""External review round 2: approval_binding, timezones, README drift."""
import pytest

from nova.approval_binding import (
    ApprovalBindingError, canonical_json, load_or_create_approval_key,
    sign_payload, validate_ceiling, verify_payload)
from nova.timezones import is_utc_alias, resolve_timezone


def test_verify_payload_non_ascii_signature_false_not_typeerror():
    assert verify_payload(b"x" * 32, {"a": 1}, "é" * 64) is False


def test_str_key_min_length_enforced():
    with pytest.raises(ApprovalBindingError):
        sign_payload("short", {"a": 1})
    assert sign_payload("x" * 16, {"a": 1})


def test_broken_symlink_approval_key_refused(tmp_path):
    p = tmp_path / "approval.key"
    p.symlink_to(tmp_path / "missing")
    with pytest.raises(ApprovalBindingError):
        load_or_create_approval_key(p)


def test_validate_ceiling_huge_int():
    with pytest.raises(ApprovalBindingError):
        validate_ceiling(10 ** 400)
    assert validate_ceiling(5) == 5.0


def test_canonical_rejects_subclasses():
    class S(str):
        pass

    class I(int):
        pass

    with pytest.raises(ApprovalBindingError):
        canonical_json({"a": S("x")})
    with pytest.raises(ApprovalBindingError):
        canonical_json({"a": I(3)})
    assert canonical_json({"a": "x", "b": 3, "c": True})


def test_timezone_case_insensitive_utc_alias():
    for name in ("utc", "Utc", "etc/utc", "GMT", "zulu"):
        assert is_utc_alias(name)
        assert resolve_timezone(name) is not None


def test_timezone_none_not_coerced():
    with pytest.raises(ValueError):
        resolve_timezone(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resolve_timezone(123)  # type: ignore[arg-type]
