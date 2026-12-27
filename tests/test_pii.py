"""Unit tests for ai_workforce_core.pii."""

from __future__ import annotations

import copy

from ai_workforce_core import PIIRedactor, RedactionResult, luhn_check


def test_luhn_check_valid_and_invalid() -> None:
    assert luhn_check("4532015112830366") is True  # Valid Visa
    assert luhn_check("4532-0151-1283-0366") is True
    assert luhn_check("378282246310005") is True  # Valid 15-digit Amex
    assert luhn_check("4532015112830367") is False  # Bad check digit
    assert luhn_check("0000000000000000") is False  # All zeros rejected
    assert luhn_check("1234567890") is False  # Too short


def test_redact_email_and_ssn() -> None:
    redactor = PIIRedactor()
    res = redactor.redact("Contact alice.smith+ops@example.com, SSN 123-45-6789.")
    assert isinstance(res, RedactionResult)
    assert res.redacted is True
    assert res.text == "Contact [REDACTED:EMAIL], SSN [REDACTED:SSN]."
    assert res.counts == {"email": 1, "ssn": 1}
    assert res.total_redactions == 2


def test_ssn_rejects_invalid_area_and_serial_numbers() -> None:
    redactor = PIIRedactor()
    # 000, 666, 9xx area numbers and 0000 serials are invalid SSNs
    text = "Refs: 000-12-3456, 666-12-3456, 912-12-3456, 123-00-3456, 123-45-0000."
    res = redactor.redact(text)
    assert res.counts.get("ssn", 0) == 0
    assert res.text == text


def test_credit_card_luhn_prevents_false_positives() -> None:
    redactor = PIIRedactor()
    valid_cc = "4532-0151-1283-0366"
    invalid_order_id = "4532-0151-1283-0367"
    res = redactor.redact(f"Card {valid_cc} paid order {invalid_order_id}")
    assert "[REDACTED:CREDIT_CARD]" in res.text
    assert invalid_order_id in res.text
    assert res.counts == {"credit_card": 1}


def test_redact_phone_numbers() -> None:
    redactor = PIIRedactor()
    res = redactor.redact("Call (415) 555-0199 or +1-212-555-0142. Date: 2026-12-27.")
    assert res.counts == {"phone": 2}
    assert "415" not in res.text
    assert "212" not in res.text
    assert "2026-12-27" in res.text


def test_redact_jwt_and_cloud_api_secrets() -> None:
    redactor = PIIRedactor()
    jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    )
    aws_id = "AKIAIOSFODNN7EXAMPLE"
    gh_tok = "ghp_" + "A" * 36
    openai_key = "sk-proj-" + "b" * 32
    stripe_key = "sk_live_" + "c" * 24
    bearer = "Bearer " + "z" * 28

    text = (
        f"jwt={jwt} aws={aws_id} gh={gh_tok} openai={openai_key} "
        f"stripe={stripe_key} auth={bearer}"
    )
    res = redactor.redact(text)
    assert res.counts == {
        "jwt": 1,
        "aws_key": 1,
        "github_token": 1,
        "openai_key": 1,
        "stripe_key": 1,
        "bearer_token": 1,
    }
    assert jwt not in res.text
    assert aws_id not in res.text
    assert gh_tok not in res.text
    assert openai_key not in res.text
    assert stripe_key not in res.text
    assert "Bearer [REDACTED:BEARER_TOKEN]" in res.text


def test_redact_aws_secret_access_key_assignment() -> None:
    redactor = PIIRedactor()
    secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    res = redactor.redact(f'aws_secret_access_key="{secret}"')
    assert secret not in res.text
    assert res.text == 'aws_secret_access_key="[REDACTED:AWS_KEY]"'
    assert res.counts == {"aws_key": 1}


def test_redact_ipv4_and_ignore_invalid_quads() -> None:
    redactor = PIIRedactor()
    res = redactor.redact("Client 192.168.10.42 vs invalid 999.168.10.42 and v1.2.3")
    assert res.text == "Client [REDACTED:IPV4] vs invalid 999.168.10.42 and v1.2.3"
    assert res.counts == {"ipv4": 1}


def test_recursive_sanitize_does_not_mutate_input() -> None:
    redactor = PIIRedactor()
    payload = {
        "user": {"email": "bob@corp.io", "ip": "10.0.0.5"},
        "notes": ["SSN 123-45-6789", {"token": "ghp_" + "9" * 36}],
        "tags": ("safe", "alice@corp.io"),
        "count": 42,
    }
    snapshot = copy.deepcopy(payload)
    sanitized, counts = redactor.sanitize_with_counts(payload)

    assert payload == snapshot  # Original untouched
    assert sanitized["user"]["email"] == "[REDACTED:EMAIL]"
    assert sanitized["user"]["ip"] == "[REDACTED:IPV4]"
    assert sanitized["notes"][0] == "SSN [REDACTED:SSN]"
    assert sanitized["notes"][1]["token"] == "[REDACTED:GITHUB_TOKEN]"
    assert sanitized["tags"] == ("safe", "[REDACTED:EMAIL]")
    assert sanitized["count"] == 42
    assert counts == {"email": 2, "ipv4": 1, "ssn": 1, "github_token": 1}


def test_category_controls_and_custom_patterns() -> None:
    redactor = PIIRedactor(
        disabled_categories={"ipv4"},
        extra_patterns={"employee_id": r"EMP-\d{6}"},
    )
    res = redactor.redact("Host 10.1.2.3 accessed by EMP-123456 (a@b.com)")
    assert "10.1.2.3" in res.text
    assert "[REDACTED:EMPLOYEE_ID]" in res.text
    assert "[REDACTED:EMAIL]" in res.text
    assert res.counts == {"email": 1, "employee_id": 1}


def test_empty_and_clean_text_returns_zero_counts() -> None:
    redactor = PIIRedactor()
    assert redactor.redact("").redacted is False
    clean = redactor.redact("Hello autonomous workforce platform")
    assert clean.redacted is False
    assert clean.total_redactions == 0
    assert clean.text == "Hello autonomous workforce platform"
