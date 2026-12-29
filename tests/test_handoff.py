"""Tests for shared v1= HMAC-SHA256 inter-agent handoff signing and verification."""

from __future__ import annotations

import pytest

from ai_workforce_core import (
    SIGNATURE_HEADER,
    SIGNATURE_PREFIX,
    TIMESTAMP_HEADER,
    HandoffSignatureError,
    build_handoff_headers,
    sign_handoff_payload,
    verify_handoff_signature,
)


def test_sign_and_verify_handoff_roundtrip() -> None:
    body = b'{"po_number":"PO-1001","amount_usd":1250}'
    headers = build_handoff_headers(body, "super-secret", timestamp=1_700_000_000)

    assert headers[TIMESTAMP_HEADER] == "1700000000"
    assert headers[SIGNATURE_HEADER].startswith(SIGNATURE_PREFIX)
    assert headers["Content-Type"] == "application/json"

    verified_ts = verify_handoff_signature(
        body,
        "super-secret",
        headers[TIMESTAMP_HEADER],
        headers[SIGNATURE_HEADER],
        now=1_700_000_120,
    )
    assert verified_ts == 1_700_000_000


def test_verify_handoff_rejects_missing_tampered_prefix_and_replay() -> None:
    body = b'{"ok":true}'
    ts, sig = sign_handoff_payload(body, "secret-1", timestamp=1_700_000_000)

    with pytest.raises(HandoffSignatureError, match="Missing required headers"):
        verify_handoff_signature(body, "secret-1", None, sig, now=1_700_000_000)

    with pytest.raises(HandoffSignatureError, match="Invalid integer"):
        verify_handoff_signature(body, "secret-1", "not-a-ts", sig, now=1_700_000_000)

    with pytest.raises(HandoffSignatureError, match="replay window"):
        verify_handoff_signature(body, "secret-1", ts, sig, now=1_700_000_600)

    with pytest.raises(HandoffSignatureError, match="must start with"):
        verify_handoff_signature(body, "secret-1", ts, f"sha256={sig[3:]}", now=1_700_000_010)

    with pytest.raises(HandoffSignatureError, match="mismatch"):
        verify_handoff_signature(b'{"ok":false}', "secret-1", ts, sig, now=1_700_000_010)
