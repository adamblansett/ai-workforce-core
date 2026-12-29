"""Timestamp-bound HMAC-SHA256 inter-agent handoff signing and verification.

Matches the canonical `v1=` signature format used by `ai-workforce-platform`:
- Timestamp header: `X-Workforce-Timestamp` (UNIX epoch seconds)
- Signature header: `X-Workforce-Signature` (`v1=<hmac_sha256_hex>`)
- Signing input: `{timestamp}.{raw_body}`
"""

from __future__ import annotations

import hashlib
import hmac
import time

SIGNATURE_HEADER = "X-Workforce-Signature"
TIMESTAMP_HEADER = "X-Workforce-Timestamp"
SIGNATURE_PREFIX = "v1="
DEFAULT_REPLAY_WINDOW_SECONDS = 300


class HandoffSignatureError(ValueError):
    """Raised when an inter-agent handoff HMAC signature cannot be verified."""


def _compute_digest(raw_body: bytes, secret: str, timestamp: int) -> str:
    if not secret:
        raise ValueError("Signing secret must not be empty")
    signing_input = f"{timestamp}.".encode() + raw_body
    return hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).hexdigest()


def sign_handoff_payload(
    raw_body: bytes,
    secret: str,
    timestamp: int | None = None,
) -> tuple[str, str]:
    """Sign raw request bytes using timestamp-bound HMAC-SHA256 (`{timestamp}.{raw_body}`).

    Returns a `(timestamp_header_value, signature_header_value)` tuple.
    """
    ts = int(time.time()) if timestamp is None else int(timestamp)
    digest = _compute_digest(raw_body, secret, ts)
    return str(ts), f"{SIGNATURE_PREFIX}{digest}"


def build_handoff_headers(
    raw_body: bytes,
    secret: str,
    timestamp: int | None = None,
) -> dict[str, str]:
    """Return HTTP headers with `X-Workforce-Timestamp`, `X-Workforce-Signature`, and JSON type."""
    ts_header, sig_header = sign_handoff_payload(raw_body, secret, timestamp=timestamp)
    return {
        TIMESTAMP_HEADER: ts_header,
        SIGNATURE_HEADER: sig_header,
        "Content-Type": "application/json",
    }


def verify_handoff_signature(
    raw_body: bytes,
    secret: str,
    timestamp_header: str | None,
    signature_header: str | None,
    *,
    now: int | None = None,
    max_age_seconds: int = DEFAULT_REPLAY_WINDOW_SECONDS,
) -> int:
    """Verify timestamp-bound HMAC-SHA256 signature with replay-window enforcement.

    Uses constant-time comparison (`hmac.compare_digest`) and returns the verified timestamp.
    """
    if not timestamp_header or not signature_header:
        raise HandoffSignatureError(
            f"Missing required headers: {TIMESTAMP_HEADER} and {SIGNATURE_HEADER}"
        )

    try:
        ts = int(timestamp_header.strip())
    except ValueError as exc:
        raise HandoffSignatureError(
            f"Invalid integer value in {TIMESTAMP_HEADER}: {timestamp_header!r}"
        ) from exc

    current_ts = int(time.time()) if now is None else int(now)
    drift = abs(current_ts - ts)
    if drift > max_age_seconds:
        raise HandoffSignatureError(
            f"Timestamp {ts} is outside the {max_age_seconds}s replay window (drift={drift}s)"
        )

    sig_value = signature_header.strip()
    if not sig_value.startswith(SIGNATURE_PREFIX):
        raise HandoffSignatureError(
            f"Signature header must start with {SIGNATURE_PREFIX!r}"
        )

    provided_digest = sig_value[len(SIGNATURE_PREFIX) :]
    expected_digest = _compute_digest(raw_body, secret, ts)
    if not hmac.compare_digest(provided_digest, expected_digest):
        raise HandoffSignatureError("HMAC-SHA256 signature mismatch")

    return ts
