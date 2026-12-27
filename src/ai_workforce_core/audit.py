"""Tamper-evident SHA-256 hash-chained audit ledger with tenant scoping and PII redaction."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from ai_workforce_core.pii import PIIRedactor

GENESIS_HASH: str = "0" * 64


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _canonical_json(payload: dict[str, Any]) -> str:
    """Serialize *payload* into deterministic canonical JSON."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


class AuditEvent(BaseModel):
    """Single immutable audit entry linked to its predecessor by SHA-256 hash."""

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sequence: int
    timestamp: datetime = Field(default_factory=_utc_now)
    tenant_id: str
    actor_id: str
    action: str
    resource: str
    outcome: str = "success"
    metadata: dict[str, Any] = Field(default_factory=dict)
    redaction_counts: dict[str, int] = Field(default_factory=dict)
    prev_hash: str
    entry_hash: str

    def hash_payload(self) -> dict[str, Any]:
        """Return the canonical dictionary covered by ``entry_hash``."""
        ts = self.timestamp
        ts = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
        return {
            "event_id": self.event_id,
            "sequence": self.sequence,
            "timestamp": ts.isoformat(),
            "tenant_id": self.tenant_id,
            "actor_id": self.actor_id,
            "action": self.action,
            "resource": self.resource,
            "outcome": self.outcome,
            "metadata": self.metadata,
            "redaction_counts": self.redaction_counts,
            "prev_hash": self.prev_hash,
        }


def compute_entry_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    """Compute ``SHA-256(prev_hash + ':' + canonical_json(payload))``."""
    canonical = _canonical_json(payload)
    digest_input = f"{prev_hash}:{canonical}".encode()
    return hashlib.sha256(digest_input).hexdigest()


class AuditVerificationResult(BaseModel):
    """Outcome of verifying a tenant's SHA-256 audit chain."""

    valid: bool
    checked_count: int
    tenant_id: str
    tampered_index: int | None = None
    tampered_event_id: str | None = None
    reason: str | None = None


@runtime_checkable
class AuditStore(Protocol):
    """Storage backend interface for ``AuditChain``."""

    def append(self, event: AuditEvent) -> None: ...

    def list_events(self, tenant_id: str | None = None) -> list[AuditEvent]: ...

    def get_last(self, tenant_id: str) -> AuditEvent | None: ...

    def get_by_id(self, event_id: str) -> AuditEvent | None: ...


class InMemoryAuditStore:
    """Thread-safe in-memory ``AuditStore`` partitioned by tenant."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_tenant: dict[str, list[AuditEvent]] = {}
        self._by_id: dict[str, AuditEvent] = {}

    def append(self, event: AuditEvent) -> None:
        with self._lock:
            bucket = self._by_tenant.setdefault(event.tenant_id, [])
            bucket.append(event)
            self._by_id[event.event_id] = event

    def list_events(self, tenant_id: str | None = None) -> list[AuditEvent]:
        with self._lock:
            if tenant_id is not None:
                return list(self._by_tenant.get(tenant_id, ()))
            all_events: list[AuditEvent] = []
            for bucket in self._by_tenant.values():
                all_events.extend(bucket)
            all_events.sort(key=lambda e: (e.timestamp, e.sequence))
            return all_events

    def get_last(self, tenant_id: str) -> AuditEvent | None:
        with self._lock:
            bucket = self._by_tenant.get(tenant_id)
            if not bucket:
                return None
            return bucket[-1]

    def get_by_id(self, event_id: str) -> AuditEvent | None:
        with self._lock:
            return self._by_id.get(event_id)


class AuditChain:
    """Tamper-evident, tenant-scoped SHA-256 hash-chained audit ledger."""

    def __init__(
        self,
        *,
        store: AuditStore | None = None,
        redactor: PIIRedactor | None = None,
        redact_pii: bool = True,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._store: AuditStore = store if store is not None else InMemoryAuditStore()
        self._redactor: PIIRedactor = redactor if redactor is not None else PIIRedactor()
        self._redact_pii = redact_pii
        self._clock: Callable[[], datetime] = clock if clock is not None else _utc_now
        self._lock = threading.Lock()

    @property
    def store(self) -> AuditStore:
        """Underlying ``AuditStore`` instance."""
        return self._store

    def record(
        self,
        *,
        tenant_id: str = "default",
        actor_id: str,
        action: str,
        resource: str,
        outcome: str = "success",
        metadata: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Append a new hash-chained event for *tenant_id* with automatic PII redaction."""
        raw_metadata = dict(metadata) if metadata is not None else {}
        if self._redact_pii:
            sanitized_metadata, redaction_counts = self._redactor.sanitize_with_counts(raw_metadata)
        else:
            sanitized_metadata = raw_metadata
            redaction_counts = {}

        with self._lock:
            previous = self._store.get_last(tenant_id)
            if previous is None:
                sequence = 0
                prev_hash = GENESIS_HASH
            else:
                sequence = previous.sequence + 1
                prev_hash = previous.entry_hash

            now = self._clock()
            now = now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)

            event_id = str(uuid.uuid4())
            draft = AuditEvent(
                event_id=event_id,
                sequence=sequence,
                timestamp=now,
                tenant_id=tenant_id,
                actor_id=actor_id,
                action=action,
                resource=resource,
                outcome=outcome,
                metadata=sanitized_metadata,
                redaction_counts=redaction_counts,
                prev_hash=prev_hash,
                entry_hash="",
            )
            entry_hash = compute_entry_hash(prev_hash, draft.hash_payload())
            event = draft.model_copy(update={"entry_hash": entry_hash})
            self._store.append(event)
            return event

    def verify(self, tenant_id: str = "default") -> AuditVerificationResult:
        """Verify full SHA-256 chain integrity for *tenant_id*.

        Pinpoints the exact index and ``event_id`` of the first tampered or broken entry.
        """
        events = self._store.list_events(tenant_id=tenant_id)
        expected_prev_hash = GENESIS_HASH

        for idx, event in enumerate(events):
            if event.tenant_id != tenant_id:
                return AuditVerificationResult(
                    valid=False,
                    checked_count=idx + 1,
                    tenant_id=tenant_id,
                    tampered_index=idx,
                    tampered_event_id=event.event_id,
                    reason=(
                        f"Tenant mismatch at index {idx}: "
                        f"expected '{tenant_id}', got '{event.tenant_id}'"
                    ),
                )

            if event.sequence != idx:
                return AuditVerificationResult(
                    valid=False,
                    checked_count=idx + 1,
                    tenant_id=tenant_id,
                    tampered_index=idx,
                    tampered_event_id=event.event_id,
                    reason=f"Sequence gap or reorder at index {idx}: got sequence {event.sequence}",
                )

            if event.prev_hash != expected_prev_hash:
                return AuditVerificationResult(
                    valid=False,
                    checked_count=idx + 1,
                    tenant_id=tenant_id,
                    tampered_index=idx,
                    tampered_event_id=event.event_id,
                    reason=(
                        f"Broken chain link at index {idx}: "
                        f"expected prev_hash {expected_prev_hash[:12]}..., "
                        f"got {event.prev_hash[:12]}..."
                    ),
                )

            recomputed = compute_entry_hash(event.prev_hash, event.hash_payload())
            if event.entry_hash != recomputed:
                return AuditVerificationResult(
                    valid=False,
                    checked_count=idx + 1,
                    tenant_id=tenant_id,
                    tampered_index=idx,
                    tampered_event_id=event.event_id,
                    reason=(
                        f"Entry hash mismatch at index {idx} (event {event.event_id}): "
                        f"payload was modified after recording"
                    ),
                )

            expected_prev_hash = event.entry_hash

        return AuditVerificationResult(
            valid=True,
            checked_count=len(events),
            tenant_id=tenant_id,
        )

    def list_events(self, tenant_id: str | None = None) -> list[AuditEvent]:
        """List recorded audit events, optionally scoped to *tenant_id*."""
        return self._store.list_events(tenant_id=tenant_id)
