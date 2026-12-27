"""Unit tests for ai_workforce_core.audit."""

from __future__ import annotations

from datetime import UTC, datetime

from ai_workforce_core import (
    GENESIS_HASH,
    AuditChain,
    AuditEvent,
    InMemoryAuditStore,
)


def test_chain_genesis_and_sequential_links() -> None:
    chain = AuditChain()
    e0 = chain.record(tenant_id="acme", actor_id="agent-1", action="read", resource="doc:1")
    e1 = chain.record(tenant_id="acme", actor_id="agent-1", action="write", resource="doc:2")
    e2 = chain.record(tenant_id="acme", actor_id="agent-2", action="delete", resource="doc:3")

    assert e0.sequence == 0
    assert e0.prev_hash == GENESIS_HASH
    assert len(e0.entry_hash) == 64

    assert e1.sequence == 1
    assert e1.prev_hash == e0.entry_hash

    assert e2.sequence == 2
    assert e2.prev_hash == e1.entry_hash

    result = chain.verify(tenant_id="acme")
    assert result.valid is True
    assert result.checked_count == 3
    assert result.tampered_index is None
    assert result.tampered_event_id is None


def test_tenant_scoping_isolates_hash_chains() -> None:
    chain = AuditChain()
    a0 = chain.record(tenant_id="tenant-a", actor_id="u1", action="login", resource="auth")
    b0 = chain.record(tenant_id="tenant-b", actor_id="u2", action="login", resource="auth")
    a1 = chain.record(tenant_id="tenant-a", actor_id="u1", action="query", resource="db")

    assert a0.prev_hash == GENESIS_HASH
    assert b0.prev_hash == GENESIS_HASH
    assert a1.prev_hash == a0.entry_hash
    assert len(chain.list_events(tenant_id="tenant-a")) == 2
    assert len(chain.list_events(tenant_id="tenant-b")) == 1
    assert len(chain.list_events()) == 3
    assert chain.verify("tenant-a").valid is True
    assert chain.verify("tenant-b").valid is True


def test_automatic_pii_redaction_on_metadata() -> None:
    chain = AuditChain()
    event = chain.record(
        tenant_id="acme",
        actor_id="support-agent",
        action="ticket.reply",
        resource="ticket:42",
        metadata={
            "customer_email": "jane@example.com",
            "note": "SSN 123-45-6789 verified from 10.2.3.4",
        },
    )

    assert event.metadata["customer_email"] == "[REDACTED:EMAIL]"
    assert event.metadata["note"] == "SSN [REDACTED:SSN] verified from [REDACTED:IPV4]"
    assert event.redaction_counts == {"email": 1, "ssn": 1, "ipv4": 1}
    assert chain.verify("acme").valid is True


def test_tamper_detection_pinpoints_modified_payload() -> None:
    store = InMemoryAuditStore()
    chain = AuditChain(store=store)
    chain.record(tenant_id="acme", actor_id="u1", action="step0", resource="r0")
    target = chain.record(tenant_id="acme", actor_id="u1", action="step1", resource="r1")
    chain.record(tenant_id="acme", actor_id="u1", action="step2", resource="r2")

    # Tamper directly with the stored event at index 1
    tampered = target.model_copy(update={"outcome": "forged"})
    store._by_tenant["acme"][1] = tampered

    result = chain.verify("acme")
    assert result.valid is False
    assert result.tampered_index == 1
    assert result.tampered_event_id == target.event_id
    assert result.reason is not None and "hash mismatch" in result.reason.lower()


def test_tamper_detection_catches_broken_prev_hash_link() -> None:
    store = InMemoryAuditStore()
    chain = AuditChain(store=store)
    chain.record(tenant_id="acme", actor_id="u1", action="step0", resource="r0")
    e1 = chain.record(tenant_id="acme", actor_id="u1", action="step1", resource="r1")
    e2 = chain.record(tenant_id="acme", actor_id="u1", action="step2", resource="r2")

    # Replace index 2 with a forged prev_hash
    forged = e2.model_copy(update={"prev_hash": "f" * 64})
    store._by_tenant["acme"][2] = forged

    result = chain.verify("acme")
    assert result.valid is False
    assert result.tampered_index == 2
    assert result.tampered_event_id == e2.event_id
    assert e1.entry_hash != forged.prev_hash


def test_tamper_detection_catches_deleted_middle_event() -> None:
    store = InMemoryAuditStore()
    chain = AuditChain(store=store)
    chain.record(tenant_id="acme", actor_id="u1", action="step0", resource="r0")
    chain.record(tenant_id="acme", actor_id="u1", action="step1", resource="r1")
    e2 = chain.record(tenant_id="acme", actor_id="u1", action="step2", resource="r2")

    del store._by_tenant["acme"][1]

    result = chain.verify("acme")
    assert result.valid is False
    assert result.tampered_index == 1
    assert result.tampered_event_id == e2.event_id
    assert result.reason is not None and "sequence" in result.reason.lower()


def test_empty_tenant_chain_verifies_valid_and_lookup_by_id() -> None:
    store = InMemoryAuditStore()
    fixed_time = datetime(2026, 12, 27, 1, 0, 0, tzinfo=UTC)
    chain = AuditChain(store=store, clock=lambda: fixed_time, redact_pii=False)

    assert chain.verify("nonexistent").valid is True
    assert chain.verify("nonexistent").checked_count == 0

    event = chain.record(
        tenant_id="acme",
        actor_id="u1",
        action="raw",
        resource="r",
        metadata={"email": "keep@me.com"},
    )
    assert isinstance(event, AuditEvent)
    assert event.metadata["email"] == "keep@me.com"
    assert store.get_by_id(event.event_id) == event
