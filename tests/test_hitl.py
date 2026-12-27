"""Unit and FastAPI integration tests for ai_workforce_core.hitl."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_workforce_core import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ApprovalStateError,
    ApprovalStatus,
    AuditChain,
    HITLGate,
    HITLRequiredError,
    SeparationOfDutiesError,
    register_hitl_handler,
)


def test_require_approval_raises_409_and_logs_audit() -> None:
    audit = AuditChain()
    gate = HITLGate(audit_chain=audit, default_ttl_seconds=600)

    with pytest.raises(HITLRequiredError) as exc_info:
        gate.require_approval(
            tenant_id="acme",
            requester_id="agent-billing",
            action="invoice.refund",
            resource="inv:999",
            payload={"amount_usd": 5000, "customer_email": "vip@acme.com"},
            reason="High-value refund",
        )

    err = exc_info.value
    assert err.status_code == 409
    body = err.to_response_dict()
    assert body["error"] == "hitl_approval_required"
    assert body["status_code"] == 409
    assert body["request_id"] == err.request.request_id

    events = audit.list_events("acme")
    assert len(events) == 1
    assert events[0].action == "hitl.requested"
    # Verify PII in payload was redacted in the audit ledger!
    assert events[0].metadata["payload"]["customer_email"] == "[REDACTED:EMAIL]"
    assert audit.verify("acme").valid is True


def test_separation_of_duties_blocks_self_approval_and_self_rejection() -> None:
    audit = AuditChain()
    gate = HITLGate(audit_chain=audit)
    req = gate.request_approval(
        tenant_id="acme",
        requester_id="alice",
        action="db.drop_table",
        resource="prod.users",
    )

    with pytest.raises(SeparationOfDutiesError):
        gate.approve(req.request_id, approver_id="alice", note="Approving myself")

    with pytest.raises(SeparationOfDutiesError):
        gate.reject(req.request_id, approver_id=" alice ", note="Self-rejecting")

    # Request remains PENDING and SoD violations are audited
    refreshed = gate.get_request(req.request_id)
    assert refreshed is not None
    assert refreshed.status == ApprovalStatus.PENDING

    sod_events = [e for e in audit.list_events("acme") if e.action == "hitl.sod_violation"]
    assert len(sod_events) == 2
    assert all(e.outcome == "denied" for e in sod_events)


def test_approval_lifecycle_and_execution_pass_through() -> None:
    audit = AuditChain()
    gate = HITLGate(audit_chain=audit)

    with pytest.raises(HITLRequiredError) as exc_info:
        gate.require_approval(
            tenant_id="acme",
            requester_id="alice",
            action="iam.grant_admin",
            resource="user:charlie",
        )
    req_id = exc_info.value.request.request_id

    # Still pending -> still raises 409
    with pytest.raises(HITLRequiredError):
        gate.require_approval(
            tenant_id="acme",
            requester_id="alice",
            action="iam.grant_admin",
            resource="user:charlie",
            approval_id=req_id,
        )

    decision = gate.approve(req_id, approver_id="bob", note="Ticket SEC-101 verified")
    assert decision.approved is True
    assert decision.status == ApprovalStatus.APPROVED
    assert decision.approver_id == "bob"

    approved_req = gate.require_approval(
        tenant_id="acme",
        requester_id="alice",
        action="iam.grant_admin",
        resource="user:charlie",
        approval_id=req_id,
    )
    assert approved_req.status == ApprovalStatus.APPROVED
    assert approved_req.approver_id == "bob"

    # Double decision is rejected
    with pytest.raises(ApprovalStateError):
        gate.reject(req_id, approver_id="carol")

    assert audit.verify("acme").valid is True


def test_rejection_and_scope_mismatch_block_execution() -> None:
    audit = AuditChain()
    gate = HITLGate(audit_chain=audit)
    req = gate.request_approval(
        tenant_id="acme",
        requester_id="alice",
        action="deploy.prod",
        resource="svc:payments",
    )
    gate.reject(req.request_id, approver_id="bob", note="Freeze window active")

    with pytest.raises(ApprovalStateError, match="rejected"):
        gate.require_approval(
            tenant_id="acme",
            requester_id="alice",
            action="deploy.prod",
            resource="svc:payments",
            approval_id=req.request_id,
        )

    # Approve another request and verify resource mismatch is rejected
    req2 = gate.request_approval(
        tenant_id="acme",
        requester_id="alice",
        action="deploy.prod",
        resource="svc:payments",
    )
    gate.approve(req2.request_id, approver_id="bob")
    with pytest.raises(ApprovalStateError, match="does not match"):
        gate.require_approval(
            tenant_id="acme",
            requester_id="alice",
            action="deploy.prod",
            resource="svc:different",
            approval_id=req2.request_id,
        )


def test_ttl_expiration_blocks_decision_and_execution() -> None:
    now = [datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)]
    audit = AuditChain(clock=lambda: now[0])
    gate = HITLGate(audit_chain=audit, default_ttl_seconds=60, clock=lambda: now[0])

    req = gate.request_approval(
        tenant_id="acme",
        requester_id="alice",
        action="db.migrate",
        resource="prod",
    )

    # Advance clock past TTL
    now[0] = now[0] + timedelta(seconds=61)

    with pytest.raises(ApprovalExpiredError):
        gate.approve(req.request_id, approver_id="bob")

    with pytest.raises(ApprovalExpiredError):
        gate.require_approval(
            tenant_id="acme",
            requester_id="alice",
            action="db.migrate",
            resource="prod",
            approval_id=req.request_id,
        )

    expired_list = gate.list_requests(tenant_id="acme", status=ApprovalStatus.EXPIRED)
    assert len(expired_list) == 1
    assert any(e.action == "hitl.expired" for e in audit.list_events("acme"))


def test_unknown_approval_id_raises_not_found() -> None:
    gate = HITLGate()
    with pytest.raises(ApprovalNotFoundError):
        gate.approve("missing-id", approver_id="bob")


def test_fastapi_http_409_integration() -> None:
    audit = AuditChain()
    gate = HITLGate(audit_chain=audit)
    app = FastAPI()
    register_hitl_handler(app)

    @app.post("/refund")
    def refund(approval_id: str | None = None) -> dict[str, str]:
        approved = gate.require_approval(
            tenant_id="acme",
            requester_id="agent-1",
            action="refund.execute",
            resource="order:123",
            approval_id=approval_id,
        )
        return {"status": "refunded", "approved_by": str(approved.approver_id)}

    client = TestClient(app)

    # First call without approval -> HTTP 409 Conflict
    resp1 = client.post("/refund")
    assert resp1.status_code == 409
    data1 = resp1.json()
    assert data1["error"] == "hitl_approval_required"
    request_id = data1["request_id"]

    # Human reviewer approves
    gate.approve(request_id, approver_id="manager-jane")

    # Retry with approval_id -> HTTP 200 OK
    resp2 = client.post("/refund", params={"approval_id": request_id})
    assert resp2.status_code == 200
    assert resp2.json() == {"status": "refunded", "approved_by": "manager-jane"}
