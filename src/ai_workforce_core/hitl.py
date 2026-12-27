"""Human-in-the-loop (HITL) approval state machine with HTTP 409 Conflict and SoD enforcement."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from ai_workforce_core.audit import AuditChain


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ApprovalStatus(StrEnum):
    """Lifecycle states for a HITL approval request."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class ApprovalRequest(BaseModel):
    """Represents a high-risk mutation gated behind human approval."""

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str
    requester_id: str
    action: str
    resource: str
    payload: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    status: ApprovalStatus = ApprovalStatus.PENDING
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None = None
    approver_id: str | None = None
    decision_note: str | None = None


class ApprovalDecision(BaseModel):
    """Immutable record of an approval or rejection decision."""

    request_id: str
    approver_id: str
    approved: bool
    note: str = ""
    decided_at: datetime
    status: ApprovalStatus


class HITLRequiredError(Exception):
    """Raised when an operation requires human approval before execution (HTTP 409 Conflict)."""

    status_code: int = 409

    def __init__(self, request: ApprovalRequest, detail: str | None = None) -> None:
        self.request = request
        self.detail = detail or (
            f"Human approval required for action '{request.action}' on '{request.resource}' "
            f"(request_id={request.request_id})."
        )
        super().__init__(self.detail)

    def to_response_dict(self) -> dict[str, Any]:
        """Serialize into a standard HTTP 409 Conflict JSON body."""
        return {
            "error": "hitl_approval_required",
            "status_code": self.status_code,
            "detail": self.detail,
            "request_id": self.request.request_id,
            "tenant_id": self.request.tenant_id,
            "action": self.request.action,
            "resource": self.request.resource,
            "status": self.request.status.value,
            "expires_at": self.request.expires_at.isoformat(),
        }


class SeparationOfDutiesError(PermissionError):
    """Raised when a requester attempts to approve or reject their own HITL request."""

    status_code: int = 403


class ApprovalExpiredError(ValueError):
    """Raised when an approval request has passed its TTL."""

    status_code: int = 410


class ApprovalNotFoundError(KeyError):
    """Raised when an approval request ID does not exist."""

    status_code: int = 404


class ApprovalStateError(ValueError):
    """Raised when an approval request is not in a valid state for the requested transition."""

    status_code: int = 409


class HITLGate:
    """Human-in-the-loop approval state machine enforcing SoD, TTLs, and audit logging."""

    def __init__(
        self,
        *,
        audit_chain: AuditChain | None = None,
        default_ttl_seconds: int = 900,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be positive")
        self._audit_chain = audit_chain
        self._default_ttl_seconds = default_ttl_seconds
        self._clock: Callable[[], datetime] = clock if clock is not None else _utc_now
        self._lock = threading.Lock()
        self._requests: dict[str, ApprovalRequest] = {}

    def _now(self) -> datetime:
        now = self._clock()
        return now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)

    def _log(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        action: str,
        resource: str,
        outcome: str,
        metadata: dict[str, Any],
    ) -> None:
        if self._audit_chain is not None:
            self._audit_chain.record(
                tenant_id=tenant_id,
                actor_id=actor_id,
                action=action,
                resource=resource,
                outcome=outcome,
                metadata=metadata,
            )

    def _expire_if_needed(self, req: ApprovalRequest, now: datetime) -> ApprovalRequest:
        if req.status == ApprovalStatus.PENDING and now >= req.expires_at:
            expired = req.model_copy(
                update={"status": ApprovalStatus.EXPIRED, "decided_at": now}
            )
            self._requests[req.request_id] = expired
            self._log(
                tenant_id=expired.tenant_id,
                actor_id="system:hitl",
                action="hitl.expired",
                resource=expired.resource,
                outcome="expired",
                metadata={
                    "request_id": expired.request_id,
                    "gated_action": expired.action,
                    "requester_id": expired.requester_id,
                },
            )
            return expired
        return req

    def request_approval(
        self,
        *,
        tenant_id: str = "default",
        requester_id: str,
        action: str,
        resource: str,
        payload: dict[str, Any] | None = None,
        reason: str = "",
        ttl_seconds: int | None = None,
    ) -> ApprovalRequest:
        """Create a new ``PENDING`` approval request and record it in the audit chain."""
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl_seconds
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive")

        now = self._now()
        req = ApprovalRequest(
            tenant_id=tenant_id,
            requester_id=requester_id,
            action=action,
            resource=resource,
            payload=dict(payload) if payload is not None else {},
            reason=reason,
            status=ApprovalStatus.PENDING,
            created_at=now,
            expires_at=now + timedelta(seconds=ttl),
        )
        with self._lock:
            self._requests[req.request_id] = req

        self._log(
            tenant_id=tenant_id,
            actor_id=requester_id,
            action="hitl.requested",
            resource=resource,
            outcome="pending",
            metadata={
                "request_id": req.request_id,
                "gated_action": action,
                "reason": reason,
                "expires_at": req.expires_at.isoformat(),
                "payload": req.payload,
            },
        )
        return req

    def require_approval(
        self,
        *,
        tenant_id: str = "default",
        requester_id: str,
        action: str,
        resource: str,
        payload: dict[str, Any] | None = None,
        reason: str = "",
        approval_id: str | None = None,
        ttl_seconds: int | None = None,
    ) -> ApprovalRequest:
        """Enforce HITL approval before executing a high-risk mutation.

        - If ``approval_id`` is ``None``, creates a pending request and raises
          :class:`HITLRequiredError` (HTTP 409 Conflict).
        - If ``approval_id`` points to an approved, non-expired request matching the
          tenant, action, and resource, returns the approved :class:`ApprovalRequest`.
        - If still pending, raises :class:`HITLRequiredError`.
        - If rejected or expired, raises :class:`ApprovalStateError` or
          :class:`ApprovalExpiredError`.
        """
        if approval_id is None:
            req = self.request_approval(
                tenant_id=tenant_id,
                requester_id=requester_id,
                action=action,
                resource=resource,
                payload=payload,
                reason=reason,
                ttl_seconds=ttl_seconds,
            )
            raise HITLRequiredError(req)

        with self._lock:
            req_opt = self._requests.get(approval_id)
            if req_opt is None:
                raise ApprovalNotFoundError(f"Approval request '{approval_id}' not found")
            req = self._expire_if_needed(req_opt, self._now())

        if req.tenant_id != tenant_id or req.action != action or req.resource != resource:
            raise ApprovalStateError(
                f"Approval request '{approval_id}' does not match "
                f"tenant='{tenant_id}', action='{action}', resource='{resource}'"
            )

        if req.status == ApprovalStatus.EXPIRED:
            raise ApprovalExpiredError(f"Approval request '{approval_id}' has expired")
        if req.status == ApprovalStatus.REJECTED:
            raise ApprovalStateError(f"Approval request '{approval_id}' was rejected")
        if req.status == ApprovalStatus.PENDING:
            raise HITLRequiredError(req)

        return req

    def decide(
        self,
        *,
        request_id: str,
        approver_id: str,
        approved: bool,
        note: str = "",
    ) -> ApprovalDecision:
        """Approve or reject a pending request while enforcing Separation of Duties."""
        normalized_approver = approver_id.strip()
        if not normalized_approver:
            raise ValueError("approver_id must be non-empty")

        now = self._now()
        with self._lock:
            req_opt = self._requests.get(request_id)
            if req_opt is None:
                raise ApprovalNotFoundError(f"Approval request '{request_id}' not found")

            req = self._expire_if_needed(req_opt, now)
            if req.status == ApprovalStatus.EXPIRED:
                raise ApprovalExpiredError(f"Approval request '{request_id}' has expired")
            if req.status != ApprovalStatus.PENDING:
                raise ApprovalStateError(
                    f"Approval request '{request_id}' is already {req.status.value}"
                )

            if normalized_approver == req.requester_id.strip():
                self._log(
                    tenant_id=req.tenant_id,
                    actor_id=normalized_approver,
                    action="hitl.sod_violation",
                    resource=req.resource,
                    outcome="denied",
                    metadata={
                        "request_id": req.request_id,
                        "gated_action": req.action,
                        "requester_id": req.requester_id,
                        "attempted_decision": "approve" if approved else "reject",
                    },
                )
                raise SeparationOfDutiesError(
                    f"Separation of Duties violation: requester '{req.requester_id}' "
                    f"cannot decide their own approval request '{request_id}'"
                )

            new_status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
            updated = req.model_copy(
                update={
                    "status": new_status,
                    "decided_at": now,
                    "approver_id": normalized_approver,
                    "decision_note": note,
                }
            )
            self._requests[request_id] = updated

        self._log(
            tenant_id=updated.tenant_id,
            actor_id=normalized_approver,
            action="hitl.approved" if approved else "hitl.rejected",
            resource=updated.resource,
            outcome=new_status.value,
            metadata={
                "request_id": updated.request_id,
                "gated_action": updated.action,
                "requester_id": updated.requester_id,
                "note": note,
            },
        )

        return ApprovalDecision(
            request_id=updated.request_id,
            approver_id=normalized_approver,
            approved=approved,
            note=note,
            decided_at=now,
            status=new_status,
        )

    def approve(self, request_id: str, *, approver_id: str, note: str = "") -> ApprovalDecision:
        """Convenience helper to approve *request_id*."""
        return self.decide(request_id=request_id, approver_id=approver_id, approved=True, note=note)

    def reject(self, request_id: str, *, approver_id: str, note: str = "") -> ApprovalDecision:
        """Convenience helper to reject *request_id*."""
        return self.decide(
            request_id=request_id, approver_id=approver_id, approved=False, note=note
        )

    def get_request(self, request_id: str) -> ApprovalRequest | None:
        """Retrieve a request by ID, updating its status if its TTL has elapsed."""
        with self._lock:
            req = self._requests.get(request_id)
            if req is None:
                return None
            return self._expire_if_needed(req, self._now())

    def list_requests(
        self,
        *,
        tenant_id: str | None = None,
        status: ApprovalStatus | None = None,
    ) -> list[ApprovalRequest]:
        """List requests, optionally filtered by tenant and current status."""
        now = self._now()
        with self._lock:
            results: list[ApprovalRequest] = []
            for req in list(self._requests.values()):
                refreshed = self._expire_if_needed(req, now)
                if tenant_id is not None and refreshed.tenant_id != tenant_id:
                    continue
                if status is not None and refreshed.status != status:
                    continue
                results.append(refreshed)
            return results


async def hitl_exception_handler(_request: Any, exc: HITLRequiredError) -> Any:
    """FastAPI/Starlette exception handler converting ``HITLRequiredError`` into HTTP 409."""
    try:
        from starlette.responses import JSONResponse
    except ImportError as err:
        raise RuntimeError(
            "Install the optional 'fastapi' extra (`pip install ai-workforce-core[fastapi]`) "
            "to use FastAPI/Starlette HITL exception handlers."
        ) from err

    return JSONResponse(status_code=exc.status_code, content=exc.to_response_dict())


def register_hitl_handler(app: Any) -> None:
    """Register :func:`hitl_exception_handler` on a FastAPI or Starlette application."""
    app.add_exception_handler(HITLRequiredError, hitl_exception_handler)
