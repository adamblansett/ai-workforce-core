"""Unit and FastAPI integration tests for ai_workforce_core.security."""

from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from ai_workforce_core import (
    AccessDeniedError,
    Permission,
    RateLimitExceededError,
    RateLimitMiddleware,
    RBACPolicy,
    Role,
    SlidingWindowRateLimiter,
    register_security_handlers,
    require_permission,
)


def test_rbac_deny_by_default() -> None:
    policy = RBACPolicy.default()
    assert policy.has_permission([], Permission.READ) is False
    assert policy.has_permission(["unknown-role"], Permission.READ) is False
    assert policy.has_permission(["viewer"], Permission.WRITE) is False

    with pytest.raises(AccessDeniedError) as exc_info:
        policy.authorize(subject_id="u1", roles=["viewer"], permission=Permission.DELETE)
    assert exc_info.value.status_code == 403


def test_rbac_inheritance_wildcards_and_cycle_protection() -> None:
    policy = RBACPolicy(
        roles=[
            Role(
                name="cycle_a",
                permissions=frozenset({"billing:*"}),
                inherits=frozenset({"cycle_b"}),
            ),
            Role(
                name="cycle_b",
                permissions=frozenset({"tickets:read"}),
                inherits=frozenset({"cycle_a"}),
            ),
            Role(name="super", permissions=frozenset({"*"})),
        ]
    )
    assert policy.has_permission(["cycle_a"], "billing:refund") is True
    assert policy.has_permission(["cycle_a"], "tickets:read") is True
    assert policy.has_permission(["cycle_a"], "tickets:delete") is False
    assert policy.has_permission(["super"], "anything:at:all") is True


def test_default_policy_roles() -> None:
    policy = RBACPolicy.default()
    assert policy.has_permission(["operator"], Permission.READ) is True
    assert policy.has_permission(["operator"], Permission.EXECUTE) is True
    assert policy.has_permission(["operator"], Permission.APPROVE) is False
    assert policy.has_permission(["approver"], Permission.APPROVE) is True
    assert policy.has_permission(["auditor"], Permission.AUDIT_READ) is True
    assert policy.has_permission(["admin"], Permission.DELETE) is True


def test_sliding_window_rate_limiter_enforces_and_expires() -> None:
    now = [1000.0]
    limiter = SlidingWindowRateLimiter(
        max_requests=3,
        window_seconds=10.0,
        clock=lambda: now[0],
    )

    r1 = limiter.enforce("acme:1.2.3.4")
    assert r1.allowed is True and r1.remaining == 2

    now[0] = 1002.0
    r2 = limiter.enforce("acme:1.2.3.4")
    assert r2.allowed is True and r2.remaining == 1

    now[0] = 1004.0
    r3 = limiter.enforce("acme:1.2.3.4")
    assert r3.allowed is True and r3.remaining == 0

    # 4th request within window is rejected with Retry-After = ceil(1000+10 - 1004) = 6
    with pytest.raises(RateLimitExceededError) as exc_info:
        limiter.enforce("acme:1.2.3.4")
    err = exc_info.value
    assert err.status_code == 429
    assert err.retry_after_seconds == 6
    assert err.headers["Retry-After"] == "6"

    # Different tenant/IP key is unaffected
    other = limiter.enforce("beta:1.2.3.4")
    assert other.allowed is True and other.remaining == 2

    # Advance past first entry's expiry (t=1010.1) -> 1 slot opens up
    now[0] = 1010.1
    r4 = limiter.enforce("acme:1.2.3.4")
    assert r4.allowed is True and r4.remaining == 0

    # Reset clears state
    limiter.reset("acme:1.2.3.4")
    assert limiter.check("acme:1.2.3.4").remaining == 2


def test_fastapi_rbac_dependency_and_rate_limit_middleware() -> None:
    now = [50.0]
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=30.0, clock=lambda: now[0])
    policy = RBACPolicy.default()

    app = FastAPI()
    register_security_handlers(app)
    app.add_middleware(
        RateLimitMiddleware,
        limiter=limiter,
        exempt_paths={"/health"},
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/jobs",
        dependencies=[Depends(require_permission(policy, Permission.EXECUTE))],
    )
    def run_job() -> dict[str, str]:
        return {"job": "started"}

    client = TestClient(app)

    # Exempt path bypasses limiter
    for _ in range(5):
        assert client.get("/health").status_code == 200

    # Missing roles -> 403 Forbidden (consumes 1 rate-limit token for tenant-a)
    r_denied = client.post("/jobs", headers={"X-Tenant-ID": "tenant-a", "X-Roles": "viewer"})
    assert r_denied.status_code == 403
    assert r_denied.headers["x-ratelimit-limit"] == "2"
    assert r_denied.headers["x-ratelimit-remaining"] == "1"

    # Operator role -> 200 OK (consumes 2nd token)
    r_ok = client.post(
        "/jobs",
        headers={"X-Tenant-ID": "tenant-a", "X-Roles": "operator", "X-Subject-ID": "bot-1"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json() == {"job": "started"}
    assert r_ok.headers["x-ratelimit-remaining"] == "0"

    # 3rd request for tenant-a -> 429 Too Many Requests with Retry-After
    r_429 = client.post(
        "/jobs",
        headers={"X-Tenant-ID": "tenant-a", "X-Roles": "operator"},
    )
    assert r_429.status_code == 429
    assert int(r_429.headers["retry-after"]) == 30
    assert r_429.json()["error"] == "rate_limit_exceeded"

    # Tenant B still has full budget
    r_other = client.post(
        "/jobs",
        headers={"X-Tenant-ID": "tenant-b", "X-Roles": "admin"},
    )
    assert r_other.status_code == 200
