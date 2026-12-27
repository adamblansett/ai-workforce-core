"""RBAC policy evaluator, sliding-window rate limiter, and FastAPI security helpers."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, MutableMapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Permission(StrEnum):
    """Common built-in permissions for AI Workforce services."""

    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    EXECUTE = "execute"
    APPROVE = "approve"
    AUDIT_READ = "audit:read"
    ADMIN = "admin"


class Role(BaseModel):
    """Named RBAC role granting explicit permissions and optional parent role inheritance."""

    model_config = ConfigDict(frozen=True)

    name: str
    permissions: frozenset[str] = Field(default_factory=frozenset)
    inherits: frozenset[str] = Field(default_factory=frozenset)
    description: str = ""


class AccessDeniedError(PermissionError):
    """Raised when a subject lacks the required RBAC permission (HTTP 403 Forbidden)."""

    status_code: int = 403

    def __init__(
        self,
        *,
        subject_id: str,
        roles: Iterable[str],
        permission: str,
        detail: str | None = None,
    ) -> None:
        self.subject_id = subject_id
        self.roles = tuple(roles)
        self.permission = permission
        self.detail = detail or (
            f"Access denied for subject '{subject_id}': missing permission '{permission}'"
        )
        super().__init__(self.detail)


def _permission_matches(granted: str, required: str) -> bool:
    if granted == "*" or granted == required:
        return True
    if granted.endswith(":*"):
        prefix = granted[:-1]  # keeps trailing ':'
        return required.startswith(prefix)
    return False


class RBACPolicy:
    """Deny-by-default Role-Based Access Control evaluator with inheritance and wildcards."""

    def __init__(self, roles: Iterable[Role] | None = None) -> None:
        self._roles: dict[str, Role] = {}
        if roles is not None:
            for role in roles:
                self.add_role(role)

    def add_role(self, role: Role) -> None:
        """Register or replace a :class:`Role` in this policy."""
        self._roles[role.name] = role

    def get_role(self, name: str) -> Role | None:
        """Look up a registered role by name."""
        return self._roles.get(name)

    def effective_permissions(self, roles: Iterable[str]) -> frozenset[str]:
        """Resolve all direct and inherited permissions for *roles* with cycle protection."""
        visited: set[str] = set()
        perms: set[str] = set()
        stack = list(roles)

        while stack:
            role_name = stack.pop()
            if role_name in visited:
                continue
            visited.add(role_name)
            role = self._roles.get(role_name)
            if role is None:
                continue
            perms.update(role.permissions)
            for parent in role.inherits:
                if parent not in visited:
                    stack.append(parent)

        return frozenset(perms)

    def has_permission(
        self,
        roles: Iterable[str],
        permission: str | Permission,
    ) -> bool:
        """Return ``True`` if any role grants *permission* (deny-by-default)."""
        required = str(permission)
        if not required:
            return False
        granted = self.effective_permissions(roles)
        return any(_permission_matches(perm, required) for perm in granted)

    def authorize(
        self,
        *,
        subject_id: str,
        roles: Iterable[str],
        permission: str | Permission,
    ) -> None:
        """Assert *subject_id* holds *permission*, raising :class:`AccessDeniedError` otherwise."""
        role_tuple = tuple(roles)
        required = str(permission)
        if not self.has_permission(role_tuple, required):
            raise AccessDeniedError(
                subject_id=subject_id,
                roles=role_tuple,
                permission=required,
            )

    @classmethod
    def default(cls) -> RBACPolicy:
        """Create a sensible default RBAC policy for AI Workforce services."""
        return cls(
            roles=[
                Role(
                    name="viewer",
                    permissions=frozenset({Permission.READ.value}),
                    description="Read-only access",
                ),
                Role(
                    name="operator",
                    permissions=frozenset({Permission.WRITE.value, Permission.EXECUTE.value}),
                    inherits=frozenset({"viewer"}),
                    description="Execute agent tasks and mutations",
                ),
                Role(
                    name="approver",
                    permissions=frozenset({Permission.APPROVE.value}),
                    inherits=frozenset({"viewer"}),
                    description="Approve or reject HITL gates",
                ),
                Role(
                    name="auditor",
                    permissions=frozenset({Permission.AUDIT_READ.value}),
                    inherits=frozenset({"viewer"}),
                    description="Inspect and verify audit chains",
                ),
                Role(
                    name="admin",
                    permissions=frozenset({"*"}),
                    description="Full administrative access",
                ),
            ]
        )


class RateLimitResult(BaseModel):
    """Decision metadata returned by :class:`SlidingWindowRateLimiter`."""

    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: float
    retry_after_seconds: int = 0

    def to_headers(self) -> dict[str, str]:
        """Format standard rate-limit HTTP response headers."""
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(self.remaining),
            "X-RateLimit-Reset": str(math.ceil(self.reset_after_seconds)),
        }
        if not self.allowed:
            headers["Retry-After"] = str(self.retry_after_seconds)
        return headers


class RateLimitExceededError(Exception):
    """Raised when a tenant/IP exceeds its sliding-window request budget (HTTP 429)."""

    status_code: int = 429

    def __init__(
        self,
        *,
        key: str,
        limit: int,
        window_seconds: float,
        retry_after_seconds: int,
    ) -> None:
        self.key = key
        self.limit = limit
        self.window_seconds = window_seconds
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            f"Rate limit exceeded for '{key}' ({limit} requests per {window_seconds}s). "
            f"Retry after {retry_after_seconds}s."
        )

    @property
    def headers(self) -> dict[str, str]:
        """Standard HTTP 429 headers including ``Retry-After``."""
        return {
            "Retry-After": str(self.retry_after_seconds),
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": "0",
        }


class SlidingWindowRateLimiter:
    """Thread-safe exact sliding-window rate limiter keyed by tenant and/or client IP."""

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")

        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._lock = threading.Lock()
        self._windows: dict[str, deque[float]] = {}

    @property
    def max_requests(self) -> int:
        return self._max_requests

    @property
    def window_seconds(self) -> float:
        return self._window_seconds

    def check(self, key: str, *, cost: int = 1) -> RateLimitResult:
        """Evaluate and consume *cost* units for *key* if within the sliding window budget."""
        if cost < 1:
            raise ValueError("cost must be >= 1")

        now = self._clock()
        cutoff = now - self._window_seconds

        with self._lock:
            entries = self._windows.get(key)
            if entries is None:
                entries = deque()
                self._windows[key] = entries

            while entries and entries[0] <= cutoff:
                entries.popleft()

            if len(entries) + cost > self._max_requests:
                if entries:
                    oldest_expiry = max(0.0, (entries[0] + self._window_seconds) - now)
                else:
                    oldest_expiry = self._window_seconds
                retry_after = max(1, math.ceil(oldest_expiry))
                return RateLimitResult(
                    allowed=False,
                    limit=self._max_requests,
                    remaining=0,
                    reset_after_seconds=round(oldest_expiry, 4),
                    retry_after_seconds=retry_after,
                )

            for _ in range(cost):
                entries.append(now)

            remaining = max(0, self._max_requests - len(entries))
            reset_after = max(0.0, (entries[0] + self._window_seconds) - now)
            return RateLimitResult(
                allowed=True,
                limit=self._max_requests,
                remaining=remaining,
                reset_after_seconds=round(reset_after, 4),
                retry_after_seconds=0,
            )

    def enforce(self, key: str, *, cost: int = 1) -> RateLimitResult:
        """Check rate limit for *key*, raising :class:`RateLimitExceededError` if blocked."""
        result = self.check(key, cost=cost)
        if not result.allowed:
            raise RateLimitExceededError(
                key=key,
                limit=self._max_requests,
                window_seconds=self._window_seconds,
                retry_after_seconds=result.retry_after_seconds,
            )
        return result

    def reset(self, key: str | None = None) -> None:
        """Clear rate-limit counters for *key* or for all keys when ``None``."""
        with self._lock:
            if key is None:
                self._windows.clear()
            else:
                self._windows.pop(key, None)


# --- Optional FastAPI / Starlette integration helpers ---

ASGIApp = Callable[
    [
        MutableMapping[str, Any],
        Callable[[], Awaitable[MutableMapping[str, Any]]],
        Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ],
    Awaitable[None],
]


def _default_asgi_key_extractor(scope: MutableMapping[str, Any]) -> str:
    headers_raw = scope.get("headers") or ()
    tenant = "default"
    for raw_name, raw_val in headers_raw:
        if raw_name.lower() == b"x-tenant-id":
            decoded = raw_val.decode("latin-1").strip()
            if decoded:
                tenant = decoded
            break
    client = scope.get("client")
    ip = client[0] if client and isinstance(client[0], str) else "unknown"
    return f"{tenant}:{ip}"


class RateLimitMiddleware:
    """Pure ASGI middleware applying :class:`SlidingWindowRateLimiter` with ``Retry-After``."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        limiter: SlidingWindowRateLimiter,
        key_extractor: Callable[[MutableMapping[str, Any]], str] | None = None,
        exempt_paths: Iterable[str] = (),
    ) -> None:
        self._app = app
        self._limiter = limiter
        self._key_extractor = key_extractor or _default_asgi_key_extractor
        self._exempt_paths = frozenset(exempt_paths)

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
        send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http" or scope.get("path") in self._exempt_paths:
            await self._app(scope, receive, send)
            return

        key = self._key_extractor(scope)
        result = self._limiter.check(key)

        if not result.allowed:
            try:
                from starlette.responses import JSONResponse
            except ImportError as err:
                raise RuntimeError(
                    "Install the optional 'fastapi' extra "
                    "(`pip install ai-workforce-core[fastapi]`) to use RateLimitMiddleware."
                ) from err

            response = JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limit_exceeded",
                    "status_code": 429,
                    "detail": f"Too many requests. Retry after {result.retry_after_seconds}s.",
                    "retry_after": result.retry_after_seconds,
                },
                headers=result.to_headers(),
            )
            await response(scope, receive, send)
            return

        extra_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in result.to_headers().items()
        ]

        async def _send_with_headers(message: MutableMapping[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                existing = list(message.get("headers") or [])
                existing.extend(extra_headers)
                message = {**message, "headers": existing}
            await send(message)

        await self._app(scope, receive, _send_with_headers)


def require_permission(
    policy: RBACPolicy,
    permission: str | Permission,
    *,
    roles_extractor: Callable[[Any], Iterable[str]] | None = None,
    subject_extractor: Callable[[Any], str] | None = None,
) -> Callable[[Any], None]:
    """Return a FastAPI dependency enforcing *permission* via *policy*.

    By default, reads roles from ``request.state.roles`` (if set) or the comma-separated
    ``X-Roles`` header, and subject ID from ``request.state.subject_id`` or ``X-Subject-ID``.
    """
    try:
        from fastapi import HTTPException, Request
    except ImportError as imp_err:
        raise RuntimeError(
            "Install the optional 'fastapi' extra (`pip install ai-workforce-core[fastapi]`) "
            "to use require_permission."
        ) from imp_err

    required = str(permission)

    def _extract_roles(request: Any) -> list[str]:
        if roles_extractor is not None:
            return list(roles_extractor(request))
        state_roles = getattr(request.state, "roles", None)
        if state_roles is not None:
            return [str(r).strip() for r in state_roles if str(r).strip()]
        header_val = request.headers.get("x-roles", "")
        return [r.strip() for r in header_val.split(",") if r.strip()]

    def _extract_subject(request: Any) -> str:
        if subject_extractor is not None:
            return subject_extractor(request)
        state_sub = getattr(request.state, "subject_id", None)
        if isinstance(state_sub, str) and state_sub:
            return state_sub
        return str(request.headers.get("x-subject-id", "anonymous"))

    def _dependency(request: Any) -> None:
        roles = _extract_roles(request)
        subject_id = _extract_subject(request)
        try:
            policy.authorize(subject_id=subject_id, roles=roles, permission=required)
        except AccessDeniedError as err:
            raise HTTPException(status_code=403, detail=err.detail) from err

    # Bind the concrete Starlette/FastAPI Request type so FastAPI injects the Request object
    # even when `from __future__ import annotations` is active.
    _dependency.__annotations__ = {"request": Request, "return": None}
    return _dependency


async def rate_limit_exception_handler(_request: Any, exc: RateLimitExceededError) -> Any:
    """FastAPI/Starlette exception handler converting ``RateLimitExceededError`` into HTTP 429."""
    from starlette.responses import JSONResponse

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "rate_limit_exceeded",
            "status_code": exc.status_code,
            "detail": str(exc),
            "retry_after": exc.retry_after_seconds,
        },
        headers=exc.headers,
    )


async def access_denied_exception_handler(_request: Any, exc: AccessDeniedError) -> Any:
    """FastAPI/Starlette exception handler converting ``AccessDeniedError`` into HTTP 403."""
    from starlette.responses import JSONResponse

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "access_denied",
            "status_code": exc.status_code,
            "detail": exc.detail,
            "permission": exc.permission,
        },
    )


def register_security_handlers(app: Any) -> None:
    """Register rate-limit (429) and RBAC access-denied (403) handlers on a FastAPI app."""
    app.add_exception_handler(RateLimitExceededError, rate_limit_exception_handler)
    app.add_exception_handler(AccessDeniedError, access_denied_exception_handler)
