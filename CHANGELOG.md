# Changelog

All notable changes to `ai-workforce-core` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-29

### Added
- **`handoff`**: Shared timestamp-bound `v1=` HMAC-SHA256 signing and constant-time verification (`sign_handoff_payload`, `verify_handoff_signature`, `build_handoff_headers`, `HandoffSignatureError`) matching `ai-workforce-platform`.
- **`telemetry`**: Zero-dependency thread-safe Prometheus exposition registry (`WorkforceMetrics`, `render_prometheus_text`) and W3C `traceparent` helpers (`TraceContext`, `parse_traceparent`, `generate_traceparent`).

## [0.1.0] - 2026-12-27

### Added
- **`llm_router`**: Multi-provider `LLMRouter` prioritizing local Ollama and vLLM OpenAI-compatible endpoints with automatic ordered fallback, per-provider `CircuitBreaker`, exponential backoff retries with jitter, token & USD cost accounting, and deterministic offline `MOCK` provider support.
- **`pii`**: Deterministic `PIIRedactor` and `RedactionResult` covering emails, US SSNs, Luhn-validated credit cards, phone numbers, JWTs, AWS/GitHub/OpenAI/Stripe keys, generic Bearer tokens, and IPv4 addresses, plus recursive dict/list/tuple/set sanitization.
- **`audit`**: Tamper-evident SHA-256 hash-chained `AuditChain` (`genesis -> prev_hash + canonical_json -> entry_hash`), tenant scoping, automatic metadata PII redaction, `InMemoryAuditStore`, and chain verifier pinpointing exact tampered index and `event_id`.
- **`hitl`**: Human-in-the-loop `HITLGate` state machine returning HTTP `409 Conflict` (`HITLRequiredError` + FastAPI exception handler), enforcing Separation of Duties (`approver_id != requester_id`), TTL expiration, and full audit-chain logging.
- **`ssrf`**: Outbound URL `SSRFGuard` and `validate_outbound_url` enforcing HTTPS (with optional per-host HTTP allowlist), blocking localhost, RFC 1918 private networks, AWS/GCP/Azure metadata endpoints (`169.254.169.254`, `fd00:ec2::254`, `metadata.google.internal`), IPv4-mapped IPv6 (`::ffff:127.0.0.1`), CGNAT (`100.64.0.0/10`), and DNS rebinding attacks, with sync/async `httpx` request hooks.
- **`security`**: Deny-by-default `RBACPolicy` (`Role`, `Permission`, inheritance, wildcard matching) and exact `SlidingWindowRateLimiter` (`RateLimitExceededError` with `Retry-After` headers) plus pure ASGI `RateLimitMiddleware` and FastAPI `require_permission` dependency helpers.
