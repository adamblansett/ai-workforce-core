# ai-workforce-core

[![CI](https://github.com/adamblansett/ai-workforce-core/actions/workflows/ci.yml/badge.svg)](https://github.com/adamblansett/ai-workforce-core/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Shared Python 3.11+ core library powering the self-hosted **Autonomous AI Workforce** suite. It consolidates six production-hardened security, routing, and governance primitives into one minimal, strictly typed (`mypy --strict`) package:

1. **`LLMRouter`** — Local-first multi-provider LLM routing (Ollama & vLLM prioritized over cloud), per-provider `CircuitBreaker`, exponential backoff with jitter, token/cost accounting, and deterministic offline mocks.
2. **`PIIRedactor`** — Deterministic PII & secret redaction (emails, US SSNs, Luhn-validated credit cards, phones, JWTs, AWS/GitHub/OpenAI/Stripe keys, Bearer tokens, IPv4) with structured counts and recursive container sanitization.
3. **`AuditChain`** — Tamper-evident, tenant-scoped SHA-256 hash-chained audit ledger (`genesis -> prev_hash + canonical_json -> entry_hash`) with automatic metadata PII redaction and pinpoint tamper detection.
4. **`HITLGate`** — Human-in-the-loop approval state machine returning **HTTP 409 Conflict** (`HITLRequiredError` + FastAPI handler), enforcing Separation of Duties (`approver_id != requester_id`), TTL expiry, and audit logging.
5. **`SSRFGuard`** — Outbound URL security validator blocking localhost, RFC 1918 private ranges, cloud IMDS (`169.254.169.254`, `fd00:ec2::254`, `metadata.google.internal`), IPv4-mapped IPv6 (`::ffff:127.0.0.1`), CGNAT (`100.64.0.0/10`), and DNS rebinding, with `httpx` request hooks.
6. **`RBACPolicy` & `SlidingWindowRateLimiter`** — Deny-by-default RBAC with role inheritance/wildcards and tenant/IP sliding-window rate limiting with `Retry-After` headers and FastAPI/ASGI helpers.

> **Important Library Disclaimer (No Compliance or Security Warranty):**
> `ai-workforce-core`—including its LLM router, PII redaction utilities, audit chain, HITL gates, SSRF guard, and middleware helpers—is provided **"as is"**, without warranty of any kind, under the MIT License. Users are solely responsible for tenant isolation, secret management, HITL approval enforcement, and regulatory compliance in downstream applications.
> **AI & Automated Output Notice:** AI models and automated tools can make mistakes—outputs may be inaccurate, incomplete, outdated, or hallucinated and do not constitute financial, investment, accounting, tax, legal, or other professional advice. Always verify results independently with a qualified professional before acting or relying on them.
> **No Liability (Use at Your Own Risk):** Neither the author nor any contributors shall be held liable for any direct, indirect, incidental, consequential, financial, or other damages, losses, penalties, or decisions arising from the use of or reliance on this software or its outputs.

---

## Installation

```bash
pip install ai-workforce-core
```

With optional FastAPI / Starlette middleware and exception handlers:

```bash
pip install "ai-workforce-core[fastapi]"
```

For local development:

```bash
pip install -e ".[dev,fastapi]"
ruff check src tests
mypy --strict src
pytest -v
```

---

## Quickstart

### 1. Local-First `LLMRouter` with Circuit Breakers & Failover

```python
import asyncio
from ai_workforce_core import (
    LLMMessage,
    LLMRequest,
    LLMRouter,
    ProviderConfig,
    ProviderKind,
)

router = LLMRouter(
    providers=[
        ProviderConfig(
            name="ollama-local",
            kind=ProviderKind.OLLAMA,
            base_url="http://localhost:11434/v1",
            model="llama3.2",
            failure_threshold=3,
            recovery_timeout_seconds=30.0,
        ),
        ProviderConfig(
            name="openai-fallback",
            kind=ProviderKind.OPENAI_COMPATIBLE,
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            api_key="sk-...",
            cost_per_1k_input_tokens=0.00015,
            cost_per_1k_output_tokens=0.00060,
        ),
    ]
)

async def main() -> None:
    response = await router.complete(
        LLMRequest(messages=[LLMMessage(role="user", content="Triage ticket #1042")])
    )
    print(response.provider_name, response.content)
    print(router.usage_summary())

asyncio.run(main())
```

### 2. Deterministic `PIIRedactor`

```python
from ai_workforce_core import PIIRedactor

redactor = PIIRedactor()
result = redactor.redact("Refund to alice@acme.com, SSN 123-45-6789, card 4532-0151-1283-0366")
print(result.text)
# Refund to [REDACTED:EMAIL], SSN [REDACTED:SSN], card [REDACTED:CREDIT_CARD]
print(result.counts)
# {'email': 1, 'credit_card': 1, 'ssn': 1}

clean_payload = redactor.sanitize({"user": {"email": "bob@acme.com"}, "ip": "10.0.0.4"})
```

### 3. Tamper-Evident SHA-256 `AuditChain`

```python
from ai_workforce_core import AuditChain

chain = AuditChain()
chain.record(
    tenant_id="acme",
    actor_id="agent-support",
    action="ticket.escalate",
    resource="ticket:1042",
    metadata={"customer_email": "alice@acme.com"},  # automatically redacted
)

verification = chain.verify(tenant_id="acme")
assert verification.valid is True
assert verification.checked_count == 1
```

### 4. HTTP 409 `HITLGate` with Separation of Duties

```python
from fastapi import FastAPI
from ai_workforce_core import AuditChain, HITLGate, register_hitl_handler

audit = AuditChain()
gate = HITLGate(audit_chain=audit, default_ttl_seconds=900)

app = FastAPI()
register_hitl_handler(app)  # Converts HITLRequiredError -> HTTP 409 Conflict JSON

@app.post("/refunds/{order_id}")
def issue_refund(order_id: str, approval_id: str | None = None) -> dict[str, str]:
    approved = gate.require_approval(
        tenant_id="acme",
        requester_id="agent-billing",
        action="refund.execute",
        resource=f"order:{order_id}",
        approval_id=approval_id,
    )
    return {"status": "refunded", "approved_by": str(approved.approver_id)}
```

### 5. Outbound `SSRFGuard` & Safe `httpx` Client

```python
from ai_workforce_core import SSRFGuard, validate_outbound_url

validate_outbound_url("https://api.example.com/webhooks/events")

guard = SSRFGuard(allow_http_hosts={"webhooks.internal.example.com"})
with guard.create_client() as client:
    # Automatically validates every outbound request and blocks IMDS / private / rebinding targets
    resp = client.get("https://api.example.com/health")
```

### 6. Deny-by-Default `RBACPolicy` & `SlidingWindowRateLimiter`

```python
from fastapi import Depends, FastAPI
from ai_workforce_core import (
    Permission,
    RateLimitMiddleware,
    RBACPolicy,
    SlidingWindowRateLimiter,
    register_security_handlers,
    require_permission,
)

policy = RBACPolicy.default()
limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60.0)

app = FastAPI()
register_security_handlers(app)
app.add_middleware(RateLimitMiddleware, limiter=limiter, exempt_paths={"/health"})

@app.post("/agents/run", dependencies=[Depends(require_permission(policy, Permission.EXECUTE))])
def run_agent() -> dict[str, str]:
    return {"status": "queued"}
```

---

## Autonomous AI Workforce Suite

`ai-workforce-core` is the shared foundation extracted for Phase 3 unification across the self-hosted Autonomous AI Workforce repositories by [Adam Blansett](https://adamblansett.com):

- [`ai-workforce-platform`](https://github.com/adamblansett/ai-workforce-platform) — Control plane & multi-agent orchestration platform
- [`ai-customer-service`](https://github.com/adamblansett/ai-customer-service) — Autonomous customer support & ticket triage agent
- [`ai-hr-platform`](https://github.com/adamblansett/ai-hr-platform) — Autonomous HR operations & onboarding platform
- [`ai-it-admin`](https://github.com/adamblansett/ai-it-admin) — Autonomous IT helpdesk & infrastructure administrator
- [`ai-paralegal`](https://github.com/adamblansett/ai-paralegal) — Autonomous legal document review & research assistant
- [`ai-recruiter`](https://github.com/adamblansett/ai-recruiter) — Autonomous candidate sourcing & screening agent
- [`ai-security-brain`](https://github.com/adamblansett/ai-security-brain) — Autonomous security operations & threat response brain
- [`ai-dba-mcp`](https://github.com/adamblansett/ai-dba-mcp) — Autonomous database administration MCP server
- [`virtual-assistant`](https://github.com/adamblansett/virtual-assistant) — Personal autonomous virtual assistant

More projects and architecture write-ups at **[adamblansett.com](https://adamblansett.com)**.

## License

MIT License — Copyright (c) 2026 Adam Blansett. See [LICENSE](LICENSE).
