"""Unit tests for ai_workforce_core.llm_router."""

from __future__ import annotations

import random

import httpx
import pytest

from ai_workforce_core import (
    AllProvidersFailedError,
    CircuitBreaker,
    CircuitState,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMRouter,
    ProviderConfig,
    ProviderKind,
    TokenUsage,
)


async def _noop_sleep(_seconds: float) -> None:
    return None


def _sample_request(text: str = "Summarize incident #42") -> LLMRequest:
    return LLMRequest(messages=[LLMMessage(role="user", content=text)])


def test_local_providers_are_prioritized_ahead_of_cloud() -> None:
    router = LLMRouter(
        providers=[
            ProviderConfig(
                name="cloud-openai",
                kind=ProviderKind.OPENAI_COMPATIBLE,
                base_url="https://api.openai.com/v1",
                model="gpt-4o-mini",
                priority=1,
            ),
            ProviderConfig(
                name="local-vllm",
                kind=ProviderKind.VLLM,
                base_url="http://localhost:8000/v1",
                model="qwen2.5-14b",
                priority=20,
            ),
            ProviderConfig(
                name="local-ollama",
                kind=ProviderKind.OLLAMA,
                base_url="http://localhost:11434/v1",
                model="llama3.2",
                priority=10,
            ),
        ]
    )
    assert [p.name for p in router.providers] == ["local-ollama", "local-vllm", "cloud-openai"]


def test_circuit_breaker_state_transitions() -> None:
    now = [100.0]
    cb = CircuitBreaker(
        failure_threshold=2,
        recovery_timeout_seconds=15.0,
        clock=lambda: now[0],
    )
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request() is True

    cb.record_failure()
    assert cb.state == CircuitState.CLOSED

    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False

    # Advance past recovery timeout -> HALF_OPEN allows 1 probe call
    now[0] += 15.0
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.allow_request() is True
    assert cb.allow_request() is False  # Second concurrent probe blocked

    # Probe fails -> immediately re-opens
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    # Advance again -> probe succeeds -> CLOSED
    now[0] += 15.0
    assert cb.allow_request() is True
    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.failure_count == 0


async def test_offline_mock_provider_and_usage_accounting() -> None:
    router = LLMRouter(
        providers=[
            ProviderConfig(
                name="offline-mock",
                kind=ProviderKind.MOCK,
                model="mock-v1",
                cost_per_1k_input_tokens=0.001,
                cost_per_1k_output_tokens=0.002,
            )
        ]
    )
    resp = await router.complete(_sample_request("Hello deterministic world"))
    assert resp.provider_name == "offline-mock"
    assert "[mock:offline-mock]" in resp.content
    assert resp.usage.total_tokens > 0
    assert resp.estimated_cost_usd > 0

    summary = router.usage_summary()
    assert summary.total_requests == 1
    assert summary.total_tokens == resp.usage.total_tokens
    assert summary.by_provider["offline-mock"].requests == 1


async def test_retry_with_backoff_succeeds_before_failover() -> None:
    sleep_calls: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    attempts = {"count": 0}

    def flaky_local(_req: LLMRequest, _cfg: ProviderConfig) -> str:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise TimeoutError("transient ollama timeout")
        return "recovered local reply"

    router = LLMRouter(
        providers=[
            ProviderConfig(
                name="ollama-local",
                kind=ProviderKind.OLLAMA,
                model="llama3.2",
                max_retries=2,
                base_backoff_seconds=0.1,
            ),
            ProviderConfig(
                name="cloud-fallback",
                kind=ProviderKind.MOCK,
                model="cloud-mini",
            ),
        ],
        mock_handlers={"ollama-local": flaky_local},
        sleep_fn=record_sleep,
        rng=random.Random(42),
    )

    resp = await router.complete(_sample_request())
    assert resp.provider_name == "ollama-local"
    assert resp.content == "recovered local reply"
    assert resp.attempts == 2
    assert resp.fallback_from == []
    assert len(sleep_calls) == 1
    assert 0.1 <= sleep_calls[0] <= 0.15


async def test_circuit_breaker_opens_and_fails_over_automatically() -> None:
    now = [0.0]
    local_calls = {"count": 0}

    def always_fail(_req: LLMRequest, _cfg: ProviderConfig) -> str:
        local_calls["count"] += 1
        raise ConnectionError("local Ollama down")

    def cloud_ok(_req: LLMRequest, cfg: ProviderConfig) -> LLMResponse:
        return LLMResponse(
            content="cloud answer",
            provider_name=cfg.name,
            model=cfg.model,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    router = LLMRouter(
        providers=[
            ProviderConfig(
                name="ollama-local",
                kind=ProviderKind.OLLAMA,
                model="llama3.2",
                max_retries=0,
                failure_threshold=2,
                recovery_timeout_seconds=60.0,
            ),
            ProviderConfig(
                name="cloud-backup",
                kind=ProviderKind.OPENAI_COMPATIBLE,
                model="gpt-4o-mini",
                cost_per_1k_input_tokens=0.00015,
                cost_per_1k_output_tokens=0.00060,
            ),
        ],
        mock_handlers={"ollama-local": always_fail, "cloud-backup": cloud_ok},
        clock=lambda: now[0],
        sleep_fn=_noop_sleep,
    )

    # Call 1 & 2 hit local, fail, and fail over to cloud -> breaker opens after 2nd failure
    r1 = await router.complete(_sample_request())
    r2 = await router.complete(_sample_request())
    assert r1.provider_name == "cloud-backup"
    assert r1.fallback_from == ["ollama-local"]
    assert r2.provider_name == "cloud-backup"
    assert local_calls["count"] == 2
    assert router.get_circuit_breaker("ollama-local").state == CircuitState.OPEN

    # Call 3 skips local completely because circuit breaker is OPEN
    r3 = await router.complete(_sample_request())
    assert r3.provider_name == "cloud-backup"
    assert local_calls["count"] == 2  # Still 2!

    summary = router.usage_summary()
    assert summary.total_requests == 3
    assert summary.total_tokens == 450
    assert summary.total_cost_usd > 0


async def test_all_providers_failed_raises_aggregated_error() -> None:
    def boom(_req: LLMRequest, cfg: ProviderConfig) -> str:
        raise RuntimeError(f"{cfg.name} crashed")

    router = LLMRouter(
        providers=[
            ProviderConfig(name="p1", kind=ProviderKind.OLLAMA, model="m1", max_retries=0),
            ProviderConfig(
                name="p2", kind=ProviderKind.OPENAI_COMPATIBLE, model="m2", max_retries=0
            ),
        ],
        mock_handlers={"p1": boom, "p2": boom},
        sleep_fn=_noop_sleep,
    )

    with pytest.raises(AllProvidersFailedError) as exc_info:
        await router.complete(_sample_request())

    assert set(exc_info.value.errors.keys()) == {"p1", "p2"}
    assert "p1 crashed" in exc_info.value.errors["p1"]


async def test_openai_compatible_http_transport_integration() -> None:
    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://localhost:11434/v1/chat/completions"
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "choices": [{"message": {"role": "assistant", "content": "All systems green."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        router = LLMRouter(
            providers=[
                ProviderConfig(
                    name="ollama",
                    kind=ProviderKind.OLLAMA,
                    base_url="http://localhost:11434/v1",
                    model="llama3.2",
                    api_key="local-key",
                    extra_headers={"X-Service": "workforce"},
                )
            ],
            http_client=client,
        )
        resp = await router.complete(_sample_request("Status check"))

    assert resp.content == "All systems green."
    assert resp.usage.total_tokens == 25
    assert captured_headers["authorization"] == "Bearer local-key"
    assert captured_headers["x-service"] == "workforce"
