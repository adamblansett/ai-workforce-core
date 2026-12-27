"""Multi-provider LLM router prioritizing local Ollama/vLLM with circuit breakers and failover."""

from __future__ import annotations

import asyncio
import inspect
import random
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from enum import StrEnum
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field


class CircuitState(StrEnum):
    """States of a per-provider circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Thread-safe circuit breaker guarding an individual LLM provider."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_seconds <= 0:
            raise ValueError("recovery_timeout_seconds must be > 0")
        if half_open_max_calls < 1:
            raise ValueError("half_open_max_calls must be >= 1")

        self._failure_threshold = failure_threshold
        self._recovery_timeout_seconds = recovery_timeout_seconds
        self._half_open_max_calls = half_open_max_calls
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._lock = threading.Lock()
        self._state: CircuitState = CircuitState.CLOSED
        self._failure_count: int = 0
        self._opened_at: float | None = None
        self._half_open_in_flight: int = 0

    @property
    def state(self) -> CircuitState:
        """Current circuit breaker state, evaluating recovery timeout lazily."""
        with self._lock:
            return self._current_state_unlocked()

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    def _current_state_unlocked(self) -> CircuitState:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self._recovery_timeout_seconds
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_in_flight = 0
        return self._state

    def allow_request(self) -> bool:
        """Return ``True`` if a call may proceed through this breaker."""
        with self._lock:
            current = self._current_state_unlocked()
            if current == CircuitState.CLOSED:
                return True
            if current == CircuitState.OPEN:
                return False
            # HALF_OPEN: permit limited probe traffic.
            if self._half_open_in_flight < self._half_open_max_calls:
                self._half_open_in_flight += 1
                return True
            return False

    def record_success(self) -> None:
        """Record a successful call, closing the circuit and resetting failures."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = 0

    def record_failure(self) -> None:
        """Record a failed call, opening the circuit once threshold is reached."""
        with self._lock:
            current = self._current_state_unlocked()
            if current == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._half_open_in_flight = 0
                self._failure_count += 1
                return

            self._failure_count += 1
            if self._failure_count >= self._failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()

    def reset(self) -> None:
        """Manually reset the circuit breaker to ``CLOSED``."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = 0


class ProviderKind(StrEnum):
    """Supported LLM provider endpoint kinds."""

    OLLAMA = "ollama"
    VLLM = "vllm"
    OPENAI_COMPATIBLE = "openai_compatible"
    MOCK = "mock"


class ProviderConfig(BaseModel):
    """Configuration for a single LLM backend endpoint."""

    name: str
    kind: ProviderKind = ProviderKind.OPENAI_COMPATIBLE
    base_url: str = ""
    model: str
    api_key: str | None = None
    priority: int = 100
    is_local: bool | None = None
    timeout_seconds: float = 30.0
    max_retries: int = 2
    base_backoff_seconds: float = 0.2
    cost_per_1k_input_tokens: float = 0.0
    cost_per_1k_output_tokens: float = 0.0
    failure_threshold: int = 3
    recovery_timeout_seconds: float = 30.0
    extra_headers: dict[str, str] = Field(default_factory=dict)

    @property
    def effective_is_local(self) -> bool:
        """True if this provider is local (Ollama/vLLM or explicitly marked local)."""
        if self.is_local is not None:
            return self.is_local
        return self.kind in (ProviderKind.OLLAMA, ProviderKind.VLLM)


class LLMMessage(BaseModel):
    """Single chat message in OpenAI-compatible role/content format."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class LLMRequest(BaseModel):
    """Chat completion request submitted to :class:`LLMRouter`."""

    messages: list[LLMMessage] = Field(min_length=1)
    model: str | None = None
    temperature: float = 0.2
    max_tokens: int | None = None
    tenant_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    """Prompt, completion, and total token counts."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    """Normalized chat completion response with cost, latency, and failover telemetry."""

    content: str
    provider_name: str
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    attempts: int = 1
    fallback_from: list[str] = Field(default_factory=list)


class ProviderUsageStats(BaseModel):
    """Aggregated token & cost accounting for a single provider."""

    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


class UsageSummary(BaseModel):
    """Aggregated token & cost accounting across all providers."""

    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    by_provider: dict[str, ProviderUsageStats] = Field(default_factory=dict)


class LLMRouterError(RuntimeError):
    """Base exception raised by :class:`LLMRouter`."""


class AllProvidersFailedError(LLMRouterError):
    """Raised when every configured provider fails or has an open circuit breaker."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors
        details = "; ".join(f"{name}: {msg}" for name, msg in errors.items())
        super().__init__(f"All LLM providers failed: {details}")


MockHandler = Callable[
    [LLMRequest, ProviderConfig],
    str | LLMResponse | Awaitable[str | LLMResponse],
]


class LLMRouter:
    """Multi-provider LLM router prioritizing local Ollama/vLLM with circuit breakers & failover."""

    def __init__(
        self,
        providers: Iterable[ProviderConfig],
        *,
        prefer_local: bool = True,
        mock_handlers: Mapping[str, MockHandler] | None = None,
        http_client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        raw_providers = list(providers)
        if not raw_providers:
            raise ValueError("LLMRouter requires at least one ProviderConfig")

        seen: set[str] = set()
        for p in raw_providers:
            if p.name in seen:
                raise ValueError(f"Duplicate provider name: '{p.name}'")
            seen.add(p.name)

        indexed = list(enumerate(raw_providers))
        if prefer_local:
            indexed.sort(
                key=lambda item: (not item[1].effective_is_local, item[1].priority, item[0])
            )
        else:
            indexed.sort(key=lambda item: (item[1].priority, item[0]))

        self._providers: list[ProviderConfig] = [p for _, p in indexed]
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._sleep: Callable[[float], Awaitable[None]] = (
            sleep_fn if sleep_fn is not None else asyncio.sleep
        )
        self._rng: random.Random = rng if rng is not None else random.Random()
        self._http_client = http_client
        self._mock_handlers: dict[str, MockHandler] = dict(mock_handlers or {})
        self._breakers: dict[str, CircuitBreaker] = {
            p.name: CircuitBreaker(
                failure_threshold=p.failure_threshold,
                recovery_timeout_seconds=p.recovery_timeout_seconds,
                clock=self._clock,
            )
            for p in self._providers
        }
        self._stats_lock = threading.Lock()
        self._stats: dict[str, ProviderUsageStats] = {
            p.name: ProviderUsageStats() for p in self._providers
        }

    @property
    def providers(self) -> list[ProviderConfig]:
        """Ordered list of providers as evaluated during routing."""
        return list(self._providers)

    def get_circuit_breaker(self, provider_name: str) -> CircuitBreaker:
        """Retrieve the :class:`CircuitBreaker` for *provider_name*."""
        return self._breakers[provider_name]

    def register_mock_handler(self, provider_name: str, handler: MockHandler) -> None:
        """Register or replace an offline mock handler for *provider_name*."""
        self._mock_handlers[provider_name] = handler

    def usage_summary(self) -> UsageSummary:
        """Return aggregated token and USD cost accounting across all calls."""
        with self._stats_lock:
            by_provider = {
                name: stats.model_copy() for name, stats in self._stats.items()
            }
        return UsageSummary(
            total_requests=sum(s.requests for s in by_provider.values()),
            total_prompt_tokens=sum(s.prompt_tokens for s in by_provider.values()),
            total_completion_tokens=sum(s.completion_tokens for s in by_provider.values()),
            total_tokens=sum(s.total_tokens for s in by_provider.values()),
            total_cost_usd=round(sum(s.cost_usd for s in by_provider.values()), 8),
            by_provider=by_provider,
        )

    @staticmethod
    def _estimate_cost(provider: ProviderConfig, usage: TokenUsage) -> float:
        input_cost = (usage.prompt_tokens / 1000.0) * provider.cost_per_1k_input_tokens
        output_cost = (usage.completion_tokens / 1000.0) * provider.cost_per_1k_output_tokens
        return round(input_cost + output_cost, 8)

    def _record_usage(self, provider_name: str, usage: TokenUsage, cost_usd: float) -> None:
        with self._stats_lock:
            stats = self._stats.setdefault(provider_name, ProviderUsageStats())
            stats.requests += 1
            stats.prompt_tokens += usage.prompt_tokens
            stats.completion_tokens += usage.completion_tokens
            stats.total_tokens += usage.total_tokens
            stats.cost_usd = round(stats.cost_usd + cost_usd, 8)

    async def _invoke_mock(
        self,
        provider: ProviderConfig,
        request: LLMRequest,
        start_time: float,
    ) -> LLMResponse:
        handler = self._mock_handlers.get(provider.name)
        model_name = request.model or provider.model

        if handler is not None:
            raw_result = handler(request, provider)
            if inspect.isawaitable(raw_result):
                resolved = await raw_result
            else:
                resolved = raw_result
            if isinstance(resolved, LLMResponse):
                cost = (
                    resolved.estimated_cost_usd
                    if resolved.estimated_cost_usd > 0
                    else self._estimate_cost(provider, resolved.usage)
                )
                return resolved.model_copy(
                    update={
                        "provider_name": provider.name,
                        "estimated_cost_usd": cost,
                        "latency_ms": round((self._clock() - start_time) * 1000.0, 3),
                    }
                )
            content = str(resolved)
        else:
            last_msg = request.messages[-1].content
            content = f"[mock:{provider.name}] {last_msg}"

        prompt_tokens = sum(max(1, len(m.content.split())) for m in request.messages)
        completion_tokens = max(1, len(content.split()))
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        return LLMResponse(
            content=content,
            provider_name=provider.name,
            model=model_name,
            usage=usage,
            estimated_cost_usd=self._estimate_cost(provider, usage),
            latency_ms=round((self._clock() - start_time) * 1000.0, 3),
        )

    async def _invoke_openai_compatible(
        self,
        provider: ProviderConfig,
        request: LLMRequest,
        start_time: float,
    ) -> LLMResponse:
        if not provider.base_url:
            raise ValueError(f"Provider '{provider.name}' is missing base_url")

        url = f"{provider.base_url.rstrip('/')}/chat/completions"
        model_name = request.model or provider.model
        body: dict[str, Any] = {
            "model": model_name,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            body["max_tokens"] = request.max_tokens

        headers: dict[str, str] = {"Content-Type": "application/json", **provider.extra_headers}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"

        if self._http_client is not None:
            resp = await self._http_client.post(
                url, json=body, headers=headers, timeout=provider.timeout_seconds
            )
        else:
            async with httpx.AsyncClient(timeout=provider.timeout_seconds) as client:
                resp = await client.post(url, json=body, headers=headers)

        resp.raise_for_status()
        data = resp.json()

        choices = data.get("choices") or []
        if not choices or "message" not in choices[0]:
            raise LLMRouterError(f"Malformed completion payload from '{provider.name}'")
        content = str(choices[0]["message"].get("content") or "")

        raw_usage = data.get("usage") or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens", 0))
        completion_tokens = int(raw_usage.get("completion_tokens", 0))
        total_tokens = int(raw_usage.get("total_tokens", prompt_tokens + completion_tokens))
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

        return LLMResponse(
            content=content,
            provider_name=provider.name,
            model=str(data.get("model") or model_name),
            usage=usage,
            estimated_cost_usd=self._estimate_cost(provider, usage),
            latency_ms=round((self._clock() - start_time) * 1000.0, 3),
        )

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Route *request* through ordered providers with retries, jitter, and failover."""
        errors: dict[str, str] = {}
        fallback_from: list[str] = []

        for provider in self._providers:
            breaker = self._breakers[provider.name]
            if not breaker.allow_request():
                errors[provider.name] = "circuit breaker open"
                fallback_from.append(provider.name)
                continue

            max_attempts = max(1, provider.max_retries + 1)
            last_error: Exception | None = None

            for attempt in range(1, max_attempts + 1):
                start_time = self._clock()
                try:
                    if provider.kind == ProviderKind.MOCK or provider.name in self._mock_handlers:
                        response = await self._invoke_mock(provider, request, start_time)
                    else:
                        response = await self._invoke_openai_compatible(
                            provider, request, start_time
                        )

                    breaker.record_success()
                    self._record_usage(
                        provider.name, response.usage, response.estimated_cost_usd
                    )
                    return response.model_copy(
                        update={
                            "attempts": attempt,
                            "fallback_from": list(fallback_from),
                        }
                    )
                except Exception as exc:
                    last_error = exc
                    if attempt < max_attempts:
                        backoff = provider.base_backoff_seconds * (2 ** (attempt - 1))
                        jitter = self._rng.uniform(0.0, backoff * 0.5)
                        await self._sleep(backoff + jitter)

            breaker.record_failure()
            errors[provider.name] = str(last_error) if last_error is not None else "unknown error"
            fallback_from.append(provider.name)

        raise AllProvidersFailedError(errors)
