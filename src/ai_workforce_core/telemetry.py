"""Shared Prometheus exposition registry and W3C traceparent helpers."""

from __future__ import annotations

import re
import secrets
import threading
from dataclasses import dataclass

TRACEPARENT_HEADER = "traceparent"
_TRACEPARENT_RE = re.compile(
    r"^(?P<version>[0-9a-f]{2})-(?P<trace_id>[0-9a-f]{32})-"
    r"(?P<span_id>[0-9a-f]{16})-(?P<flags>[0-9a-f]{2})$"
)
_ZERO_TRACE_ID = "0" * 32
_ZERO_SPAN_ID = "0" * 16


@dataclass(frozen=True)
class TraceContext:
    """Parsed W3C Trace Context (`traceparent`) header."""

    version: str
    trace_id: str
    span_id: str
    trace_flags: str

    def to_header(self) -> str:
        """Format back into canonical W3C `traceparent` header string."""
        return f"{self.version}-{self.trace_id}-{self.span_id}-{self.trace_flags}"


def parse_traceparent(header_value: str | None) -> TraceContext | None:
    """Parse a W3C `traceparent` header, returning `None` if absent or invalid."""
    if not header_value:
        return None
    match = _TRACEPARENT_RE.match(header_value.strip().lower())
    if not match:
        return None
    version = match.group("version")
    trace_id = match.group("trace_id")
    span_id = match.group("span_id")
    flags = match.group("flags")
    if version == "ff" or trace_id == _ZERO_TRACE_ID or span_id == _ZERO_SPAN_ID:
        return None
    return TraceContext(version=version, trace_id=trace_id, span_id=span_id, trace_flags=flags)


def generate_traceparent(
    *,
    trace_id: str | None = None,
    sampled: bool = True,
) -> str:
    """Generate a valid W3C `traceparent` header value (version `00`)."""
    resolved_trace = trace_id.lower() if trace_id else secrets.token_hex(16)
    if len(resolved_trace) != 32 or resolved_trace == _ZERO_TRACE_ID:
        raise ValueError("trace_id must be a non-zero 32-char lowercase hex string")
    span_id = secrets.token_hex(8)
    flags = "01" if sampled else "00"
    return f"00-{resolved_trace}-{span_id}-{flags}"


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    joined = ",".join(f'{k}="{_escape_label_value(v)}"' for k, v in labels)
    return f"{{{joined}}}"


class WorkforceMetrics:
    """Thread-safe zero-dependency Prometheus exposition registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._gauges: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._help: dict[str, str] = {}

    def inc_counter(
        self,
        name: str,
        value: float = 1.0,
        *,
        labels: dict[str, str] | None = None,
        help_text: str | None = None,
    ) -> None:
        """Increment a named Prometheus counter."""
        if value < 0:
            raise ValueError("Prometheus counter increment must be non-negative")
        key = tuple(sorted((labels or {}).items()))
        with self._lock:
            if help_text:
                self._help[name] = help_text
            series = self._counters.setdefault(name, {})
            series[key] = series.get(key, 0.0) + value

    def set_gauge(
        self,
        name: str,
        value: float,
        *,
        labels: dict[str, str] | None = None,
        help_text: str | None = None,
    ) -> None:
        """Set a named Prometheus gauge value."""
        key = tuple(sorted((labels or {}).items()))
        with self._lock:
            if help_text:
                self._help[name] = help_text
            series = self._gauges.setdefault(name, {})
            series[key] = float(value)

    def render(self) -> str:
        """Render all registered counters and gauges in Prometheus text format."""
        lines: list[str] = []
        with self._lock:
            for name in sorted(self._counters):
                if name in self._help:
                    lines.append(f"# HELP {name} {self._help[name]}")
                lines.append(f"# TYPE {name} counter")
                for label_key, val in sorted(self._counters[name].items()):
                    lines.append(f"{name}{_format_labels(label_key)} {val:g}")

            for name in sorted(self._gauges):
                if name in self._help:
                    lines.append(f"# HELP {name} {self._help[name]}")
                lines.append(f"# TYPE {name} gauge")
                for label_key, val in sorted(self._gauges[name].items()):
                    lines.append(f"{name}{_format_labels(label_key)} {val:g}")

        return "\n".join(lines) + ("\n" if lines else "")


def render_prometheus_text(metrics: WorkforceMetrics) -> str:
    """Convenience wrapper rendering a `WorkforceMetrics` registry."""
    return metrics.render()
