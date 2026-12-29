"""Tests for shared Prometheus exposition registry and W3C traceparent helpers."""

from __future__ import annotations

import pytest

from ai_workforce_core import (
    WorkforceMetrics,
    generate_traceparent,
    parse_traceparent,
    render_prometheus_text,
)


def test_traceparent_generate_and_parse() -> None:
    tp = generate_traceparent()
    parsed = parse_traceparent(tp)
    assert parsed is not None
    assert parsed.version == "00"
    assert parsed.trace_flags == "01"
    assert parsed.to_header() == tp

    child = generate_traceparent(trace_id=parsed.trace_id, sampled=False)
    child_parsed = parse_traceparent(child)
    assert child_parsed is not None
    assert child_parsed.trace_id == parsed.trace_id
    assert child_parsed.span_id != parsed.span_id
    assert child_parsed.trace_flags == "00"

    assert parse_traceparent(None) is None
    assert parse_traceparent("invalid") is None
    assert parse_traceparent(f"00-{'0'*32}-{'1'*16}-01") is None
    assert parse_traceparent(f"ff-{'1'*32}-{'2'*16}-01") is None

    with pytest.raises(ValueError, match="trace_id"):
        generate_traceparent(trace_id="bad")


def test_workforce_metrics_prometheus_exposition() -> None:
    registry = WorkforceMetrics()
    registry.inc_counter(
        "workforce_requests_total",
        labels={"agent": "ai-finance-ops", "status": "200"},
        help_text="Total HTTP requests.",
    )
    registry.inc_counter(
        "workforce_requests_total",
        2.0,
        labels={"agent": "ai-finance-ops", "status": "200"},
    )
    registry.set_gauge(
        "workforce_queue_depth",
        4.0,
        labels={"queue": 'po-"main"'},
        help_text="Current queue depth.",
    )

    text = render_prometheus_text(registry)
    assert "# HELP workforce_requests_total Total HTTP requests." in text
    assert "# TYPE workforce_requests_total counter" in text
    assert 'workforce_requests_total{agent="ai-finance-ops",status="200"} 3' in text
    assert "# TYPE workforce_queue_depth gauge" in text
    assert r'workforce_queue_depth{queue="po-\"main\""} 4' in text

    with pytest.raises(ValueError, match="non-negative"):
        registry.inc_counter("workforce_requests_total", -1.0)
