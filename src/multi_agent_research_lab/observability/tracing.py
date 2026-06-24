"""Tracing hooks.

This file intentionally avoids binding to one provider. Students can plug in LangSmith,
Langfuse, OpenTelemetry, or simple JSON traces.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from multi_agent_research_lab.core.state import ResearchState


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Minimal local span; OpenAI calls are also traced through LangSmith when enabled."""

    started = perf_counter()
    span: dict[str, Any] = {
        "name": name,
        "attributes": attributes or {},
        "started_at": datetime.now(UTC).isoformat(),
        "duration_seconds": None,
    }
    try:
        yield span
    finally:
        span["duration_seconds"] = perf_counter() - started


def export_trace(state: ResearchState, path: Path) -> Path:
    """Write a self-contained JSON trace artifact."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "query": state.request.query,
        "route_history": state.route_history,
        "trace": state.trace,
        "agent_results": [result.model_dump(mode="json") for result in state.agent_results],
        "errors": state.errors,
        "usage": {
            "input_tokens": state.input_tokens,
            "output_tokens": state.output_tokens,
            "estimated_cost_usd": state.estimated_cost_usd,
            "web_search_calls": state.web_search_calls,
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
