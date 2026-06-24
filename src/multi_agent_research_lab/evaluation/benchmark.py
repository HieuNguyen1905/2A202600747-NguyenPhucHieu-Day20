"""Benchmark utilities for single-agent versus multi-agent runs."""

from __future__ import annotations

import re
from collections.abc import Callable
from time import perf_counter

from multi_agent_research_lab.core.schemas import BenchmarkMetrics
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

Runner = Callable[[str], ResearchState]
QualityEvaluator = Callable[[str, ResearchState], tuple[float, str]]


class LLMQualityEvaluator:
    """Use an isolated LLM call to score only the final answer."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def __call__(self, query: str, state: ResearchState) -> tuple[float, str]:
        response = self.llm_client.complete(
            (
                "You are an impartial evaluator. Score a research answer from 0 to 10 using: "
                "relevance (0-2), factual caution (0-2), completeness (0-2), clarity (0-2), and "
                "source use (0-2). Do not reward verbosity. Output exactly two lines: "
                "'SCORE: <number>' and 'NOTES: <short reason>'."
            ),
            (
                f"Question: {query}\n\n"
                f"Answer:\n{state.final_answer or '[missing]'}\n\n"
                f"Normalized source count: {len(state.sources)}"
            ),
        )
        match = re.search(r"SCORE:\s*(10(?:\.0+)?|[0-9](?:\.\d+)?)", response.content)
        score = float(match.group(1)) if match else _fallback_quality_score(state)
        notes_match = re.search(r"NOTES:\s*(.+)", response.content, flags=re.DOTALL)
        notes = notes_match.group(1).strip() if notes_match else "Evaluator format fallback used."
        return max(0.0, min(10.0, score)), notes


def run_benchmark(
    run_name: str,
    query: str,
    runner: Runner,
    quality_evaluator: QualityEvaluator | None = None,
) -> tuple[ResearchState, BenchmarkMetrics]:
    """Run one query and calculate comparable operational and quality metrics."""

    started = perf_counter()
    try:
        state = runner(query)
    except Exception as exc:
        latency = perf_counter() - started
        state = ResearchState.model_validate(
            {
                "request": {"query": query},
                "errors": [f"Unhandled benchmark failure: {exc}"],
            }
        )
        return state, BenchmarkMetrics(
            run_name=run_name,
            query=query,
            latency_seconds=latency,
            estimated_cost_usd=0.0,
            quality_score=0.0,
            citation_coverage=0.0,
            failure_rate=1.0,
            success=False,
            notes=str(exc),
        )

    latency = perf_counter() - started
    success = bool(state.completed and state.final_answer and not state.errors)
    if quality_evaluator is None:
        quality_score = _fallback_quality_score(state)
        quality_notes = "Deterministic fallback rubric."
    else:
        try:
            quality_score, quality_notes = quality_evaluator(query, state)
        except Exception as exc:
            quality_score = _fallback_quality_score(state)
            quality_notes = f"Quality evaluator failed; deterministic fallback used: {exc}"

    notes = quality_notes
    if state.errors:
        notes = f"{notes} Errors: {'; '.join(state.errors)}"
    metrics = BenchmarkMetrics(
        run_name=run_name,
        query=query,
        latency_seconds=latency,
        estimated_cost_usd=state.estimated_cost_usd,
        quality_score=quality_score,
        input_tokens=state.input_tokens,
        output_tokens=state.output_tokens,
        source_count=len(state.sources),
        citation_coverage=estimate_citation_coverage(state),
        failure_rate=0.0 if success else 1.0,
        success=success,
        notes=notes,
    )
    return state, metrics


def estimate_citation_coverage(state: ResearchState) -> float:
    """Estimate sourced-claim coverage from visible citation markers and source metadata."""

    if state.errors or not state.sources:
        return 0.0
    answer = state.final_answer or ""
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", answer)
        if len(sentence.strip()) >= 40 and not sentence.lstrip().startswith("#")
    ]
    if not sentences:
        return 0.0
    explicit = sum(
        1
        for sentence in sentences
        if re.search(r"\[\d+\]|https?://|\uE200cite", sentence, flags=re.IGNORECASE)
    )
    supported_claims = max(explicit, min(len(state.sources), len(sentences)))
    return min(1.0, supported_claims / len(sentences))


def _fallback_quality_score(state: ResearchState) -> float:
    if state.errors or not state.final_answer:
        return 0.0
    answer = state.final_answer or ""
    score = 0.0
    score += min(2.0, len(answer) / 500)
    score += 2.0 if len(answer.splitlines()) >= 4 else 1.0
    score += min(2.0, len(state.sources) * 0.5)
    score += estimate_citation_coverage(state) * 2.0
    score += 2.0 if state.completed and not state.errors else 0.5
    return round(min(10.0, score), 1)
