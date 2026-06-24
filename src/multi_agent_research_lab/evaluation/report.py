"""Markdown benchmark report rendering."""

from collections import defaultdict
from statistics import mean

from multi_agent_research_lab.core.schemas import BenchmarkMetrics


def render_markdown_report(metrics: list[BenchmarkMetrics]) -> str:
    """Render detailed rows, aggregate comparison, and failure-mode analysis."""

    lines = ["# Benchmark Report", ""]
    if metrics and all(not item.success for item in metrics):
        lines.extend(
            [
                "## Execution Status",
                "",
                "All benchmark runs failed. The current report validates failure handling only "
                "and is not a quality comparison. Review the evaluation notes, fix the runtime "
                "credential/provider error, and rerun `python -m multi_agent_research_lab.cli "
                "benchmark`.",
                "",
            ]
        )
    lines.extend(
        [
            "| Run | Query | Latency (s) | Cost (USD) | Quality | Citations | Sources | Failure |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in metrics:
        cost = "" if item.estimated_cost_usd is None else f"{item.estimated_cost_usd:.4f}"
        quality = "" if item.quality_score is None else f"{item.quality_score:.1f}"
        coverage = "" if item.citation_coverage is None else f"{item.citation_coverage:.0%}"
        query = _cell(item.query)
        lines.append(
            f"| {item.run_name} | {query} | {item.latency_seconds:.2f} | {cost} | "
            f"{quality} | {coverage} | {item.source_count} | {item.failure_rate:.0%} |"
        )

    grouped: dict[str, list[BenchmarkMetrics]] = defaultdict(list)
    for item in metrics:
        grouped[item.run_name].append(item)
    lines.extend(
        [
            "",
            "## Aggregate Comparison",
            "",
            "| Run | Queries | Avg latency (s) | Total cost (USD) | Avg quality | "
            "Avg citation coverage | Failure rate |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run_name, items in grouped.items():
        costs = [item.estimated_cost_usd or 0.0 for item in items]
        qualities = [item.quality_score for item in items if item.quality_score is not None]
        coverages = [item.citation_coverage for item in items if item.citation_coverage is not None]
        lines.append(
            f"| {run_name} | {len(items)} | {mean(i.latency_seconds for i in items):.2f} | "
            f"{sum(costs):.4f} | {mean(qualities) if qualities else 0.0:.1f} | "
            f"{mean(coverages) if coverages else 0.0:.0%} | "
            f"{mean(i.failure_rate for i in items):.0%} |"
        )

    lines.extend(
        [
            "",
            "## Evaluation Notes",
            "",
        ]
    )
    for item in metrics:
        lines.append(f"- **{item.run_name}** — {_cell(item.query)}: {_cell(item.notes)}")
    lines.extend(
        [
            "",
            "## Failure Mode And Mitigation",
            "",
            "A primary failure mode is loss of live search or an upstream model timeout. The "
            "workflow records the exception, uses a role-specific fallback, and continues toward "
            "a transparent final response instead of looping indefinitely. `max_iterations`, "
            "per-request timeout, exponential retry, output validation, and the LangGraph "
            "recursion limit bound the failure.",
            "",
            "Quality scores are produced by an isolated LLM judge with a deterministic fallback. "
            "They should be supplemented with peer review because automated judging can be biased.",
            "",
        ]
    )
    return "\n".join(lines)


def _cell(value: str) -> str:
    return " ".join(value.replace("|", "\\|").split())
