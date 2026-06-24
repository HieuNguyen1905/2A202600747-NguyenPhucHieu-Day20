from multi_agent_research_lab.core.schemas import BenchmarkMetrics
from multi_agent_research_lab.evaluation.report import render_markdown_report


def test_report_renders_markdown() -> None:
    report = render_markdown_report(
        [
            BenchmarkMetrics(
                run_name="baseline",
                query="Explain agents",
                latency_seconds=1.23,
                quality_score=7.5,
                citation_coverage=0.5,
            )
        ]
    )
    assert "Benchmark Report" in report
    assert "baseline" in report
    assert "Aggregate Comparison" in report
