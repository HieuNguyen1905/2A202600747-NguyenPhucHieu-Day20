"""Command-line entrypoint for running and evaluating the research system."""

from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import LabError
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import LLMQualityEvaluator, run_benchmark
from multi_agent_research_lab.evaluation.report import render_markdown_report
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.observability.tracing import export_trace
from multi_agent_research_lab.runners import run_baseline, run_multi_agent
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.storage import LocalArtifactStore

app = typer.Typer(help="Multi-Agent Research Lab CLI")
console = Console()


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


def _show_result(title: str, state: ResearchState) -> None:
    console.print(Panel(state.final_answer or "No answer produced.", title=title))
    table = Table(show_header=False)
    table.add_row("Routes", " -> ".join(state.route_history) or "single-agent")
    table.add_row("Sources", str(len(state.sources)))
    table.add_row("Tokens", f"{state.input_tokens} in / {state.output_tokens} out")
    table.add_row("Estimated cost", f"${state.estimated_cost_usd:.4f}")
    table.add_row("Errors", str(len(state.errors)))
    console.print(table)


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the real single-agent baseline."""

    _init()
    try:
        state = run_baseline(query)
    except LabError as exc:
        console.print(Panel(str(exc), title="Baseline failed", style="red"))
        raise typer.Exit(code=1) from exc
    export_trace(state, Path("reports/traces/baseline.json"))
    _show_result("Single-Agent Baseline", state)


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the Supervisor/Researcher/Analyst/Writer workflow."""

    _init()
    try:
        state = run_multi_agent(query)
    except LabError as exc:
        console.print(Panel(str(exc), title="Workflow failed", style="red"))
        raise typer.Exit(code=1) from exc
    export_trace(state, Path("reports/traces/multi-agent.json"))
    _show_result("Multi-Agent Result", state)


@app.command()
def benchmark(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="YAML benchmark config"),
    ] = Path("configs/lab_default.yaml"),
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Markdown report path"),
    ] = Path("reports/benchmark_report.md"),
) -> None:
    """Compare baseline and multi-agent runs for all configured queries."""

    _init()
    settings = get_settings()
    client = LLMClient(settings)
    workflow = MultiAgentWorkflow(settings=settings, llm_client=client)
    evaluator = LLMQualityEvaluator(client)
    queries = _load_queries(config)
    all_metrics = []

    for index, query in enumerate(queries, start=1):
        console.print(f"[bold]Query {index}/{len(queries)}[/bold]: {query}")
        for run_name, runner in (
            ("baseline", lambda value: run_baseline(value, settings=settings, llm_client=client)),
            ("multi-agent", lambda value: run_multi_agent(value, workflow=workflow)),
        ):
            state, metrics = run_benchmark(run_name, query, runner, evaluator)
            all_metrics.append(metrics)
            export_trace(state, Path(f"reports/traces/{run_name}-{index}.json"))
            console.print(
                f"  {run_name}: quality={metrics.quality_score:.1f}, "
                f"latency={metrics.latency_seconds:.2f}s, "
                f"cost=${(metrics.estimated_cost_usd or 0.0):.4f}"
            )

    report = render_markdown_report(all_metrics)
    store = LocalArtifactStore(output.parent)
    written = store.write_text(output.name, report)
    console.print(f"[green]Report written to {written}[/green]")


def _load_queries(path: Path) -> list[str]:
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    queries = data.get("benchmark", {}).get("queries", []) if isinstance(data, dict) else []
    if not isinstance(queries, list) or not all(isinstance(item, str) for item in queries):
        raise typer.BadParameter("benchmark.queries must be a list of strings")
    if not queries:
        raise typer.BadParameter("No benchmark queries configured")
    return queries


if __name__ == "__main__":
    app()
