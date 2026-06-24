"""Reusable single-agent and multi-agent runners."""

from time import perf_counter

from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import AgentName, AgentResult, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.services.llm_client import LLMClient


def run_baseline(
    query: str,
    *,
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
) -> ResearchState:
    """Run one model call with web search as the single-agent baseline."""

    active_settings = settings or get_settings()
    client = llm_client or LLMClient(active_settings)
    state = ResearchState(request=ResearchQuery(query=query))
    started = perf_counter()
    state.add_trace_event("baseline.started", {"model": active_settings.openai_model})
    response = client.complete(
        (
            "You are a single-agent research assistant. Search the web, analyze the evidence, "
            "and write the final answer yourself. Prefer authoritative sources, cite factual "
            "claims, disclose uncertainty, and end with a Sources section."
        ),
        f"Question: {query}\nAudience: {state.request.audience}",
        use_web_search=True,
        force_web_search=True,
    )
    state.record_usage(
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        estimated_cost_usd=response.cost_usd,
        web_search_calls=response.web_search_calls,
    )
    if not response.content.strip():
        raise AgentExecutionError("Single-agent baseline returned an empty answer")
    state.sources = list(response.sources[: state.request.max_sources])
    state.final_answer = response.content.strip()
    state.completed = bool(state.final_answer)
    duration = perf_counter() - started
    state.agent_results.append(
        AgentResult(
            agent=AgentName.WRITER,
            content=state.final_answer,
            metadata={"mode": "single-agent", "duration_seconds": duration},
        )
    )
    state.add_trace_event(
        "baseline.completed",
        {"duration_seconds": duration, "source_count": len(state.sources)},
    )
    return state


def run_multi_agent(
    query: str,
    *,
    workflow: MultiAgentWorkflow | None = None,
) -> ResearchState:
    """Run the full multi-agent graph."""

    state = ResearchState(request=ResearchQuery(query=query))
    return (workflow or MultiAgentWorkflow()).run(state)
