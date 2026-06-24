"""LangGraph orchestration for the multi-agent research workflow."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, StateGraph

from multi_agent_research_lab.agents import (
    AnalystAgent,
    ResearcherAgent,
    SupervisorAgent,
    WriterAgent,
)
from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import RouteName
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient


class MultiAgentWorkflow:
    """Build and run a guarded Supervisor/Researcher/Analyst/Writer graph."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: LLMClient | None = None,
        search_client: SearchClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        shared_llm = llm_client or LLMClient(self.settings)
        shared_search = search_client or SearchClient(shared_llm)
        self.supervisor = SupervisorAgent(self.settings)
        self.researcher = ResearcherAgent(shared_llm, shared_search)
        self.analyst = AnalystAgent(shared_llm)
        self.writer = WriterAgent(shared_llm)
        self._compiled: Any | None = None
        self._deadline = 0.0

    def build(self) -> Any:
        """Create and compile the LangGraph workflow."""

        if self._compiled is not None:
            return self._compiled

        graph = StateGraph(ResearchState)
        graph.add_node("supervisor", RunnableLambda(self._node(self.supervisor)))
        graph.add_node("researcher", RunnableLambda(self._node(self.researcher)))
        graph.add_node("analyst", RunnableLambda(self._node(self.analyst)))
        graph.add_node("writer", RunnableLambda(self._node(self.writer)))
        graph.set_entry_point("supervisor")
        graph.add_conditional_edges(
            "supervisor",
            self._next_route,
            {
                RouteName.RESEARCHER.value: "researcher",
                RouteName.ANALYST.value: "analyst",
                RouteName.WRITER.value: "writer",
                RouteName.DONE.value: END,
            },
        )
        graph.add_edge("researcher", "supervisor")
        graph.add_edge("analyst", "supervisor")
        graph.add_edge("writer", "supervisor")
        self._compiled = graph.compile()
        return self._compiled

    def run(self, state: ResearchState) -> ResearchState:
        """Execute the graph and return a validated final state."""

        self._deadline = perf_counter() + self.settings.timeout_seconds
        state.add_trace_event(
            "workflow.started",
            {
                "max_iterations": self.settings.max_iterations,
                "timeout_seconds": self.settings.timeout_seconds,
            },
        )
        result = self.build().invoke(
            state.model_dump(),
            config={"recursion_limit": self.settings.max_iterations * 2 + 5},
        )
        final_state = (
            result if isinstance(result, ResearchState) else ResearchState.model_validate(result)
        )
        final_state.completed = bool(final_state.final_answer)
        final_state.add_trace_event(
            "workflow.completed",
            {
                "completed": final_state.completed,
                "iterations": final_state.iteration,
                "errors": len(final_state.errors),
            },
        )
        return final_state

    def _node(
        self,
        agent: BaseAgent,
    ) -> Callable[[ResearchState], dict[str, Any]]:
        def execute(state: ResearchState) -> dict[str, Any]:
            working = state.model_copy(deep=True)
            try:
                if perf_counter() > self._deadline:
                    raise AgentExecutionError(
                        f"Workflow exceeded timeout of {self.settings.timeout_seconds} seconds"
                    )
                updated = agent.run(working)
            except Exception as exc:
                updated = self._fallback(working, agent.name, exc)
            return updated.model_dump()

        return execute

    @staticmethod
    def _next_route(state: ResearchState) -> str:
        return (state.next_route or RouteName.DONE).value

    @staticmethod
    def _fallback(state: ResearchState, agent_name: str, exc: Exception) -> ResearchState:
        message = f"{agent_name} failed: {exc}"
        state.errors.append(message)
        state.add_trace_event("agent.failed", {"agent": agent_name, "error": str(exc)})

        if agent_name == "researcher":
            state.research_notes = (
                "Live research failed. Continue cautiously, disclose that external sources could "
                "not be retrieved, and avoid unsupported specific claims."
            )
        elif agent_name == "analyst":
            state.analysis_notes = state.research_notes or "No analysis could be produced."
        elif agent_name == "writer":
            state.final_answer = (
                f"The system could not produce a grounded final answer. Failure detail: {exc}"
            )
        elif agent_name == "supervisor":
            if not state.final_answer:
                state.final_answer = (
                    state.analysis_notes
                    or state.research_notes
                    or "The workflow stopped before producing an answer."
                )
            state.next_route = RouteName.DONE
            state.completed = True
        return state
