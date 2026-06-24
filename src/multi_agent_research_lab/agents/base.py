"""Base agent contract.

The concrete agent classes intentionally contain TODOs. The goal is to force students
to make design decisions instead of receiving a finished implementation.
"""

from abc import ABC, abstractmethod
from time import perf_counter
from typing import Any

from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMResponse


class BaseAgent(ABC):
    """Minimal interface every agent must implement."""

    name: str

    @abstractmethod
    def run(self, state: ResearchState) -> ResearchState:
        """Read and update shared state, then return it."""

    @staticmethod
    def started_at() -> float:
        return perf_counter()

    def record_response(self, state: ResearchState, response: LLMResponse) -> None:
        state.record_usage(
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            estimated_cost_usd=response.cost_usd,
            web_search_calls=response.web_search_calls,
        )

    def finish(
        self,
        state: ResearchState,
        *,
        content: str,
        started: float,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchState:
        duration = perf_counter() - started
        result_metadata = {"duration_seconds": duration, **(metadata or {})}
        state.agent_results.append(
            AgentResult(
                agent=AgentName(self.name),
                content=content,
                metadata=result_metadata,
            )
        )
        state.add_trace_event(
            "agent.completed",
            {"agent": self.name, "duration_seconds": duration, **(metadata or {})},
        )
        return state
