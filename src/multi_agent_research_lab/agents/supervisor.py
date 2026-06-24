"""Deterministic supervisor/router for the research workflow."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.schemas import RouteName
from multi_agent_research_lab.core.state import ResearchState


class SupervisorAgent(BaseAgent):
    """Choose the next worker based on missing artifacts and guardrails."""

    name = "supervisor"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def run(self, state: ResearchState) -> ResearchState:
        started = self.started_at()

        if state.final_answer:
            route = RouteName.DONE
        elif state.iteration >= self.settings.max_iterations:
            if state.analysis_notes or state.research_notes:
                route = RouteName.WRITER
                state.errors.append(
                    "Maximum iterations reached; routing directly to writer fallback"
                )
            else:
                route = RouteName.DONE
                state.errors.append(
                    "Maximum iterations reached before usable research was produced"
                )
        elif not state.research_notes:
            route = RouteName.RESEARCHER
        elif not state.analysis_notes:
            route = RouteName.ANALYST
        else:
            route = RouteName.WRITER

        state.next_route = route
        state.record_route(route)
        state.completed = route == RouteName.DONE
        return self.finish(
            state,
            content=f"route={route.value}",
            started=started,
            metadata={"route": route.value, "iteration": state.iteration},
        )
