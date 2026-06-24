"""Analyst agent implementation."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient


class AnalystAgent(BaseAgent):
    """Convert research notes into defensible conclusions."""

    name = "analyst"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        started = self.started_at()
        response = self.llm_client.complete(
            (
                "You are the Analyst in a multi-agent research system. Extract the strongest "
                "claims, compare viewpoints, identify weak evidence, and preserve [n] citations. "
                "Do not invent evidence and do not write the polished final answer."
            ),
            (
                f"Question: {state.request.query}\n\n"
                f"Research notes:\n{state.research_notes or 'No research notes available.'}\n\n"
                "Return: key findings, evidence assessment, contradictions/uncertainties, and a "
                "recommended answer outline."
            ),
        )
        self.record_response(state, response)
        if not response.content.strip():
            raise AgentExecutionError("Analyst returned empty analysis")
        state.analysis_notes = response.content.strip()
        return self.finish(state, content=state.analysis_notes, started=started)
