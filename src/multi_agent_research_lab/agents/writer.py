"""Writer agent implementation."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient


class WriterAgent(BaseAgent):
    """Synthesize the final audience-aware answer with source references."""

    name = "writer"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        started = self.started_at()
        sources = "\n".join(
            f"[{index}] {source.title} - {source.url}"
            for index, source in enumerate(state.sources, start=1)
        )
        response = self.llm_client.complete(
            (
                "You are the Writer in a multi-agent research system. Write a direct, well "
                "structured answer for the requested audience. Ground factual claims in the "
                "provided evidence, cite them as [n], disclose material uncertainty, and end with "
                "a Sources section containing only sources actually used."
            ),
            (
                f"Question: {state.request.query}\n"
                f"Audience: {state.request.audience}\n\n"
                f"Research notes:\n{state.research_notes or 'Unavailable'}\n\n"
                f"Analysis:\n{state.analysis_notes or 'Unavailable'}\n\n"
                f"Sources:\n{sources or 'No normalized sources available.'}"
            ),
        )
        self.record_response(state, response)
        if not response.content.strip():
            raise AgentExecutionError("Writer returned an empty answer")
        state.final_answer = response.content.strip()
        return self.finish(state, content=state.final_answer, started=started)
