"""Researcher agent implementation."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient


class ResearcherAgent(BaseAgent):
    """Collect live sources and turn them into concise, cited notes."""

    name = "researcher"

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        search_client: SearchClient | None = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.search_client = search_client or SearchClient(self.llm_client)

    def run(self, state: ResearchState) -> ResearchState:
        started = self.started_at()
        search = self.search_client.search_with_context(
            state.request.query,
            state.request.max_sources,
        )
        self.record_response(state, search.llm_response)
        state.sources = list(search.sources)

        source_list = "\n".join(
            f"[{index}] {source.title} - {source.url}\nEvidence: {source.snippet}"
            for index, source in enumerate(state.sources, start=1)
        )
        response = self.llm_client.complete(
            (
                "You are the Researcher in a multi-agent system. Produce factual research notes, "
                "separate established facts from uncertain claims, and cite sources as [n]. Do not "
                "write the final answer."
            ),
            (
                f"Question: {state.request.query}\n"
                f"Audience: {state.request.audience}\n\n"
                f"Web evidence digest:\n{search.digest}\n\n"
                f"Normalized sources:\n{source_list or 'No normalized URLs were returned.'}\n\n"
                "Create compact research notes with key facts, dates, disagreements, and gaps."
            ),
        )
        self.record_response(state, response)
        if not response.content.strip():
            raise AgentExecutionError("Researcher returned empty notes")
        state.research_notes = response.content.strip()
        return self.finish(
            state,
            content=state.research_notes,
            started=started,
            metadata={"source_count": len(state.sources)},
        )
