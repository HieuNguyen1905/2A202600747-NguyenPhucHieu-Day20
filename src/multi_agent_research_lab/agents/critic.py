"""Optional critic agent for fact-checking and citation review."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient


class CriticAgent(BaseAgent):
    """Review the final answer without silently rewriting it."""

    name = "critic"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        if not state.final_answer:
            raise AgentExecutionError("Critic requires a final answer")
        started = self.started_at()
        response = self.llm_client.complete(
            (
                "You are a strict fact-checker. Identify unsupported claims, citation mismatches, "
                "missing uncertainty, and safety concerns. Return a short review; do not rewrite."
            ),
            (
                f"Question: {state.request.query}\n\n"
                f"Answer:\n{state.final_answer}\n\n"
                f"Available sources: {len(state.sources)}"
            ),
        )
        self.record_response(state, response)
        if not response.content.strip():
            raise AgentExecutionError("Critic returned an empty review")
        return self.finish(state, content=response.content.strip(), started=started)
