"""Web search abstraction used by the researcher agent."""

from dataclasses import dataclass

from multi_agent_research_lab.core.schemas import SourceDocument
from multi_agent_research_lab.services.llm_client import LLMClient, LLMResponse


@dataclass(frozen=True)
class SearchResponse:
    sources: tuple[SourceDocument, ...]
    digest: str
    llm_response: LLMResponse


class SearchClient:
    """Search the live web through the hosted OpenAI web search tool."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def search_with_context(self, query: str, max_results: int = 5) -> SearchResponse:
        response = self.llm_client.complete(
            (
                "You are a research search specialist. Search the live web, prefer primary and "
                "authoritative sources, avoid duplicate domains when possible, and cite every "
                "factual bullet."
            ),
            (
                f"Research query: {query}\n\n"
                f"Return a concise evidence digest using at most {max_results} distinct sources. "
                "Include dates when recency matters and clearly flag uncertainty or disagreement."
            ),
            use_web_search=True,
            force_web_search=True,
        )
        sources = response.sources[:max_results]
        return SearchResponse(sources=sources, digest=response.content, llm_response=response)

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        return list(self.search_with_context(query, max_results).sources)
