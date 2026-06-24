from multi_agent_research_lab.core.config import Settings
from multi_agent_research_lab.core.schemas import ResearchQuery, SourceDocument
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.services.llm_client import LLMResponse
from multi_agent_research_lab.services.search_client import SearchResponse


class FakeLLMClient:
    def __init__(self) -> None:
        self.responses = iter(
            [
                LLMResponse(content="Research notes [1]", input_tokens=10, output_tokens=5),
                LLMResponse(content="Analysis [1]", input_tokens=8, output_tokens=4),
                LLMResponse(content="Final answer [1].", input_tokens=9, output_tokens=6),
            ]
        )

    def complete(self, *_args: object, **_kwargs: object) -> LLMResponse:
        return next(self.responses)


class FakeSearchClient:
    def search_with_context(self, _query: str, _max_results: int) -> SearchResponse:
        source = SourceDocument(
            title="Primary source",
            url="https://example.com/source",
            snippet="Evidence",
        )
        search_response = LLMResponse(
            content="Digest [1]",
            input_tokens=12,
            output_tokens=4,
            sources=(source,),
            web_search_calls=1,
            cost_usd=0.01,
        )
        return SearchResponse(
            sources=(source,),
            digest=search_response.content,
            llm_response=search_response,
        )


def test_workflow_runs_all_agents() -> None:
    settings = Settings(
        openai_api_key="test",
        max_iterations=6,
        timeout_seconds=30,
        enable_langsmith=False,
    )
    workflow = MultiAgentWorkflow(
        settings=settings,
        llm_client=FakeLLMClient(),  # type: ignore[arg-type]
        search_client=FakeSearchClient(),  # type: ignore[arg-type]
    )
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))

    result = workflow.run(state)

    assert result.completed
    assert result.final_answer == "Final answer [1]."
    assert result.route_history == ["researcher", "analyst", "writer", "done"]
    assert result.input_tokens == 39
    assert result.web_search_calls == 1
    assert not result.errors
