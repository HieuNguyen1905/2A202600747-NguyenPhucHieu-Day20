from multi_agent_research_lab.agents import SupervisorAgent
from multi_agent_research_lab.core.config import Settings
from multi_agent_research_lab.core.schemas import ResearchQuery, RouteName
from multi_agent_research_lab.core.state import ResearchState


def test_supervisor_routes_through_required_workers() -> None:
    settings = Settings(max_iterations=6)
    agent = SupervisorAgent(settings)
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))

    state = agent.run(state)
    assert state.next_route == RouteName.RESEARCHER

    state.research_notes = "Research"
    state = agent.run(state)
    assert state.next_route == RouteName.ANALYST

    state.analysis_notes = "Analysis"
    state = agent.run(state)
    assert state.next_route == RouteName.WRITER

    state.final_answer = "Answer"
    state = agent.run(state)
    assert state.next_route == RouteName.DONE
    assert state.completed
