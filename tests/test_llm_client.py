from multi_agent_research_lab.services.llm_client import LLMClient


def test_extract_sources_from_response_annotations() -> None:
    payload = {
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "A supported claim.",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://example.com",
                                "title": "Example",
                                "start_index": 0,
                                "end_index": 17,
                            }
                        ],
                    }
                ],
            }
        ]
    }

    sources = LLMClient._extract_sources(payload, "A supported claim.")

    assert len(sources) == 1
    assert sources[0].title == "Example"
    assert sources[0].url == "https://example.com"


def test_authentication_errors_are_not_retried() -> None:
    class AuthenticationFailure(Exception):
        status_code = 401

    assert not LLMClient._is_retryable(AuthenticationFailure())
