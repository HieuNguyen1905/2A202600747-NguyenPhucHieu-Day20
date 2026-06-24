"""Provider-agnostic LLM client backed by the OpenAI Responses API."""

from __future__ import annotations

import importlib
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import SourceDocument

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    web_search_calls: int = 0
    sources: tuple[SourceDocument, ...] = ()
    response_id: str | None = None
    model: str | None = None


class LLMClient:
    """Small OpenAI client with retries, timeouts, usage accounting, and tracing."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.openai_api_key:
            raise AgentExecutionError("OPENAI_API_KEY is required")

        openai_module = importlib.import_module("openai")
        client: Any = openai_module.OpenAI(
            api_key=self.settings.openai_api_key,
            timeout=float(self.settings.timeout_seconds),
            max_retries=0,
        )
        self._client = self._wrap_with_langsmith(client)

    def _wrap_with_langsmith(self, client: Any) -> Any:
        if not (
            self.settings.enable_langsmith
            and self.settings.langsmith_api_key
            and self.settings.langsmith_project
        ):
            return client

        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_API_KEY", self.settings.langsmith_api_key)
        os.environ.setdefault("LANGSMITH_PROJECT", self.settings.langsmith_project)
        try:
            wrappers = importlib.import_module("langsmith.wrappers")
            return wrappers.wrap_openai(client)
        except (ImportError, AttributeError):
            logger.warning("LangSmith wrapper is unavailable; local JSON tracing remains enabled")
            return client

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        use_web_search: bool = False,
        force_web_search: bool = False,
    ) -> LLMResponse:
        """Generate one response and normalize usage and citation metadata."""

        request: dict[str, Any] = {
            "model": self.settings.openai_model,
            "instructions": system_prompt,
            "input": user_prompt,
            "store": False,
        }
        if use_web_search:
            request["tools"] = [{"type": "web_search"}]
            request["tool_choice"] = "required" if force_web_search else "auto"
            request["include"] = ["web_search_call.action.sources"]

        try:
            response = Retrying(
                stop=stop_after_attempt(self.settings.max_retries),
                wait=wait_exponential(multiplier=1, min=1, max=8),
                retry=retry_if_exception(self._is_retryable),
                reraise=True,
            )(self._client.responses.create, **request)
        except Exception as exc:
            safe_error = re.sub(r"sk-[A-Za-z0-9_.*-]+", "[REDACTED]", str(exc))
            raise AgentExecutionError(f"OpenAI request failed: {safe_error}") from exc

        payload = self._to_dict(response)
        input_tokens, output_tokens = self._extract_usage(payload)
        web_search_calls = sum(
            1 for item in payload.get("output", []) if item.get("type") == "web_search_call"
        )
        cost_usd = (
            input_tokens * self.settings.input_cost_per_million / 1_000_000
            + output_tokens * self.settings.output_cost_per_million / 1_000_000
            + web_search_calls * self.settings.web_search_cost_per_call
        )
        content = str(getattr(response, "output_text", "") or "")
        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            web_search_calls=web_search_calls,
            sources=tuple(self._extract_sources(payload, content)),
            response_id=payload.get("id"),
            model=payload.get("model"),
        )

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            return status_code in {408, 409, 429} or status_code >= 500
        return True

    @staticmethod
    def _to_dict(response: Any) -> dict[str, Any]:
        if hasattr(response, "model_dump"):
            data = response.model_dump()
            return data if isinstance(data, dict) else {}
        return {}

    @staticmethod
    def _extract_usage(payload: dict[str, Any]) -> tuple[int, int]:
        usage = payload.get("usage") or {}
        return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)

    @classmethod
    def _extract_sources(
        cls,
        payload: dict[str, Any],
        response_text: str,
    ) -> list[SourceDocument]:
        candidates: list[dict[str, Any]] = []
        for item in payload.get("output", []):
            if item.get("type") == "web_search_call":
                action = item.get("action") or {}
                candidates.extend(action.get("sources") or [])
            if item.get("type") != "message":
                continue
            for content in item.get("content") or []:
                for annotation in content.get("annotations") or []:
                    citation = annotation.get("url_citation") or annotation
                    if citation.get("url"):
                        candidates.append(citation)

        sources: list[SourceDocument] = []
        seen_urls: set[str] = set()
        for candidate in candidates:
            url = str(candidate.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            title = str(candidate.get("title") or url).strip()
            snippet = cls._citation_snippet(candidate, response_text) or title
            sources.append(
                SourceDocument(
                    title=title,
                    url=url,
                    snippet=snippet,
                    metadata={"source_type": candidate.get("type", "web")},
                )
            )
        return sources

    @staticmethod
    def _citation_snippet(candidate: dict[str, Any], response_text: str) -> str:
        start = candidate.get("start_index")
        end = candidate.get("end_index")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end:
            return response_text[start:end].strip()
        return str(candidate.get("snippet") or "").strip()
