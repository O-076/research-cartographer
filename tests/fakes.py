"""Fake HTTP seam that records requests and returns canned responses, no network."""

from collections.abc import Callable
from typing import Any

import httpx

from src.agents.base_agent import BaseAgent


def chat_response(
    content: str | None = "{}",
    model: str = "gpt-5.4-mini-2026-03-17",
    reasoning_tokens: int = 0,
    cached_tokens: int = 0,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """Return a chat completion body shaped like the Azure OpenAI response."""
    return {
        "model": model,
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "total_tokens": 150,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


def embedding_response(vector: list[float]) -> dict[str, Any]:
    """Return an embeddings body shaped like the Azure OpenAI response."""
    return {
        "model": "text-embedding-3-large",
        "data": [{"embedding": vector}],
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }


def embedding_batch_response(vectors: list[list[float]]) -> dict[str, Any]:
    """Return an embeddings body for a list input, one indexed vector per text."""
    return {
        "model": "text-embedding-3-large",
        "data": [{"embedding": v, "index": i} for i, v in enumerate(vectors)],
        "usage": {"prompt_tokens": 5 * len(vectors), "total_tokens": 5 * len(vectors)},
    }


def http_error(status: int, headers: dict[str, str] | None = None) -> httpx.HTTPStatusError:
    """Build an HTTPStatusError as raise_for_status() would."""
    request = httpx.Request("POST", "https://example.invalid")
    response = httpx.Response(status, headers=headers or {}, request=request)
    return httpx.HTTPStatusError(f"HTTP {status}", request=request, response=response)


class FakeTransport:
    """Mixin that replaces the BaseAgent HTTP seam.

    ``responses`` feeds chat calls in order. An item may be a response dict,
    an exception to raise, or a callable taking the request body.
    ``embed`` maps input text to a vector (default ``[0.1, 0.2, 0.3]``);
    ``embed_responses`` optionally feeds embedding calls in order first.
    """

    def __init__(
        self,
        responses: list[Any] | None = None,
        embed: Callable[[str], list[float]] | None = None,
        embed_responses: list[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.requests: list[dict[str, Any]] = []
        self.responses = list(responses or [chat_response()])
        self.embed = embed or (lambda text: [0.1, 0.2, 0.3])
        self.embed_responses = list(embed_responses or [])

    @staticmethod
    def _resolve(item: Any, body: dict[str, Any]) -> dict[str, Any]:
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(body)
        return item

    async def _post_chat(self, url, body, headers):
        self.requests.append({"url": url, "body": body})
        item = self.responses[0] if callable(self.responses[0]) else self.responses.pop(0)
        return self._resolve(item, body)

    async def _post_embeddings(self, url, body, headers):
        self.requests.append({"url": url, "body": body})
        if self.embed_responses:
            return self._resolve(self.embed_responses.pop(0), body)
        if isinstance(body["input"], list):
            return embedding_batch_response([self.embed(text) for text in body["input"]])
        return embedding_response(self.embed(body["input"]))


class FakeAgent(FakeTransport, BaseAgent):
    """BaseAgent with the HTTP seam replaced by canned responses."""

    SYSTEM_PROMPT = "You are a test agent."
    ROLE = "extractor"


def fake(agent_cls: type[BaseAgent]) -> type:
    """Return ``agent_cls`` with the fake HTTP seam mixed in."""
    return type(f"Fake{agent_cls.__name__}", (FakeTransport, agent_cls), {})
