"""Fake agent that records requests and returns canned responses, no network."""

from typing import Any

from src.agents.base_agent import BaseAgent


def chat_response(
    content: str = "{}",
    model: str = "gpt-5.4-mini-2026-03-17",
    reasoning_tokens: int = 0,
    cached_tokens: int = 0,
) -> dict[str, Any]:
    """Return a chat completion body shaped like the Azure OpenAI response."""
    return {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "total_tokens": 150,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


class FakeAgent(BaseAgent):
    """BaseAgent with the HTTP seam replaced by canned responses."""

    SYSTEM_PROMPT = "You are a test agent."
    ROLE = "extractor"

    def __init__(self, responses: list[Any] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.requests: list[dict[str, Any]] = []
        self.responses = list(responses or [chat_response()])

    async def _post_chat(self, url, body, headers):
        self.requests.append({"url": url, "body": body})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def _post_embeddings(self, url, body, headers):
        self.requests.append({"url": url, "body": body})
        return {
            "model": "text-embedding-3-large",
            "data": [{"embedding": [0.1, 0.2, 0.3]}],
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        }
