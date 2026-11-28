"""Shared base class for all Research Cartographer agents.

Every agent inherits from ``BaseAgent`` which provides:
- Azure OpenAI client (chat + embeddings)
- Optional Foundry IQ query wrapper (see ``foundry_active``)
- Retry on transport errors, 429 and 5xx only, honoring Retry-After
- Structured JSON output parsing with Pydantic validation
- Correlation-aware logging
"""

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.core.config import Settings, get_settings
from src.core.ledger import CACHE_HIT_STATUS, UsageLedger, get_ledger, usage_fields
from src.core.llm_cache import ResponseCache, cache_key

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_TIMEOUT_SECONDS = 120.0
MAX_RETRIES = 3
BACKOFF_MIN_SECONDS = 1
BACKOFF_MAX_SECONDS = 16
# Upper bound on a server-supplied Retry-After delay.
RETRY_AFTER_MAX_SECONDS = 60

# Deployment names in this family take max_completion_tokens and reject
# temperature: gpt-5.x and the o-series (o1, o3, o4-mini, ...).
_REASONING_FAMILY = re.compile(r"^(gpt-5|o\d)", re.IGNORECASE)

# Set once a reasoning-token warning has been logged in this process.
_reasoning_warning_logged = False


def is_reasoning_family(deployment: str) -> bool:
    """Return True for gpt-5.x and o-series deployment names."""
    return bool(_REASONING_FAMILY.match(deployment.strip()))


# Deployment names in this family reject response_format json_object.
_NO_JSON_MODE = re.compile(r"^o1-(mini|preview)", re.IGNORECASE)


def supports_json_mode(deployment: str) -> bool:
    """Return False for families without response_format json_object (o1-mini, o1-preview)."""
    return not _NO_JSON_MODE.match(deployment.strip())


# ---------------------------------------------------------------------------
# Retry policy
# ---------------------------------------------------------------------------

def is_retryable(exc: BaseException) -> bool:
    """Retry transport errors, HTTP 429 and HTTP 5xx. Never other 4xx."""
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return False


def retry_after_seconds(exc: BaseException | None) -> float | None:
    """Return the Retry-After delay of an HTTP error, capped, or None.

    Accepts delta-seconds and HTTP-date values; anything else is ignored.
    """
    if not isinstance(exc, httpx.HTTPStatusError):
        return None
    value = exc.response.headers.get("Retry-After")
    if not value:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    return min(max(seconds, 0.0), RETRY_AFTER_MAX_SECONDS)


def _retry_wait(retry_state: RetryCallState) -> float:
    """Honor Retry-After when present, otherwise exponential backoff."""
    outcome = retry_state.outcome
    delay = retry_after_seconds(outcome.exception() if outcome else None)
    if delay is not None:
        return delay
    backoff = wait_exponential(
        multiplier=1, min=BACKOFF_MIN_SECONDS, max=BACKOFF_MAX_SECONDS
    )
    return backoff(retry_state)


async def _retry_sleep(seconds: float) -> None:
    """Sleep between attempts. Tests replace this to run without waiting."""
    await asyncio.sleep(seconds)


def _retry_policy() -> dict[str, Any]:
    """Keyword arguments shared by every tenacity retry in this module."""
    return {
        "retry": retry_if_exception(is_retryable),
        "stop": stop_after_attempt(MAX_RETRIES),
        "wait": _retry_wait,
        # Looked up at call time so tests can patch _retry_sleep.
        "sleep": lambda seconds: _retry_sleep(seconds),
        "reraise": True,
    }


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class ExtractionError(Exception):
    """Raised when claim extraction fails."""


class FoundryQueryError(Exception):
    """Raised when a Foundry IQ query fails."""


class LLMResponseError(Exception):
    """Raised when the LLM returns unparseable output."""


class LLMTruncatedError(LLMResponseError):
    """Raised when a chat reply ended with finish_reason "length"."""


class BudgetExceededError(Exception):
    """Raised before a request when the run total has reached RC_MAX_RUN_USD.

    Nothing is sent. Requests already in flight are not affected.
    """

    def __init__(self, total_usd: float, cap_usd: float) -> None:
        super().__init__(
            f"Run spend cap reached: {total_usd:.4f} USD of {cap_usd:.4f} USD"
        )
        self.total_usd = total_usd
        self.cap_usd = cap_usd


# ---------------------------------------------------------------------------
# Base agent
# ---------------------------------------------------------------------------

class BaseAgent:
    """Abstract base for all Research Cartographer agents.

    Sub-classes must define ``SYSTEM_PROMPT`` as a class attribute and
    declare ``ROLE`` (one of ``src.core.config.ROLES``), which selects the
    chat deployment from ``Settings``.
    """

    SYSTEM_PROMPT: str = ""
    ROLE: str = ""

    def __init__(
        self,
        azure_openai_endpoint: str | None = None,
        azure_openai_key: str | None = None,
        azure_openai_deployment: str | None = None,
        azure_openai_embedding_deployment: str | None = None,
        foundry_iq_endpoint: str | None = None,
        foundry_iq_key: str | None = None,
        foundry_iq_kb_id: str | None = None,
        settings: Settings | None = None,
        ledger: UsageLedger | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._ledger = ledger or get_ledger()
        self._openai_endpoint = (
            azure_openai_endpoint
            or self._settings.azure_openai_endpoint
            or _required_env("AZURE_OPENAI_ENDPOINT")
        ).rstrip("/")
        self._openai_key = azure_openai_key or _required_env("AZURE_OPENAI_KEY")
        self._openai_deployment = (
            azure_openai_deployment or self._settings.deployment_for(self.ROLE)
        )
        self._embedding_deployment = (
            azure_openai_embedding_deployment
            or self._settings.azure_openai_embedding_deployment
            or _required_env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        )
        # Foundry IQ is optional: missing values never fail construction.
        self._foundry_endpoint = (
            foundry_iq_endpoint or os.getenv("AZURE_FOUNDRY_IQ_ENDPOINT") or ""
        ).rstrip("/")
        self._foundry_key = foundry_iq_key or os.getenv("AZURE_FOUNDRY_IQ_KEY") or ""
        self._foundry_kb_id = (
            foundry_iq_kb_id or os.getenv("AZURE_FOUNDRY_IQ_KB_ID") or ""
        )

        self._http_client: httpx.AsyncClient | None = None
        self._cache: ResponseCache | None = (
            ResponseCache(self._settings.llm_cache_dir) if self._settings.llm_cache else None
        )

        if self.SYSTEM_PROMPT:
            _safe_ledger_call(
                self._ledger.register_prompt, type(self).__name__, self.SYSTEM_PROMPT
            )

    @property
    def foundry_active(self) -> bool:
        """True when RC_FOUNDRY_ENABLED is on and all Foundry IQ values are set."""
        return bool(
            self._settings.foundry_enabled
            and self._foundry_endpoint
            and self._foundry_key
            and self._foundry_kb_id
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazily create a shared async HTTP client."""
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS)
        return self._http_client

    async def close(self) -> None:
        """Release the underlying HTTP client."""
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None

    # ------------------------------------------------------------------
    # Azure OpenAI - Chat Completion
    # ------------------------------------------------------------------

    async def chat_completion(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        json_mode: bool = True,
        *,
        agent: str,
        purpose: str,
        paper_id: str | None = None,
    ) -> str:
        """Send a chat completion request to Azure OpenAI.

        ``agent`` and ``purpose`` label the usage ledger row written for each
        attempt. Returns the raw text content of the first choice. Raises
        ``LLMTruncatedError`` (a ``LLMResponseError``) when the reply was cut
        off (finish_reason "length") and ``LLMResponseError`` when its
        content is None or empty.
        """
        system = system_prompt or self.SYSTEM_PROMPT
        if system_prompt:
            _safe_ledger_call(
                self._ledger.register_prompt, f"{agent}.{purpose}", system_prompt
            )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ]
        body = self._build_chat_body(messages, temperature, max_tokens, json_mode)

        url = (
            f"{self._openai_endpoint}/openai/deployments/"
            f"{self._openai_deployment}/chat/completions"
            f"?api-version={self._settings.chat_api_version}"
        )
        headers = {
            "api-key": self._openai_key,
            "Content-Type": "application/json",
        }

        data = await self._post_with_ledger(
            self._post_chat,
            url,
            body,
            headers,
            model=self._openai_deployment,
            api_version=self._settings.chat_api_version,
            cacheable=_chat_cacheable,
            agent=agent,
            purpose=purpose,
            paper_id=paper_id,
        )
        self._check_reasoning_tokens(data.get("usage") or {})
        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason")
        content = (choice.get("message") or {}).get("content")
        if finish_reason == "length" or not content or not content.strip():
            problem = "truncated" if finish_reason == "length" else "empty"
            logger.warning(
                "LLM response %s",
                problem,
                extra={
                    "agent": agent,
                    "purpose": purpose,
                    "paper_id": paper_id,
                    "finish_reason": finish_reason,
                },
            )
            error = LLMTruncatedError if finish_reason == "length" else LLMResponseError
            raise error(
                f"LLM response {problem} for {agent}.{purpose} "
                f"(finish_reason={finish_reason})"
            )
        logger.debug("LLM raw response", extra={"response_length": len(content)})
        return content

    def _build_chat_body(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> dict[str, Any]:
        """Build the request body for the deployment's model family.

        gpt-5.x and o-series models get ``max_completion_tokens`` and no
        temperature; ``reasoning_effort`` (the effective value for ``ROLE``)
        is sent only when configured. Other models keep ``max_tokens`` and
        ``temperature``.
        """
        body: dict[str, Any] = {"messages": messages}
        if is_reasoning_family(self._openai_deployment):
            body["max_completion_tokens"] = max_tokens
            effort = self._settings.effort_for(self.ROLE)
            if effort:
                body["reasoning_effort"] = effort
        else:
            body["temperature"] = temperature
            body["max_tokens"] = max_tokens
        if json_mode and supports_json_mode(self._openai_deployment):
            body["response_format"] = {"type": "json_object"}
        return body

    def _check_reasoning_tokens(self, usage: dict[str, Any]) -> None:
        """Warn once per run if the model reasons while effort is unset or none."""
        global _reasoning_warning_logged
        if _reasoning_warning_logged:
            return
        details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = details.get("reasoning_tokens") or 0
        effort = self._settings.effort_for(self.ROLE)
        if reasoning_tokens > 0 and effort in (None, "", "none"):
            _reasoning_warning_logged = True
            logger.warning(
                "Response reported %d reasoning tokens while reasoning effort for role %s "
                "is %s; reasoning tokens are billed as output",
                reasoning_tokens,
                self.ROLE or "unset",
                effort or "unset",
                extra={"deployment": self._openai_deployment},
            )

    async def _post_chat(
        self, url: str, body: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any]:
        """POST a chat request and return the JSON body. Tests override this."""
        client = await self._get_client()
        response = await client.post(url, json=body, headers=headers)
        response.raise_for_status()
        return response.json()

    async def _post_embeddings(
        self, url: str, body: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any]:
        """POST an embeddings request and return the JSON body. Tests override this."""
        client = await self._get_client()
        response = await client.post(url, json=body, headers=headers)
        response.raise_for_status()
        return response.json()

    # ------------------------------------------------------------------
    # Azure OpenAI - Embeddings
    # ------------------------------------------------------------------

    def _embedding_request(self) -> tuple[str, dict[str, str]]:
        """Return the embeddings URL and headers."""
        url = (
            f"{self._openai_endpoint}/openai/deployments/"
            f"{self._embedding_deployment}/embeddings"
            f"?api-version={self._settings.embeddings_api_version}"
        )
        headers = {
            "api-key": self._openai_key,
            "Content-Type": "application/json",
        }
        return url, headers

    async def get_embedding(
        self,
        text: str,
        *,
        agent: str,
        purpose: str,
        paper_id: str | None = None,
    ) -> list[float]:
        """Generate a single embedding via the Azure OpenAI embedding deployment."""
        url, headers = self._embedding_request()
        # No ``dimensions`` parameter: vectors keep the deployment's native size.
        body = {"input": text}

        data = await self._post_with_ledger(
            self._post_embeddings,
            url,
            body,
            headers,
            model=self._embedding_deployment,
            api_version=self._settings.embeddings_api_version,
            cacheable=_embedding_cacheable,
            agent=agent,
            purpose=purpose,
            paper_id=paper_id,
        )
        embedding: list[float] = data["data"][0]["embedding"]
        return embedding

    async def get_embeddings_batch(
        self,
        texts: list[str],
        *,
        agent: str,
        purpose: str,
        paper_id: str | None = None,
    ) -> list[list[float]]:
        """Return one embedding per text, in the order of ``texts``.

        With RC_LLM_CACHE on, each text is looked up under the same
        single-text key ``get_embedding`` uses (one ``cache_hit`` row per
        text found). The remaining distinct texts are sent in requests of up
        to ``Settings.embed_batch_size`` inputs, run concurrently, one ledger
        row per attempt. Each returned vector is stored under its own
        single-text key, so later single or batched calls reuse it. Raises
        ``LLMResponseError`` when a reply has the wrong number of vectors;
        ``BudgetExceededError`` is raised after the other requests finish.
        """
        if not texts:
            return []
        model = self._embedding_deployment
        version = self._settings.embeddings_api_version
        found: dict[str, list[float]] = {}
        missing: list[str] = []
        for text in dict.fromkeys(texts):
            if self._cache is not None:
                hit = self._cached(
                    cache_key(model, version, {"input": text}),
                    model=model, agent=agent, purpose=purpose, paper_id=paper_id,
                )
                if hit is not None and _embedding_cacheable(hit):
                    found[text] = hit["data"][0]["embedding"]
                    continue
            missing.append(text)

        size = max(1, self._settings.embed_batch_size)
        chunks = [missing[i : i + size] for i in range(0, len(missing), size)]
        results = await asyncio.gather(
            *(self._embed_chunk(chunk, agent=agent, purpose=purpose, paper_id=paper_id)
              for chunk in chunks),
            return_exceptions=True,
        )
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors:
            raise next((e for e in errors if isinstance(e, BudgetExceededError)), errors[0])
        for chunk, vectors in zip(chunks, results):
            found.update(zip(chunk, vectors))
        return [found[text] for text in texts]

    async def _embed_chunk(
        self, texts: list[str], *, agent: str, purpose: str, paper_id: str | None
    ) -> list[list[float]]:
        """Send one embeddings request with a list input; cache each vector per text."""
        url, headers = self._embedding_request()
        model = self._embedding_deployment
        version = self._settings.embeddings_api_version
        data = await self._post_attempts(
            self._post_embeddings, url, {"input": list(texts)}, headers,
            model=model, agent=agent, purpose=purpose, paper_id=paper_id,
        )
        items = sorted(data.get("data") or [], key=lambda item: item.get("index", 0))
        if len(items) != len(texts):
            raise LLMResponseError(
                f"Embeddings reply has {len(items)} vectors for {len(texts)} inputs"
            )
        vectors = [list(item.get("embedding") or []) for item in items]
        if self._cache is not None:
            # Per-text entries in the single-text shape; the request's prompt
            # tokens are split across the texts by character share.
            total_tokens = (data.get("usage") or {}).get("prompt_tokens") or 0
            total_chars = sum(len(text) for text in texts) or 1
            for text, vector in zip(texts, vectors):
                if not vector:
                    continue
                share = round(total_tokens * len(text) / total_chars)
                entry = {
                    "model": data.get("model"),
                    "data": [{"embedding": vector, "index": 0}],
                    "usage": {"prompt_tokens": share, "total_tokens": share},
                }
                try:
                    self._cache.put(cache_key(model, version, {"input": text}), entry)
                except OSError as exc:
                    logger.warning("LLM cache write failed: %s", exc)
        return vectors

    # ------------------------------------------------------------------
    # Retry loop with one usage ledger row per attempt
    # ------------------------------------------------------------------

    async def _post_with_ledger(
        self,
        post: Callable[[str, dict[str, Any], dict[str, str]], Awaitable[dict[str, Any]]],
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
        *,
        model: str,
        api_version: str,
        cacheable: Callable[[dict[str, Any]], bool],
        agent: str,
        purpose: str,
        paper_id: str | None,
    ) -> dict[str, Any]:
        """Run ``post`` under the retry policy and record every attempt.

        With RC_LLM_CACHE on, a cached body is returned without a request and
        recorded as a ``cache_hit`` row at zero cost. Cache hits are served
        even when the spend cap is reached, since they cost nothing. A fresh
        body is stored only when ``cacheable(body)`` is true.
        """
        key: str | None = None
        if self._cache is not None:
            key = cache_key(model, api_version, body)
            hit = self._cached(
                key, model=model, agent=agent, purpose=purpose, paper_id=paper_id
            )
            if hit is not None:
                return hit

        data = await self._post_attempts(
            post, url, body, headers,
            model=model, agent=agent, purpose=purpose, paper_id=paper_id,
        )
        if key is not None and cacheable(data):
            try:
                self._cache.put(key, data)
            except OSError as exc:
                logger.warning("LLM cache write failed: %s", exc)
        return data

    def _cached(
        self, key: str, *, model: str, agent: str, purpose: str, paper_id: str | None
    ) -> dict[str, Any] | None:
        """Return the cached body for ``key`` and record a cache_hit row, or None."""
        started = time.perf_counter()
        hit = self._cache.get(key) if self._cache is not None else None
        if hit is None:
            return None
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": agent,
            "purpose": purpose,
            "model": model,
            "paper_id": paper_id,
            "attempt": None,
            "latency_ms": _elapsed_ms(started),
            "status": CACHE_HIT_STATUS,
            **usage_fields(hit),
        }
        _safe_ledger_call(self._ledger.record, row)
        return hit

    async def _post_attempts(
        self,
        post: Callable[[str, dict[str, Any], dict[str, str]], Awaitable[dict[str, Any]]],
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
        *,
        model: str,
        agent: str,
        purpose: str,
        paper_id: str | None,
    ) -> dict[str, Any]:
        """Run ``post`` under the retry policy, one ledger row per attempt, no cache."""
        retrying = AsyncRetrying(**_retry_policy())
        async for attempt in retrying:
            with attempt:
                started = time.perf_counter()
                row: dict[str, Any] = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "agent": agent,
                    "purpose": purpose,
                    "model": model,
                    "paper_id": paper_id,
                    "attempt": attempt.retry_state.attempt_number,
                }
                self._check_budget()
                try:
                    data = await post(url, body, headers)
                except Exception as exc:
                    row["latency_ms"] = _elapsed_ms(started)
                    row["status"] = _attempt_status(exc)
                    _safe_ledger_call(self._ledger.record, row)
                    raise
                row["latency_ms"] = _elapsed_ms(started)
                row["status"] = "ok"
                row.update(usage_fields(data))
                _safe_ledger_call(self._ledger.record, row)
                return data
        raise RuntimeError("Retry loop ended without a result")

    def _check_budget(self) -> None:
        """Raise BudgetExceededError when the run total is at or above the cap."""
        cap = self._settings.max_run_usd
        if cap is None:
            return
        total = self._ledger.total_usd
        if total >= cap:
            raise BudgetExceededError(total, cap)

    # ------------------------------------------------------------------
    # Foundry IQ - Knowledge Base Query
    # ------------------------------------------------------------------

    async def query_foundry_iq(
        self,
        query: str,
        paper_id: str | None = None,
        section: str | None = None,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Query the Foundry IQ knowledge base.

        Optionally filter by paper_id and/or section. Raises
        ``FoundryQueryError`` without any HTTP call when Foundry IQ is
        disabled or not configured.
        """
        if not self.foundry_active:
            raise FoundryQueryError("Foundry IQ is disabled or not configured")
        return await self._query_foundry_iq(query, paper_id, section, top_k)

    @retry(**_retry_policy())
    async def _query_foundry_iq(
        self,
        query: str,
        paper_id: str | None,
        section: str | None,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """POST a Foundry IQ query under the retry policy."""
        url = (
            f"{self._foundry_endpoint}"
            f"/knowledge-base/{self._foundry_kb_id}/query"
        )
        headers = {
            "api-key": self._foundry_key,
            "Content-Type": "application/json",
        }

        body: dict[str, Any] = {"query": query, "top": top_k}

        filters: dict[str, str] = {}
        if paper_id:
            filters["paper_id"] = paper_id
        if section:
            filters["section"] = section
        if filters:
            body["filter"] = filters

        client = await self._get_client()
        response = await client.post(url, json=body, headers=headers)
        response.raise_for_status()

        data = response.json()
        results: list[dict[str, Any]] = data.get("results", data.get("value", []))
        logger.info(
            "Foundry IQ query returned results",
            extra={
                "query_length": len(query),
                "paper_id": paper_id,
                "result_count": len(results),
            },
        )
        return results

    # ------------------------------------------------------------------
    # Structured JSON parsing
    # ------------------------------------------------------------------

    def parse_json_response(
        self, raw: str, model_class: type[T]
    ) -> T:
        """Parse raw LLM text into a validated Pydantic model.

        Strips markdown fences and attempts JSON parsing.
        """
        cleaned = _strip_markdown_fences(raw).strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(
                f"LLM output is not valid JSON: {cleaned[:200]}"
            ) from exc

        try:
            return model_class.model_validate(parsed)
        except ValidationError as exc:
            raise LLMResponseError(
                f"LLM JSON does not match schema {model_class.__name__}: {exc}"
            ) from exc

    def parse_json_list(
        self, raw: str, item_model: type[T], list_key: str | None = None
    ) -> list[T]:
        """Parse raw LLM text into a list of validated Pydantic models.

        If ``list_key`` is provided, extracts the list from that key in the
        JSON object; otherwise the top-level value must be a list.
        """
        cleaned = _strip_markdown_fences(raw).strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(
                f"LLM output is not valid JSON: {cleaned[:200]}"
            ) from exc

        if list_key and isinstance(parsed, dict):
            parsed = parsed.get(list_key, [])

        if not isinstance(parsed, list):
            raise LLMResponseError(
                f"Expected a JSON array, got {type(parsed).__name__}"
            )

        items: list[T] = []
        for i, entry in enumerate(parsed):
            try:
                items.append(item_model.model_validate(entry))
            except ValidationError as exc:
                logger.warning(
                    "Skipping invalid item in LLM list",
                    extra={"index": i, "error": str(exc)},
                )
        return items

    # ------------------------------------------------------------------
    # Cosine similarity (numpy-free for lightweight usage)
    # ------------------------------------------------------------------

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(vec_a) != len(vec_b) or not vec_a:
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _attempt_status(exc: BaseException) -> str:
    """Return the ledger status string for a failed attempt."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.RequestError):
        return "request_error"
    return f"error_{type(exc).__name__}"


def _chat_cacheable(data: dict[str, Any]) -> bool:
    """Cache a chat reply only when it finished and has non-empty content."""
    choice = (data.get("choices") or [{}])[0] or {}
    content = (choice.get("message") or {}).get("content")
    return (
        choice.get("finish_reason") != "length"
        and isinstance(content, str)
        and bool(content.strip())
    )


def _embedding_cacheable(data: dict[str, Any]) -> bool:
    """Cache an embedding reply only when it holds a non-empty vector."""
    items = data.get("data") or [{}]
    return bool((items[0] or {}).get("embedding"))


def _safe_ledger_call(func: Callable[..., None], *args: Any) -> None:
    """Never let a ledger write failure break an API call."""
    try:
        func(*args)
    except Exception as exc:
        logger.warning("Usage ledger write failed: %s", exc)


def _required_env(name: str) -> str:
    """Read a required environment variable or raise."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` fences and conversational filler from LLM responses."""
    text = text.strip()
    
    # Fast path if it's already a clean block
    if text.startswith("{") and text.endswith("}"):
        return text
    if text.startswith("[") and text.endswith("]"):
        return text

    # Match everything between ```json and ```
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
        
    # If no fences but starts with { somewhere
    start_idx = text.find("{")
    if start_idx != -1:
        end_idx = text.rfind("}")
        if end_idx > start_idx:
            return text[start_idx:end_idx + 1]
            
    return text.strip()
