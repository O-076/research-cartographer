"""RC_MAX_RUN_USD: requests stop before sending, and the Cartographer stops cleanly."""

import asyncio
from typing import Any

import pytest

from src.agents import cartographer as cartographer_module
from src.agents.base_agent import BudgetExceededError
from src.agents.cartographer import CartographerAgent
from src.core.config import get_settings
from src.ingestion.pdf_parser import PaperChunk, ParsedPaper
from tests.fakes import FakeAgent, chat_response


def _cap(monkeypatch, value: str) -> None:
    monkeypatch.setenv("RC_MAX_RUN_USD", value)
    get_settings.cache_clear()


def test_cap_zero_blocks_first_chat_and_embedding_without_sending(monkeypatch):
    _cap(monkeypatch, "0")
    agent = FakeAgent()
    with pytest.raises(BudgetExceededError):
        asyncio.run(agent.chat_completion("hi", agent="extractor", purpose="p"))
    with pytest.raises(BudgetExceededError):
        asyncio.run(agent.get_embedding("hi", agent="extractor", purpose="p"))
    assert agent.requests == []


def test_request_after_total_reaches_cap_is_not_sent(monkeypatch):
    _cap(monkeypatch, "0.000001")
    agent = FakeAgent(responses=[chat_response(), chat_response()])
    asyncio.run(agent.chat_completion("hi", agent="extractor", purpose="p"))
    assert len(agent.requests) == 1
    with pytest.raises(BudgetExceededError) as info:
        asyncio.run(agent.chat_completion("hi", agent="extractor", purpose="p"))
    assert len(agent.requests) == 1
    assert info.value.cap_usd == 0.000001


def test_no_cap_by_default():
    assert get_settings().max_run_usd is None


class _Graph:
    def __init__(self) -> None:
        self.statuses: list[tuple[str, str | None]] = []
        self.claims: list[str] = []

    async def add_paper(self, paper) -> None:
        pass

    async def update_paper_status(self, paper_id, status, reason=None) -> None:
        self.statuses.append((status, reason))

    async def add_claim(self, claim) -> None:
        self.claims.append(claim.id)


class _Emitter:
    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    async def emit_paper_status(self, paper_id, status, reason=None) -> None:
        self.events.append(("paper_status", status, reason))

    async def emit_node_added(self, data) -> None:
        self.events.append(("node_added", data.get("label"), None))

    async def emit_edge_added(self, data) -> None:
        self.events.append(("edge_added", data.get("type"), None))


def test_cartographer_marks_paper_failed_with_budget_reason(monkeypatch):
    _cap(monkeypatch, "0")

    async def fake_parse(pdf_bytes, paper_id):
        return ParsedPaper([PaperChunk(paper_id, 0, "Some text.", "results", 2, [1])])

    monkeypatch.setattr(cartographer_module, "parse_pdf_document", fake_parse)
    graph, emitter = _Graph(), _Emitter()
    carto = CartographerAgent(graph_manager=graph, delta_emitter=emitter)

    summary = asyncio.run(carto.process_paper("paper-1", b"%PDF", title="T"))

    assert summary["status"] == "error" and summary["reason"] == "budget"
    assert graph.statuses[-1] == ("error", "budget")
    errors = [e for e in emitter.events if e[0] == "paper_status" and e[1] == "error"]
    assert errors == [("paper_status", "error", "budget")]
    assert graph.claims == []
