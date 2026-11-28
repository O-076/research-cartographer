"""RC_FOUNDRY_ENABLED switch, optional Foundry variables and upload failures."""

import asyncio
import json
import logging
from dataclasses import replace

import httpx
import pytest

from src.agents import cartographer as cartographer_module
from src.agents.base_agent import FoundryQueryError
from src.agents.cartographer import CartographerAgent
from src.core.config import get_settings
from src.graph.delta_emitter import DeltaEmitter
from src.ingestion.foundry_uploader import FoundryIQUploader
from src.ingestion.pdf_parser import PaperChunk, ParsedPaper
from tests.fakes import FakeAgent, chat_response, fake
from tests.fixtures import corpus

FOUNDRY_VARS = ("AZURE_FOUNDRY_IQ_ENDPOINT", "AZURE_FOUNDRY_IQ_KEY", "AZURE_FOUNDRY_IQ_KB_ID")
UPLOAD_WARNING = "Foundry IQ upload failed"


class FakeGraph:
    """Accepts every GraphManager write; reads return nothing."""

    def __getattr__(self, name):
        async def noop(*args, **kwargs):
            return [] if name.startswith("get_") else True

        return noop


class StubExtractor:
    async def run(self, paper_id, chunks=None, section_map=None):
        for claim in corpus.claims("paper-A"):
            yield replace(claim, id=f"{paper_id}-{claim.id}", paper_id=paper_id), []

    async def close(self):
        pass


class StubEmpty:
    async def run(self, *args, **kwargs):
        return
        yield

    async def close(self):
        pass


class StubClassifier:
    async def classify(self, claims, titles=None):
        return list(claims)

    async def close(self):
        pass


class CountingUploader:
    def __init__(self) -> None:
        self.calls = 0

    async def upload_chunks(self, chunks):
        self.calls += 1
        raise AssertionError("upload must be skipped")


def _metadata(body):
    return chat_response(json.dumps({"title": "T", "authors": [], "year": 2024, "abstract": ""}))


def _cartographer(uploader=None) -> CartographerAgent:
    carto = fake(CartographerAgent)(
        responses=[_metadata],
        graph_manager=FakeGraph(),
        delta_emitter=DeltaEmitter(),
        foundry_uploader=uploader,
    )
    carto._extractor = StubExtractor()
    carto._classifier = StubClassifier()
    carto._comparator = StubEmpty()
    carto._gap_finder = StubEmpty()
    return carto


@pytest.fixture(autouse=True)
def fake_parser(monkeypatch):
    async def parse_pdf(pdf_bytes, paper_id):
        return ParsedPaper([PaperChunk(paper_id, 0, "Some results text.", "results", 3, [1])])

    monkeypatch.setattr(cartographer_module, "parse_pdf_document", parse_pdf)


def _process(carto: CartographerAgent, *paper_ids: str) -> list[dict]:
    async def run():
        return [await carto.process_paper(pid, b"%PDF", title=pid) for pid in paper_ids]

    return asyncio.run(run())


def test_flag_defaults_true_and_parses_false(monkeypatch):
    assert get_settings().foundry_enabled is True
    monkeypatch.setenv("RC_FOUNDRY_ENABLED", "false")
    get_settings.cache_clear()
    assert get_settings().foundry_enabled is False


def test_disabled_skips_upload_and_query(monkeypatch):
    monkeypatch.setenv("RC_FOUNDRY_ENABLED", "false")
    get_settings.cache_clear()
    uploader = CountingUploader()
    carto = _cartographer(uploader)
    assert carto.foundry_active is False
    (summary,) = _process(carto, "paper-1")
    assert uploader.calls == 0
    assert summary["status"] == "complete"
    with pytest.raises(FoundryQueryError):
        asyncio.run(carto.query_foundry_iq("q"))


def test_empty_foundry_vars_are_not_required(monkeypatch):
    for name in FOUNDRY_VARS:
        monkeypatch.delenv(name)
    agent = FakeAgent()  # must not raise
    assert agent.foundry_active is False
    with pytest.raises(FoundryQueryError):
        asyncio.run(agent.query_foundry_iq("q"))
    assert agent.requests == []

    uploader = CountingUploader()
    (summary,) = _process(_cartographer(uploader), "paper-1")
    assert uploader.calls == 0 and summary["status"] == "complete"


def test_partial_foundry_vars_count_as_unconfigured(monkeypatch):
    monkeypatch.setenv("AZURE_FOUNDRY_IQ_KB_ID", "")
    assert FakeAgent().foundry_active is False


def test_upload_failure_logged_once_per_paper_and_result_unchanged(caplog):
    assert FakeAgent().foundry_active is True  # placeholders from conftest
    hits: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        return httpx.Response(503, request=request)

    async def run_with_failing_uploader():
        uploader = FoundryIQUploader.from_env()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            uploader.client = client
            carto = _cartographer(uploader)
            return [
                await carto.process_paper(pid, b"%PDF", title=pid)
                for pid in ("paper-1", "paper-2")
            ]

    with caplog.at_level(logging.WARNING, logger="src.agents.cartographer"):
        failing = asyncio.run(run_with_failing_uploader())

    baseline = _process(_cartographer(None), "paper-1", "paper-2")
    assert failing == baseline
    assert [s["claims"] for s in failing] == [4, 4]
    assert hits == ["foundry.example.invalid"] * 2

    warnings = [r for r in caplog.records if UPLOAD_WARNING in r.getMessage()]
    assert [r.paper_id for r in warnings] == ["paper-1", "paper-2"]
