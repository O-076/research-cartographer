"""Gap Finder scheduling: on_demand by default, POST /gaps/run, scripts/run_gaps.py (no network)."""

import asyncio
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts import run_gaps
from src.agents import cartographer as cartographer_module
from src.agents.cartographer import CartographerAgent
from src.api.routes.graph import router
from src.core.config import get_settings
from src.graph.delta_emitter import DeltaEmitter
from src.graph.schema import Claim, OpenQuestion, claim_to_props
from src.ingestion.pdf_parser import PaperChunk, ParsedPaper
from tests.fakes import chat_response, fake


class _Graph:
    def __init__(self, claims=()) -> None:
        self.claims = list(claims)
        self.questions: list[OpenQuestion] = []
        self.statuses: list[str] = []

    async def get_all_claims(self):
        return [claim_to_props(c) for c in self.claims]

    async def upsert_question(self, question):
        self.questions.append(question)

    async def update_paper_status(self, paper_id, status, reason=None):
        self.statuses.append(status)

    def __getattr__(self, name):
        async def noop(*args, **kwargs):
            return [] if name.startswith("get_") else True

        return noop


class _Gaps:
    def __init__(self) -> None:
        self.claims: list[list[Claim]] = []

    async def run(self, claims, existing_questions=None):
        self.claims.append(list(claims))
        yield OpenQuestion(question="Q?", related_claim_ids=[claims[0].id], novelty_basis="openalex")

    async def close(self):
        pass


class _Empty:
    async def run(self, *args, **kwargs):
        return
        yield

    async def classify(self, claims, titles=None):
        return list(claims)

    async def close(self):
        pass


class _Extractor(_Empty):
    async def run(self, paper_id, chunks=None, section_map=None):
        yield Claim(id="n1", paper_id=paper_id, text="Zeta wins.", embedding=[1.0]), []


def _carto(graph, monkeypatch) -> tuple[CartographerAgent, _Gaps]:
    async def parse_pdf(pdf_bytes, paper_id):
        return ParsedPaper([PaperChunk(paper_id, 0, "Some text.", "results", 2, [1])])

    monkeypatch.setattr(cartographer_module, "parse_pdf_document", parse_pdf)
    meta = chat_response(json.dumps({"title": "T", "authors": [], "year": 2024}))
    carto = fake(CartographerAgent)(responses=[meta], graph_manager=graph,
                                    delta_emitter=DeltaEmitter())
    carto._extractor = _Extractor()
    carto._classifier = carto._comparator = _Empty()
    carto._gap_finder = gaps = _Gaps()
    return carto, gaps


def test_default_on_demand_mode_skips_the_gap_finder_per_upload(monkeypatch):
    assert get_settings().gap_finder_mode == "on_demand"
    graph = _Graph()
    carto, gaps = _carto(graph, monkeypatch)
    summary = asyncio.run(carto.process_paper("p1", b"%PDF", title="T"))
    assert summary["status"] == "complete" and summary["questions"] == 0
    assert gaps.claims == [] and "gap_finding" not in graph.statuses


def test_per_upload_mode_runs_it_after_each_paper(monkeypatch):
    monkeypatch.setenv("RC_GAP_FINDER_MODE", "per_upload")
    get_settings.cache_clear()
    graph = _Graph([Claim(id="old", paper_id="p0", text="Eta loses.")])
    carto, gaps = _carto(graph, monkeypatch)
    summary = asyncio.run(carto.process_paper("p1", b"%PDF", title="T"))
    assert summary["questions"] == 1 and "gap_finding" in graph.statuses
    assert len(gaps.claims) == 1


def test_find_gaps_runs_once_over_the_whole_graph_with_the_kind_filter(monkeypatch):
    claims = [Claim(id="a", paper_id="p1", text="A", kind="finding"),
              Claim(id="b", paper_id="p2", text="B", kind="trivia"),
              Claim(id="c", paper_id="p2", text="C", kind="design_choice")]
    graph = _Graph(claims)
    carto, gaps = _carto(graph, monkeypatch)
    result = asyncio.run(carto.find_gaps())
    assert result == {"claims": 2, "questions": 1}
    assert [[c.id for c in batch] for batch in gaps.claims] == [["a", "c"]]
    assert graph.questions[0].novelty_basis == "openalex"
    assert not carto.gap_run_active


class _StubCarto:
    def __init__(self, active: bool) -> None:
        self.gap_run_active = active
        self.calls = 0

    async def find_gaps(self):
        self.calls += 1
        return {"claims": 4, "questions": 2}


def _client(cartographer) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.cartographer = cartographer
    return TestClient(app)


def test_post_gaps_run_returns_counts():
    carto = _StubCarto(active=False)
    response = _client(carto).post("/gaps/run")
    assert response.status_code == 200
    assert response.json() == {"claims": 4, "questions": 2}
    assert carto.calls == 1


def test_post_gaps_run_refuses_a_second_run():
    carto = _StubCarto(active=True)
    response = _client(carto).post("/gaps/run")
    assert response.status_code == 409 and carto.calls == 0


def test_run_gaps_script_prints_counts(capsys):
    assert asyncio.run(run_gaps.run(_StubCarto(active=False))) == {"claims": 4, "questions": 2}
    assert "claims used: 4  questions written: 2" in capsys.readouterr().out
