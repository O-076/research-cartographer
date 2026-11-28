"""Claim kind classifier, the compare_kinds filter and score_dev claims (fake client, invented text)."""

import asyncio
import json
import logging
import re
from dataclasses import replace

import pydantic
import pytest

from scripts import score_dev
from src.agents import cartographer as cartographer_module
from src.agents.base_agent import BudgetExceededError
from src.agents.cartographer import CartographerAgent
from src.agents.claim_classifier import (
    KIND_DEFINITIONS,
    ClaimClassifierAgent,
    kind_filter,
    parse_kind_reply,
)
from src.agents.comparator import ComparatorAgent
from src.core.config import Settings, get_settings
from src.core.ledger import get_ledger
from src.graph.delta_emitter import DeltaEmitter
from src.graph.schema import Claim, browser_props, claim_to_props
from src.ingestion.pdf_parser import PaperChunk, ParsedPaper
from tests.fakes import chat_response, fake
from tests.fixtures import corpus

_CLAIM = re.compile(r"Claim (\d+)\nPaper: <title>(.*?)</title>\nQuote: <quote>(.*?)</quote>")


def _claims(n: int, paper_id: str = "p1") -> list[Claim]:
    return [Claim(id=f"c{i}", paper_id=paper_id, text=f"Model Zeta claim {i}.") for i in range(n)]


def _replying(kind_for):
    """Fake LLM that answers kind_for(quote) for every claim, or skips it on None."""

    def reply(body: dict) -> dict:
        rows = []
        for number, _title, quote in _CLAIM.findall(body["messages"][1]["content"]):
            kind = kind_for(quote)
            if kind is not None:
                rows.append([int(number), kind])
        return chat_response(json.dumps({"k": rows}))

    return reply


def test_prompt_holds_the_four_definitions_verbatim():
    prompt = ClaimClassifierAgent.SYSTEM_PROMPT
    assert "finding: a result, measurement or conclusion that this paper itself reports." in prompt
    assert ("design_choice: a method or architecture decision this paper makes, with or "
            "without a stated reason.") in prompt
    assert ("trivia: a low-level setting or procedural detail, such as a single hyperparameter "
            "value or step count, that no other paper would support or contradict.") in prompt
    assert ("background: a statement about prior work, a definition or general knowledge that "
            "this paper restates.") in prompt
    assert set(KIND_DEFINITIONS) == {"finding", "design_choice", "trivia", "background"}
    assert '{"k": [[claim_number, "kind"]]}' in prompt


def test_parser_tolerates_case_spaces_and_numeric_strings():
    raw = json.dumps({"k": [["1", " Finding "], [2, "DESIGN_CHOICE"], [3, "bogus"],
                            [True, "trivia"], [4, "trivia"], [4, "background"], ["x", "trivia"],
                            [9, "trivia"], "junk"]})
    assert parse_kind_reply(raw, 4) == {1: "finding", 2: "design_choice", 4: "trivia"}
    fenced = "```json\n" + json.dumps({"k": [[" 2 ", "background"]]}) + "\n```"
    assert parse_kind_reply(fenced, 2) == {2: "background"}


def test_batches_of_25_quote_or_text_and_missing_kinds_default_with_one_warning(caplog):
    claims = _claims(27)
    claims[0] = replace(claims[0], quote="Zeta beats the baseline by 3 points")
    # Claims 5 and 6 get no row; claim 26 gets an invalid kind.
    agent = fake(ClaimClassifierAgent)(responses=[_replying(
        lambda q: None if q.endswith((" 5.", " 6.")) else ("x" if q.endswith(" 26.") else "trivia")
    )])
    with caplog.at_level(logging.WARNING, logger="src.agents.claim_classifier"):
        result = asyncio.run(agent.classify(claims, {"p1": "Invented paper on Zeta"}))

    assert [c.id for c in result] == [c.id for c in claims]
    assert [c.kind for c in result].count("finding") == 3
    assert {result[i].kind for i in (5, 6, 26)} == {"finding"}
    bodies = [r["body"] for r in agent.requests]
    assert len(bodies) == 2
    first, second = (_CLAIM.findall(b["messages"][1]["content"]) for b in bodies)
    assert (len(first), len(second)) == (25, 2)
    assert first[0] == ("1", "Invented paper on Zeta", "Zeta beats the baseline by 3 points")
    assert first[1][2] == "Model Zeta claim 1."
    assert all(b["response_format"] == {"type": "json_object"} for b in bodies)
    warnings = [r for r in caplog.records if r.getMessage().startswith("Claims without a valid kind")]
    assert sorted(r.defaulted for r in warnings) == [1, 2]
    rows = [json.loads(line) for line in get_ledger().usage_path.read_text().splitlines()]
    assert {(r["agent"], r["purpose"]) for r in rows} == {("classifier", "classify_claims")}


def test_unparseable_reply_gives_finding_for_the_whole_batch(caplog):
    agent = fake(ClaimClassifierAgent)(responses=[chat_response("not json")])
    with caplog.at_level(logging.WARNING, logger="src.agents.claim_classifier"):
        result = asyncio.run(agent.classify(_claims(3)))
    assert [c.kind for c in result] == ["finding"] * 3
    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warning.defaulted == 3 and warning.error


def test_budget_error_propagates(monkeypatch):
    monkeypatch.setenv("RC_MAX_RUN_USD", "0")
    get_settings.cache_clear()
    agent = fake(ClaimClassifierAgent)(responses=[_replying(lambda q: "trivia")])
    with pytest.raises(BudgetExceededError):
        asyncio.run(agent.classify(_claims(2)))
    assert agent.requests == []


def test_classifier_role_settings_and_compare_kinds(monkeypatch):
    s = get_settings()
    assert s.deployment_for("classifier") == "gpt-5.4-mini"
    assert s.effort_for("classifier") == "low"
    assert s.compare_kind_set() == {"finding", "design_choice", "background"}
    assert s.manifest()["resolved_reasoning_effort"]["classifier"] == "low"
    monkeypatch.setenv("RC_MODEL_CLASSIFIER", "gpt-5.4-nano")
    monkeypatch.setenv("RC_REASONING_EFFORT_CLASSIFIER", "minimal")
    monkeypatch.setenv("RC_COMPARE_KINDS", " Finding , trivia ")
    get_settings.cache_clear()
    s = get_settings()
    assert (s.deployment_for("classifier"), s.effort_for("classifier")) == ("gpt-5.4-nano", "minimal")
    assert s.compare_kind_set() == {"finding", "trivia"}
    with pytest.raises(pydantic.ValidationError):
        Settings.from_env({"RC_COMPARE_KINDS": "finding,anecdote"})


def test_kind_is_stored_and_in_payloads():
    claim = Claim(id="c1", text="t", kind="trivia")
    assert claim_to_props(claim)["kind"] == "trivia"
    assert browser_props(claim_to_props(claim))["kind"] == "trivia"
    assert Claim().kind == "finding"


def test_kind_filter_keeps_only_trivia_out_of_candidates():
    keep = kind_filter()
    assert keep(Claim(kind="finding")) and keep(Claim(kind="design_choice"))
    assert keep(Claim(kind="background"))
    assert not keep(Claim(kind="trivia"))
    assert keep(Claim(kind=""))  # no kind reads as finding

    agent = fake(ComparatorAgent)()
    new = corpus.claims("paper-A")
    others = [replace(c, kind="trivia") if c.id == "B1" else c for c in corpus.others("paper-A")]
    new = [replace(c, kind="trivia") if c.id == "A3" else c for c in new]
    batches = agent._select_candidates(new, others, keep)
    pairs = {(p[0].id, p[1].id) for batch in batches for p in batch}
    assert pairs == {("A2", "B2"), ("A1", "B2")}


# ---------------------------------------------------------------------------
# Cartographer: classify before writing, filter both comparison and gaps
# ---------------------------------------------------------------------------


class _Graph:
    def __init__(self) -> None:
        self.claims: list[Claim] = []

    async def add_claim(self, claim):
        self.claims.append(claim)

    async def get_paper_titles(self):
        return {"p1": "Invented paper"}

    async def get_all_claims(self):
        return [claim_to_props(c) for c in self.claims]

    def __getattr__(self, name):
        async def noop(*args, **kwargs):
            return [] if name.startswith("get_") else True

        return noop


class _Extractor:
    async def run(self, paper_id, chunks=None, section_map=None):
        for i, text in enumerate(("Zeta wins.", "Zeta uses 3 layers.", "Prior work used Eta.")):
            yield Claim(id=f"k{i}", paper_id=paper_id, text=text, embedding=[1.0]), []

    async def close(self):
        pass


class _Recorder:
    def __init__(self) -> None:
        self.calls: list = []

    async def run(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return
        yield

    async def close(self):
        pass


def test_cartographer_writes_kinds_and_filters_comparison_and_gaps(monkeypatch):
    monkeypatch.setenv("RC_GAP_FINDER_MODE", "per_upload")
    get_settings.cache_clear()

    async def parse_pdf(pdf_bytes, paper_id):
        return ParsedPaper([PaperChunk(paper_id, 0, "Some results text.", "results", 3, [1])])

    monkeypatch.setattr(cartographer_module, "parse_pdf_document", parse_pdf)
    kinds = {"Zeta wins.": "finding", "Zeta uses 3 layers.": "trivia",
             "Prior work used Eta.": "background"}

    def reply(body):
        user = body["messages"][1]["content"]
        if "<quote>" not in user:
            return chat_response(json.dumps({"title": "T", "authors": [], "year": 2024}))
        return _replying(kinds.get)(body)

    graph = _Graph()
    carto = fake(CartographerAgent)(responses=[reply], graph_manager=graph,
                                    delta_emitter=DeltaEmitter())
    carto._extractor = _Extractor()
    carto._classifier = fake(ClaimClassifierAgent)(responses=[reply])
    carto._comparator = comparator = _Recorder()
    carto._gap_finder = gaps = _Recorder()
    asyncio.run(carto.process_paper("p1", b"%PDF", title="T"))

    assert [(c.text, c.kind) for c in graph.claims] == list(kinds.items())
    (_, kwargs), = comparator.calls
    keep = kwargs["claim_filter"]
    assert [c.kind for c in graph.claims if keep(c)] == ["finding", "background"]
    (args, _), = gaps.calls
    assert [c.text for c in args[0]] == ["Zeta wins.", "Prior work used Eta."]


# ---------------------------------------------------------------------------
# score_dev claims on an invented set
# ---------------------------------------------------------------------------

INVENTED = [
    # item, paper, text, gold_kind, what the fake answers
    ("K1", "Invented paper Rho", "Rho reaches 70 on set W.", "finding", "finding"),
    ("K2", "Invented paper Rho", "Rho uses a sparse router.", "design_choice", "design_choice"),
    ("K3", "Invented paper Rho", "Rho trains for 9 epochs.", "trivia", "finding"),
    ("K4", "Invented paper Tau", "Routers predate Tau.", "background", "background"),
    ("K5", "Invented paper Tau", "Tau beats Rho on W.", "finding", "trivia"),
    ("K6", "Invented paper Tau", "Tau cites a blog post.", "not_supported", "finding"),
]


def test_score_dev_claims_on_invented_set(tmp_path, capsys, monkeypatch):
    # The shares below are measured under the stricter filter.
    monkeypatch.setenv("RC_COMPARE_KINDS", "finding,design_choice")
    get_settings.cache_clear()
    claims = [{"item": i, "claim_id": f"id-{i}", "paper": p, "type": "finding",
               "section": "results", "text": t, "gold_kind": g,
               "baseline_excerpt_has_claim": True} for i, p, t, g, _ in INVENTED]
    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"name": "invented", "claims": claims}))
    answers = {t: a for _, _, t, _, a in INVENTED}
    agent = fake(ClaimClassifierAgent)(responses=[_replying(answers.get)])

    summary = asyncio.run(score_dev.run_claims(path, agent, get_ledger(), tmp_path / "out"))
    m = summary["metrics"]
    assert summary["skipped_not_supported"] == 1 and m["claims"] == 5
    assert m["confusion"]["trivia"]["finding"] == 1
    assert m["confusion"]["finding"] == {"finding": 1, "design_choice": 0, "trivia": 1,
                                         "background": 0}
    assert (m["gold_keep_kept"], m["gold_keep"]) == (2, 3)
    assert (m["gold_exclude_excluded"], m["gold_exclude"]) == (1, 2)
    out = capsys.readouterr().out
    assert score_dev.NO_QUOTE_NOTE in out
    assert "gold finding and design_choice kept for comparison: 2 of 3 (0.667)" in out
    assert "gold trivia and background excluded: 1 of 2 (0.500)" in out
    sent = agent.requests[0]["body"]["messages"][1]["content"]
    assert "<quote>Rho reaches 70 on set W.</quote>" in sent
    assert "Tau cites a blog post." not in sent
    assert (tmp_path / "out" / "dev_claims.csv").exists()
