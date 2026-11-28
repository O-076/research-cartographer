"""Comparator and contradiction-check request bodies stay byte-identical under default settings.

Dev reruns are served from the response cache only while these bodies do not
change. The digests are cache keys captured on master (commit 92dadaf), before
the claims-v2 changes, with the default settings of that commit.
"""

import asyncio
import json

from src.agents.comparator import _CONTRADICTION_CHECK_PROMPT, ComparatorAgent
from src.core.llm_cache import cache_key
from src.graph.schema import Claim
from tests.fakes import chat_response, fake
from tests.fixtures import corpus

TITLES = {"paper-A": "Paper A title", "paper-B": "Paper B title", "paper-C": "Paper C title"}
CHECK = json.dumps(
    {"scope_a": "s", "scope_b": "s", "same_scope": True, "conflict": True, "reason": "r"}
)

RUN_DIGESTS = {
    "compare_pairs": [
        "44a42aaf88b5fc013fad8d5a2784e32a7a597602b9dea49e50e15b98d2ed2f62",
        "fa18fabc09d525d3f547d3fdff37c22ac79183c3199cee858da5b298e0c742e4",
    ],
    "verify_contradiction": [
        "29a5825ac7e3a61f152b46e9b9590e162500379088b701f7a14fb0ab7f46a4f9",
        "d22f1c3a7a0621ca2d5dfe981de57eaa50907920227c5fbe6d8fd7f1526c4a2c",
    ],
}
PAIRS_DIGESTS = {
    "compare_pairs": ["4b58453d0555cc107ce24ad1ee8e0eb71cfd43cbde88c59055623da72606b4cd"],
    "verify_contradiction": ["e90ca7a9acad86dc2ec73622a79810478aaf44d393359b6f42e0662e0c697ae7"],
}


def _reply(body: dict) -> dict:
    """Pair 1 of every batch contradicts, the rest support; every check keeps."""
    if body["messages"][0]["content"] == _CONTRADICTION_CHECK_PROMPT:
        return chat_response(CHECK)
    n = body["messages"][1]["content"].count("Pair ")
    rows = [[i, "CONTRADICTS" if i == 1 else "SUPPORTS", "ab", 0.9, "r"] for i in range(1, n + 1)]
    return chat_response(json.dumps({"r": rows}))


def _digests(requests: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for request in requests:
        body = request["body"]
        if "messages" not in body:
            continue
        is_check = body["messages"][0]["content"] == _CONTRADICTION_CHECK_PROMPT
        purpose = "verify_contradiction" if is_check else "compare_pairs"
        out.setdefault(purpose, []).append(cache_key("gpt-5.4-mini", "2024-12-01-preview", body))
    return {purpose: sorted(keys) for purpose, keys in sorted(out.items())}


def test_run_bodies_match_master_digests():
    agent = fake(ComparatorAgent)(responses=[_reply])

    async def collect():
        return [
            e async for e in agent.run(
                corpus.claims("paper-A"), corpus.others("paper-A"), titles=TITLES
            )
        ]

    asyncio.run(collect())
    assert _digests(agent.requests) == RUN_DIGESTS


def test_compare_pairs_bodies_match_master_digests():
    a = Claim(id="a1", paper_id="pa", text="Auxiliary loss L helps model M on task T.",
              embedding=[1.0])
    b = Claim(id="b1", paper_id="pb", text="Dropping loss L from model M on task T matches it.",
              embedding=[1.0])
    agent = fake(ComparatorAgent)(responses=[_reply])

    async def collect():
        titles = {"pa": "Invented paper one", "pb": "Invented paper two"}
        return [e async for e in agent.compare_pairs([(a, b)], titles)]

    asyncio.run(collect())
    assert _digests(agent.requests) == PAIRS_DIGESTS


# Invented paper text: numbered and unnumbered headings, several chunks.
PARSER_PAGES = [
    (1, "A Study of Invented Widgets\nAbstract\nWe describe widget folding at small scale.\n"
        "1 Introduction\nWidgets fold under load. Prior folding studies used gears.\n"
        "2 Related Work\nEarlier widget work measured hinge wear only."),
    (2, "3 Method\nWe fold each widget forty times on a press.\n"
        "3.1 Press Setup\nThe press applies a fixed load to every hinge.\n"
        "4 Experiments\nFolding twice as often halves hinge life in our runs.\n"
        "Results\nHinge life drops with fold count across all widget sizes."),
    (3, "5 Discussion\nThe drop may come from heat in the hinge.\n"
        "Conclusion\nFold count limits widget life.\nReferences\nNone listed here."),
]
# Cache keys of the extraction bodies built from PARSER_PAGES through the real
# parser, captured on master (commit e5ec7dd) before the section derivation.
PARSER_EXTRACTION_DIGESTS = [
    "1a3199e34a5a0e94e6c1a0bdcc118760e4004b71e868e038e68118d016c44018",
    "55c5cb151544932e2570ddf2ac5c59f8387fd7a2f7fc07a6281c42e331e712c8",
]


def parser_extraction_digests(monkeypatch) -> list[str]:
    from src.agents.extractor import ExtractorAgent, chunks_to_dicts
    from src.core.config import get_settings
    from src.ingestion import pdf_parser

    pages = [pdf_parser._PageText(n, text) for n, text in PARSER_PAGES]
    monkeypatch.setattr(pdf_parser, "_extract_pages_with_fitz", lambda b: pages)
    monkeypatch.setenv("RC_CHUNK_SIZE_TOKENS", "24")
    monkeypatch.setenv("RC_CHUNK_OVERLAP_TOKENS", "4")
    get_settings.cache_clear()
    chunks = pdf_parser.parse_pdf_bytes(b"%PDF-fake", "paper-1")
    agent = fake(ExtractorAgent)(responses=[lambda body: chat_response('{"claims": []}')])

    async def collect():
        return [c async for c, _ in agent.run("paper-1", chunks=chunks_to_dicts(chunks))]

    asyncio.run(collect())
    return sorted(
        cache_key("gpt-5.4-mini", "2024-12-01-preview", r["body"])
        for r in agent.requests
        if "messages" in r["body"]
    )


def test_parser_to_extraction_bodies_match_master(monkeypatch):
    assert parser_extraction_digests(monkeypatch) == PARSER_EXTRACTION_DIGESTS
