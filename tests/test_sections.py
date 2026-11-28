"""Heading detection, canonical sections and claim sections from headings (invented text)."""

import asyncio
import json
import logging

import pytest

from src.agents.extractor import ExtractorAgent, chunks_to_dicts, split_chunks
from src.core.config import get_settings
from src.ingestion import pdf_parser
from src.ingestion.pdf_parser import _PageText, parse_pdf_document_bytes
from src.ingestion.sections import (
    Heading,
    SectionMap,
    build_section_map,
    canonical_section,
    detect_headings,
)
from tests.fakes import chat_response, fake

NUMBERED = (
    "Folding Invented Widgets\n"
    "Abstract\n"
    "We study widget folding.\n"
    "1 Introduction\n"
    "Widgets fold under load.\n"
    "2 Related Work\n"
    "Earlier work measured hinges.\n"
    "3 Our Approach\n"
    "We fold widgets on a press.\n"
    "3.1 Evaluation Protocol\n"
    "Each widget is folded forty times.\n"
    "Results\n"
    "This line is a table cell, not a heading.\n"
    "4 Experiments\n"
    "Folding twice as often halves hinge life.\n"
    "5 Conclusion and Future Work\n"
    "Fold count limits widget life.\n"
    "A.1 Extra Press Runs\n"
    "More runs gave the same trend.\n"
    "References\n"
)


def _sections(headings: list[Heading]) -> list[tuple[str, str]]:
    return [(h.text, h.section) for h in headings]


def test_numbered_and_unnumbered_headings_with_subsection_and_appendix():
    headings = detect_headings(NUMBERED)
    assert _sections(headings) == [
        ("Abstract", "abstract"),
        ("1 Introduction", "intro"),
        ("2 Related Work", "other"),
        ("3 Our Approach", "methods"),
        # A subsection takes its parent's section, whatever its own title says.
        ("3.1 Evaluation Protocol", "methods"),
        ("4 Experiments", "results"),
        ("5 Conclusion and Future Work", "discussion"),
        ("A.1 Extra Press Runs", "other"),
        ("References", "other"),
    ]
    assert all(NUMBERED[h.offset:].startswith(h.text) for h in headings)


def test_unnumbered_paper_uses_every_known_title_in_any_case():
    text = (
        "ABSTRACT\nWe fold.\nIntroduction:\nWidgets fold.\nMethods\nA press.\n"
        "Experimental Setup\nForty folds.\nresults\nLife halves.\nDiscussion\nHeat.\n"
        "Acknowledgements\nThanks.\n"
    )
    assert _sections(detect_headings(text)) == [
        ("ABSTRACT", "abstract"),
        ("Introduction:", "intro"),
        ("Methods", "methods"),
        ("Experimental Setup", "methods"),
        ("results", "results"),
        ("Discussion", "discussion"),
        ("Acknowledgements", "other"),
    ]


@pytest.mark.parametrize(
    "line",
    [
        "3 widgets were folded",  # title not capitalized
        "2 We fold each widget forty times on the press and record it.",  # sentence
        "A Simple Press",  # bare letter
        "7 41.2 38.9 40.0",  # numbers, not a title
        "Results show that hinge life drops",  # not a known title
        "4 " + "Long " * 20,  # too long
    ],
)
def test_lines_that_are_not_headings(line):
    assert detect_headings(line + "\n") == []


def test_top_level_numbers_must_not_decrease():
    text = "1 Introduction\nx\n2 Method\ny\n1 Widget Count Table\nz\n3 Results\n"
    assert [h.text for h in detect_headings(text)] == ["1 Introduction", "2 Method", "3 Results"]


@pytest.mark.parametrize(
    "title, section",
    [
        ("Abstract", "abstract"),
        ("Introduction", "intro"),
        ("Background", "other"),
        ("Related Work", "other"),
        ("Model Architecture", "methods"),
        ("Pre-training", "methods"),
        ("Training Details", "methods"),
        ("Experimental Setup", "methods"),
        ("Ablation Studies", "results"),
        ("Evaluation", "results"),
        ("Analysis", "results"),
        ("Conclusions", "discussion"),
        ("Future Directions", "discussion"),
        ("Appendix B: Experiment Details", "other"),
        ("Acknowledgments", "other"),
        ("Widget Folding", "other"),
    ],
)
def test_canonical_section(title, section):
    assert canonical_section(title) == section


def test_abstract_rule_for_text_before_the_first_heading():
    body = "1 Introduction\nx\n2 Method\ny\n3 Results\nz\n"
    with_heading = build_section_map("Title\nAbstract\nWe fold.\n" + body)
    assert with_heading.section_at(0) == "abstract"
    in_lead = build_section_map("Title line\nabstract: we fold widgets.\n" + body)
    assert in_lead.lead_section == "abstract" and in_lead.headings[0].text == "1 Introduction"
    far = build_section_map("Title\n" + "word " * 500 + "abstract\n" + body)
    assert far.lead_section == "other"
    assert build_section_map("Title\n" + body).section_at(0) == "other"


def test_section_at_uses_the_nearest_heading_at_or_before():
    smap = build_section_map(NUMBERED)
    at = NUMBERED.index("Folding twice")
    assert smap.section_at(at) == "results"
    assert smap.section_at(NUMBERED.index("4 Experiments")) == "results"
    assert smap.section_at(NUMBERED.index("4 Experiments") - 1) == "methods"


def test_fewer_than_min_headings_is_not_usable(monkeypatch):
    smap = SectionMap((Heading(0, "1 Method", "methods"), Heading(9, "2 Results", "results")))
    assert not smap.usable
    monkeypatch.setenv("RC_SECTION_MIN_HEADINGS", "2")
    get_settings.cache_clear()
    assert smap.usable


# ---------------------------------------------------------------------------
# Parser offsets and the Extractor
# ---------------------------------------------------------------------------


def _parse(monkeypatch, pages: list[str], chunk_tokens: int = 500):
    page_texts = [_PageText(n, text) for n, text in enumerate(pages, 1)]
    monkeypatch.setattr(pdf_parser, "_extract_pages_with_fitz", lambda b: page_texts)
    monkeypatch.setenv("RC_CHUNK_SIZE_TOKENS", str(chunk_tokens))
    monkeypatch.setenv("RC_CHUNK_OVERLAP_TOKENS", "2")
    get_settings.cache_clear()
    return parse_pdf_document_bytes(b"%PDF-fake", "paper-1")


def test_chunk_char_start_points_into_the_document_text(monkeypatch):
    half = NUMBERED.index("4 Experiments")
    parsed = _parse(monkeypatch, [NUMBERED[:half], "  " + NUMBERED[half:]], chunk_tokens=8)
    assert len(parsed.chunks) > 4
    for chunk in parsed.chunks:
        span = parsed.text[chunk.char_start : chunk.char_start + len(chunk.text)]
        assert span.replace("\n", " ") == chunk.text


def _extract(parsed, claims: list[dict]):
    agent = fake(ExtractorAgent)(responses=[chat_response(json.dumps({"claims": claims}))])

    async def collect():
        return [
            c async for c, _ in agent.run(
                "paper-1", chunks=chunks_to_dicts(parsed.chunks), section_map=parsed.section_map
            )
        ]

    return asyncio.run(collect())


def _claim(quote: str, section: str) -> dict:
    return {"text": quote, "type": "finding", "confidence": 0.9, "section": section,
            "concepts": [], "quote": quote}


def test_quote_position_gives_the_heading_section(monkeypatch, caplog):
    parsed = _parse(monkeypatch, [NUMBERED])
    # "3 Our Approach" and "4 Experiments" are not parser headers, so both
    # quotes sit in one parser chunk; the headings still tell them apart.
    with caplog.at_level(logging.INFO, logger="src.agents.extractor"):
        claims = _extract(parsed, [
            _claim("We fold widgets on a press.", "results"),
            _claim("Folding twice as often halves hinge life.", "methods"),
            _claim("A sentence that is not in the paper.", "Results "),
        ])
    got = [(c.section, c.section_model, c.section_source) for c in claims]
    assert got == [
        ("methods", "results", "heading"),
        ("results", "methods", "heading"),
        ("results", "results", "model"),  # unverified quote keeps the model label
    ]
    (record,) = [r for r in caplog.records if r.getMessage() == "Claim sections"]
    assert record.headings_detected == 9 and record.headings_used is True
    assert record.by_source == {"heading": 2, "model": 1}
    assert record.sections == {"methods": 1, "results": 2}


def test_fewer_than_three_headings_keeps_model_labels(monkeypatch):
    text = (
        "Folding Widgets\n1 Introduction\nWidgets fold under a steady load in every run.\n"
        "2 Experiments\nWe folded each widget forty times.\nLife halves.\n"
    )
    parsed = _parse(monkeypatch, [text])
    assert len(parsed.section_map.headings) == 2 and not parsed.section_map.usable
    (claim,) = _extract(parsed, [_claim("Life halves.", "discussion")])
    assert (claim.section, claim.section_model, claim.section_source) == (
        "discussion", "discussion", "model"
    )


def test_split_chunk_keeps_its_document_offset():
    text = "First sentence here. Second sentence follows. Third one ends."
    chunk = {"content": text, "metadata": {"section": "results", "char_start": 100}}
    first, second = split_chunks([chunk])
    (tail,) = second
    local = len(text) - len(tail["content"])
    assert text[local:] == tail["content"]
    assert tail["metadata"]["char_start"] == 100 + local
    assert first[0]["metadata"]["char_start"] == 100
    assert chunk["metadata"]["char_start"] == 100  # the original is not changed
