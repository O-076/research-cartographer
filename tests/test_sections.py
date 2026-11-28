"""Heading detection, canonical sections and claim sections from headings (invented text)."""

import asyncio
import json
import logging

import pytest

from src.agents.extractor import ExtractorAgent, chunks_to_dicts, split_chunks
from src.core.config import get_settings
from src.ingestion import pdf_parser
from src.ingestion.pdf_parser import _LineStyle, _PageText, parse_pdf_document_bytes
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


def test_only_five_unnumbered_titles_are_headings():
    text = (
        "ABSTRACT\nWe fold.\nIntroduction:\nWidgets fold.\nMethods\nA press.\nModel\n"
        "Experimental Setup\nForty folds.\nresults\nLife halves.\nDiscussion\nHeat.\n"
        "Acknowledgements\nThanks.\nAcknowledgments\nReferences:\nAppendix\n"
    )
    assert _sections(detect_headings(text)) == [
        ("ABSTRACT", "abstract"),
        ("Acknowledgements", "other"),
        ("Acknowledgments", "other"),
        ("References:", "other"),
        ("Appendix", "other"),
    ]


@pytest.mark.parametrize(
    "line",
    [
        "1 widgets were folded",  # title not capitalized
        "1 We fold each widget forty times on the press and record it.",  # sentence
        "A Simple Press",  # bare letter
        "1 41.2 38.9 40.0",  # numbers, not a title
        "Results show that hinge life drops",  # not a known title
        "1 " + "Long " * 20,  # too long
        "1\nwidgets were folded",  # split, title not capitalized
        "1\nWe fold each widget forty times.",  # split, sentence
    ],
)
def test_lines_that_are_not_headings(line):
    assert detect_headings(line + "\n") == []


SPLIT = (
    "Folding Invented Widgets\nAbstract\nWe study widget folding.\n"
    "1\nIntroduction\nWidgets fold under load.\n"
    "2\nPress Rig\nWe fold widgets on a press.\n"
    "2.1\nHinge Clamps\nEach clamp holds one hinge.\n"
    "3\nResults\nFolding twice as often halves hinge life.\n"
    "4\nConclusion\nFold count limits widget life.\nReferences\n"
)


def test_number_and_title_on_two_lines_are_one_heading_at_the_number():
    headings = detect_headings(SPLIT)
    assert [(h.text, h.number, h.section) for h in headings] == [
        ("Abstract", None, "abstract"),
        ("1 Introduction", "1", "intro"),
        ("2 Press Rig", "2", "methods"),
        ("2.1 Hinge Clamps", "2.1", "methods"),
        ("3 Results", "3", "results"),
        ("4 Conclusion", "4", "discussion"),
        ("References", None, "other"),
    ]
    assert SPLIT[headings[2].offset:].startswith("2\nPress Rig\n")
    smap = build_section_map(SPLIT)
    assert smap.usable
    assert smap.section_at(SPLIT.index("Each clamp")) == "methods"


def test_sequence_rule_rejects_gaps_repeats_and_foreign_subsections():
    text = (
        "1 Introduction\nx\n2 Method\ny\n1 Widget Count Table\n2 Repeated Title\n"
        "4 Skipped Ahead\n3 Results\n3.1 Main Runs\n2.4 Stale Subsection\n"
        "5 Out Of Order\n4 Conclusion\n"
    )
    assert [h.text for h in detect_headings(text)] == [
        "1 Introduction", "2 Method", "3 Results", "3.1 Main Runs", "4 Conclusion",
    ]
    # Numbering must start at 1; a paper whose first number is 2 has no headings.
    assert detect_headings("2 Method\nx\n3 Results\n") == []


@pytest.mark.parametrize(
    "text",
    [
        "1\nTable 1: Widget Counts\n",
        "1\nFigure 1 Widget Press\n",
        "Table 1 Widget Counts\n",
        "Fig. 1\n",
        "1\nA1 B2 3456 7890\n",  # mostly digits
        "1 Hinge 2345 6789\n",  # mostly digits
    ],
)
def test_table_and_caption_lines_are_not_headings(text):
    assert detect_headings(text) == []


@pytest.mark.parametrize(
    "titles, sections",
    [
        # After the intro and before the first results heading: methods.
        (["Introduction", "Widget Presses", "Results", "Hinge Notes"],
         ["intro", "methods", "results", "other"]),
        # Before the intro: other.
        (["Widget Primer", "Introduction", "Folding Rig", "Evaluation"],
         ["other", "intro", "methods", "results"]),
        # No results heading: every unmatched title after the intro.
        (["Introduction", "Folding Rig", "Hinge Notes", "Conclusion"],
         ["intro", "methods", "methods", "discussion"]),
        # No intro heading: other.
        (["Widget Primer", "Folding Rig", "Results"], ["other", "other", "results"]),
    ],
)
def test_unmatched_top_level_title_maps_by_position(titles, sections):
    text = "".join(f"{n}\n{t}\nBody line.\n" for n, t in enumerate(titles, 1))
    assert [h.section for h in detect_headings(text)] == sections


def test_subsection_takes_the_positional_section_of_its_parent():
    text = "1 Introduction\nx\n2 Widget Presses\n2.1 Clamp Settings\ny\n3 Results\n"
    assert [h.section for h in detect_headings(text)] == ["intro", "methods", "methods", "results"]


def test_results_subsection_overrides_its_parent_and_passes_to_its_children():
    text = (
        "1 Introduction\nx\n"
        "2 Folding Method\nx\n"
        "2.1 Hinge Results\nx\n"
        "2.1.1 Press Speed\nx\n"
        "2.2 Evaluation\nx\n"
        "2.3 Model Variations\nx\n"
        "2.4 Resulting Folds\nx\n"
        "3 Conclusion\nx\n"
        "A.2 Results\nx\n"
    )
    assert _sections(detect_headings(text)) == [
        ("1 Introduction", "intro"),
        ("2 Folding Method", "methods"),
        ("2.1 Hinge Results", "results"),
        ("2.1.1 Press Speed", "results"),
        # Other keywords in a subsection title do not override the parent.
        ("2.2 Evaluation", "methods"),
        ("2.3 Model Variations", "methods"),
        # Whole word only.
        ("2.4 Resulting Folds", "methods"),
        ("3 Conclusion", "discussion"),
        ("A.2 Results", "other"),
    ]


def test_font_emphasis_rejects_plain_lines_and_unknown_passes():
    text = "1\nIntroduction\nx\n2\nMethod\ny\n3\nPlain Page Title\nReferences\n"
    emphasis = [True, True, False, True, None, False, False, False, True, None]
    assert len(emphasis) == len(text.split("\n"))
    assert [h.text for h in detect_headings(text, emphasis)] == [
        "1 Introduction", "2 Method", "References",
    ]
    assert "3 Plain Page Title" in [h.text for h in detect_headings(text)]
    # A plain number line rejects the pair even when the title is bold.
    assert detect_headings("1\nIntroduction\n", [False, True, None]) == []
    # A plain unnumbered title is rejected too.
    assert detect_headings("References\n", [False, None]) == []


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


def _top(offset: int, number: str) -> Heading:
    return Heading(offset, f"{number} Widget Part", "other", number)


def test_usable_needs_min_numbered_top_level_headings_from_one(monkeypatch):
    two = SectionMap((_top(0, "1"), _top(9, "2"), Heading(20, "2.1 Sub", "other", "2.1")))
    assert not two.usable
    assert SectionMap((_top(0, "1"), _top(9, "2"), _top(20, "3"))).usable
    assert not SectionMap((_top(0, "2"), _top(9, "3"), _top(20, "4"))).usable
    unnumbered = SectionMap(
        tuple(Heading(i, t, "other") for i, t in enumerate(["Abstract", "References", "Appendix"]))
    )
    assert not unnumbered.usable
    monkeypatch.setenv("RC_SECTION_MIN_HEADINGS", "2")
    get_settings.cache_clear()
    assert two.usable
    monkeypatch.setenv("RC_SECTION_MIN_HEADINGS", "0")
    get_settings.cache_clear()
    assert not unnumbered.usable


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


def test_parser_line_styles_give_heading_emphasis(monkeypatch):
    body, big = _LineStyle(10.0, False, 40), _LineStyle(12.0, False, 5)
    bold = _LineStyle(10.0, True, 5)
    text = (
        "Folding Widgets\n1\nIntroduction\nWidgets fold under load in every run.\n"
        "2\nPress Rig\nWe press.\n3\nResults\nLife halves.\n4\nConclusion\nFold less.\n"
    )
    styles = (body, big, big, body, bold, bold, body, body, body, body, big, big, body)
    # "3 Results" is set in body text, as a table cell or page number would be.
    page = _PageText(1, text, styles)
    assert pdf_parser._line_emphasis([page]) == [
        False, True, True, False, True, True, False, False, False, False, True, True, False,
    ]
    monkeypatch.setattr(pdf_parser, "_extract_pages_with_fitz", lambda b: [page])
    parsed = parse_pdf_document_bytes(b"%PDF-fake", "paper-1")
    assert [h.text for h in parsed.section_map.headings] == ["1 Introduction", "2 Press Rig"]
    # Without font data every line passes the font rule.
    assert pdf_parser._line_emphasis([_PageText(1, text)]) is None
    # A page whose style count does not match its lines gives unknown fonts.
    short = _PageText(2, "Hinge Notes\nMore runs.\n", styles[:3])
    assert pdf_parser._line_emphasis([page, short])[-2:] == [None, None]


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
