"""pdf_parser section detection and chunking on short synthetic text."""

import pytest

from src.ingestion import pdf_parser
from src.ingestion.pdf_parser import (
    _build_chunks,
    _classify_section_header,
    _collect_sections,
    _PageText,
    parse_pdf_bytes,
)

PAGES = [
    _PageText(1, "A Synthetic Paper\nAbstract\nWe study sleep.\n1. Introduction\nSleep matters."),
    _PageText(2, "2 Materials and Methods\nWe ran a trial.\nResults:\nRecall dropped."),
    _PageText(3, "Discussion\nEffects were small.\nReferences are omitted."),
]


@pytest.mark.parametrize(
    "line, expected",
    [
        ("Abstract", "abstract"),
        ("ABSTRACT.", "abstract"),
        ("1. Introduction", "intro"),
        ("Background", "intro"),
        ("2 Materials and Methods", "methods"),
        ("3.1 Experimental Setup", "methods"),
        ("Methodology:", "methods"),
        ("Results:", "results"),
        ("4 Findings", "results"),
        ("Conclusions", "discussion"),
        ("5. Limitations", "discussion"),
        ("Results show that recall dropped", None),
        ("Introduction to the method", None),
        ("Abstract " + "x" * 100, None),
    ],
)
def test_classify_section_header(line, expected):
    assert _classify_section_header(line) == expected


def test_collect_sections_on_synthetic_pages():
    sections = _collect_sections(PAGES)
    got = [(s.section, " ".join(s.tokens), sorted(set(s.page_numbers))) for s in sections]
    assert got == [
        ("unknown", "A Synthetic Paper", [1]),
        ("abstract", "We study sleep.", [1]),
        ("intro", "Sleep matters.", [1]),
        ("methods", "We ran a trial.", [2]),
        ("results", "Recall dropped.", [2]),
        ("discussion", "Effects were small. References are omitted.", [3]),
    ]


def test_build_chunks_overlap_and_indexes():
    sections = _collect_sections([_PageText(1, "Results\n" + " ".join(f"w{i}" for i in range(10)))])
    chunks = _build_chunks("p1", sections, max_tokens=4, overlap_tokens=1)
    assert [c.text for c in chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert {c.section for c in chunks} == {"results"}
    assert all(c.token_count == 4 and c.page_numbers == [1] for c in chunks)


@pytest.mark.parametrize("max_tokens, overlap", [(0, 0), (4, 4), (4, -1)])
def test_build_chunks_rejects_bad_sizes(max_tokens, overlap):
    with pytest.raises(ValueError):
        _build_chunks("p1", [], max_tokens, overlap)


def test_parse_pdf_bytes_uses_settings_and_skips_short_text(monkeypatch):
    long_pages = [_PageText(1, "Abstract\n" + "word " * 120)]
    monkeypatch.setattr(pdf_parser, "_extract_pages_with_fitz", lambda b: long_pages)
    monkeypatch.setenv("RC_CHUNK_SIZE_TOKENS", "100")
    monkeypatch.setenv("RC_CHUNK_OVERLAP_TOKENS", "10")
    pdf_parser.get_settings.cache_clear()
    chunks = parse_pdf_bytes(b"%PDF-fake", "p1")
    assert [(c.section, c.token_count) for c in chunks] == [("abstract", 100), ("abstract", 30)]

    short = [_PageText(1, "tiny")]
    monkeypatch.setattr(pdf_parser, "_extract_pages_with_fitz", lambda b: short)
    monkeypatch.setattr(pdf_parser, "_extract_pages_with_pdfplumber", lambda b: short)
    assert parse_pdf_bytes(b"%PDF-fake", "p1") == []
