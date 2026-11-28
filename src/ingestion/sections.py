"""Detect section headings in document text and map positions to claim sections.

The canonical sections are the claim ``SectionType`` values in
``src/graph/schema.py`` (abstract, intro, methods, results, discussion,
other). There is no related-work or background value, so those headings map
to ``other``.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Sequence
from dataclasses import dataclass

from src.core.config import get_settings

MAX_HEADING_CHARS = 80
MAX_TITLE_WORDS = 10
MAX_TOP_NUMBER = 20
MIN_TITLE_LETTER_SHARE = 0.6
LEAD_ABSTRACT_CHARS = 2000

ABSTRACT, INTRO, METHODS, RESULTS, DISCUSSION, OTHER = (
    "abstract", "intro", "methods", "results", "discussion", "other",
)

# The only unnumbered titles accepted as headings, compared in lower case
# after a trailing ":" or "." is removed. Body titles such as "Model" or
# "Results" on a line of their own are more often table cells than headings.
UNNUMBERED_TITLES = frozenset({
    "abstract", "acknowledgments", "acknowledgements", "references", "appendix",
})
# Share of a line's visible characters that are digits above which it is a
# table row or cell, never a heading.
MAX_DIGIT_SHARE = 0.5

# Keyword groups, checked in this order; the first group with a keyword at a
# word start wins. "other" titles are checked first so that, for example,
# "Appendix B: Experiment Details" stays out of results, and methods before
# results so that "Experimental Setup" is methods.
_KEYWORD_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (OTHER, ("reference", "appendix", "acknowledg")),
    (ABSTRACT, ("abstract",)),
    (INTRO, ("intro",)),
    (OTHER, ("related", "background")),
    (METHODS, ("model", "architecture", "method", "approach", "pre-training",
               "pretraining", "training", "setup")),
    (RESULTS, ("experiment", "result", "evaluation", "ablation", "analys")),
    (DISCUSSION, ("discussion", "conclusion", "future")),
)

_NUMBERED = re.compile(
    r"^(?P<num>(?:\d{1,2}|[A-Z])(?:\.\d{1,2}){0,3})\.?\s+(?P<title>[A-Z].*)$"
)
# A line holding only a section number; the title is on the next line.
_NUMBER_ONLY = re.compile(r"^(?P<num>(?:\d{1,2}|[A-Z])(?:\.\d{1,2}){0,3})\.?$")
_CAPTION = re.compile(r"^(?:table|figure|fig\.)\s*\d", re.I)
# A digit-numbered subsection with this word in its own title is results,
# whatever its parent's section.
_RESULTS_WORD = re.compile(r"\bresults?\b", re.I)


@dataclass(frozen=True, slots=True)
class Heading:
    """A detected heading: start offset in the document text, text, section.

    ``number`` is the section number ("3", "3.2", "A.1") or ``None`` for an
    unnumbered heading. For a number and title on two lines, ``offset`` is the
    number's and ``text`` joins both with a space.
    """

    offset: int
    text: str
    section: str
    number: str | None = None

    @property
    def top_level(self) -> bool:
        """True for a digit-numbered top-level heading such as "3"."""
        return self.number is not None and self.number.isdigit()


@dataclass(frozen=True, slots=True)
class SectionMap:
    """Headings of one document, in order, plus the section of the text before them."""

    headings: tuple[Heading, ...] = ()
    lead_section: str = OTHER

    @property
    def usable(self) -> bool:
        """True when the numbered top-level headings are enough to trust over model labels.

        That needs at least ``Settings.section_min_headings`` of them, the
        first numbered 1.
        """
        tops = [h for h in self.headings if h.top_level]
        minimum = get_settings().section_min_headings
        return bool(tops) and len(tops) >= minimum and tops[0].number == "1"

    def section_at(self, position: int) -> str:
        """Section of the nearest heading at or before ``position``."""
        offsets = [h.offset for h in self.headings]
        index = bisect.bisect_right(offsets, position) - 1
        return self.headings[index].section if index >= 0 else self.lead_section


def _keyword_section(title: str) -> str | None:
    lowered = title.lower()
    for section, keywords in _KEYWORD_GROUPS:
        if any(re.search(r"\b" + re.escape(k), lowered) for k in keywords):
            return section
    return None


def canonical_section(title: str) -> str:
    """Map a top-level heading title to a canonical section by keywords."""
    return _keyword_section(title) or OTHER


def _clean_title(text: str) -> str:
    return re.sub(r"[.:]+$", "", text.strip()).strip()


def _table_like(text: str) -> bool:
    """True for a table or figure caption, or a line that is mostly digits."""
    if _CAPTION.match(text):
        return True
    visible = [ch for ch in text if not ch.isspace()]
    return not visible or sum(ch.isdigit() for ch in visible) / len(visible) > MAX_DIGIT_SHARE


def _title_ok(title: str) -> bool:
    if title.endswith((".", ",", ";")) or len(title.split()) > MAX_TITLE_WORDS:
        return False
    if _table_like(title):
        return False
    visible = [ch for ch in title if not ch.isspace()]
    letters = sum(ch.isalpha() for ch in visible)
    return letters / len(visible) >= MIN_TITLE_LETTER_SHARE


def _number_parts(number: str) -> list[str] | None:
    parts = number.split(".")
    if parts[0].isalpha() and len(parts) == 1:
        return None  # a bare letter is too often the first word of a sentence
    if parts[0].isdigit() and not 1 <= int(parts[0]) <= MAX_TOP_NUMBER:
        return None
    return parts


def _numbered(line: str) -> tuple[list[str], str] | None:
    """Return (number parts, title) of a one-line numbered heading, else None."""
    match = _NUMBERED.match(line)
    if match is None:
        return None
    parts = _number_parts(match["num"])
    title = match["title"].rstrip(":").strip()
    if parts is None or not _title_ok(title):
        return None
    return parts, title


def _split_numbered(line: str, next_line: str) -> tuple[list[str], str] | None:
    """Return (number parts, title) when ``line`` is only a number and ``next_line`` a title."""
    match = _NUMBER_ONLY.match(line)
    if match is None or not next_line[:1].isupper() or len(next_line) > MAX_HEADING_CHARS:
        return None
    parts = _number_parts(match["num"])
    title = next_line.rstrip(":").strip()
    if parts is None or not _title_ok(title):
        return None
    return parts, title


def _lines(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    offset = 0
    for line in text.split("\n"):
        out.append((offset, line.strip()))
        offset += len(line) + 1
    return out


@dataclass(frozen=True, slots=True)
class _Candidate:
    offset: int
    text: str
    title: str
    parts: tuple[str, ...] | None  # None for an unnumbered heading


def _accept_numbered(parts: list[str], last_top: int) -> bool:
    """Sequence rule: tops go 1, 2, 3...; a subsection starts with the current top."""
    if parts[0].isalpha():
        return True  # appendix subsection such as "A.1"
    top = int(parts[0])
    if len(parts) == 1:
        return top == last_top + 1
    return last_top > 0 and top == last_top


def _assign_sections(found: list[_Candidate]) -> list[Heading]:
    """Map accepted candidates to canonical sections.

    A top-level title with no keyword match is ``methods`` when it comes after
    the first intro heading and before the first top-level heading whose
    keywords give ``results`` (anywhere after the intro when there is none);
    otherwise ``other``. A subsection takes its parent's section, except that
    a digit-numbered subsection whose own title has the word "result" or
    "results" is ``results`` (and so are its subsections). Letter-numbered
    headings are ``other``.
    """
    keyword = {
        i: _keyword_section(c.title)
        for i, c in enumerate(found)
        if c.parts is not None and len(c.parts) == 1 and c.parts[0].isdigit()
    }
    intro = next((i for i, s in keyword.items() if s == INTRO), None)
    results = next((i for i, s in keyword.items() if s == RESULTS), len(found))

    headings: list[Heading] = []
    numbered_sections: dict[tuple[str, ...], str] = {}
    for i, cand in enumerate(found):
        parts = cand.parts
        number = ".".join(parts) if parts is not None else None
        if parts is None:
            section = canonical_section(cand.title)
        elif parts[0].isalpha():
            section = OTHER
        elif len(parts) == 1:
            section = keyword[i] or (
                METHODS if intro is not None and intro < i < results else OTHER
            )
            numbered_sections[parts] = section
        else:
            if _RESULTS_WORD.search(cand.title):
                section = RESULTS
            else:
                section = next(
                    numbered_sections[parts[:k]]
                    for k in range(len(parts) - 1, 0, -1)
                    if parts[:k] in numbered_sections
                )
            numbered_sections[parts] = section
        headings.append(Heading(cand.offset, cand.text, section, number))
    return headings


def detect_headings(text: str, emphasis: Sequence[bool | None] | None = None) -> list[Heading]:
    """Return the headings of ``text`` in order.

    A heading is a line of at most ``MAX_HEADING_CHARS`` characters that is
    numbered ("3", "3.2" or "A.1", then a capitalized title, on the same line
    or on the next) or one of ``UNNUMBERED_TITLES`` in any case. Top-level
    numbers must go 1, 2, 3 without gaps or repeats and a subsection must
    start with the current top-level number; a candidate that breaks this is
    skipped. Table and figure captions and mostly-digit lines are never
    headings.

    ``emphasis`` holds one entry per line of ``text`` (split on newlines).
    When it is given, a heading line marked ``False`` (no larger or bolder
    than body text) is rejected; ``None`` entries are unknown and pass.
    """
    lines = _lines(text)

    def emphasized(index: int) -> bool:
        return emphasis is None or index >= len(emphasis) or emphasis[index] is not False

    found: list[_Candidate] = []
    last_top = 0
    index = 0
    while index < len(lines):
        offset, line = lines[index]
        if not line or len(line) > MAX_HEADING_CHARS or _CAPTION.match(line):
            index += 1
            continue
        next_line = lines[index + 1][1] if index + 1 < len(lines) else ""
        numbered, used = _split_numbered(line, next_line), 2
        if numbered is None:
            numbered, used = _numbered(line), 1
        if numbered is not None:
            parts, title = numbered
            if all(emphasized(index + k) for k in range(used)) and _accept_numbered(
                parts, last_top
            ):
                if parts[0].isdigit() and len(parts) == 1:
                    last_top = int(parts[0])
                joined = line if used == 1 else f"{line} {next_line}"
                found.append(_Candidate(offset, joined, title, tuple(parts)))
                index += used
                continue
        else:
            title = _clean_title(line)
            if title.lower() in UNNUMBERED_TITLES and emphasized(index):
                found.append(_Candidate(offset, line, title, None))
        index += 1
    return _assign_sections(found)


def build_section_map(text: str, emphasis: Sequence[bool | None] | None = None) -> SectionMap:
    """Detect headings and set the lead section of ``text``.

    ``emphasis`` is passed to ``detect_headings``. Text before the first
    heading counts as abstract when an Abstract heading was found or the
    first ``LEAD_ABSTRACT_CHARS`` characters contain "abstract" in any case;
    otherwise it counts as other.
    """
    headings = detect_headings(text, emphasis)
    has_abstract = any(h.section == ABSTRACT for h in headings)
    if has_abstract or "abstract" in text[:LEAD_ABSTRACT_CHARS].lower():
        lead = ABSTRACT
    else:
        lead = OTHER
    return SectionMap(tuple(headings), lead)
