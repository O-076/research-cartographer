"""Detect section headings in document text and map positions to claim sections.

The canonical sections are the claim ``SectionType`` values in
``src/graph/schema.py`` (abstract, intro, methods, results, discussion,
other). There is no related-work or background value, so those headings map
to ``other``.
"""

from __future__ import annotations

import bisect
import re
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

# Unnumbered titles accepted as headings, compared in lower case after a
# trailing ":" or "." is removed.
KNOWN_TITLES = frozenset({
    "abstract", "introduction", "related work", "background", "method", "methods",
    "model", "approach", "experiments", "experimental setup", "results", "analysis",
    "discussion", "conclusion", "conclusions", "acknowledgments", "acknowledgements",
    "references", "appendix",
})
# In a paper that numbers its sections, body titles such as "Model" or
# "Results" on a line of their own are more often table cells than headings;
# only these unnumbered titles are then kept.
UNNUMBERED_IN_NUMBERED_PAPER = frozenset({
    "abstract", "acknowledgments", "acknowledgements", "references", "appendix",
})
MIN_NUMBERED_TOP_LEVEL = 2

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


@dataclass(frozen=True, slots=True)
class Heading:
    """A detected heading: start offset in the document text, line text, section."""

    offset: int
    text: str
    section: str


@dataclass(frozen=True, slots=True)
class SectionMap:
    """Headings of one document, in order, plus the section of the text before them."""

    headings: tuple[Heading, ...] = ()
    lead_section: str = OTHER

    @property
    def usable(self) -> bool:
        """True when enough headings were found to trust them over model labels."""
        return len(self.headings) >= get_settings().section_min_headings

    def section_at(self, position: int) -> str:
        """Section of the nearest heading at or before ``position``."""
        offsets = [h.offset for h in self.headings]
        index = bisect.bisect_right(offsets, position) - 1
        return self.headings[index].section if index >= 0 else self.lead_section


def canonical_section(title: str) -> str:
    """Map a top-level heading title to a canonical section by keywords."""
    lowered = title.lower()
    for section, keywords in _KEYWORD_GROUPS:
        if any(re.search(r"\b" + re.escape(k), lowered) for k in keywords):
            return section
    return OTHER


def _clean_title(text: str) -> str:
    return re.sub(r"[.:]+$", "", text.strip()).strip()


def _title_ok(title: str) -> bool:
    if title.endswith((".", ",", ";")) or len(title.split()) > MAX_TITLE_WORDS:
        return False
    visible = [ch for ch in title if not ch.isspace()]
    letters = sum(ch.isalpha() for ch in visible)
    return bool(visible) and letters / len(visible) >= MIN_TITLE_LETTER_SHARE


def _numbered(line: str) -> tuple[list[str], str] | None:
    """Return (number parts, title) of a numbered heading line, else None."""
    match = _NUMBERED.match(line)
    if match is None:
        return None
    parts = match["num"].split(".")
    title = match["title"].rstrip(":").strip()
    if parts[0].isalpha() and len(parts) == 1:
        return None  # a bare letter is too often the first word of a sentence
    if parts[0].isdigit() and not 1 <= int(parts[0]) <= MAX_TOP_NUMBER:
        return None
    if not _title_ok(title):
        return None
    return parts, title


def _lines(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    offset = 0
    for line in text.split("\n"):
        out.append((offset, line.strip()))
        offset += len(line) + 1
    return out


def detect_headings(text: str) -> list[Heading]:
    """Return the headings of ``text`` in order.

    A heading is a line of at most ``MAX_HEADING_CHARS`` characters that is
    either numbered ("3", "3.2" or "A.1", then a capitalized title) or one of
    ``KNOWN_TITLES`` in any case. Top-level numbers must not decrease. A
    subsection takes the section of its top-level parent; letter-numbered
    headings are appendix material and map to ``other``.
    """
    lines = [(o, s) for o, s in _lines(text) if s and len(s) <= MAX_HEADING_CHARS]
    numbered_top = sum(
        1 for _, s in lines if (n := _numbered(s)) and len(n[0]) == 1 and n[0][0].isdigit()
    )
    allowed = (
        UNNUMBERED_IN_NUMBERED_PAPER if numbered_top >= MIN_NUMBERED_TOP_LEVEL else KNOWN_TITLES
    )

    headings: list[Heading] = []
    top_sections: dict[str, str] = {}
    last_top = 0
    for offset, line in lines:
        numbered = _numbered(line)
        if numbered is not None:
            parts, title = numbered
            if parts[0].isalpha():
                section = OTHER
            else:
                top = int(parts[0])
                if top < last_top:
                    continue
                last_top = top
                if len(parts) == 1:
                    section = canonical_section(title)
                    top_sections[parts[0]] = section
                else:
                    section = top_sections.get(parts[0]) or canonical_section(title)
            headings.append(Heading(offset, line, section))
            continue
        title = _clean_title(line).lower()
        if title in allowed:
            headings.append(Heading(offset, line, canonical_section(title)))
    return headings


def build_section_map(text: str) -> SectionMap:
    """Detect headings and set the lead section of ``text``.

    Text before the first heading counts as abstract when an Abstract heading
    was found or the first ``LEAD_ABSTRACT_CHARS`` characters contain
    "abstract" in any case; otherwise it counts as other.
    """
    headings = detect_headings(text)
    has_abstract = any(h.section == ABSTRACT for h in headings)
    if has_abstract or "abstract" in text[:LEAD_ABSTRACT_CHARS].lower():
        lead = ABSTRACT
    else:
        lead = OTHER
    return SectionMap(tuple(headings), lead)
