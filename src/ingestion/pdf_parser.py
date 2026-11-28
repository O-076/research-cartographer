"""Parse scientific PDFs into structured paper chunks."""

import asyncio
import difflib
import io
import logging
import re
from collections import Counter
from dataclasses import dataclass, field

from src.core.config import get_settings
from src.ingestion.sections import SectionMap, build_section_map

logger = logging.getLogger(__name__)

try:
    import fitz
except ImportError as exc:
    logger.warning("Failed to import fitz (PyMuPDF): %s. Will use pdfplumber exclusively.", exc)
    fitz = None
import pdfplumber

MIN_EXTRACTED_TEXT_CHARS = 100
UNKNOWN_SECTION = "unknown"
# A line counts as emphasized (a possible heading) when its largest span is at
# least this many points above the body size, or all its spans are bold.
EMPHASIS_SIZE_MARGIN = 0.5
# PyMuPDF span flag for bold; some fonts carry the weight only in their name
# (for example "NimbusRomNo9L-Medi").
_FITZ_BOLD_FLAG = 16
_BOLD_FONT_NAME = re.compile(r"bold|black|heavy|demi|medi", re.I)

SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("abstract", re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+)?abstract[.:]?$", re.I)),
    (
        "intro",
        re.compile(
            r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:introduction|background)[.:]?$",
            re.I,
        ),
    ),
    (
        "methods",
        re.compile(
            r"^(?:\d+(?:\.\d+)*\.?\s+)?"
            r"(?:methods?|materials\s+(?:and|&)\s+methods|methodology|experimental\s+setup)"
            r"[.:]?$",
            re.I,
        ),
    ),
    (
        "results",
        re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:results?|findings)[.:]?$", re.I),
    ),
    (
        "discussion",
        re.compile(
            r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:discussion|conclusions?|limitations?)[.:]?$",
            re.I,
        ),
    ),
)


class PDFParsingError(Exception):
    """Raised when a PDF cannot be parsed into text chunks."""


@dataclass(frozen=True, slots=True)
class PaperChunk:
    """A chunk of paper text with section and page metadata.

    ``char_start`` is the offset of the chunk's first character in the
    document text of ``ParsedPaper``; character k of ``text`` sits at
    ``char_start + k`` there.
    """

    paper_id: str
    chunk_index: int
    text: str
    section: str
    token_count: int
    page_numbers: list[int]
    char_start: int = 0


@dataclass(frozen=True, slots=True)
class ParsedPaper:
    """Chunks of one paper, its document text and its detected headings.

    The document text holds every normalized non-empty line, header lines
    included, each followed by a newline.
    """

    chunks: list[PaperChunk]
    text: str = ""
    section_map: SectionMap | None = None


@dataclass(frozen=True, slots=True)
class _LineStyle:
    """Font of one line: largest span size, whether every span is bold, visible characters."""

    size: float
    bold: bool
    chars: int


@dataclass(frozen=True, slots=True)
class _PageText:
    """Text of one page.

    ``line_styles`` holds one entry per normalized non-empty line of ``text``,
    in order (``None`` where the font is unknown), or is ``None`` when the
    extractor gives no font data.
    """

    page_number: int
    text: str
    line_styles: tuple[_LineStyle | None, ...] | None = None


@dataclass(slots=True)
class _SectionTokens:
    section: str
    tokens: list[str]
    page_numbers: list[int]
    # Offset of each token in the document text.
    offsets: list[int] = field(default_factory=list)

    def add_line(self, line: str, page_number: int, line_offset: int = 0) -> None:
        """Add a normalized line of text that starts at ``line_offset``."""
        tokens = _tokenize(line)
        position = line_offset
        for token in tokens:
            self.offsets.append(position)
            position += len(token) + 1
        self.tokens.extend(tokens)
        self.page_numbers.extend([page_number] * len(tokens))


async def parse_pdf(
    pdf_bytes: bytes,
    paper_id: str,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[PaperChunk]:
    """Parse PDF bytes without blocking the event loop."""
    return await asyncio.to_thread(
        parse_pdf_bytes,
        pdf_bytes,
        paper_id,
        max_tokens,
        overlap_tokens,
    )


async def parse_pdf_document(
    pdf_bytes: bytes,
    paper_id: str,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> ParsedPaper:
    """Parse PDF bytes into a ``ParsedPaper`` without blocking the event loop."""
    return await asyncio.to_thread(
        parse_pdf_document_bytes,
        pdf_bytes,
        paper_id,
        max_tokens,
        overlap_tokens,
    )


def parse_pdf_bytes(
    pdf_bytes: bytes,
    paper_id: str,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[PaperChunk]:
    """Parse PDF bytes into section-aware chunks.

    ``max_tokens`` and ``overlap_tokens`` default to
    ``Settings.chunk_size_tokens`` and ``Settings.chunk_overlap_tokens``.
    """
    return parse_pdf_document_bytes(pdf_bytes, paper_id, max_tokens, overlap_tokens).chunks


def parse_pdf_document_bytes(
    pdf_bytes: bytes,
    paper_id: str,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> ParsedPaper:
    """Parse PDF bytes into chunks, document text and detected headings.

    The chunks are exactly those of ``parse_pdf_bytes``.
    """
    settings = get_settings()
    if max_tokens is None:
        max_tokens = settings.chunk_size_tokens
    if overlap_tokens is None:
        overlap_tokens = settings.chunk_overlap_tokens
    if not pdf_bytes:
        raise PDFParsingError("PDF bytes are empty.")

    try:
        pages = _extract_pages_with_fitz(pdf_bytes)
    except (RuntimeError, ValueError, Exception) as exc:
        logger.warning(
            "PyMuPDF parsing failed; falling back to pdfplumber",
            extra={"paper_id": paper_id, "error": str(exc)},
        )
        pages = _extract_pages_with_pdfplumber(pdf_bytes)

    if _text_length(pages) < MIN_EXTRACTED_TEXT_CHARS:
        logger.warning(
            "PyMuPDF extracted little text; falling back to pdfplumber",
            extra={"paper_id": paper_id},
        )
        pages = _extract_pages_with_pdfplumber(pdf_bytes)

    if _text_length(pages) < MIN_EXTRACTED_TEXT_CHARS:
        logger.warning(
            "PDF appears scanned or empty; no chunks generated",
            extra={"paper_id": paper_id},
        )
        return ParsedPaper(chunks=[])

    text, sections = _collect_document(pages)
    chunks = _build_chunks(paper_id, sections, max_tokens, overlap_tokens)
    section_map = build_section_map(text, _line_emphasis(pages))
    logger.info(
        "Headings detected",
        extra={
            "paper_id": paper_id,
            "headings": len(section_map.headings),
            "lead_section": section_map.lead_section,
        },
    )
    return ParsedPaper(chunks=chunks, text=text, section_map=section_map)


def _extract_pages_with_fitz(pdf_bytes: bytes) -> list[_PageText]:
    if fitz is None:
        raise RuntimeError("fitz module is not available (DLL load failed).")
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages = []
        for index, page in enumerate(document):
            text = page.get_text("text") or ""
            pages.append(
                _PageText(
                    page_number=index + 1,
                    text=text,
                    line_styles=_fitz_line_styles(page, text),
                )
            )
        return pages
    finally:
        document.close()


def _fitz_line_styles(page, text: str) -> tuple[_LineStyle | None, ...]:
    """Font of each normalized non-empty line of ``text``, from the page's span data.

    The "dict" lines are matched to the "text" lines by content; a line that
    the two outputs split differently gets ``None``.
    """
    styled: list[tuple[str, _LineStyle]] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            joined = _normalize_line("".join(s.get("text", "") for s in line.get("spans", [])))
            if not joined or not spans:
                continue
            bold = all(
                s.get("flags", 0) & _FITZ_BOLD_FLAG or _BOLD_FONT_NAME.search(s.get("font", ""))
                for s in spans
            )
            size = max(float(s.get("size", 0.0)) for s in spans)
            styled.append((joined, _LineStyle(size, bool(bold), len(joined))))

    lines = _page_lines(text)
    styles: list[_LineStyle | None] = [None] * len(lines)
    matcher = difflib.SequenceMatcher(None, lines, [t for t, _ in styled], autojunk=False)
    for tag, a_start, a_end, b_start, _ in matcher.get_opcodes():
        if tag == "equal":
            for k in range(a_end - a_start):
                styles[a_start + k] = styled[b_start + k][1]
    return tuple(styles)


def _extract_pages_with_pdfplumber(pdf_bytes: bytes) -> list[_PageText]:
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            return [
                _PageText(page_number=index + 1, text=page.extract_text() or "")
                for index, page in enumerate(pdf.pages)
            ]
    except (RuntimeError, ValueError, OSError) as exc:
        raise PDFParsingError("PDF fallback parsing failed.") from exc


def _collect_sections(pages: list[_PageText]) -> list[_SectionTokens]:
    return _collect_document(pages)[1]


def _collect_document(pages: list[_PageText]) -> tuple[str, list[_SectionTokens]]:
    """Return the document text and the token runs of each detected section.

    The document text holds every normalized non-empty line, header lines
    included, each followed by a newline. A header line starts a new section
    and gives no tokens, so no line outside a section's tokens falls between
    two of its tokens: chunk text offsets map one to one onto the document.
    """
    current = _SectionTokens(section=UNKNOWN_SECTION, tokens=[], page_numbers=[])
    sections: list[_SectionTokens] = [current]
    lines: list[str] = []
    offset = 0

    for page in pages:
        for line in _page_lines(page.text):
            line_offset = offset
            lines.append(line)
            offset += len(line) + 1

            section = _classify_section_header(line)
            if section is not None:
                current = _SectionTokens(section=section, tokens=[], page_numbers=[])
                sections.append(current)
                continue

            current.add_line(line, page.page_number, line_offset)

    text = "".join(f"{line}\n" for line in lines)
    return text, [section for section in sections if section.tokens]


def _build_chunks(
    paper_id: str,
    sections: list[_SectionTokens],
    max_tokens: int,
    overlap_tokens: int,
) -> list[PaperChunk]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero.")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError(
            "overlap_tokens must be non-negative and smaller than max_tokens."
        )

    chunks: list[PaperChunk] = []
    stride = max_tokens - overlap_tokens

    for section in sections:
        start = 0
        while start < len(section.tokens):
            end = min(start + max_tokens, len(section.tokens))
            chunk_tokens = section.tokens[start:end]
            page_numbers = sorted(set(section.page_numbers[start:end]))
            chunks.append(
                PaperChunk(
                    paper_id=paper_id,
                    chunk_index=len(chunks),
                    text=" ".join(chunk_tokens),
                    section=section.section,
                    token_count=len(chunk_tokens),
                    page_numbers=page_numbers,
                    char_start=section.offsets[start] if section.offsets else 0,
                )
            )

            if end == len(section.tokens):
                break
            start += stride

    return chunks


def _classify_section_header(line: str) -> str | None:
    if len(line) > 96:
        return None

    for section, pattern in SECTION_PATTERNS:
        if pattern.match(line):
            return section
    return None


def _line_emphasis(pages: list[_PageText]) -> list[bool | None] | None:
    """Per document text line: True when larger or bolder than body text.

    The body size is the most common line size (rounded to 0.5 points),
    weighted by characters. ``None`` entries mark lines of unknown font; the
    result is ``None`` when no page has font data.
    """
    if all(page.line_styles is None for page in pages):
        return None
    styles: list[_LineStyle | None] = []
    for page in pages:
        count = len(_page_lines(page.text))
        known = page.line_styles if page.line_styles and len(page.line_styles) == count else None
        styles.extend(known if known is not None else [None] * count)
    weights: Counter[float] = Counter()
    for style in styles:
        if style is not None:
            weights[round(style.size * 2) / 2] += style.chars
    if not weights:
        return None
    body = weights.most_common(1)[0][0]
    return [
        None if style is None
        else style.bold or style.size >= body + EMPHASIS_SIZE_MARGIN
        for style in styles
    ]


def _page_lines(text: str) -> list[str]:
    """Normalized non-empty lines of a page, as they appear in the document text."""
    return [line for line in (_normalize_line(raw) for raw in text.splitlines()) if line]


def _normalize_line(line: str) -> str:
    return " ".join(line.strip().split())


def _tokenize(text: str) -> list[str]:
    return text.split()


def _text_length(pages: list[_PageText]) -> int:
    return sum(len(page.text.strip()) for page in pages)
