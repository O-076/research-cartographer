"""Verify that a claim's quote appears in the chunk text sent to the model.

Both sides are normalized the same way:

1. Unicode NFKC per character cluster (a base character plus its combining
   marks), with typographic ligatures (U+FB00 to U+FB06) expanded.
2. Soft hyphens removed.
3. Hyphenation at line breaks joined: a hyphen after a letter or digit,
   followed by whitespace and a lowercase letter, is removed with the
   whitespace. The PDF parser joins lines with one space, so a line-break
   hyphen reaches the chunk as ``"consoli- dation"``; a real newline works too.
4. Whitespace runs collapsed to one space, ends stripped.
5. Case folded.

Matching: an exact substring of the normalized chunk first. Otherwise the
quote is accepted when at least 90% of its word tokens appear in order
(longest common subsequence) within a window of chunk tokens no longer than
1.5 times the quote's token count.

The normalizer keeps, for each normalized character, its index in the
original text, so the excerpt can be cut from the original chunk.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

LIGATURES: dict[str, str] = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "ﬅ": "st",
    "ﬆ": "st",
}
SOFT_HYPHEN = "­"
MIN_SHARE = 0.9
WINDOW_FACTOR = 1.5
EXCERPT_CONTEXT_CHARS = 250

_WORD = re.compile(r"\w+")

Chars = list[tuple[str, int]]


@dataclass(frozen=True, slots=True)
class QuoteMatch:
    """Where a quote was found in one chunk."""

    offset: int  # start in the normalized chunk
    orig_start: int  # start in the original chunk text
    orig_end: int  # end (exclusive) in the original chunk text
    exact: bool
    share: float  # share of quote tokens matched (1.0 for exact)


def _expand(text: str) -> Chars:
    out: Chars = []
    i = 0
    while i < len(text):
        j = i + 1
        while j < len(text) and unicodedata.combining(text[j]):
            j += 1
        cluster = text[i:j]
        rep = LIGATURES.get(cluster) or unicodedata.normalize("NFKC", cluster)
        out.extend((c, i) for c in rep if c != SOFT_HYPHEN)
        i = j
    return out


def _join_hyphens(chars: Chars) -> Chars:
    out: Chars = []
    k = 0
    while k < len(chars):
        c = chars[k][0]
        if c == "-" and out and out[-1][0].isalnum():
            j = k + 1
            while j < len(chars) and chars[j][0].isspace():
                j += 1
            if j > k + 1 and j < len(chars) and chars[j][0].islower():
                k = j
                continue
        out.append(chars[k])
        k += 1
    return out


def _collapse_whitespace(chars: Chars) -> Chars:
    out: Chars = []
    for c, idx in chars:
        if c.isspace():
            if out and out[-1][0] != " ":
                out.append((" ", idx))
        else:
            out.append((c, idx))
    while out and out[-1][0] == " ":
        out.pop()
    return out


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Return the normalized text and, per character, its original index."""
    chars = _collapse_whitespace(_join_hyphens(_expand(text)))
    folded = [(f, idx) for c, idx in chars for f in c.casefold()]
    return "".join(c for c, _ in folded), [idx for _, idx in folded]


def normalize(text: str) -> str:
    """Return the normalized text only."""
    return normalize_with_map(text)[0]


def _lcs_and_end(quote: list[str], window: list[str]) -> tuple[int, int]:
    """Return the LCS length and the shortest window prefix length reaching it."""
    dp = [0] * (len(quote) + 1)
    best, end = 0, 0
    for j, token in enumerate(window, 1):
        prev_diag = 0
        for i, q in enumerate(quote, 1):
            current = dp[i]
            dp[i] = prev_diag + 1 if q == token else max(dp[i], dp[i - 1])
            prev_diag = current
        if dp[-1] > best:
            best, end = dp[-1], j
    return best, end


def match_quote(quote: str, chunk: str) -> QuoteMatch | None:
    """Return where ``quote`` occurs in ``chunk`` under the rules above, or None."""
    q_norm = normalize(quote)
    if not q_norm:
        return None
    c_norm, index = normalize_with_map(chunk)
    if not c_norm:
        return None

    pos = c_norm.find(q_norm)
    if pos >= 0:
        end = pos + len(q_norm)
        return QuoteMatch(pos, index[pos], index[end - 1] + 1, True, 1.0)

    q_tokens = _WORD.findall(q_norm)
    n = len(q_tokens)
    if n == 0:
        return None
    need = math.ceil(MIN_SHARE * n)
    width = max(n, math.floor(WINDOW_FACTOR * n))
    c_tokens = list(_WORD.finditer(c_norm))
    # The first matched quote token is among the first n - need + 1 tokens.
    starts = set(q_tokens[: n - need + 1])

    best: tuple[int, int, int] | None = None  # (lcs, start token, end token)
    for i, token in enumerate(c_tokens):
        if token.group() not in starts:
            continue
        window = [t.group() for t in c_tokens[i : i + width]]
        lcs, end = _lcs_and_end(q_tokens, window)
        if lcs >= need and (best is None or lcs > best[0]):
            best = (lcs, i, i + end - 1)
            if lcs == n:
                break
    if best is None:
        return None
    lcs, first, last = best
    start = c_tokens[first].start()
    stop = c_tokens[last].end()
    return QuoteMatch(start, index[start], index[stop - 1] + 1, False, lcs / n)


def find_quote(quote: str, chunks: list[str]) -> tuple[int, QuoteMatch] | None:
    """Return (chunk position, match) for the best chunk, or None.

    The first exact match in chunk order wins; otherwise the fuzzy match
    with the highest token share, earliest chunk on ties.
    """
    best: tuple[int, QuoteMatch] | None = None
    for position, chunk in enumerate(chunks):
        found = match_quote(quote, chunk)
        if found is None:
            continue
        if found.exact:
            return position, found
        if best is None or found.share > best[1].share:
            best = (position, found)
    return best


def excerpt(chunk: str, found: QuoteMatch, context: int = EXCERPT_CONTEXT_CHARS) -> str:
    """Return the quote span of the original chunk plus ``context`` characters each side."""
    start = max(0, found.orig_start - context)
    return chunk[start : found.orig_end + context].strip()
