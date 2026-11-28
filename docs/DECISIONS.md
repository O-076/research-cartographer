# Design Decisions

Hard technical problems in this project and how the code handles them. Values quoted here are the constants in the code at the time of writing; the code is the source of truth.

---

## 1. Claim deduplication across chunks

**Problem:** Papers are split into overlapping chunks, so the same claim can be extracted twice.

**Status:** Not implemented. Each extracted claim becomes a `Claim` node. A planned approach: embed each claim and skip it when cosine similarity against an existing claim of the same paper exceeds a threshold.

**Avoid:** String matching, which misses paraphrases.

---

## 2. Comparator scaling

**Problem:** Comparing every claim with every other claim is quadratic and too expensive for per-pair LLM calls.

**Decision** (`src/agents/comparator.py`):
- Embedding pre-filter: only pairs with cosine similarity above `Settings.comparator_similarity_threshold` (0.35) are candidates.
- Per-claim top-k: each new claim keeps its `Settings.comparator_top_k` (5) most similar claims from other papers. Unordered duplicates are dropped. Pairs are ordered by similarity descending, ties by claim ids; there is no random sampling.
- An optional claim filter predicate (default: all claims) can restrict both sides before selection.
- Pairs are batched by paper pair (one call holds pairs of a single paper A and paper B), `Settings.comparator_pairs_per_call` (10) per prompt.
- Total LLM calls are capped by `Settings.comparator_max_calls` (500): the most similar pairs that fit are kept and the cut count is logged. Concurrency is limited by an `asyncio.Semaphore` of `Settings.comparator_concurrency` (15).
- One log line per paper reports claims, pairs above threshold, pairs after top-k and calls planned.
- Edges weaker than `Settings.comparator_min_edge_strength` (0.15) are dropped.
- Every CONTRADICTS edge goes through a second, single-pair call (purpose `verify_contradiction`, same deployment, `contradiction_check_max_tokens`, 3000 while the comparator effort is set and not `none`, else 400) that states each claim's subject, setting and measure. The edge is written only when `same_scope` and `conflict` are both true (the JSON value, or the string "true" in any case); the check's reason is stored on the edge as `check_reason`. A failed or unparseable check drops the edge with a WARNING. Kept and dropped counts are logged per paper.
- The prompt asks for numbered pairs and compact rows, so the reply cannot reference a claim outside the batch: a pair number outside 1..n is rejected in code. This replaces the earlier check that dropped edges naming claim ids not in the batch.

---

## 3. WebSocket connection management

**Problem:** WebSocket connections die silently, and sending to a dead one raises.

**Decision** (`src/graph/delta_emitter.py`): every send is wrapped in try/except, dead connections are collected in a list during the loop and removed after it.

---

## 4. D3.js layout stability on live updates

**Problem:** Adding nodes to a running force simulation makes the graph jump.

**Decision** (`src/frontend/graph.js`): restart with `simulation.alpha(0.3).restart()` after a delta update, never a bare `restart()` (which defaults alpha to 1.0). `CONFIG.graph.alphaDecay` is 0.04 for slower settling. Nodes are pinned only while dragged.

---

## 5. Asynchronous orchestration

**Problem:** Running several agents per paper must not block the FastAPI event loop.

**Decision:** `POST /upload` starts the pipeline with `asyncio.create_task(...)`. The Cartographer calls the Extractor, Comparator and Gap Finder in sequence as async methods. No agent framework or agent-to-agent protocol is used; plain `asyncio` is easier to trace.

---

## 6. Foundry IQ indexing latency

**Problem:** Chunks uploaded to Foundry IQ are not queryable until indexing finishes.

**Decision:** `src/ingestion/foundry_uploader.py` polls index status with backoff `DEFAULT_INDEXING_BACKOFF_SECONDS` (2, 4, 8, 16, 32 s). The current pipeline does not construct the uploader, so this path is inactive; see `docs/ROADMAP.md`.

---

## 7. Section detection in PDFs

**Problem:** Academic PDFs vary in structure (two-column, no headers, scanned).

**Decision** (`src/ingestion/pdf_parser.py`): try header-based section detection, fall back to sliding-window chunks with section `unknown`. A paper without section metadata is still valid. Parsing uses PyMuPDF and falls back to pdfplumber; if both yield less than `MIN_EXTRACTED_TEXT_CHARS` of text (scanned or empty PDFs), no chunks are generated.

---

## 8. Hallucinated claims

**Problem:** The extraction LLM may invent claims that are not in the paper.

**Decision** (`src/agents/extractor.py`, `src/ingestion/quote_match.py`): the extraction prompt asks for a `quote` per claim, the shortest verbatim span of the chunk (at most 40 words) that states it. The quote is checked in code against the exact chunk texts sent in that call. Both sides are normalized (NFKC, ligatures expanded, line-break hyphenation joined, whitespace collapsed, case folded); an exact substring wins, otherwise at least 90% of the quote's word tokens must appear in order within a window of chunk tokens no longer than 1.5 times the quote. Each Claim stores `quote`, `quote_verified` and `quote_char_offset` (in the normalized chunk). For a verified quote, `source_chunk_text` holds the quote plus up to 250 characters of chunk context on each side; an unverified claim keeps the best-overlap chunk prefix (500 characters) and is flagged. `RC_DROP_UNVERIFIED_CLAIMS=true` skips unverified claims. The verified share is logged per paper.

---

## 9. External API rate limits

**Problem:** The free Semantic Scholar API rate-limited requests from shared cloud IPs, causing constant `429` errors in the Gap Finder.

**Decision:** the Gap Finder uses the OpenAlex API (`src/agents/gap_finder.py`). Requests retry on `429` with exponential backoff and fall back to an LLM estimate.

**Update, February 2026:** since February 13, 2026 OpenAlex requires a free API key. The polite pool is retired and the `mailto` parameter is ignored, and the keyless daily allowance is small enough that a live run hit `429` on most lookups, so scores mixed OpenAlex counts with LLM estimates. The Gap Finder now reads `OPENALEX_API_KEY` from the environment at call time and sends it as the `api_key` query parameter; `mailto` is gone. Without a key it makes no OpenAlex request, warns once per process and uses the LLM fallback. The `httpx` and `httpcore` loggers are set to WARNING in `src/api/main.py` so the key in the request URL never reaches the logs. A `novelty_sources` INFO line at the end of each Gap Finder run shows how many scores came from OpenAlex, the LLM fallback and the deterministic fallback.

---

## 10. Phase 2 defaults: compared claim kinds and classifier effort

**Problem:** the claim classifier decides which claims reach candidate selection. A filter that drops too many findings and design choices hides real relationships from the Comparator.

**Decision** (`src/core/config.py`):
- `compare_kinds` defaults to `finding,design_choice,background`, so only trivia is excluded. On the 59 labelled development claims, the classifier kept 72% of findings and design choices under the stricter `finding,design_choice` filter, below the 90% target. Excluding only trivia keeps 92%.
- `reasoning_effort_classifier` defaults to `low`. At low effort the classifier found all 7 trivia claims in the development set; at `none` it found 6 of 7.
- `kind_filter` also selects the Gap Finder's input, so background claims now reach the Gap Finder too.
- Both values can still be overridden with `RC_COMPARE_KINDS` and `RC_REASONING_EFFORT_CLASSIFIER`.
