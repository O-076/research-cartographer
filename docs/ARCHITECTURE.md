# Architecture

## System Overview

Research Cartographer is a multi-agent pipeline that turns scientific PDFs into a live knowledge graph. Papers are parsed and chunked locally. Four agents then run in sequence as a plain `asyncio` pipeline: one extracts structured claims, one compares them against existing claims, and one identifies research gaps using OpenAlex. A fourth agent (the Cartographer) orchestrates the whole sequence and streams delta events over a WebSocket so the D3.js frontend can update the graph in real time.

Four additional agents handle interactive features triggered by user actions: consensus explanation, claim verification, thread tracing, and literature review generation.

---

## Codebase Layout

```
src/
  agents/
    base_agent.py               # shared Azure OpenAI + Foundry IQ client, retry logic, JSON parsing
    cartographer.py              # pipeline orchestrator (Agent 4)
    extractor.py                 # structured claim extraction from paper chunks (Agent 1)
    comparator.py                # cross-paper edge detection via embedding pre-filter + LLM (Agent 2)
    gap_finder.py                # open question discovery using OpenAlex (Agent 3)
    consensus_explainer.py       # generates qualitative consensus narratives
    claim_verifier.py            # verifies user statements against corpus claims
    thread_tracer.py             # narrates shortest-path reasoning chains
    literature_review_agent.py   # produces APA-format literature reviews
  api/
    main.py                      # FastAPI app, lifespan, agent initialization, static file serving
    models.py                    # all Pydantic request/response models
    limiter.py                   # slowapi rate limiter config
    routes/
      upload.py                  # POST /upload
      graph.py                   # all GET/POST/WS endpoints
  frontend/
    index.html                   # single-page app shell
    graph.js                     # D3.js IIFE (all client logic)
    styles.css                   # dark theme with CSS custom properties
  graph/
    schema.py                    # dataclasses (Paper, Claim, Edge, Concept, OpenQuestion), Neo4j DDL
    graph_manager.py             # sole file containing Cypher queries
    delta_emitter.py             # WebSocket pub/sub for graph change events
  ingestion/
    pdf_parser.py                # PyMuPDF + pdfplumber, section detection, token-based chunking
    foundry_uploader.py          # uploads PaperChunk list to Foundry IQ knowledge base (not wired in)
```

---

## Ingestion Layer

### pdf_parser.py

Parses PDF bytes into a list of `PaperChunk` objects. Uses PyMuPDF (`fitz`) as the primary text extractor. Falls back to pdfplumber when PyMuPDF yields fewer than 100 characters (common with scanned or multi-column layouts).

Text is split into sections using regex matching against common academic headings (Abstract, Introduction, Methods, Results, Discussion). Sections are then chunked by whitespace tokens with configurable size (default 500 tokens, 50-token overlap). These chunk sections only label the chunks in the extraction prompt.

`parse_pdf_document` also returns the document text (every normalized non-empty line, header lines included, joined by newlines) and a `SectionMap` from `src/ingestion/sections.py`. Each chunk carries `char_start`, its offset in that text, so character k of a chunk sits at `char_start + k`. Headings are lines of at most 80 characters that are either numbered ("3", "3.2" or "A.1" followed by a capitalized title, on the same line or on the next line, as PyMuPDF often splits them) or one of Abstract, Acknowledgments, Acknowledgements, References and Appendix in any case. Top-level numbers must go 1, 2, 3 with no gap or repeat and a subsection must start with the current top-level number; a candidate that breaks this is skipped, which drops page numbers and table cells. A line starting with Table, Figure or Fig. plus a number, or more than half digits, is never a heading. With PyMuPDF the parser also reads each line's font from the span data (largest size, and bold from the bold flag or a font name containing bold, black, heavy, demi or medi); a heading line must then be at least 0.5 points larger than the most common body size or bold. Lines whose font is unknown, and every line from pdfplumber, pass this check. A top-level title maps to a claim section by keywords, checked in this order: references, appendix or acknowledgments to `other`; abstract; introduction to `intro`; related or background to `other` (the section set has no value for them); model, architecture, method, approach, pre-training, training or setup to `methods`; experiment, result, evaluation, ablation or analysis to `results`; discussion, conclusion or future to `discussion`. A top-level title with no keyword match is `methods` when it comes after the intro heading and before the first top-level heading that maps to `results` (or anywhere after the intro when none does), else `other`. A subsection takes its parent's section, except that a digit-numbered subsection whose own title contains the whole word "result" or "results" (any case) is `results`, and its own subsections inherit that. Letter-numbered headings are `other`. Text before the first heading is `abstract` when an Abstract heading exists or the first 2,000 characters contain "abstract", else `other`.

```python
@dataclass(frozen=True, slots=True)
class PaperChunk:
    paper_id: str
    chunk_index: int
    text: str
    section: str       # abstract | intro | methods | results | discussion | other | unknown
    token_count: int
    page_numbers: list[int]
    char_start: int = 0  # offset of the chunk in the document text
```

### foundry_uploader.py

Takes a list of `PaperChunk` objects and uploads them as documents to the Foundry IQ knowledge base. Each document is tagged with `paper_id` and `section` metadata so agents can filter their queries (e.g., "all results-section chunks from paper X"). Waits for Foundry IQ indexing to complete before returning.

### Foundry IQ status

The Foundry IQ code path exists but is inactive in the current pipeline. `main.py` builds `CartographerAgent` without a `FoundryIQUploader`, so the upload step is skipped, and the Cartographer passes locally parsed chunks to the Extractor, so `query_foundry_iq()` is never called. `RC_FOUNDRY_ENABLED` (default true) is the switch: Foundry IQ is active only when it is true and all three `AZURE_FOUNDRY_IQ_*` variables are set (`BaseAgent.foundry_active`). `BaseAgent` no longer requires those variables. When Foundry IQ is inactive the Cartographer skips the upload even if an uploader is passed, and `query_foundry_iq()` raises `FoundryQueryError` without an HTTP call. An upload failure is logged once per paper and does not change the pipeline result.

---

## Agent Layer

All agents inherit from `BaseAgent` (`base_agent.py`), which provides:

- `chat_completion()` - Azure OpenAI chat with retry/backoff. Each agent declares a `ROLE` (extractor, comparator, verifier, gap, report, classifier) and uses the matching `RC_MODEL_<ROLE>` deployment, falling back to `AZURE_OPENAI_DEPLOYMENT` (currently `gpt-5.4-mini`; `gpt-5.4-nano` is also deployed). Requests to gpt-5.x and o-series deployments send `max_completion_tokens` and no temperature, plus `reasoning_effort` only when the effective effort for the agent role is set (`RC_REASONING_EFFORT_<ROLE>`, else `RC_REASONING_EFFORT`; the comparator defaults to `low`); other models get `max_tokens` and `temperature`. The family is detected from the deployment name.
- `get_embedding()` / `get_embeddings_batch()` - Azure OpenAI embeddings (the batch call sends up to `RC_EMBED_BATCH_SIZE` texts per request, keeps the input order and caches each vector per text), using the deployment in `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` (currently `text-embedding-3-large`, 3,072 dimensions). No `dimensions` parameter is sent and no code assumes a vector size. Vectors are stored as the `embedding` property on `Claim` and `Concept` nodes, so vectors from different embedding models must not be mixed in one database: cosine similarity returns 0.0 for vectors of different lengths.
- `query_foundry_iq()` - Foundry IQ knowledge base query with optional paper_id/section filters. Raises `FoundryQueryError` when Foundry IQ is inactive.
- `parse_json_response()` / `parse_json_list()` - strips markdown fences, parses JSON, validates against Pydantic models.
- `cosine_similarity()` - numpy-free dot-product implementation.

HTTP calls use `httpx.AsyncClient` with `tenacity` retry: 3 attempts, only on `httpx.RequestError`, HTTP 429 and HTTP 5xx. Other 4xx responses fail at once. A `Retry-After` header (seconds or HTTP date, capped at `RETRY_AFTER_MAX_SECONDS` = 60) sets the wait; otherwise backoff is exponential, 1-16 s. Each chat and embedding attempt is its own ledger row.

### Pipeline Agents (run automatically per upload)

**Cartographer (`cartographer.py`)**
Orchestrates the pipeline as a single async method `process_paper()`. Steps:

1. Create Paper node in Neo4j
2. Parse PDF into chunks
3. Extract metadata (title, authors, year, abstract) from the first few chunks via LLM
4. Upload chunks to Foundry IQ (skipped when no uploader is configured, which is the current default)
5. Run Extractor, then the claim kind classifier, then merge the paper's concepts (`src/graph/concept_merge.py`); claims, concepts and links are written once all three finish
6. Run Comparator against all existing claims, comparing only claims whose kind is in `RC_COMPARE_KINDS`
7. Run Gap Finder against the full claim set, only with `RC_GAP_FINDER_MODE=per_upload`. In the default `on_demand` mode the paper goes from `edges_ready` to `complete`, and the Gap Finder runs through `CartographerAgent.find_gaps()` (`POST /gaps/run` or `python scripts/run_gaps.py`), once over the whole graph
8. Mark pipeline complete

Tracks per-paper state through: `QUEUED -> EXTRACTING -> CLAIMS_READY -> COMPARING -> EDGES_READY -> GAP_FINDING -> COMPLETE` (or `ERROR`). Each transition emits a `paper_status` WebSocket event and updates the Neo4j Paper node.

Sub-agents are lazily instantiated and reused across papers.

**Extractor (`extractor.py`)**
Receives the parsed chunks from the Cartographer, sends them in batches to the LLM with a structured extraction prompt, and yields `Claim` + `Concept` objects. Each claim gets an embedding. If called without chunks, it falls back to querying Foundry IQ per section type. The section label from the model is stripped and lower-cased; a label outside abstract, intro, methods, results, discussion, other and unknown becomes "other" instead of failing validation, and one INFO line per paper ("Section labels coerced to other") gives the count. When the paper has at least `RC_SECTION_MIN_HEADINGS` (3) numbered top-level headings, the first numbered 1, a claim whose quote was verified takes the section of the nearest heading at or before the quote's position (chunk `char_start` plus the quote's start in the chunk), with `section_source` "heading"; every other claim keeps the model's label with `section_source` "model". `section_model` always holds the model's label, and all three are stored on the Claim node. One INFO line per paper ("Claim sections") gives the headings detected, the claims per source and the counts per derived section and per model label. Claims are not deduplicated (see `docs/DECISIONS.md`).

**Claim kind classifier (`claim_classifier.py`)**
Runs after extraction and quote verification. Sends claims in numbered batches of `Settings.classifier_claims_per_call` (25), each with its paper title and its quote (the claim text when no quote exists), under ledger purpose `classify_claims` and role `classifier`. The model answers `{"k": [[claim_number, kind], ...]}` with one of `finding`, `design_choice`, `trivia` or `background`. The parser strips and lower-cases the kind and accepts numeric strings for the number. A claim with no valid kind, or in a batch whose call failed, gets `finding`, with one WARNING per batch giving the count. The kind is stored on the Claim node and sent in graph payloads. Candidate selection and the Gap Finder use only claims whose kind is in `RC_COMPARE_KINDS`; claims stored before the classifier existed read as `finding`.

**Comparator (`comparator.py`)**
Compares new claims against all existing claims from other papers. Uses a cosine similarity pre-filter (`Settings.comparator_similarity_threshold`, 0.35) and per-claim top-k (`Settings.comparator_top_k`, 5) to avoid sending every pair to the LLM; pairs are batched by paper pair. The system prompt is a strict rubric (most pairs are NONE; shared topic or benchmark is not a relation) that stays byte-identical across calls so the prompt cache can reuse it. The user message lists numbered pairs, each with paper title and claim text for claim A and claim B; claim ids are never sent. The model answers `{"r": [[n, relation, direction, strength, reason], ...]}` with JSON mode when the deployment supports it, listing only non-NONE pairs. Rows with an unknown pair number, relation (SUPPORTS, CONTRADICTS, REPLICATES, EXTENDS, REFINES), direction ("ab" or "ba") or a strength outside [0, 1] are rejected with one WARNING per batch. Harmless variations are normalized first: the relation is stripped and upper-cased, the direction is lower-cased with non-letters removed ("a b" and "A_B" become "ab"), and a numeric string strength is parsed as a float; any row labelled NONE is skipped; pair numbers map back to claim ids in code. `max_completion_tokens` is `comparator_tokens_per_pair` (40) per pair plus `comparator_tokens_base` (4000 while the comparator effort is set and not `none`, else 50, unless `RC_COMPARATOR_TOKENS_BASE` is set). Edges are written to Neo4j with a strength score and reasoning text.

**Gap Finder (`gap_finder.py`)**
Takes all claims in the graph whose kind is in `RC_COMPARE_KINDS`, prompts the LLM to identify open research questions, and in the same call asks for 2 to 4 short search keywords per question. Novelty is scored by an OpenAlex search for the keywords (never the question text). Each question stores `novelty_basis`: `openalex`, `openalex_no_hits` (zero results; the score of 0.95 is kept), `llm_fallback` (no key, no keywords, or OpenAlex failed) or `deterministic` (the LLM fallback failed too). Questions are written as `OpenQuestion` nodes linked to their related claims.

### Interactive Agents (triggered by user actions)

**Consensus Explainer (`consensus_explainer.py`)**
Called by `GET /claim/{id}/consensus/explain`. Receives a claim, its connected edges, and a pre-computed consensus percentage. Produces a 2-3 sentence narrative explaining the field's agreement or disagreement on that claim.

**Claim Verifier (`claim_verifier.py`)**
Called by `GET /verify?statement=...`. Embeds the user's statement, retrieves the top 15 most similar claims by cosine similarity (threshold 0.40; `Settings.verifier_top_k` and `Settings.verifier_similarity_threshold`), then sends a single batched LLM call to classify each as `supports`, `contradicts`, or `neutral`.

**Thread Tracer (`thread_tracer.py`)**
Called by `GET /trace?from_id=...&to_id=...`. Receives the shortest path between two nodes (computed by `graph_manager.get_path_between()` using Cypher `shortestPath`, max 6 hops). Generates a 3-5 sentence narrative explaining the conceptual chain.

**Literature Review Agent (`literature_review_agent.py`)**
Called by `POST /generate/review`. Queries Neo4j for all papers, concept clusters, contradictions, and open questions via `graph_manager.get_review_data()`. Formats APA citations in Python, then sends a single LLM call to produce a structured review (title, abstract, thematic sections, references). The result can be downloaded as a `.docx` file via `POST /generate/review/docx`.

---

## Graph Layer

### schema.py

Defines all graph types as frozen dataclasses:

| Node type      | Key fields                                          |
|----------------|-----------------------------------------------------|
| `Paper`        | id, title, authors, year, abstract, status          |
| `Claim`        | id, paper_id, text, type, confidence, embedding     |
| `Concept`      | id, name, embedding                                 |
| `OpenQuestion` | id, question, novelty_score, related_claim_ids      |

| Edge type    | Between         |
|--------------|-----------------|
| `SUPPORTS`   | Claim -> Claim  |
| `CONTRADICTS`| Claim -> Claim  |
| `EXTENDS`    | Claim -> Claim  |
| `REPLICATES` | Claim -> Claim  |
| `REFINES`    | Claim -> Claim  |
| `CONTAINS`   | Paper -> Claim  |
| `RELATES_TO` | Claim -> Concept|
| `GAPS`       | OpenQuestion -> Claim |

Also defines `*_to_props()` serialization helpers for converting dataclasses to Neo4j property maps, and `ALL_NEO4J_DDL` (uniqueness constraints + indexes).

### graph_manager.py

The only file with Cypher. Provides async methods for all graph reads and writes through `neo4j.AsyncDriver`. Key operations:

- `add_paper()`, `add_claim()`, `add_edge()`, `add_concept()`, `upsert_question()`
- `get_full_graph()` - full snapshot for initial frontend load
- `get_edge_with_claims()` - edge detail with both claims and their parent papers
- `get_claim_consensus_context()` - claim plus all its semantic edges
- `get_path_between()` - Cypher `shortestPath` up to 6 hops
- `get_review_data()` - papers, concept clusters, contradictions, open questions for the literature review agent
- `update_paper_metadata()` - sets title, authors, year, abstract after LLM extraction
- `clear_all()` - wipes the database

Connects via `GraphManager.from_env()` using `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`. With `RC_NEO4J_USE_CERTIFI=true` and a `+s` scheme, the constructor drops the `+s` (`neo4j+s://host` becomes `neo4j://host`) and passes `encrypted=True` with `TrustCustomCAs(certifi.where())`, because neo4j 5.21.0 rejects trust options on a `+s` scheme. Certificate and hostname verification stay on. One INFO line at construction logs the trust mode, scheme and host.

### delta_emitter.py

Process-level pub/sub. WebSocket connections register via `subscribe()`. When any agent writes to Neo4j, it also calls the appropriate `emit_*()` method, which JSON-serializes a `GraphDelta` (type, data, timestamp) and sends it to every subscriber. Dead connections are removed after each emit cycle. Protected by `asyncio.Lock`.

Event types: `node_added`, `edge_added`, `edge_updated`, `question_added`, `question_resolved`, `paper_status`.

---

## API Layer

FastAPI app defined in `main.py`. Uses `@asynccontextmanager` lifespan to initialize all dependencies at startup:

1. Load `.env` from project root
2. Create `GraphManager`, run Neo4j schema DDL
3. Create `DeltaEmitter`
4. Create `CartographerAgent` (with graph_manager + emitter)
5. Create interactive agents (`ConsensusExplainerAgent`, `ClaimVerifierAgent`, `ThreadTracerAgent`, `LiteratureReviewAgent`)

All agents are stored on `app.state` and accessed by route handlers via `request.app.state.*`.

### Endpoints

| Method | Path                              | Response model             |
|--------|-----------------------------------|----------------------------|
| POST   | `/upload`                         | `UploadResponse`           |
| GET    | `/graph`                          | `GraphResponse`            |
| GET    | `/paper/{paper_id}/status`        | `PaperStatusResponse`      |
| GET    | `/edge/{edge_id}`                 | `EdgeDetailResponse`       |
| GET    | `/claim/{claim_id}/consensus/explain` | `ConsensusExplainResponse` |
| GET    | `/verify?statement={text}`        | `VerificationResponse`     |
| GET    | `/trace?from_id={id}&to_id={id}`  | `TraceResponse`            |
| POST   | `/generate/review`                | `LiteratureReviewResponse` |
| POST   | `/gaps/run`                       | `GapRunResponse` (409 while a run is in progress) |
| POST   | `/generate/review/docx`           | `.docx` binary             |
| WS     | `/ws/graph`                       | delta event stream         |

The upload endpoint reads PDF bytes, creates a Paper node, then launches `cartographer.process_paper()` as a detached `asyncio.Task` so the client gets an immediate response.

When a request handler gets `LLMResponseError` (an empty, truncated or unparseable model reply), the app returns HTTP 502; when it gets `BudgetExceededError` (`RC_MAX_RUN_USD` reached), HTTP 503. Both bodies are `ErrorResponse`, `{"error": "..."}`, with a fixed message; the details go to the log only (`install_error_handlers` in `main.py`). The Claim Verifier and the Literature Review agent raise these errors instead of returning empty results.

Pipeline progress is mapped to percentages in `models.py`:
```
queued: 0% -> extracting: 15% -> claims_ready: 35% -> comparing: 50%
-> edges_ready: 70% -> gap_finding: 85% -> complete: 100%
```

---

## Frontend

Three static files served by FastAPI from `src/frontend/`.

### graph.js

Single IIFE. Manages the full client: D3.js force simulation, SVG rendering, WebSocket connection with auto-reconnect, drag, zoom, tooltips, and all interactive panels.

Key design decisions:
- Nodes and edges stored in `Map` objects keyed by ID for O(1) lookups
- `render()` is debounced (50ms) to batch rapid delta events
- After every data update: `simulation.alpha(0.3).restart()` (not 1.0, to avoid jarring jumps)
- Edge IDs resolved carefully because D3 mutates `source`/`target` from strings to objects after simulation starts
- `CONTAINS` and `RELATES_TO` edges are excluded from consensus calculations (they are structural, not semantic)

Interactive features in graph.js:
- Click a node to open the detail panel (shows claim text, paper info, source chunk, consensus meter)
- Click an edge to see both claims side-by-side with the comparator's reasoning
- Press `/` to open the search overlay (claim verification)
- Shift-click two nodes to trace the shortest path between them
- "Generate Review" button in the header to produce a literature review

### styles.css

Dark theme built on CSS custom properties. Key color mappings:
```
Paper:         #4a9eff (blue)
Finding:       #00ff88 (green)
Method:        #ffd700 (gold)
Contradiction: #EF4444 (red)
Concept:       #8B5CF6 (purple)
OpenQuestion:  #F3F4F6 (light gray)
```

---

## Environment Variables

All values in `.env` (gitignored). See `.env.example` for the full list.

All required (the app fails at startup without them):
- `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_KEY`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`
- `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`

Optional:
- `AZURE_FOUNDRY_IQ_ENDPOINT`, `AZURE_FOUNDRY_IQ_KEY`, `AZURE_FOUNDRY_IQ_KB_ID`: Foundry IQ, used only when all three are set and `RC_FOUNDRY_ENABLED` is true.
- `RC_FOUNDRY_ENABLED`: Foundry IQ switch, default true.
- `OPENALEX_API_KEY`: OpenAlex key for Gap Finder novelty scoring, read from the environment at call time and kept out of `Settings` and `manifest.json`. It is sent as the `api_key` query parameter; the `httpx` and `httpcore` loggers run at WARNING so request URLs are never logged. Unset or empty makes no OpenAlex request, logs one warning per process and uses the LLM fallback. Each finished Gap Finder run logs `novelty_sources openalex=N openalex_no_hits=N llm_fallback=N deterministic=N` (per-process totals); `openalex` counts only searches with at least one result.
- `NEO4J_DATABASE`: database name. Unset uses the driver default. New Aura instances use the instance id as the database name.
- `RC_NEO4J_USE_CERTIFI`: default false. When true and `NEO4J_URI` uses a `+s` scheme, the driver connects with the plain scheme, `encrypted=True` and the certifi CA bundle instead of the OS certificate store. Use it when the OS store cannot verify the Aura certificate. Full verification is kept.
- `RC_MODEL_EXTRACTOR`, `RC_MODEL_COMPARATOR`, `RC_MODEL_VERIFIER`, `RC_MODEL_GAP`, `RC_MODEL_REPORT`, `RC_MODEL_CLASSIFIER`: per-role chat deployments. Each defaults to `AZURE_OPENAI_DEPLOYMENT`.
- `RC_REASONING_EFFORT`: sent to gpt-5.x and o-series deployments only when set.
- `RC_REASONING_EFFORT_EXTRACTOR`, `RC_REASONING_EFFORT_COMPARATOR`, `RC_REASONING_EFFORT_VERIFIER`, `RC_REASONING_EFFORT_GAP`, `RC_REASONING_EFFORT_REPORT`, `RC_REASONING_EFFORT_CLASSIFIER`: per-role effort that overrides `RC_REASONING_EFFORT`; empty means use the global value. The comparator defaults to `low` (the contradiction check uses it too) and the classifier to `low` (see `docs/DECISIONS.md`, section 10); the others are unset. While the comparator effort is set and not `none`, `comparator_tokens_base` defaults to 4000 and `contradiction_check_max_tokens` to 3000 (else 50 and 400); `RC_COMPARATOR_TOKENS_BASE` and `RC_CONTRADICTION_CHECK_MAX_TOKENS` override both. The run manifest records the effective values under `resolved_reasoning_effort` and `resolved_comparator_tokens`.
- `RC_COMPARE_KINDS`: default `finding,design_choice,background`, so only trivia is excluded (see `docs/DECISIONS.md`, section 10). Comma-separated claim kinds that candidate selection and the Gap Finder use. Claims of other kinds are stored but never compared. An unknown kind fails at startup.
- `RC_SECTION_MIN_HEADINGS`: default 3. A paper with fewer numbered top-level headings, or whose first one is not numbered 1, keeps the model's section labels for every claim.
- `RC_CLASSIFIER_CLAIMS_PER_CALL` (default 25) and `RC_CLASSIFIER_MAX_TOKENS` (default 4000): claim kind classifier batch size and `max_completion_tokens`.
- `RC_CONCEPT_MERGE_THRESHOLD`: default 0.92. Before a paper's concepts are written, concepts whose normalized names match (case, punctuation and one trailing plural "s" ignored) or whose embeddings have cosine similarity at or above this value merge into one, named by the most frequent surface name. Concept ids come from the normalized name, so the same concept from another paper reaches the same node. One INFO line per paper ("Concepts merged") gives the counts before and after and each merge.
- `RC_GAP_FINDER_MODE`: `on_demand` (default) or `per_upload`. In `on_demand` mode uploads skip the Gap Finder; `POST /gaps/run` or `python scripts/run_gaps.py [--max-usd 1.00]` runs it once over the whole graph. `per_upload` runs it after every paper, as before.
- `RC_EMBED_BATCH_SIZE`: default 64. Texts per embeddings request in `get_embeddings_batch`; the Extractor embeds the claims and the distinct concept names of each extraction call this way. One ledger row per request; with `RC_LLM_CACHE` on, cached texts are skipped (one `cache_hit` row each) and each new vector is stored per text, with the request's prompt tokens split across its texts by character share.
- `RC_CONTRADICTION_CHECK_ENABLED`: default true. A CONTRADICTS verdict goes through the single-pair contradiction check and is written only when the check confirms it. Each contradiction the check drops (`drop` = `check`), whose check failed (`check_failed`) or was not sent at the spend cap (`budget_skipped`) is appended to `runs/<run_id>/dropped_contradictions.jsonl` with both claim ids, texts and paper titles, the Comparator strength and reason, and the check's `scope_a`, `scope_b`, `same_scope`, `conflict` and `reason`; nothing is written to Neo4j for it. False writes CONTRADICTS edges without the check and appends nothing.
- `RC_RUN_LABEL`: suffix for the run id.
- `RC_MAX_RUN_USD`: spend cap in USD for one run (process). Unset means no cap. Before every chat and embedding request, if the ledger total is at or above the cap, `BudgetExceededError` is raised and nothing is sent; requests already in flight finish. The Cartographer then sets the paper to `error` with `status_reason` "budget", sends one `paper_status` event carrying `reason: "budget"` and stops. Claims and edges already written stay.
- `RC_EXTRACTOR_RETRY_MAX_TOKENS`: default 12000. An extraction reply cut off with finish_reason "length" (first attempt at 4096 tokens, unchanged so other cache keys stay the same) is retried once with this limit (ledger purpose `extract_claims_retry`). If the retry is cut off too, the batch is split into two halves at the chunk or sentence boundary nearest the middle and each half is extracted once at this limit (`extract_claims_half`); a half that is still cut off is skipped with a WARNING. Truncated replies are never cached, so a rerun resends the first attempt.
- `RC_DROP_UNVERIFIED_CLAIMS`: default false. When true the Extractor skips claims whose quote is not found in the chunk text; otherwise they are kept with `quote_verified` false.
- `RC_LLM_CACHE`: default false. When true, successful chat and embedding responses are stored under `.cache/llm/<first two hex>/<sha256>.json` (gitignored), keyed by the sha256 of canonical JSON of deployment, api-version and the full request body. Replies cut off (finish_reason "length") or empty are never stored. Embeddings are cached per text under the single-text request key, also when sent in batches, so a changed batch still reuses known texts. A hit writes a ledger row with status `cache_hit`, the stored token counts and `cost_usd` 0, and is served even at the spend cap. `RC_LLM_CACHE_DIR` moves the directory. Delete it to force fresh calls.

## Usage Ledger

Every chat and embedding attempt, including failed and retried ones, appends one JSON line to `runs/<run_id>/usage.jsonl` (gitignored) with timestamp, agent, purpose, model (deployment), model_returned, paper_id, prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens, latency_ms, attempt, status, finish_reason (from the first choice; null for embeddings) and cost_usd. Cost comes from `config/prices.json` (USD per 1M tokens per deployment name, with source and check date): uncached prompt tokens at the input rate, cached tokens at the cached rate, completion tokens (which include reasoning tokens) at the output rate. A deployment missing from the file gets `cost_usd` null and one WARNING per run, and is not counted toward `RC_MAX_RUN_USD`. The ledger keeps the running total for the run. `run_id` is the process start time in UTC plus `RC_RUN_LABEL`. `runs/<run_id>/manifest.json` holds `Settings.manifest()`, the embedding deployment, the sha256 of each system prompt and the git commit hash. `python scripts/usage_report.py [runs/<run_id>]` prints tokens and cost by model, by agent and purpose, per paper and per paper and purpose. `python scripts/db_clear.py` deletes every node after showing the target host and asking you to type it.

### Run folder

`runs/<run_id>/` holds these files. None of them changes what is written to Neo4j.
- `usage.jsonl` and `manifest.json`: the usage ledger and the run manifest above.
- `dropped_contradictions.jsonl`: one line per contradiction the check dropped (see `RC_CONTRADICTION_CHECK_ENABLED`).
- `compared_pairs.jsonl`: one line per pair the Comparator sent to the model, with both claim ids, paper ids and titles, claim texts and kinds, the cosine similarity (null on the dev `compare_pairs` path, which has none), the batch number, the model's strength, direction and reason when present, `detail` (the drop reason) and `outcome`. The outcome is the edge type when an edge was kept, else one of `omitted` (the reply left the pair out), `model_none`, `validation`, `strength_filter`, `dropped_by_check`, `batch_failed` or `budget_skipped` (the spend cap stopped the batch before it was sent, or stopped its contradiction check). The outcome comes from the same stage events and classification (`src/agents/pair_outcomes.py`) that `scripts/score_dev.py` uses.
- `candidates_cut.jsonl`: one line per pair above the similarity threshold that candidate selection removed, with both claim ids and paper ids, the cosine and `reason` `top_k` or `call_cap`. Pairs are compared unordered: a pair cut from one claim's top-k but selected from the other's is only in `compared_pairs.jsonl`.
- Dev scripts add their own outputs (`claims_dev.jsonl`, `projection_dev.json`, `dev_edges.csv` and others).

Dev harness (live Azure OpenAI calls when run, never Neo4j). Both scripts load `.env` like the app, set `RC_LLM_CACHE=true` for their own process, pass `--max-usd` (default 1.00) into `RC_MAX_RUN_USD` and write their ledger under `runs/<run_id>/`:
- `python scripts/score_dev.py edges [--set eval/dev/edges_dev_v1.json]` feeds every pair through `ComparatorAgent.compare_pairs` (prompt builder, batching by paper pair, parser, strength filter, contradiction check) and writes `dev_edges.csv` and `dev_edges_summary.json`: false edges on gold-NONE pairs, real relations kept (and gold direction matched), precision among kept pairs, the weighted precision labelled "estimated precision on the baseline's accepted pairs" (each pair weighted by `stratum_totals[stratum] / plan[stratum]`), calls, tokens and cost. Each CSV row also carries the raw relation, direction and strength the model returned, `dropped_at` (`omitted`, `model_none`, `validation`, `strength_filter`, `contradiction_check`, `batch_failed`, or empty when kept) and `drop_reason`; the script prints a count per `dropped_at` value and writes `dev_edges_trace.jsonl` (every stage per pair) and `rejected_rows.jsonl` (reply rows that match no pair, and repeat rows, as returned, with the batch number). The trace only observes, so request bodies and cache keys are unchanged. With `--kind-filter` the script also classifies every distinct claim of the pairs with the real claim kind classifier and prints the metrics a second time for only the pairs whose two claims both have a kind in `RC_COMPARE_KINDS`, plus how many pairs the filter removes and how many of those are gold NONE (`dev_edges_kinds.csv`, `kind_filter` in the summary). The Comparator still runs on every pair, so its calls come from the cache.
- `python scripts/score_dev.py claims [--set eval/dev/claims_dev_v1.json]` classifies every claim of the set except gold_kind `not_supported` through `ClaimClassifierAgent.classify` and prints the 4 by 4 confusion matrix (gold rows, predicted columns), the share of gold finding and design_choice claims kept for comparison and the share of gold trivia and background claims excluded, under the current `RC_COMPARE_KINDS`. The set has no quotes, so each claim's text is sent in the quote's place, and the output says so. Writes `dev_claims.csv` and `dev_claims_summary.json`.
- `python scripts/dev_extract.py --pdf PATH [--pdf PATH ...]` runs the PDF parser and the Extractor only and writes `claims_dev.jsonl`, printing per paper chunks, claims, verified quote share, the detected headings with their canonical section, claims per derived section beside the model's labels, claims per section source, truncation retries, splits and skipped halves, calls and cost. `--project` then runs the claim kind classifier, concept merging and Comparator candidate selection with the real settings across the given papers in upload order, without calling the Comparator, and prints per paper the claims, claims per kind, claims kept for comparison, candidate pairs, planned Comparator calls, concepts before and after merging (each merged group with its members and their pairwise cosine) and the concept ids shared with earlier papers. It then prints a projected Comparator cost: planned calls times the mean cost of `compare_pairs` rows not served from the cache in the newest ledger under `runs/` with at least 5 such rows (the ledger, row count and mean are printed), plus a contradiction-check allowance of 10% of that cost, labelled as an assumption. Writes `projection_dev.json`.

## Settings

Thresholds, limits and API versions live in one frozen `Settings` object in `src/core/config.py`. Each field defaults to the value the code used before and can be overridden by `RC_` plus the upper-case field name, for example `RC_COMPARATOR_SIMILARITY_THRESHOLD`. Host, port and log level are constants in code.
