# AGENTS.md

## What this is

Research Cartographer turns scientific PDFs into a live knowledge graph of claims, cross-paper relationships and open questions.
A FastAPI backend runs an asyncio agent pipeline per upload and streams graph deltas over a WebSocket to a D3.js frontend.
Interactive agents explain consensus, verify statements, trace reasoning paths and generate APA literature reviews.

## Stack

Python 3.12, FastAPI, httpx + tenacity, Azure OpenAI (chat and embeddings), Neo4j AuraDB, PyMuPDF + pdfplumber,
python-docx, D3.js v7. OpenAlex for novelty scoring. Foundry IQ integration code exists but is inactive at runtime.

## Commands

```bash
pip install -r requirements.txt
uvicorn src.api.main:app --reload       # serves the app on http://localhost:8000
python -m compileall -q src              # syntax check
ruff check src                           # lint (4 pre-existing E402/E701 findings)
black .                                  # format
pytest                                   # tests/ only, no network
```

On Windows the virtual environment is `.venv-win/`.

## Repo map

```
src/agents/      base_agent (shared LLM, embedding, retry), cartographer (pipeline),
                 extractor, comparator, gap_finder, consensus_explainer,
                 claim_verifier, thread_tracer, literature_review_agent
src/api/         main.py (app + lifespan), models.py (all Pydantic models),
                 limiter.py, routes/graph.py (GET/POST/WS), routes/upload.py
src/graph/       graph_manager.py (all Cypher), schema.py, delta_emitter.py
src/ingestion/   pdf_parser.py, foundry_uploader.py, quote_match.py (claim quote verification)
src/core/        config.py (frozen Settings: thresholds, limits, API versions, deployments),
                 ledger.py (per-run usage.jsonl, manifest.json, cost and running total),
                 prices.py (reads config/prices.json), llm_cache.py (RC_LLM_CACHE)
config/          prices.json (USD per 1M tokens per deployment; public prices)
src/frontend/    index.html, graph.js (single IIFE), styles.css
docs/            ARCHITECTURE, DECISIONS, CONVENTIONS, ROADMAP, EVALUATION
scripts/         usage_report.py (summarizes runs/<run_id>/usage.jsonl),
                 db_clear.py (deletes all nodes after host confirmation),
                 score_dev.py (scores the Comparator on eval/dev edges; live calls),
                 dev_extract.py (parser plus Extractor on PDFs; live calls),
                 dev_common.py (shared setup for the two dev scripts),
                 run_gaps.py (Gap Finder over the whole graph; live calls),
                 export_run.py (run export from Neo4j and the run folder; read only),
                 sample_eval.py (blinded samples and key files for judges),
                 replay_pairs.py (pairs through the Comparator under current env; live calls),
                 score_eval.py (scores judged labels into a markdown report),
                 dev_keys.py (blinded edges and keys for a dev set baseline)
src/eval/        evaluation kit helpers: files, export, sampling, labels, stats
                 (see docs/EVALUATION.md)
eval/dev/        development sets; read structure only, never copy into prompts or tests
tests/           pytest suite, no network (fake client via _post_chat/_post_embeddings)
scratch/         local-only debug scripts (gitignored)
```

## Conventions that matter

- All Cypher lives in `src/graph/graph_manager.py`. No queries anywhere else, scripts included.
- Agents are constructed with no arguments and stored on `app.state` (`graph_manager`, `cartographer`,
  `emitter`, `consensus_explainer`, `claim_verifier`, `thread_tracer`, `literature_review`).
- All request and response models live in `src/api/models.py`.
- LLM calls go through `BaseAgent.chat_completion()`; embeddings through `BaseAgent.get_embedding()`.
  Both require `agent=` and `purpose=` keyword arguments (pass `paper_id=` when known) for the usage ledger.
- In `graph.js`, D3 replaces edge `source`/`target` strings with objects; resolve IDs with
  `typeof e.source === "object" ? e.source.id : e.source`.
- Thresholds, limits and API versions live in `Settings` (`src/core/config.py`); read them with `get_settings()` at call time.
- Do not refactor working code or restructure the pipeline without a stated reason.
- Full style guide: `docs/CONVENTIONS.md`.

## Hard rules

- This repo is public. Never read, print, copy or commit `.env` or any key. `.env.example` holds names only.
- Stage files by explicit path and run `git diff --cached` before every commit.
- No PII in code, comments or docs.
- Never invent citations, numbers, model names or results. State only what the code or a cited source shows.
- Writing style: no em dashes, no "it is not X, it is Y" constructions, no emojis.

## Deeper docs

- `docs/ARCHITECTURE.md`: layers, agents, API contract, environment variables
- `docs/DECISIONS.md`: hard problems and how the code handles them
- `docs/CONVENTIONS.md`: code style, naming, async and logging rules
- `docs/ROADMAP.md`: shipped features, known gaps, backlog
- `docs/EVALUATION.md`: evaluation kit files, label sets, formulas and command sequence
- `SECURITY.md`: secret handling and incident steps
