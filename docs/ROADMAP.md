# Roadmap

## Vision

Research Cartographer takes scientific PDFs and turns them into an interactive knowledge graph. Most tools that work with research papers operate on one document at a time. This system reads across the whole corpus, finds where papers agree and disagree, and makes those relationships navigable.

When a paper is uploaded, the graph updates live: claim nodes appear, edges form between them, contradiction clusters turn red, and open question nodes emerge.

## Shipped features

| Feature | Entry point |
|---------|-------------|
| PDF ingestion and live graph | `POST /upload`, `WS /ws/graph` |
| Contradiction drill-down | `GET /edge/{edge_id}` |
| Field consensus meter and AI explanation | `GET /claim/{claim_id}/consensus/explain` |
| Claim verification | `GET /verify` |
| Research thread tracer | `GET /trace` |
| Literature review and .docx download | `POST /generate/review`, `POST /generate/review/docx` |
| Claim kinds (finding, design_choice, trivia, background); only `RC_COMPARE_KINDS` are compared | `src/agents/claim_classifier.py` |
| On-demand Gap Finder with keyword novelty search | `POST /gaps/run`, `scripts/run_gaps.py` |

## Known gaps

- Foundry IQ integration code exists (`src/ingestion/foundry_uploader.py`, `BaseAgent.query_foundry_iq`), but the current pipeline grounds extraction on locally parsed PDF chunks and does not call Foundry IQ at runtime.
- The offline test suite in `tests/` uses a fake HTTP seam (`tests/fakes.py`); no test runs against Neo4j or live Azure endpoints.
- Claim deduplication is not implemented (`docs/DECISIONS.md` section 1); `tests/test_extractor.py` pins the current behavior.
- No maximum upload size on `POST /upload`.

## Backlog

- Relationship filter bar
- Batch upload
- Time travel slider
- Graph export as PNG

## Out of scope

- User authentication
- Multi-user sessions
- Mobile responsiveness
- Real-time collaboration
