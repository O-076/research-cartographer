# Research Cartographer

**Upload papers. Watch knowledge think.**

Research Cartographer takes scientific PDFs and turns them into a live knowledge graph. Four AI agents run in sequence per paper: one extracts structured claims, one compares them against every existing claim, and one identifies research gaps. A fourth agent orchestrates the pipeline and streams each step to the browser over a WebSocket. Every new paper causes the graph to re-evaluate itself in real time.

Originally built for the Microsoft Agents League Hackathon 2026, Creative Apps track.

---

## Demo

[![Research Cartographer Demo](https://img.youtube.com/vi/wnj3TmWvWkQ/maxresdefault.jpg)](https://youtu.be/wnj3TmWvWkQ)

---

## What it does

**Core pipeline.** Drop in a PDF and the system immediately begins extracting structured claims, comparing them against everything already in the graph, and streaming updates to your browser via WebSocket. The graph visibly thinks as each agent finishes its work.

**Contradiction detection.** When two papers disagree, the edge between their claims turns red. Click that edge and a panel opens showing both claims side by side, the source text each was drawn from, and the agent's full reasoning for why it flagged the conflict.

**Field consensus meter.** Click any claim node to see a percentage bar showing how much of the corpus agrees with that claim, broken down by supporting, disputing, and extending relationships. An "Ask AI to explain" button generates a 2-3 sentence qualitative interpretation grounded in the actual evidence.

**Claim verification.** Press `/` to open a search overlay. Type any statement and the system embeds it, finds the most semantically similar claims across all uploaded papers, and classifies each as supporting, contradicting, or neutral. Results link back to the graph nodes.

**Research thread tracer.** Shift-click two nodes to find the shortest reasoning path connecting them through the graph. The path highlights in the graph and the panel shows a step-by-step chain with an AI-generated narrative explaining the conceptual journey.

**Literature review generator.** One button produces a full APA-formatted literature review synthesized from the entire corpus: thematic sections grouped by concept clusters, explicit discussion of contradictions, and a research gaps section drawn from the graph's open question nodes. Viewable in the browser and downloadable as a `.docx` file.

---

## Architecture

```
PDF upload
  -> Cartographer (pipeline orchestrator)
       -> PyMuPDF parsing + LLM metadata extraction
       -> Extractor Agent (structured claim extraction)
       -> Comparator Agent (cross-paper edge detection)
       -> Gap Finder (open question discovery via OpenAlex)
  -> Neo4j graph database (all writes)
  -> DeltaEmitter -> WebSocket (live event streaming)
  -> D3.js force-directed graph (frontend)
```

The Cartographer runs the three sub-agents in sequence per paper as a plain `asyncio` pipeline. Each agent writes to Neo4j and emits delta events so the frontend updates as the pipeline progresses. Claim extraction is grounded in the text parsed from the uploaded PDFs.

---

## Microsoft IQ Integration

The codebase includes an Azure AI Foundry IQ integration: an uploader that indexes paper chunks into a Foundry IQ knowledge base, and a query method agents can use to retrieve grounded context. In the current pipeline this path is inactive: chunks come from the local PDF parser and Foundry IQ is not called at runtime. See `docs/ARCHITECTURE.md` for details.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Knowledge base | Azure AI Foundry IQ (integration present, inactive) |
| LLM | Azure OpenAI (gpt-5.4-mini default, per-role overrides such as gpt-5.4-nano) |
| Embeddings | Azure OpenAI text-embedding-3-large |
| Web grounding | OpenAlex API |
| Graph database | Neo4j AuraDB |
| Backend | FastAPI + asyncio + WebSockets |
| PDF parsing | PyMuPDF + pdfplumber |
| Frontend graph | D3.js v7 |
| Document export | python-docx |
| Deployment | Local |

---

## Getting Started

```bash
git clone https://github.com/O-076/research-cartographer
cd research-cartographer
cp .env.example .env
# Fill in your credentials in .env - never commit this file
pip install -r requirements.txt
uvicorn src.api.main:app --reload
```

Open `http://localhost:8000`, upload a few PDFs on the same topic, and watch the graph build.

### Required environment variables

See `.env.example` for the full list. You will need:

- Azure AI Foundry IQ endpoint, key and knowledge base ID (optional; missing values do not stop startup)
- Azure OpenAI endpoint, key, and deployment names
- Neo4j AuraDB connection URI and credentials

---

## Security note

This is a public repository. The `.env` file is gitignored and must never be committed. See `SECURITY.md` for the full checklist before every push.

---

## License

MIT. See [LICENSE](LICENSE).
