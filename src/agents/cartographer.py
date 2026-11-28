"""Agent 4 - Cartographer (asyncio pipeline orchestrator).

Coordinates the full ingestion pipeline:

    parse PDF → upload to Foundry IQ → Extract claims → Classify kinds →
    merge concepts → write claims and concepts → Compare → Gap Find

The Gap Finder step runs per upload only with RC_GAP_FINDER_MODE=per_upload.
In the default on_demand mode it runs through ``find_gaps()`` (POST
/gaps/run or scripts/run_gaps.py), once over the whole graph.

Claims are written once extraction and classification finish, because the
kind is stored on each Claim node, and concepts once the paper's concepts
are merged.

Emits delta events at each stage so the frontend receives live updates.
Tracks per-paper pipeline state:

    QUEUED → EXTRACTING → CLAIMS_READY → COMPARING → EDGES_READY → GAP_FINDING → COMPLETE
                                                                                     ↕
                                                                                  ERROR
"""

import asyncio
import logging
from typing import Any

from src.agents.base_agent import BaseAgent, BudgetExceededError
from src.agents.claim_classifier import ClaimClassifierAgent, kind_filter
from src.agents.comparator import ComparatorAgent
from src.agents.extractor import ExtractorAgent, chunks_to_dicts
from src.agents.gap_finder import GapFinderAgent
from src.core.config import get_settings
from src.graph.concept_merge import merge_concepts
from src.graph.delta_emitter import DeltaEmitter
from src.graph.graph_manager import GraphManager
from src.graph.schema import (
    Claim,
    Edge,
    Paper,
    PipelineStatus,
    browser_props,
    claim_to_props,
    edge_to_props,
    paper_to_props,
    question_to_props,
)
from src.ingestion.foundry_uploader import FoundryIQUploader
from src.ingestion.pdf_parser import parse_pdf_document

logger = logging.getLogger(__name__)


class CartographerAgent(BaseAgent):
    """Asyncio orchestrator that drives the full paper-processing pipeline.

    Usage::

        carto = CartographerAgent(graph_manager=gm, delta_emitter=de)
        await carto.process_paper(paper_id, pdf_bytes, title="My Paper")
    """

    SYSTEM_PROMPT = ""  # Not used directly - sub-agents have their own prompts
    ROLE = "extractor"  # paper metadata extraction

    def __init__(
        self,
        graph_manager: GraphManager,
        delta_emitter: DeltaEmitter,
        foundry_uploader: FoundryIQUploader | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._graph = graph_manager
        self._delta = delta_emitter
        self._uploader = foundry_uploader

        # Per-paper state tracking
        self._paper_states: dict[str, PipelineStatus] = {}
        # Held while find_gaps() runs, so POST /gaps/run can refuse a second run.
        self._gap_lock = asyncio.Lock()

        # Pipeline work queue
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        # Sub-agents (lazily initialised to share credentials)
        self._extractor: ExtractorAgent | None = None
        self._classifier: ClaimClassifierAgent | None = None
        self._comparator: ComparatorAgent | None = None
        self._gap_finder: GapFinderAgent | None = None

    # ------------------------------------------------------------------
    # Sub-agent initialisation (shares Azure credentials; each sub-agent
    # resolves its own chat deployment from its ROLE)
    # ------------------------------------------------------------------

    def _get_extractor(self) -> ExtractorAgent:
        if self._extractor is None:
            self._extractor = ExtractorAgent(
                azure_openai_endpoint=self._openai_endpoint,
                azure_openai_key=self._openai_key,
                azure_openai_embedding_deployment=self._embedding_deployment,
                foundry_iq_endpoint=self._foundry_endpoint,
                foundry_iq_key=self._foundry_key,
                foundry_iq_kb_id=self._foundry_kb_id,
            )
        return self._extractor

    def _get_classifier(self) -> ClaimClassifierAgent:
        if self._classifier is None:
            self._classifier = ClaimClassifierAgent(
                azure_openai_endpoint=self._openai_endpoint,
                azure_openai_key=self._openai_key,
                azure_openai_embedding_deployment=self._embedding_deployment,
                foundry_iq_endpoint=self._foundry_endpoint,
                foundry_iq_key=self._foundry_key,
                foundry_iq_kb_id=self._foundry_kb_id,
            )
        return self._classifier

    def _get_comparator(self) -> ComparatorAgent:
        if self._comparator is None:
            self._comparator = ComparatorAgent(
                azure_openai_endpoint=self._openai_endpoint,
                azure_openai_key=self._openai_key,
                azure_openai_embedding_deployment=self._embedding_deployment,
                foundry_iq_endpoint=self._foundry_endpoint,
                foundry_iq_key=self._foundry_key,
                foundry_iq_kb_id=self._foundry_kb_id,
            )
        return self._comparator

    def _get_gap_finder(self) -> GapFinderAgent:
        if self._gap_finder is None:
            self._gap_finder = GapFinderAgent(
                azure_openai_endpoint=self._openai_endpoint,
                azure_openai_key=self._openai_key,
                azure_openai_embedding_deployment=self._embedding_deployment,
                foundry_iq_endpoint=self._foundry_endpoint,
                foundry_iq_key=self._foundry_key,
                foundry_iq_kb_id=self._foundry_kb_id,
            )
        return self._gap_finder

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def enqueue_paper(
        self,
        paper_id: str,
        pdf_bytes: bytes,
        title: str = "Untitled",
        authors: list[str] | None = None,
    ) -> None:
        """Add a paper to the processing queue."""
        await self._queue.put({
            "paper_id": paper_id,
            "pdf_bytes": pdf_bytes,
            "title": title,
            "authors": authors or [],
        })
        self._paper_states[paper_id] = PipelineStatus.QUEUED
        logger.info("Paper enqueued", extra={"paper_id": paper_id, "title": title})

    async def run_queue(self) -> None:
        """Process all items currently in the queue.

        Designed to be called after uploads, or run as a background task.
        """
        while not self._queue.empty():
            item = await self._queue.get()
            try:
                await self.process_paper(
                    paper_id=item["paper_id"],
                    pdf_bytes=item["pdf_bytes"],
                    title=item["title"],
                    authors=item.get("authors", []),
                )
            except Exception as exc:
                logger.error(
                    "Pipeline failed for paper",
                    extra={"paper_id": item["paper_id"], "error": str(exc)},
                )
            finally:
                self._queue.task_done()

    async def process_paper(
        self,
        paper_id: str,
        pdf_bytes: bytes,
        title: str = "Untitled",
        authors: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run the full pipeline for a single paper.

        Returns a summary dict with counts of claims, edges, and questions.
        """
        summary: dict[str, Any] = {
            "paper_id": paper_id,
            "claims": 0,
            "edges": 0,
            "questions": 0,
            "status": PipelineStatus.QUEUED.value,
        }

        try:
            # 0. Create Paper node
            paper = Paper(
                id=paper_id,
                title=title,
                authors=authors or [],
                status=PipelineStatus.QUEUED.value,
            )
            await self._graph.add_paper(paper)
            await self._delta.emit_node_added(
                {"label": "Paper", **paper_to_props(paper)}
            )
            await self._set_status(paper_id, PipelineStatus.EXTRACTING)

            # 1. Parse PDF
            logger.info("Parsing PDF", extra={"paper_id": paper_id})
            parsed = await parse_pdf_document(pdf_bytes, paper_id)
            chunks = parsed.chunks
            logger.info(
                "PDF parsed",
                extra={"paper_id": paper_id, "chunk_count": len(chunks)},
            )
            
            if chunks:
                await self._extract_metadata(chunks, paper_id)

            # 2. Upload to Foundry IQ (skipped when disabled or unconfigured)
            if self._uploader and chunks and self.foundry_active:
                try:
                    upload_result = await self._uploader.upload_chunks(chunks)
                    logger.info(
                        "Chunks uploaded to Foundry IQ",
                        extra={
                            "paper_id": paper_id,
                            "status": upload_result.status,
                        },
                    )
                except Exception as exc:
                    logger.warning(
                        "Foundry IQ upload failed — continuing with local chunks",
                        extra={"paper_id": paper_id, "error": str(exc)},
                    )

            # 3. Extract claims, then classify their kinds
            new_claims: list[Claim] = []
            extractor = self._get_extractor()

            # Convert parsed chunks to dict format the extractor expects
            chunk_dicts = chunks_to_dicts(chunks)

            from src.graph.schema import concept_to_props

            extracted = [
                item async for item in extractor.run(
                    paper_id, chunks=chunk_dicts, section_map=parsed.section_map
                )
            ]
            titles = await self._graph.get_paper_titles()
            classified = await self._get_classifier().classify(
                [claim for claim, _ in extracted], titles
            )
            extracted = [
                (claim, concepts) for claim, (_, concepts) in zip(classified, extracted)
            ]
            merge = merge_concepts(extracted, get_settings().concept_merge_threshold)
            extracted = merge.items
            logger.info(
                "Concepts merged",
                extra={
                    "paper_id": paper_id,
                    "concepts_before": merge.concepts_before,
                    "concepts_after": merge.concepts_after,
                    "merges": [
                        f"{' + '.join(name for name, _, _ in g.members)} -> {g.concept.name}"
                        for g in merge.merged_groups
                    ],
                },
            )

            for claim, concepts in extracted:
                await self._graph.add_claim(claim)
                await self._delta.emit_node_added(browser_props(claim_to_props(claim)))
                
                # Emit the CONTAINS edge so the frontend links them
                await self._delta.emit_edge_added({
                    "id": f"{paper_id}:CONTAINS:{claim.id}",
                    "source": paper_id,
                    "target": claim.id,
                    "rel_type": "CONTAINS",
                    "type": "contains"
                })
                
                # Link Concepts
                for concept in concepts:
                    await self._graph.add_concept(concept)
                    await self._delta.emit_node_added(
                        {"label": "Concept", **browser_props(concept_to_props(concept))}
                    )
                    
                    await self._graph.link_claim_to_concept(claim.id, concept.id)
                    await self._delta.emit_edge_added({
                        "id": f"{claim.id}:RELATES_TO:{concept.id}",
                        "source": claim.id,
                        "target": concept.id,
                        "rel_type": "RELATES_TO",
                        "type": "relates_to"
                    })
                
                new_claims.append(claim)

            summary["claims"] = len(new_claims)
            logger.info(
                "Claims extracted",
                extra={"paper_id": paper_id, "count": len(new_claims)},
            )

            await self._set_status(paper_id, PipelineStatus.CLAIMS_READY)

            if not new_claims:
                logger.warning(
                    "No claims extracted — skipping comparison and gap-finding",
                    extra={"paper_id": paper_id},
                )
                await self._set_status(paper_id, PipelineStatus.COMPLETE)
                summary["status"] = PipelineStatus.COMPLETE.value
                return summary

            # 4. Compare claims
            await self._set_status(paper_id, PipelineStatus.COMPARING)

            existing_claim_dicts = await self._graph.get_claims_excluding_paper(paper_id)
            existing_claims = [
                Claim(
                    id=d["id"],
                    paper_id=d.get("paper_id", ""),
                    text=d.get("text", ""),
                    type=d.get("type", "finding"),
                    confidence=d.get("confidence", 0.0),
                    section=d.get("section", "unknown"),
                    embedding=d.get("embedding", []),
                    kind=d.get("kind") or "finding",
                )
                for d in existing_claim_dicts
            ]

            titles = await self._graph.get_paper_titles()
            comparator = self._get_comparator()
            edge_count = 0
            async for edge in comparator.run(
                new_claims, existing_claims, titles=titles, claim_filter=kind_filter()
            ):
                if await self._write_edge(edge):
                    edge_count += 1

            summary["edges"] = edge_count
            logger.info(
                "Edges created/updated",
                extra={"paper_id": paper_id, "count": edge_count},
            )

            await self._set_status(paper_id, PipelineStatus.EDGES_READY)

            # 5. Find gaps (per_upload mode only; on_demand uses find_gaps())
            if get_settings().gap_finder_mode == "per_upload":
                await self._set_status(paper_id, PipelineStatus.GAP_FINDING)
                gaps = await self.find_gaps()
                summary["questions"] = gaps["questions"]
                logger.info(
                    "Open questions found",
                    extra={"paper_id": paper_id, "count": gaps["questions"]},
                )

            # 6. Done
            await self._set_status(paper_id, PipelineStatus.COMPLETE)
            summary["status"] = PipelineStatus.COMPLETE.value

        except BudgetExceededError as exc:
            # Spend cap: stop this paper cleanly. Claims and edges already
            # written stay in the graph.
            logger.warning(
                "Run spend cap reached; stopping paper",
                extra={
                    "paper_id": paper_id,
                    "total_usd": round(exc.total_usd, 6),
                    "cap_usd": exc.cap_usd,
                },
            )
            await self._set_status(paper_id, PipelineStatus.ERROR, reason="budget")
            summary["status"] = PipelineStatus.ERROR.value
            summary["reason"] = "budget"

        except Exception as exc:
            logger.error(
                "Pipeline error",
                extra={"paper_id": paper_id, "error": str(exc)},
                exc_info=True,
            )
            await self._set_status(paper_id, PipelineStatus.ERROR)
            summary["status"] = PipelineStatus.ERROR.value

        return summary

    @property
    def gap_run_active(self) -> bool:
        """True while find_gaps() runs."""
        return self._gap_lock.locked()

    async def find_gaps(self) -> dict[str, int]:
        """Run the Gap Finder once over every claim in the graph.

        Only claims whose kind is in RC_COMPARE_KINDS are used. Questions are
        written and emitted as they are found. Returns the number of claims
        given to the Gap Finder and of questions written.
        ``BudgetExceededError`` propagates.
        """
        async with self._gap_lock:
            all_claim_dicts = await self._graph.get_all_claims()
            all_claims_for_gaps = [
                Claim(
                    id=d["id"],
                    paper_id=d.get("paper_id", ""),
                    text=d.get("text", ""),
                    type=d.get("type", "finding"),
                    confidence=d.get("confidence", 0.0),
                    section=d.get("section", "unknown"),
                    embedding=d.get("embedding", []),
                    kind=d.get("kind") or "finding",
                )
                for d in all_claim_dicts
            ]
            compared = kind_filter()
            all_claims_for_gaps = [c for c in all_claims_for_gaps if compared(c)]

            existing_questions = await self._graph.get_open_questions()

            gap_finder = self._get_gap_finder()
            question_count = 0
            async for question in gap_finder.run(all_claims_for_gaps, existing_questions):
                await self._graph.upsert_question(question)
                await self._delta.emit_question_added(question_to_props(question))

                for claim_id in question.related_claim_ids:
                    await self._delta.emit_edge_added({
                        "id": f"{question.id}:GAPS:{claim_id}",
                        "source": question.id,
                        "target": claim_id,
                        "rel_type": "GAPS",
                        "type": "gaps"
                    })

                question_count += 1
            return {"claims": len(all_claims_for_gaps), "questions": question_count}

    async def _write_edge(self, edge: Edge) -> bool:
        """Write one comparator edge and emit its delta.

        Returns False, and emits nothing, when the graph wrote nothing.
        """
        is_new = await self._graph.add_edge(edge)
        if is_new is None:
            return False
        if is_new:
            await self._delta.emit_edge_added(edge_to_props(edge))
        else:
            await self._graph.update_edge(edge)
            await self._delta.emit_edge_updated(edge_to_props(edge))
        return True

    # ------------------------------------------------------------------
    # Status helpers
    # ------------------------------------------------------------------

    def get_paper_status(self, paper_id: str) -> str:
        """Return the current pipeline status for a paper."""
        status = self._paper_states.get(paper_id)
        return status.value if status else "unknown"

    async def _set_status(
        self, paper_id: str, status: PipelineStatus, reason: str | None = None
    ) -> None:
        """Update pipeline state in memory, Neo4j, and via WebSocket.

        ``reason`` (for example "budget") is stored on the Paper and sent with
        the status event.
        """
        self._paper_states[paper_id] = status
        try:
            await self._graph.update_paper_status(paper_id, status.value, reason=reason)
        except Exception as exc:
            logger.warning(
                "Failed to update paper status in Neo4j",
                extra={"paper_id": paper_id, "error": str(exc)},
            )
        await self._delta.emit_paper_status(paper_id, status.value, reason=reason)
        logger.info(
            "Pipeline status changed",
            extra={"paper_id": paper_id, "status": status.value},
        )

    async def _extract_metadata(self, chunks: list, paper_id: str) -> None:
        """Extract title, authors, year, and abstract from the first few chunks using LLM."""
        text_preview = "\n".join(c.text for c in chunks[:3])[:3500]
        sys_prompt = "Extract the paper's title, list of author full names, publication year (integer), and the abstract. Return strictly JSON: {\"title\": \"...\", \"authors\": [\"...\"], \"year\": 2023, \"abstract\": \"...\"}"
        try:
            import json
            raw = await self.chat_completion(user_prompt=text_preview, system_prompt=sys_prompt, json_mode=True, temperature=0.1, agent="cartographer", purpose="paper_metadata", paper_id=paper_id)
            parsed = json.loads(raw)
            title = parsed.get("title", "Untitled")
            authors = parsed.get("authors", [])
            year = parsed.get("year")
            if year is not None:
                try: year = int(year)
                except ValueError: year = None
            abstract = parsed.get("abstract")
            
            await self._graph.update_paper_metadata(paper_id, title, authors, year, abstract)
            
            # Emit an updated node event (using the schema to ensure we don't send garbage)
            p = Paper(id=paper_id, title=title, authors=authors, year=year, abstract=abstract, status=self.get_paper_status(paper_id))
            await self._delta.emit_node_added({"label": "Paper", **paper_to_props(p)})
            logger.info("Paper metadata extracted", extra={"paper_id": paper_id, "title": title, "year": year})
        except BudgetExceededError:
            raise
        except Exception as exc:
            logger.warning("Paper metadata extraction failed", extra={"paper_id": paper_id, "error": str(exc)})

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Release resources for all sub-agents."""
        for agent in (self._extractor, self._classifier, self._comparator, self._gap_finder):
            if agent is not None:
                await agent.close()
        await super().close()
