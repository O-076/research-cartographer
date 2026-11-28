"""Neo4j CRUD and query interface for the knowledge graph.

This is the *only* file that contains Cypher queries.
All graph reads and writes go through ``GraphManager``.
"""

import logging
import uuid
import os
from typing import Any
from urllib.parse import urlsplit

import certifi
from neo4j import AsyncDriver, AsyncGraphDatabase, AsyncSession, TrustCustomCAs

from src.core.config import get_settings

from src.graph.schema import (
    ALL_NEO4J_DDL,
    EDGE_TYPE_TO_NEO4J,
    Claim,
    Concept,
    Edge,
    OpenQuestion,
    Paper,
    browser_props,
    claim_to_props,
    concept_to_props,
    edge_to_props,
    paper_to_props,
    question_to_props,
)

logger = logging.getLogger(__name__)


class GraphWriteError(Exception):
    """Raised when a graph write operation fails."""


def _driver_config(uri: str, use_certifi: bool) -> tuple[str, dict[str, Any], str]:
    """Return the driver URI, extra driver kwargs and a trust-mode label.

    The driver rejects trust options on a ``+s`` scheme, so with certifi on the
    ``+s`` is dropped and encryption is requested explicitly. Certificate and
    hostname verification stay on; ``+ssc`` and TrustAll are never used.
    """
    scheme = urlsplit(uri).scheme
    if use_certifi and scheme.endswith("+s"):
        plain_uri = scheme[:-2] + uri[len(scheme):]
        kwargs = {
            "encrypted": True,
            "trusted_certificates": TrustCustomCAs(certifi.where()),
        }
        return plain_uri, kwargs, "certifi CA bundle"
    if use_certifi:
        return uri, {}, f"driver default, RC_NEO4J_USE_CERTIFI ignored for scheme {scheme}"
    return uri, {}, "driver default"


class GraphManager:
    """Async interface to the Neo4j knowledge graph.

    Usage::

        gm = GraphManager.from_env()
        await gm.initialize()    # create constraints / indexes
        await gm.add_paper(paper)
        ...
        await gm.close()
    """

    def __init__(
        self, uri: str, username: str, password: str, database: str | None = None
    ) -> None:
        driver_uri, trust_kwargs, trust_mode = _driver_config(
            uri, get_settings().neo4j_use_certifi
        )
        # Scheme and host only: the URI may carry credentials.
        parts = urlsplit(uri)
        logger.info(
            "Neo4j TLS trust: %s (scheme=%s, host=%s)",
            trust_mode,
            parts.scheme,
            parts.hostname,
        )
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(
            driver_uri, auth=(username, password), **trust_kwargs
        )
        # None means the driver default database. New Aura instances name the
        # database after the instance id, so set NEO4J_DATABASE for those.
        self._database = database

    def _session(self) -> AsyncSession:
        """Open a session on the configured database (driver default when unset)."""
        if self._database:
            return self._driver.session(database=self._database)
        return self._driver.session()

    @classmethod
    def from_env(cls) -> "GraphManager":
        """Create a GraphManager from environment variables."""
        uri = _required_env("NEO4J_URI")
        username = _required_env("NEO4J_USERNAME")
        password = _required_env("NEO4J_PASSWORD")
        return cls(
            uri=uri,
            username=username,
            password=password,
            database=get_settings().neo4j_database,
        )

    async def close(self) -> None:
        """Close the Neo4j driver."""
        await self._driver.close()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Run all constraint and index DDL statements."""
        async with self._session() as session:
            for ddl in ALL_NEO4J_DDL:
                await session.run(ddl)
        logger.info("Neo4j schema initialized", extra={"ddl_count": len(ALL_NEO4J_DDL)})

    # ------------------------------------------------------------------
    # Paper CRUD
    # ------------------------------------------------------------------

    async def add_paper(self, paper: Paper) -> None:
        """Create or merge a Paper node."""
        query = """
        MERGE (p:Paper {id: $id})
        SET p += $props
        """
        props = paper_to_props(paper)
        await self._write(query, {"id": paper.id, "props": props}, "add_paper")

    async def update_paper_status(
        self, paper_id: str, status: str, reason: str | None = None
    ) -> None:
        """Update the pipeline status on a Paper node.

        ``reason`` is stored as ``status_reason``; None removes it.
        """
        query = """
        MATCH (p:Paper {id: $id})
        SET p.status = $status, p.status_reason = $reason
        """
        await self._write(
            query,
            {"id": paper_id, "status": status, "reason": reason},
            "update_paper_status",
        )

    async def update_paper_metadata(self, paper_id: str, title: str, authors: list[str], year: int | None, abstract: str | None) -> None:
        """Update the extracted metadata on a Paper node."""
        query = """
        MATCH (p:Paper {id: $id})
        SET p.title = $title,
            p.authors = $authors,
            p.year = $year,
            p.abstract = $abstract
        """
        await self._write(query, {
            "id": paper_id,
            "title": title,
            "authors": authors,
            "year": year,
            "abstract": abstract
        }, "update_paper_metadata")

    async def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        """Fetch a single Paper node by id."""
        query = "MATCH (p:Paper {id: $id}) RETURN p"
        async with self._session() as session:
            result = await session.run(query, {"id": paper_id})
            record = await result.single()
            return dict(record["p"]) if record else None

    # ------------------------------------------------------------------
    # Claim CRUD
    # ------------------------------------------------------------------

    async def add_claim(self, claim: Claim) -> None:
        """Create a Claim node and link it to its Paper."""
        query = """
        MERGE (c:Claim {id: $id})
        SET c += $props
        WITH c
        MATCH (p:Paper {id: $paper_id})
        MERGE (p)-[r:CONTAINS]->(c)
        ON CREATE SET r.id = $edge_id
        """
        props = claim_to_props(claim)
        await self._write(
            query,
            {
                "id": claim.id,
                "props": props,
                "paper_id": claim.paper_id,
                "edge_id": str(uuid.uuid4()),
            },
            "add_claim",
        )

    async def get_claims_for_paper(self, paper_id: str) -> list[dict[str, Any]]:
        """Return all claims belonging to a paper."""
        query = """
        MATCH (p:Paper {id: $paper_id})-[:CONTAINS]->(c:Claim)
        RETURN c
        ORDER BY c.created_at
        """
        return await self._read_nodes(query, {"paper_id": paper_id}, "c")

    async def get_all_claims(self) -> list[dict[str, Any]]:
        """Return every Claim node in the graph."""
        query = "MATCH (c:Claim) RETURN c ORDER BY c.created_at"
        return await self._read_nodes(query, {}, "c")

    async def get_claims_excluding_paper(self, paper_id: str) -> list[dict[str, Any]]:
        """Return all claims that do NOT belong to the given paper."""
        query = """
        MATCH (c:Claim) WHERE c.paper_id <> $paper_id
        RETURN c ORDER BY c.created_at
        """
        return await self._read_nodes(query, {"paper_id": paper_id}, "c")

    async def get_paper_titles(self) -> dict[str, str]:
        """Return paper id to title for every Paper node."""
        query = """
        MATCH (p:Paper)
        RETURN p.id AS id, p.title AS title
        """
        async with self._session() as session:
            result = await session.run(query, {})
            return {r["id"]: r["title"] or "" async for r in result}

    async def get_claims_for_verification(self) -> list[dict[str, Any]]:
        """Return all claims with embeddings and paper titles for verification.

        Only returns claims that have a non-empty embedding vector.
        Excludes source_chunk_text and section to keep the payload lean.
        """
        query = """
        MATCH (p:Paper)-[:CONTAINS]->(c:Claim)
        WHERE c.embedding IS NOT NULL AND size(c.embedding) > 0
        RETURN c.id        AS id,
               c.text      AS text,
               c.type      AS type,
               c.paper_id  AS paper_id,
               c.embedding AS embedding,
               p.title     AS paper_title
        """
        async with self._session() as session:
            result = await session.run(query, {})
            return [dict(r) async for r in result]

    async def get_review_data(self) -> dict[str, Any]:
        """Gather all data needed to generate a literature review.

        Returns: papers, concept clusters (≥2 claims), contradiction pairs, open questions.
        """
        papers_query = """
        MATCH (p:Paper) WHERE p.status = 'complete'
        RETURN p.id AS id, p.title AS title, p.authors AS authors,
               p.year AS year, p.abstract AS abstract
        ORDER BY coalesce(p.year, 9999) ASC
        """

        concepts_query = """
        MATCH (concept:Concept)<-[:RELATES_TO]-(claim:Claim)<-[:CONTAINS]-(paper:Paper)
        WITH concept.name AS concept_name,
             count(DISTINCT claim) AS claim_count,
             collect(DISTINCT {
                 text: claim.text,
                 paper_title: paper.title,
                 paper_year: paper.year,
                 authors: paper.authors,
                 claim_type: claim.type
             }) AS all_claims
        WHERE claim_count >= 2
        WITH concept_name, claim_count, all_claims[0..6] AS claims
        RETURN concept_name AS concept, claim_count, claims
        ORDER BY claim_count DESC
        LIMIT 8
        """

        contradictions_query = """
        MATCH (c1:Claim)-[r:CONTRADICTS]->(c2:Claim)
        MATCH (p1:Paper)-[:CONTAINS]->(c1)
        MATCH (p2:Paper)-[:CONTAINS]->(c2)
        RETURN c1.text AS claim1_text,
               p1.title AS paper1_title, p1.authors AS paper1_authors, p1.year AS paper1_year,
               c2.text AS claim2_text,
               p2.title AS paper2_title, p2.authors AS paper2_authors, p2.year AS paper2_year,
               r.reasoning AS reasoning
        LIMIT 5
        """

        questions_query = """
        MATCH (q:OpenQuestion) WHERE q.status = 'open'
        RETURN q.question AS question, q.novelty_score AS novelty_score
        ORDER BY q.novelty_score DESC
        LIMIT 8
        """

        async with self._session() as session:
            papers_r = await session.run(papers_query, {})
            papers = [dict(r) async for r in papers_r]

            concepts_r = await session.run(concepts_query, {})
            concepts = [dict(r) async for r in concepts_r]

            contradictions_r = await session.run(contradictions_query, {})
            contradictions = [dict(r) async for r in contradictions_r]

            questions_r = await session.run(questions_query, {})
            questions = [dict(r) async for r in questions_r]

        return {
            "papers": papers,
            "concepts": concepts,
            "contradictions": contradictions,
            "questions": questions,
        }

    async def get_path_between(
        self, from_id: str, to_id: str
    ) -> dict[str, Any] | None:
        """Find shortest path between two nodes (up to 6 hops, any relationship type).

        Returns None if no path exists within 6 hops or if either node is missing.
        """
        query = """
        MATCH (start {id: $from_id}), (end {id: $to_id})
        MATCH path = shortestPath((start)-[*..6]-(end))
        WITH path,
             [n IN nodes(path) | {
                 id: n.id,
                 label: head(labels(n)),
                 text: coalesce(n.text, n.name, n.title, n.question, n.id),
                 paper_id: n.paper_id,
                 type: n.type
             }] AS path_nodes,
             [r IN relationships(path) | {
                 id: r.id,
                 edge_type: type(r),
                 strength: r.strength,
                 reasoning: r.reasoning
             }] AS path_edges
        RETURN path_nodes, path_edges, length(path) AS path_length
        ORDER BY path_length ASC
        LIMIT 1
        """
        async with self._session() as session:
            result = await session.run(query, {"from_id": from_id, "to_id": to_id})
            record = await result.single()
            if not record:
                return None
            return {
                "nodes": list(record["path_nodes"]),
                "edges": list(record["path_edges"]),
                "path_length": record["path_length"],
            }

    # ------------------------------------------------------------------
    # Edge (Relationship) CRUD
    # ------------------------------------------------------------------

    async def add_edge(self, edge: Edge) -> bool | None:
        """Create a typed relationship between two claims.

        Returns True if the edge was newly created, False if it already existed,
        and None if nothing was written because a claim id matched no node.
        """
        rel_type = EDGE_TYPE_TO_NEO4J.get(edge.type)
        if not rel_type:
            raise GraphWriteError(f"Unknown edge type: {edge.type}")

        query = f"""
        MATCH (src:Claim {{id: $src_id}})
        MATCH (tgt:Claim {{id: $tgt_id}})
        MERGE (src)-[r:{rel_type} {{id: $edge_id}}]->(tgt)
        ON CREATE SET r += $props, r._created = true
        ON MATCH SET
            r.source_claim_id = $src_id,
            r.target_claim_id = $tgt_id,
            r.type = $edge_type,
            r.strength = $strength,
            r.reasoning = $reasoning,
            r.check_reason = $check_reason,
            r._created = false
        RETURN r._created AS created
        """
        props = edge_to_props(edge)
        async with self._session() as session:
            result = await session.run(
                query,
                {
                    "src_id": edge.source_claim_id,
                    "tgt_id": edge.target_claim_id,
                    "edge_id": edge.id,
                    "props": props,
                    "edge_type": edge.type,
                    "strength": edge.strength,
                    "reasoning": edge.reasoning,
                    "check_reason": edge.check_reason,
                },
            )
            record = await result.single()

        if record is None:
            logger.warning(
                "Edge not written: source or target claim not found",
                extra={
                    "edge_id": edge.id,
                    "source_claim_id": edge.source_claim_id,
                    "target_claim_id": edge.target_claim_id,
                },
            )
            return None
        created = bool(record["created"])

        logger.info(
            "Edge written",
            extra={
                "edge_id": edge.id,
                "type": edge.type,
                "is_new": created,
            },
        )
        return created

    async def get_edge_with_claims(
        self, edge_id: str
    ) -> dict[str, Any] | None:
        """Fetch a relationship and both connected claims with their papers.

        Returns a dict with keys: edge, source_claim, target_claim,
        source_paper, target_paper. Returns None if the edge is not found.
        """
        query = """
        MATCH (src:Claim)-[r {id: $edge_id}]->(tgt:Claim)
        MATCH (p1:Paper)-[:CONTAINS]->(src)
        MATCH (p2:Paper)-[:CONTAINS]->(tgt)
        RETURN
            r.id           AS edge_id,
            r.type         AS edge_type,
            r.strength     AS edge_strength,
            r.reasoning    AS edge_reasoning,
            r.created_at   AS edge_created_at,
            src.id         AS src_id,
            src.text       AS src_text,
            src.type       AS src_type,
            src.confidence AS src_confidence,
            src.section    AS src_section,
            src.source_chunk_text AS src_chunk,
            src.paper_id   AS src_paper_id,
            tgt.id         AS tgt_id,
            tgt.text       AS tgt_text,
            tgt.type       AS tgt_type,
            tgt.confidence AS tgt_confidence,
            tgt.section    AS tgt_section,
            tgt.source_chunk_text AS tgt_chunk,
            tgt.paper_id   AS tgt_paper_id,
            p1.id          AS src_paper_id_full,
            p1.title       AS src_paper_title,
            p1.authors     AS src_paper_authors,
            p1.year        AS src_paper_year,
            p2.id          AS tgt_paper_id_full,
            p2.title       AS tgt_paper_title,
            p2.authors     AS tgt_paper_authors,
            p2.year        AS tgt_paper_year
        """
        async with self._session() as session:
            result = await session.run(query, {"edge_id": edge_id})
            record = await result.single()
            if not record:
                return None

            data = dict(record)
            return {
                "edge": {
                    "id": data["edge_id"],
                    "type": data["edge_type"],
                    "strength": data["edge_strength"] or 0.0,
                    "reasoning": data["edge_reasoning"] or "",
                    "created_at": data["edge_created_at"],
                },
                "source_claim": {
                    "id": data["src_id"],
                    "text": data["src_text"],
                    "type": data["src_type"],
                    "confidence": data["src_confidence"] or 0.0,
                    "section": data["src_section"],
                    "source_chunk_text": data["src_chunk"] or "",
                    "paper_id": data["src_paper_id"],
                },
                "target_claim": {
                    "id": data["tgt_id"],
                    "text": data["tgt_text"],
                    "type": data["tgt_type"],
                    "confidence": data["tgt_confidence"] or 0.0,
                    "section": data["tgt_section"],
                    "source_chunk_text": data["tgt_chunk"] or "",
                    "paper_id": data["tgt_paper_id"],
                },
                "source_paper": {
                    "id": data["src_paper_id_full"],
                    "title": data["src_paper_title"],
                    "authors": data["src_paper_authors"] or [],
                    "year": data["src_paper_year"],
                },
                "target_paper": {
                    "id": data["tgt_paper_id_full"],
                    "title": data["tgt_paper_title"],
                    "authors": data["tgt_paper_authors"] or [],
                    "year": data["tgt_paper_year"],
                },
            }

    async def get_claim_consensus_context(
        self, claim_id: str
    ) -> dict[str, Any] | None:
        """Fetch a claim, its paper, and all semantic edges with connected claims.

        Used by ConsensusExplainerAgent to build its prompt.
        Returns None if the claim is not found.
        """
        # Query 1: get the claim and its paper
        claim_query = """
        MATCH (c:Claim {id: $claim_id})
        OPTIONAL MATCH (p:Paper)-[:CONTAINS]->(c)
        RETURN c.id AS id, c.text AS text, c.type AS type,
               c.confidence AS confidence, c.section AS section,
               p.title AS paper_title
        """
        # Query 2: get all semantic edges in both directions with connected claims/papers
        edges_query = """
        MATCH (c:Claim {id: $claim_id})-[r]->(other:Claim)
        WHERE type(r) IN ['SUPPORTS','CONTRADICTS','EXTENDS','REPLICATES','REFINES']
        OPTIONAL MATCH (op:Paper)-[:CONTAINS]->(other)
        RETURN type(r) AS edge_type, r.strength AS strength,
               r.reasoning AS reasoning, other.text AS other_claim_text,
               coalesce(op.title, 'Unknown paper') AS other_paper_title,
               'outgoing' AS direction
        UNION ALL
        MATCH (other:Claim)-[r]->(c:Claim {id: $claim_id})
        WHERE type(r) IN ['SUPPORTS','CONTRADICTS','EXTENDS','REPLICATES','REFINES']
        OPTIONAL MATCH (op:Paper)-[:CONTAINS]->(other)
        RETURN type(r) AS edge_type, r.strength AS strength,
               r.reasoning AS reasoning, other.text AS other_claim_text,
               coalesce(op.title, 'Unknown paper') AS other_paper_title,
               'incoming' AS direction
        """
        async with self._session() as session:
            claim_result = await session.run(claim_query, {"claim_id": claim_id})
            claim_record = await claim_result.single()
            if not claim_record:
                return None

            edges_result = await session.run(edges_query, {"claim_id": claim_id})
            edge_records = [dict(r) async for r in edges_result]

        return {
            "claim": {
                "id": claim_record["id"],
                "text": claim_record["text"],
                "type": claim_record["type"],
                "confidence": claim_record["confidence"],
                "section": claim_record["section"],
                "paper_title": claim_record["paper_title"] or "Unknown paper",
            },
            "semantic_edges": edge_records,
        }

    async def update_edge(self, edge: Edge) -> None:
        """Update an existing edge's properties (re-scoring)."""
        rel_type = EDGE_TYPE_TO_NEO4J.get(edge.type)
        if not rel_type:
            raise GraphWriteError(f"Unknown edge type: {edge.type}")

        query = f"""
        MATCH (src:Claim {{id: $src_id}})-[r:{rel_type} {{id: $edge_id}}]->(tgt:Claim {{id: $tgt_id}})
        SET
            r.source_claim_id = $src_id,
            r.target_claim_id = $tgt_id,
            r.type = $edge_type,
            r.strength = $strength,
            r.reasoning = $reasoning,
            r.check_reason = $check_reason
        """
        await self._write(
            query,
            {
                "src_id": edge.source_claim_id,
                "tgt_id": edge.target_claim_id,
                "edge_id": edge.id,
                "edge_type": edge.type,
                "strength": edge.strength,
                "reasoning": edge.reasoning,
                "check_reason": edge.check_reason,
            },
            "update_edge",
        )

    async def get_edges_for_claim(self, claim_id: str) -> list[dict[str, Any]]:
        """Return all edges where the given claim is source or target."""
        query = """
        MATCH (c:Claim {id: $claim_id})-[r]->(other:Claim)
        RETURN r, type(r) AS rel_type, c.id AS source_id, other.id AS target_id
        UNION
        MATCH (other:Claim)-[r]->(c:Claim {id: $claim_id})
        RETURN r, type(r) AS rel_type, other.id AS source_id, c.id AS target_id
        """
        async with self._session() as session:
            result = await session.run(query, {"claim_id": claim_id})
            records = [record async for record in result]

        return [
            {
                **dict(record["r"]),
                "rel_type": record["rel_type"],
                "source_claim_id": record["source_id"],
                "target_claim_id": record["target_id"],
            }
            for record in records
        ]

    # ------------------------------------------------------------------
    # Concept CRUD
    # ------------------------------------------------------------------

    async def add_concept(self, concept: Concept) -> None:
        """Create or merge a Concept node."""
        query = """
        MERGE (c:Concept {id: $id})
        SET c += $props
        """
        props = concept_to_props(concept)
        await self._write(query, {"id": concept.id, "props": props}, "add_concept")

    async def link_claim_to_concept(self, claim_id: str, concept_id: str) -> None:
        """Create a RELATES_TO edge from Claim to Concept."""
        query = """
        MATCH (cl:Claim {id: $claim_id})
        MATCH (co:Concept {id: $concept_id})
        MERGE (cl)-[r:RELATES_TO]->(co)
        ON CREATE SET r.id = $edge_id
        """
        await self._write(
            query,
            {
                "claim_id": claim_id,
                "concept_id": concept_id,
                "edge_id": str(uuid.uuid4()),
            },
            "link_claim_concept",
        )

    # ------------------------------------------------------------------
    # OpenQuestion CRUD
    # ------------------------------------------------------------------

    async def upsert_question(self, question: OpenQuestion) -> None:
        """Create or update an OpenQuestion node and link to related claims."""
        query = """
        MERGE (q:OpenQuestion {id: $id})
        SET q += $props
        """
        props = question_to_props(question)
        await self._write(query, {"id": question.id, "props": props}, "upsert_question")

        for claim_id in question.related_claim_ids:
            link_query = """
            MATCH (q:OpenQuestion {id: $question_id})
            MATCH (c:Claim {id: $claim_id})
            MERGE (q)-[r:GAPS]->(c)
            ON CREATE SET r.id = $edge_id
            """
            await self._write(
                link_query,
                {
                    "question_id": question.id,
                    "claim_id": claim_id,
                    "edge_id": str(uuid.uuid4()),
                },
                "link_question_to_claim",
            )

    async def resolve_question(self, question_id: str) -> None:
        """Mark an OpenQuestion as resolved."""
        query = """
        MATCH (q:OpenQuestion {id: $id})
        SET q.status = 'resolved'
        """
        await self._write(query, {"id": question_id}, "resolve_question")

    async def get_open_questions(self) -> list[dict[str, Any]]:
        """Return all OpenQuestion nodes that are not resolved."""
        query = """
        MATCH (q:OpenQuestion)
        WHERE q.status <> 'resolved'
        RETURN q ORDER BY q.novelty_score DESC
        """
        return await self._read_nodes(query, {}, "q")

    # ------------------------------------------------------------------
    # Full graph snapshot (for initial frontend load)
    # ------------------------------------------------------------------

    async def get_full_graph(self) -> dict[str, Any]:
        """Return the entire graph as nodes + edges for GET /graph."""
        nodes_query = """
        MATCH (n)
        RETURN n, labels(n)[0] AS label
        """
        edges_query = """
        MATCH (a)-[r]->(b)
        RETURN a.id AS source, b.id AS target, type(r) AS rel_type,
               properties(r) AS props
        """
        async with self._session() as session:
            nodes_result = await session.run(nodes_query)
            node_records = [record async for record in nodes_result]

            edges_result = await session.run(edges_query)
            edge_records = [record async for record in edges_result]

        nodes = [
            {"label": record["label"], **browser_props(dict(record["n"]))}
            for record in node_records
        ]
        edges: list[dict[str, Any]] = []
        for record in edge_records:
            props = dict(record["props"])
            rel_type = record["rel_type"]
            source = record["source"]
            target = record["target"]
            edge_id = props.get("id") or f"{source}:{rel_type}:{target}"
            edges.append(
                {
                    "id": edge_id,
                    "source": source,
                    "target": target,
                    "rel_type": rel_type,
                    "type": props.get("type", rel_type.lower()),
                    **props,
                }
            )

        return {"nodes": nodes, "edges": edges}

    # ------------------------------------------------------------------
    # Contradiction clusters (for D3.js tension highlights)
    # ------------------------------------------------------------------

    async def get_contradiction_clusters(self) -> list[dict[str, Any]]:
        """Return claims with the most contradiction edges."""
        query = """
        MATCH (c1:Claim)-[r:CONTRADICTS]-(c2:Claim)
        RETURN c1.id AS claim_id, count(r) AS tension_score
        ORDER BY tension_score DESC
        LIMIT 20
        """
        async with self._session() as session:
            result = await session.run(query)
            return [dict(record) async for record in result]

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    async def count_nodes(self) -> int:
        """Return the number of nodes in the configured database."""
        async with self._session() as session:
            result = await session.run("MATCH (n) RETURN count(n) AS n")
            record = await result.single()
        return int(record["n"]) if record else 0

    async def clear_all(self) -> dict[str, int]:
        """Delete every node and relationship. Used by scripts/db_clear.py."""
        async with self._session() as session:
            result = await session.run("MATCH (n) DETACH DELETE n")
            summary = await result.consume()
        return {
            "nodes_deleted": summary.counters.nodes_deleted,
            "relationships_deleted": summary.counters.relationships_deleted,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _write(
        self, query: str, params: dict[str, Any], operation: str
    ) -> None:
        """Execute a write query with error handling."""
        try:
            async with self._session() as session:
                await session.run(query, params)
        except Exception as exc:
            logger.error(
                f"Graph write failed: {operation}",
                extra={"operation": operation, "error": str(exc)},
            )
            raise GraphWriteError(f"{operation} failed: {exc}") from exc

    async def _read_nodes(
        self, query: str, params: dict[str, Any], node_var: str
    ) -> list[dict[str, Any]]:
        """Execute a read query and return a list of node property dicts."""
        async with self._session() as session:
            result = await session.run(query, params)
            records = [record async for record in result]
        return [dict(record[node_var]) for record in records]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _required_env(name: str) -> str:
    """Read a required environment variable or raise."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value
