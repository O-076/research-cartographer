"""Pydantic request/response models for the Research Cartographer API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# REST response models
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    """Returned by POST /upload after a PDF is accepted."""

    paper_id: str
    status: str = "queued"


class PaperStatusResponse(BaseModel):
    """Returned by GET /paper/{paper_id}/status."""

    paper_id: str
    status: str
    progress_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Estimated pipeline progress percentage.",
    )


class GraphResponse(BaseModel):
    """Returned by GET /graph — the full snapshot of the knowledge graph."""

    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    questions: list[dict[str, Any]] = Field(default_factory=list)


class EdgeDetailResponse(BaseModel):
    """Returned by GET /edge/{edge_id}."""

    edge: dict[str, Any]
    source_claim: dict[str, Any]
    target_claim: dict[str, Any]
    source_paper: dict[str, Any]
    target_paper: dict[str, Any]


class ConsensusExplainResponse(BaseModel):
    """Returned by GET /claim/{claim_id}/consensus/explain."""

    claim_id: str
    explanation: str
    consensus_pct: int | None = None


class VerificationResultItem(BaseModel):
    """A single claim result from GET /verify."""

    claim_id: str
    claim_text: str
    paper_title: str
    relation: str        # "supports" | "contradicts" | "neutral"
    reason: str
    similarity_score: float


class VerificationResponse(BaseModel):
    """Returned by GET /verify."""

    statement: str
    supports: list[VerificationResultItem]
    contradicts: list[VerificationResultItem]
    neutral: list[VerificationResultItem]
    total_claims_checked: int


class TracePathNode(BaseModel):
    """A single node in a traced path."""

    id: str
    label: str           # "Paper", "Claim", "Concept", "OpenQuestion"
    text: str
    paper_id: str | None = None
    type: str | None = None


class TracePathEdge(BaseModel):
    """A single relationship in a traced path."""

    id: str | None = None
    edge_type: str       # "SUPPORTS", "CONTRADICTS", "EXTENDS", etc.
    strength: float | None = None
    reasoning: str | None = None


class TraceResponse(BaseModel):
    """Returned by GET /trace."""

    from_id: str
    to_id: str
    path_nodes: list[TracePathNode]
    path_edges: list[TracePathEdge]
    path_length: int
    narrative: str


class ReviewSection(BaseModel):
    """A single section in the literature review."""
    heading: str
    content: str


class LiteratureReviewData(BaseModel):
    """The structured review document."""
    title: str
    abstract: str
    sections: list[ReviewSection]
    references: list[str]


class LiteratureReviewResponse(BaseModel):
    """Returned by POST /generate/review."""
    review: LiteratureReviewData
    paper_count: int


class ErrorResponse(BaseModel):
    """Body of HTTP 502 (unusable LLM reply) and 503 (spend cap reached) responses."""

    error: str


class GapRunResponse(BaseModel):
    """Response for POST /gaps/run."""

    claims: int  # claims given to the Gap Finder (kinds in RC_COMPARE_KINDS)
    questions: int  # open questions written


class ReviewDownloadRequest(BaseModel):
    """Body for POST /generate/review/docx."""
    review: dict[str, Any]


# ---------------------------------------------------------------------------
# WebSocket delta event models
# ---------------------------------------------------------------------------

class NodeData(BaseModel):
    """Payload for node_added WebSocket events."""

    id: str
    label: str  # "Paper", "Claim", "Concept", "OpenQuestion"
    paper_id: str | None = None
    text: str | None = None
    type: str | None = None
    confidence: float | None = None
    section: str | None = None
    kind: str | None = None
    title: str | None = None
    authors: list[str] | None = None
    year: int | None = None
    abstract: str | None = None
    status: str | None = None


class EdgeData(BaseModel):
    """Payload for edge_added / edge_updated WebSocket events."""

    id: str
    source: str
    target: str
    rel_type: str
    strength: float = 0.0
    reasoning: str = ""


class QuestionData(BaseModel):
    """Payload for question_added WebSocket events."""

    id: str
    question: str
    novelty_score: float = 0.0
    related_claim_ids: list[str] = Field(default_factory=list)
    web_evidence: str = ""
    status: str = "open"
    novelty_basis: str = ""


class DeltaEvent(BaseModel):
    """Generic wrapper for any WebSocket delta event."""

    type: str
    data: dict[str, Any]
    timestamp: str


# ---------------------------------------------------------------------------
# Pipeline status → progress mapping
# ---------------------------------------------------------------------------

PIPELINE_PROGRESS: dict[str, float] = {
    "queued": 0.0,
    "extracting": 15.0,
    "claims_ready": 35.0,
    "comparing": 50.0,
    "edges_ready": 70.0,
    "gap_finding": 85.0,
    "complete": 100.0,
    "error": 0.0,
}
