"""Concept merging by normalized name and embedding similarity (hand-made 3-d embeddings)."""

import asyncio
import json
import logging

from src.agents import cartographer as cartographer_module
from src.agents.cartographer import CartographerAgent
from src.graph.concept_merge import concept_id, merge_concepts, normalize_concept
from src.graph.delta_emitter import DeltaEmitter
from src.graph.schema import Claim, Concept
from src.ingestion.pdf_parser import PaperChunk, ParsedPaper
from tests.fakes import chat_response, fake

X, NEAR_X, Y, Z = [1.0, 0.0, 0.0], [0.95, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


def _c(name: str, vector: list[float]) -> Concept:
    return Concept(id=concept_id(name), name=name, embedding=vector)


def test_normalize_ignores_case_punctuation_and_one_trailing_s():
    assert normalize_concept("Transformers") == normalize_concept("transformer") == "transformer"
    assert normalize_concept("Self-Attention!") == "self attention"
    assert normalize_concept("  Graph   Networks ") == "graph network"
    assert normalize_concept("Loss") == "loss"
    assert normalize_concept("gas") == "gas"
    assert concept_id("Self-Attention Layers") == "concept_self_attention_layer"


def test_name_and_embedding_merges_keep_the_most_frequent_name():
    items = [
        (Claim(id="1"), [_c("Transformers", X), _c("Sparse Routing", Y)]),
        (Claim(id="2"), [_c("transformer", X), _c("Token Routing", [0.0, 0.96, 0.28])]),
        (Claim(id="3"), [_c("Transformer", X), _c("Attention Model", NEAR_X)]),
        (Claim(id="4"), [_c("Transformer", X), _c("Data Mixing", Z)]),
    ]
    result = merge_concepts(items, threshold=0.92)

    by_claim = {claim.id: [c.name for c in concepts] for claim, concepts in result.items}
    # "Transformer" appears twice, more than the other surface forms.
    assert by_claim == {
        "1": ["Transformer", "Sparse Routing"],
        "2": ["Transformer", "Sparse Routing"],
        "3": ["Transformer"],  # Attention Model merged by cosine (0.978), de-duplicated
        "4": ["Transformer", "Data Mixing"],
    }
    assert (result.concepts_before, result.concepts_after) == (7, 3)
    merged = {g.concept.name: [m[0] for m in g.members] for g in result.merged_groups}
    assert merged == {
        "Transformer": ["Transformers", "transformer", "Transformer", "Attention Model"],
        "Sparse Routing": ["Sparse Routing", "Token Routing"],  # cosine 0.96, tie: first seen
    }
    transformer = result.items[0][1][0]
    assert transformer.id == "concept_transformer" and transformer.embedding == X


def test_below_threshold_and_missing_embeddings_do_not_merge():
    items = [
        (Claim(id="1"), [_c("Pruning", [1.0, 0.0, 0.0]), _c("Distillation", [])]),
        (Claim(id="2"), [_c("Quantization", [0.9, 0.43589, 0.0]), _c("Distilling", [])]),
        (Claim(id="3"), [_c("  ", X)]),
    ]
    result = merge_concepts(items, threshold=0.92)
    assert result.merged_groups == []
    assert result.concepts_after == 4
    assert result.items[2][1] == []  # empty name dropped


class _Graph:
    def __init__(self) -> None:
        self.concepts: list[Concept] = []
        self.links: list[tuple[str, str]] = []

    async def add_concept(self, concept):
        self.concepts.append(concept)

    async def link_claim_to_concept(self, claim_id, concept_id):
        self.links.append((claim_id, concept_id))

    def __getattr__(self, name):
        async def noop(*args, **kwargs):
            return [] if name.startswith("get_") else True

        return noop


class _Extractor:
    async def run(self, paper_id, chunks=None, section_map=None):
        yield Claim(id="k1", paper_id=paper_id, text="a"), [_c("Routers", Y), _c("Mixing", Z)]
        yield Claim(id="k2", paper_id=paper_id, text="b"), [_c("router", Y)]
        yield Claim(id="k3", paper_id=paper_id, text="c"), [_c("Router", Y)]

    async def close(self):
        pass


class _Passthrough:
    async def classify(self, claims, titles=None):
        return list(claims)

    async def run(self, *args, **kwargs):
        return
        yield

    async def close(self):
        pass


def test_cartographer_writes_merged_concepts_and_logs_merges(monkeypatch, caplog):
    async def parse_pdf(pdf_bytes, paper_id):
        return ParsedPaper([PaperChunk(paper_id, 0, "Some text.", "results", 2, [1])])

    monkeypatch.setattr(cartographer_module, "parse_pdf_document", parse_pdf)
    graph = _Graph()
    meta = chat_response(json.dumps({"title": "T", "authors": [], "year": 2024}))
    carto = fake(CartographerAgent)(responses=[meta], graph_manager=graph,
                                    delta_emitter=DeltaEmitter())
    carto._extractor = _Extractor()
    carto._classifier = carto._comparator = carto._gap_finder = _Passthrough()
    with caplog.at_level(logging.INFO, logger="src.agents.cartographer"):
        asyncio.run(carto.process_paper("p1", b"%PDF", title="T"))

    assert {c.id for c in graph.concepts} == {"concept_router", "concept_mixing"}
    assert graph.links == [("k1", "concept_router"), ("k1", "concept_mixing"),
                           ("k2", "concept_router"), ("k3", "concept_router")]
    (log,) = [r for r in caplog.records if r.getMessage() == "Concepts merged"]
    assert (log.paper_id, log.concepts_before, log.concepts_after) == ("p1", 4, 2)
    assert log.merges == ["Routers + router + Router -> Routers"]
