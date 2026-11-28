"""Merge near-duplicate concepts of one paper before they are written.

Two concepts merge when their normalized names match (case, punctuation and
one trailing plural "s" ignored) or when their embeddings have cosine
similarity at or above ``Settings.concept_merge_threshold``. Merging is
transitive. A merged group keeps its most frequent surface name (ties go to
the name seen first) and that name's embedding; its id comes from the
normalized kept name, so the same concept from another paper reaches the
same Concept node through MERGE on the id.

No Cypher here: the Cartographer writes the merged concepts through
``GraphManager``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.agents.base_agent import BaseAgent
from src.graph.schema import Claim, Concept

_APOSTROPHES = re.compile(r"['’]")
_PUNCTUATION = re.compile(r"[^\w\s]|_")
_SPACES = re.compile(r"\s+")


def normalize_concept(name: str) -> str:
    """Lower-case, drop punctuation, collapse spaces and one trailing plural "s".

    The "s" is dropped only from names longer than 3 characters that do not
    end in "ss", so "Transformers" and "transformer" match while "loss" and
    "gas" stay as they are.
    """
    text = _APOSTROPHES.sub("", name.lower())
    text = _SPACES.sub(" ", _PUNCTUATION.sub(" ", text)).strip()
    if len(text) > 3 and text.endswith("s") and not text.endswith("ss"):
        text = text[:-1]
    return text


def concept_id(name: str) -> str:
    """Return the Concept node id for a concept name."""
    return "concept_" + normalize_concept(name).replace(" ", "_")


@dataclass(frozen=True, slots=True)
class MergeGroup:
    """One concept after merging and the distinct surface names it came from."""

    concept: Concept
    # (surface name, occurrences in the paper, embedding), in first-seen order.
    members: list[tuple[str, int, list[float]]] = field(default_factory=list)

    @property
    def merged(self) -> bool:
        return len(self.members) > 1


@dataclass(frozen=True, slots=True)
class MergeResult:
    items: list[tuple[Claim, list[Concept]]]
    groups: list[MergeGroup]

    @property
    def concepts_before(self) -> int:
        return sum(len(g.members) for g in self.groups)

    @property
    def concepts_after(self) -> int:
        return len(self.groups)

    @property
    def merged_groups(self) -> list[MergeGroup]:
        return [g for g in self.groups if g.merged]


def merge_concepts(
    items: list[tuple[Claim, list[Concept]]], threshold: float
) -> MergeResult:
    """Merge the concepts of one paper's (claim, concepts) items.

    Returns the items with each claim's concepts replaced by the merged
    concepts (no duplicates per claim, first-seen order) and one group per
    merged concept. Concepts whose normalized name is empty are dropped.
    """
    # Distinct surface names: occurrences, first-seen index, first non-empty embedding.
    counts: dict[str, int] = {}
    embeddings: dict[str, list[float]] = {}
    for _, concepts in items:
        for concept in concepts:
            name = concept.name.strip()
            if not normalize_concept(name):
                continue
            counts[name] = counts.get(name, 0) + 1
            if concept.embedding and not embeddings.get(name):
                embeddings[name] = list(concept.embedding)
            embeddings.setdefault(name, [])
    names = list(counts)

    parent = list(range(len(names)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[max(root_i, root_j)] = min(root_i, root_j)

    by_key: dict[str, int] = {}
    for index, name in enumerate(names):
        key = normalize_concept(name)
        if key in by_key:
            union(by_key[key], index)
        else:
            by_key[key] = index
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            vec_i, vec_j = embeddings[names[i]], embeddings[names[j]]
            if vec_i and vec_j and BaseAgent.cosine_similarity(vec_i, vec_j) >= threshold:
                union(i, j)

    members_by_root: dict[int, list[int]] = {}
    for index in range(len(names)):
        members_by_root.setdefault(find(index), []).append(index)

    groups: list[MergeGroup] = []
    concept_for_name: dict[str, Concept] = {}
    for indexes in members_by_root.values():
        kept = names[max(indexes, key=lambda i: (counts[names[i]], -i))]
        embedding = embeddings[kept] or next(
            (embeddings[names[i]] for i in indexes if embeddings[names[i]]), []
        )
        concept = Concept(id=concept_id(kept), name=kept, embedding=embedding)
        members = [(names[i], counts[names[i]], embeddings[names[i]]) for i in indexes]
        groups.append(MergeGroup(concept=concept, members=members))
        for i in indexes:
            concept_for_name[names[i]] = concept

    merged_items: list[tuple[Claim, list[Concept]]] = []
    for claim, concepts in items:
        seen: set[str] = set()
        merged: list[Concept] = []
        for concept in concepts:
            target = concept_for_name.get(concept.name.strip())
            if target is None or target.id in seen:
                continue
            seen.add(target.id)
            merged.append(target)
        merged_items.append((claim, merged))
    return MergeResult(items=merged_items, groups=groups)
