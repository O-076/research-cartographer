"""Central configuration for Research Cartographer.

One frozen ``Settings`` object holds every threshold, limit, API version and
deployment name the code uses. Each field defaults to the value that was
hard-coded before this module existed.

Every field can be overridden by an environment variable named ``RC_`` plus
the upper-case field name (for example ``RC_COMPARATOR_SIMILARITY_THRESHOLD``).
A few fields also accept a legacy variable name, listed in ``_LEGACY_ENV``;
the ``RC_`` name wins when both are set.

Read settings through ``get_settings()`` at call time, never at import time:
``src/api/main.py`` loads ``.env`` inside the app lifespan, after imports.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

ENV_PREFIX = "RC_"

# Agent roles that map to a per-role chat deployment.
ROLES: tuple[str, ...] = (
    "extractor", "comparator", "verifier", "gap", "report", "classifier"
)

# Claim kinds the classifier assigns (src/agents/claim_classifier.py).
CLAIM_KINDS: tuple[str, ...] = ("finding", "design_choice", "trivia", "background")

# Fields that also read a variable without the RC_ prefix.
_LEGACY_ENV: dict[str, str] = {
    "azure_openai_endpoint": "AZURE_OPENAI_ENDPOINT",
    "azure_openai_deployment": "AZURE_OPENAI_DEPLOYMENT",
    "azure_openai_embedding_deployment": "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
    "neo4j_database": "NEO4J_DATABASE",
}

# Per-role reasoning effort fields, one per role.
_ROLE_EFFORT_FIELDS: frozenset[str] = frozenset(f"reasoning_effort_{role}" for role in ROLES)

# Fields left out of the run manifest.
_MANIFEST_EXCLUDE: frozenset[str] = frozenset({"azure_openai_endpoint"})


class Settings(BaseModel):
    """Immutable application settings."""

    # protected_namespaces=() allows the model_<role> field names.
    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    # Comparator (src/agents/comparator.py)
    comparator_similarity_threshold: float = 0.35
    comparator_pairs_per_call: int = 10
    comparator_max_calls: int = 500
    comparator_min_edge_strength: float = 0.15
    comparator_concurrency: int = 15
    # Per new claim, the k most similar claims from other papers.
    comparator_top_k: int = 5
    # Comparator max_completion_tokens: tokens_per_pair * batch size + base.
    comparator_tokens_per_pair: int = 40
    # Unset means an effort-dependent default; see comparator_tokens_base_effective().
    comparator_tokens_base: int | None = None
    # max_completion_tokens of the single-pair contradiction check. Unset means
    # an effort-dependent default; see contradiction_check_max_tokens_effective().
    contradiction_check_max_tokens: int | None = None
    # False writes CONTRADICTS edges without the single-pair check.
    contradiction_check_enabled: bool = True

    # Claim verifier (src/agents/claim_verifier.py)
    verifier_similarity_threshold: float = 0.40
    verifier_top_k: int = 15

    # Extractor (src/agents/extractor.py)
    extractor_chunks_per_call: int = 6
    # max_completion_tokens of the one retry after a truncated extraction
    # reply, and of each half when the retry is truncated too.
    extractor_retry_max_tokens: int = 12000
    # True skips claims whose quote is not found in the chunk text.
    drop_unverified_claims: bool = False

    # Claim kind classifier (src/agents/claim_classifier.py)
    classifier_claims_per_call: int = 25
    classifier_max_tokens: int = 4000
    # Comma-separated claim kinds that candidate selection and the Gap
    # Finder use; claims of other kinds are stored but never compared.
    # Only trivia is excluded by default (docs/DECISIONS.md, section 10).
    compare_kinds: str = "finding,design_choice,background"

    # Concept merging (src/graph/concept_merge.py): concepts of one paper
    # whose embeddings have cosine similarity at or above this value merge.
    concept_merge_threshold: float = 0.92

    # Gap finder (src/agents/gap_finder.py)
    gap_claims_per_call: int = 30
    gap_min_novelty_score: float = 0.0
    # "on_demand": the Gap Finder runs only through POST /gaps/run or
    # scripts/run_gaps.py; "per_upload": after every paper, as before.
    gap_finder_mode: Literal["on_demand", "per_upload"] = "on_demand"

    # Embeddings: texts per request in BaseAgent.get_embeddings_batch
    embed_batch_size: int = 64

    # PDF chunking (src/ingestion/pdf_parser.py)
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    # Claim sections (src/ingestion/sections.py): a paper keeps the model's
    # section labels unless it has at least this many numbered top-level
    # headings, the first numbered 1.
    section_min_headings: int = 3

    # Azure OpenAI
    azure_openai_endpoint: str | None = None
    azure_openai_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None
    chat_api_version: str = "2024-12-01-preview"
    embeddings_api_version: str = "2024-06-01"
    reasoning_effort: str | None = None
    # Per-role reasoning effort; a set value overrides reasoning_effort, and
    # None or "" means use reasoning_effort. See effort_for().
    reasoning_effort_extractor: str | None = None
    reasoning_effort_comparator: str | None = "low"
    reasoning_effort_verifier: str | None = None
    reasoning_effort_gap: str | None = None
    reasoning_effort_report: str | None = None
    reasoning_effort_classifier: str | None = "low"

    # Per-role chat deployments; each falls back to azure_openai_deployment.
    model_extractor: str | None = None
    model_comparator: str | None = None
    model_verifier: str | None = None
    model_gap: str | None = None
    model_report: str | None = None
    model_classifier: str | None = None

    # Foundry IQ: active only when enabled and all three AZURE_FOUNDRY_IQ_*
    # variables are set. Off or unconfigured means no upload and no queries.
    foundry_enabled: bool = True

    # Neo4j: unset means the driver default database.
    neo4j_database: str | None = None
    # True turns a +s URI into the plain scheme with encrypted=True and the
    # certifi CA bundle, for hosts whose OS store cannot verify Aura.
    neo4j_use_certifi: bool = False

    # Run ledger
    run_label: str | None = None
    runs_dir: str = "runs"
    # Spend cap in USD for one run (process). Unset means no cap. Checked
    # before every chat and embedding request against the ledger total.
    max_run_usd: float | None = None

    # Response cache (src/core/llm_cache.py). Off in the app by default; the
    # dev scripts turn it on. A relative directory is under the project root.
    llm_cache: bool = False
    llm_cache_dir: str = ".cache/llm"

    @field_validator("azure_openai_endpoint")
    @classmethod
    def _strip_trailing_slash(cls, value: str | None) -> str | None:
        return value.rstrip("/") if value else value

    @field_validator("compare_kinds")
    @classmethod
    def _known_kinds(cls, value: str) -> str:
        unknown = sorted(set(_split_kinds(value)) - set(CLAIM_KINDS))
        if unknown:
            raise ValueError(f"Unknown claim kinds in compare_kinds: {', '.join(unknown)}")
        return value

    def compare_kind_set(self) -> frozenset[str]:
        """Return the claim kinds that are compared, from ``compare_kinds``."""
        return frozenset(_split_kinds(self.compare_kinds))

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``RC_`` variables plus the legacy names."""
        env = os.environ if environ is None else environ
        values: dict[str, Any] = {}
        for name in cls.model_fields:
            for key in (ENV_PREFIX + name.upper(), _LEGACY_ENV.get(name)):
                if key and env.get(key, "") != "":
                    values[name] = env[key]
                    break
            # An empty per-role effort means "use the global value", which
            # differs from the field default for the comparator.
            if name in _ROLE_EFFORT_FIELDS and env.get(ENV_PREFIX + name.upper()) == "":
                values[name] = ""
        return cls.model_validate(values)

    def effort_for(self, role: str) -> str | None:
        """Return the effective reasoning effort for an agent role.

        The role value wins when set; otherwise the global reasoning_effort.
        An empty role (an agent without ROLE) gets the global value.
        """
        if role and role not in ROLES:
            raise ValueError(f"Unknown agent role: {role}")
        role_value = getattr(self, f"reasoning_effort_{role}") if role else None
        return role_value or self.reasoning_effort or None

    def _comparator_reasons(self) -> bool:
        return self.effort_for("comparator") not in (None, "none")

    def comparator_tokens_base_effective(self) -> int:
        """Return comparator_tokens_base, or 4000 with comparator effort set (not none), else 50."""
        if self.comparator_tokens_base is not None:
            return self.comparator_tokens_base
        return 4000 if self._comparator_reasons() else 50

    def contradiction_check_max_tokens_effective(self) -> int:
        """Return contradiction_check_max_tokens, or 3000 with comparator effort set (not none), else 400."""
        if self.contradiction_check_max_tokens is not None:
            return self.contradiction_check_max_tokens
        return 3000 if self._comparator_reasons() else 400

    def deployment_for(self, role: str) -> str:
        """Return the chat deployment for an agent role."""
        if role and role not in ROLES:
            raise ValueError(f"Unknown agent role: {role}")
        deployment = (getattr(self, f"model_{role}") if role else None) or (
            self.azure_openai_deployment
        )
        if not deployment:
            raise RuntimeError(
                "Missing required environment variable: AZURE_OPENAI_DEPLOYMENT"
            )
        return deployment

    def manifest(self) -> dict[str, Any]:
        """Return a plain dict of non-secret settings for the run manifest."""
        data = self.model_dump(exclude=set(_MANIFEST_EXCLUDE))
        data["resolved_deployments"] = {
            role: getattr(self, f"model_{role}") or self.azure_openai_deployment
            for role in ROLES
        }
        data["resolved_reasoning_effort"] = {role: self.effort_for(role) for role in ROLES}
        data["resolved_comparator_tokens"] = {
            "comparator_tokens_base": self.comparator_tokens_base_effective(),
            "contradiction_check_max_tokens": self.contradiction_check_max_tokens_effective(),
        }
        return data


def _split_kinds(value: str) -> list[str]:
    return [part.strip().lower() for part in value.split(",") if part.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read from the environment once."""
    return Settings.from_env()
