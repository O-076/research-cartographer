"""Settings defaults, RC_ overrides and manifest."""

import pytest
from pydantic import ValidationError

from src.core.config import Settings, get_settings


def test_defaults_match_previous_constants():
    s = Settings()
    assert s.comparator_similarity_threshold == 0.35
    assert s.comparator_pairs_per_call == 10
    assert s.comparator_max_calls == 500
    assert s.comparator_min_edge_strength == 0.15
    assert s.comparator_concurrency == 15
    assert s.verifier_similarity_threshold == 0.40
    assert s.verifier_top_k == 15
    assert s.extractor_chunks_per_call == 6
    assert s.gap_claims_per_call == 30
    assert s.gap_min_novelty_score == 0.0
    assert s.chunk_size_tokens == 500
    assert s.chunk_overlap_tokens == 50
    assert s.chat_api_version == "2024-12-01-preview"
    assert s.embeddings_api_version == "2024-06-01"
    assert s.neo4j_database is None
    assert s.neo4j_use_certifi is False
    assert s.reasoning_effort is None
    assert s.reasoning_effort_comparator == "low"
    assert s.comparator_tokens_base is None
    assert s.contradiction_check_max_tokens is None


def test_neo4j_use_certifi_override(monkeypatch):
    monkeypatch.setenv("RC_NEO4J_USE_CERTIFI", "true")
    get_settings.cache_clear()
    assert get_settings().neo4j_use_certifi is True


def test_settings_are_frozen():
    s = Settings()
    with pytest.raises(ValidationError):
        s.comparator_concurrency = 1


def test_rc_overrides_and_legacy_names(monkeypatch):
    monkeypatch.setenv("RC_COMPARATOR_SIMILARITY_THRESHOLD", "0.5")
    monkeypatch.setenv("RC_VERIFIER_TOP_K", "7")
    monkeypatch.setenv("RC_MODEL_GAP", "gpt-5.4-nano")
    monkeypatch.setenv("NEO4J_DATABASE", "abc123")
    s = get_settings()
    assert s.comparator_similarity_threshold == 0.5
    assert s.verifier_top_k == 7
    assert s.neo4j_database == "abc123"
    assert s.azure_openai_endpoint == "https://example.invalid"
    assert s.deployment_for("gap") == "gpt-5.4-nano"
    assert s.deployment_for("extractor") == "gpt-5.4-mini"


def test_rc_name_wins_over_legacy_name(monkeypatch):
    monkeypatch.setenv("RC_AZURE_OPENAI_DEPLOYMENT", "gpt-5.4-nano")
    assert get_settings().deployment_for("verifier") == "gpt-5.4-nano"


def test_unknown_role_rejected():
    with pytest.raises(ValueError):
        Settings(azure_openai_deployment="x").deployment_for("planner")


def test_manifest_is_plain_dict_without_endpoint():
    m = get_settings().manifest()
    assert isinstance(m, dict)
    assert "azure_openai_endpoint" not in m
    assert m["azure_openai_embedding_deployment"] == "text-embedding-3-large"
    assert m["resolved_deployments"]["report"] == "gpt-5.4-mini"
    assert m["comparator_similarity_threshold"] == 0.35
