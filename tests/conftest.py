"""Shared fixtures. Tests never touch the network or a real .env file."""

import os

import pytest

from src.core.config import get_settings
from src.core.ledger import get_ledger

FAKE_ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://example.invalid/",
    "AZURE_OPENAI_KEY": "test-key",
    "AZURE_OPENAI_DEPLOYMENT": "gpt-5.4-mini",
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "text-embedding-3-large",
    "AZURE_FOUNDRY_IQ_ENDPOINT": "https://foundry.example.invalid",
    "AZURE_FOUNDRY_IQ_KEY": "test-foundry-key",
    "AZURE_FOUNDRY_IQ_KB_ID": "test-kb",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Replace every RC_ and service variable with fake values."""
    for key in list(os.environ):
        if key.startswith("RC_") or key in FAKE_ENV or key in ("NEO4J_DATABASE", "OPENALEX_API_KEY"):
            monkeypatch.delenv(key, raising=False)
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("RC_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("RC_LLM_CACHE_DIR", str(tmp_path / "llm_cache"))
    get_settings.cache_clear()
    get_ledger.cache_clear()
    yield
    get_settings.cache_clear()
    get_ledger.cache_clear()
