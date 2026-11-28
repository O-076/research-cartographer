"""GraphManager picks the Neo4j trust options from RC_NEO4J_USE_CERTIFI. No network."""

import logging

import certifi
import pytest
from neo4j import TrustCustomCAs

from src.core.config import get_settings
from src.graph import graph_manager as gm_module
from src.graph.graph_manager import GraphManager


@pytest.fixture
def driver_calls(monkeypatch):
    """Replace AsyncGraphDatabase.driver with a recorder."""
    calls = []

    def fake_driver(uri, **kwargs):
        calls.append((uri, kwargs))
        return object()

    monkeypatch.setattr(gm_module.AsyncGraphDatabase, "driver", fake_driver)
    return calls


def _use_certifi(monkeypatch, value: str) -> None:
    monkeypatch.setenv("RC_NEO4J_USE_CERTIFI", value)
    get_settings.cache_clear()


def _assert_certifi_trust(kwargs) -> None:
    assert kwargs["encrypted"] is True
    trust = kwargs["trusted_certificates"]
    assert isinstance(trust, TrustCustomCAs)
    assert trust.certs == (certifi.where(),)


def test_default_passes_original_uri_without_trust_options(driver_calls):
    GraphManager("neo4j+s://db.example.invalid", "user", "pw")
    assert driver_calls == [("neo4j+s://db.example.invalid", {"auth": ("user", "pw")})]


def test_false_passes_original_uri_without_trust_options(monkeypatch, driver_calls):
    _use_certifi(monkeypatch, "false")
    GraphManager("neo4j+s://db.example.invalid", "user", "pw")
    assert driver_calls == [("neo4j+s://db.example.invalid", {"auth": ("user", "pw")})]


def test_true_uses_plain_scheme_and_certifi(monkeypatch, driver_calls):
    _use_certifi(monkeypatch, "true")
    GraphManager("neo4j+s://db.example.invalid:7687", "user", "pw")
    [(uri, kwargs)] = driver_calls
    assert uri == "neo4j://db.example.invalid:7687"
    assert kwargs["auth"] == ("user", "pw")
    _assert_certifi_trust(kwargs)


def test_true_rewrites_bolt_scheme(monkeypatch, driver_calls):
    _use_certifi(monkeypatch, "true")
    GraphManager("bolt+s://db.example.invalid", "user", "pw")
    [(uri, kwargs)] = driver_calls
    assert uri == "bolt://db.example.invalid"
    _assert_certifi_trust(kwargs)


def test_true_leaves_non_tls_scheme_unchanged(monkeypatch, driver_calls):
    _use_certifi(monkeypatch, "true")
    GraphManager("neo4j://localhost:7687", "user", "pw")
    assert driver_calls == [("neo4j://localhost:7687", {"auth": ("user", "pw")})]


def test_from_env_applies_certifi(monkeypatch, driver_calls):
    monkeypatch.setenv("NEO4J_URI", "neo4j+s://db.example.invalid")
    monkeypatch.setenv("NEO4J_USERNAME", "user")
    monkeypatch.setenv("NEO4J_PASSWORD", "pw")
    _use_certifi(monkeypatch, "true")
    GraphManager.from_env()
    [(uri, kwargs)] = driver_calls
    assert uri == "neo4j://db.example.invalid"
    _assert_certifi_trust(kwargs)


def test_trust_mode_logged_once_without_credentials(monkeypatch, driver_calls, caplog):
    _use_certifi(monkeypatch, "true")
    with caplog.at_level(logging.INFO, logger=gm_module.__name__):
        GraphManager("neo4j+s://someuser:s3cret@db.example.invalid", "u", "p")
    records = [r for r in caplog.records if "Neo4j TLS trust" in r.getMessage()]
    assert len(records) == 1
    message = records[0].getMessage()
    assert records[0].levelno == logging.INFO
    assert "certifi CA bundle" in message
    assert "db.example.invalid" in message
    assert "someuser" not in message
    assert "s3cret" not in message
