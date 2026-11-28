"""scripts/db_clear.py confirmation helpers. No database connection is made."""

import asyncio

from scripts import db_clear


def test_target_host_shows_only_host():
    assert db_clear.target_host("neo4j+s://abcd1234.databases.neo4j.io") == (
        "abcd1234.databases.neo4j.io"
    )
    assert db_clear.target_host("bolt://localhost:7687") == "localhost"


def test_confirmation_requires_exact_host():
    host = "abcd1234.databases.neo4j.io"
    assert db_clear.is_confirmed(host, f"  {host}\n")
    assert not db_clear.is_confirmed(host, "y")
    assert not db_clear.is_confirmed(host, "")
    assert not db_clear.is_confirmed("", "")


def test_missing_uri_exits_without_prompt(monkeypatch):
    monkeypatch.delenv("NEO4J_URI", raising=False)

    def no_prompt(_):
        raise AssertionError("must not prompt")

    assert asyncio.run(db_clear._clear(no_prompt)) == 2
