"""JSON parsing and markdown fence stripping of LLM output."""

import pytest
from pydantic import BaseModel

from src.agents.base_agent import LLMResponseError, _strip_markdown_fences
from tests.fakes import FakeAgent


class Item(BaseModel):
    name: str
    score: float


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"a": 1}', '{"a": 1}'),
        ("  [1, 2]  ", "[1, 2]"),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('```JSON\n{"a": 1}\n```', '{"a": 1}'),
        ('```\n[{"a": 1}]\n```', '[{"a": 1}]'),
        ('Here you go:\n```json\n{"a": 1}\n```\nThanks', '{"a": 1}'),
        ('Sure! {"a": {"b": 2}} Hope that helps.', '{"a": {"b": 2}}'),
        ("no json here", "no json here"),
    ],
)
def test_strip_markdown_fences(raw, expected):
    assert _strip_markdown_fences(raw) == expected


def test_parse_json_response_validates_model():
    item = FakeAgent().parse_json_response('```json\n{"name": "x", "score": 0.5}\n```', Item)
    assert item == Item(name="x", score=0.5)


def test_parse_json_response_rejects_invalid_json_and_schema():
    agent = FakeAgent()
    with pytest.raises(LLMResponseError, match="not valid JSON"):
        agent.parse_json_response("{not json}", Item)
    with pytest.raises(LLMResponseError, match="does not match schema Item"):
        agent.parse_json_response('{"name": "x"}', Item)


def test_parse_json_list_with_key_skips_invalid_items():
    raw = '{"items": [{"name": "a", "score": 1}, {"name": "b"}, {"name": "c", "score": 0}]}'
    items = FakeAgent().parse_json_list(raw, Item, list_key="items")
    assert [i.name for i in items] == ["a", "c"]


def test_parse_json_list_top_level_and_missing_key():
    agent = FakeAgent()
    assert [i.name for i in agent.parse_json_list('[{"name": "a", "score": 1}]', Item)] == ["a"]
    assert agent.parse_json_list('{"other": []}', Item, list_key="items") == []


def test_parse_json_list_rejects_non_list():
    with pytest.raises(LLMResponseError, match="Expected a JSON array"):
        FakeAgent().parse_json_list('{"items": {"name": "a"}}', Item, list_key="items")
