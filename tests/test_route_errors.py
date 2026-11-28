"""Interactive routes return 502 on LLMResponseError and 503 on BudgetExceededError (no network)."""

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agents.base_agent import BudgetExceededError, LLMResponseError
from src.agents.claim_verifier import ClaimVerifierAgent
from src.agents.literature_review_agent import LiteratureReviewAgent
from src.api.main import BUDGET_ERROR_MESSAGE, LLM_ERROR_MESSAGE, install_error_handlers
from src.api.routes.graph import router
from src.core.config import get_settings
from tests.fakes import chat_response, fake

ERRORS = {
    "llm": (LLMResponseError("reply was not JSON: secret model text"), 502, LLM_ERROR_MESSAGE),
    "budget": (BudgetExceededError(1.5, 1.0), 503, BUDGET_ERROR_MESSAGE),
}


class _Graph:
    async def get_claim_consensus_context(self, claim_id):
        return {"claim": {"text": "t", "paper_title": "P"}, "semantic_edges": []}

    async def get_claims_for_verification(self):
        return [{"id": "c1", "text": "t", "paper_title": "P", "embedding": [1.0]}]

    async def get_path_between(self, from_id, to_id):
        return {"nodes": [{"id": from_id}, {"id": to_id}], "edges": [], "path_length": 1}

    async def get_review_data(self):
        return {"papers": [{"title": "P"}]}


class _Raising:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def _raise(self, *args, **kwargs):
        raise self.exc

    explain = verify = trace = generate = find_gaps = _raise
    gap_run_active = False


ROUTES = [
    ("get", "/claim/c1/consensus/explain"),
    ("get", "/verify?statement=Model%20Iota%20wins"),
    ("get", "/trace?from_id=a&to_id=b"),
    ("post", "/generate/review"),
    ("post", "/gaps/run"),
]


def _client(exc: Exception) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    install_error_handlers(app)
    agent = _Raising(exc)
    app.state.graph_manager = _Graph()
    for name in ("consensus_explainer", "claim_verifier", "thread_tracer",
                 "literature_review", "cartographer"):
        setattr(app.state, name, agent)
    return TestClient(app)


@pytest.mark.parametrize("error", sorted(ERRORS))
@pytest.mark.parametrize("method, path", ROUTES)
def test_route_maps_error_to_status_with_json_body(method, path, error):
    exc, status, message = ERRORS[error]
    response = getattr(_client(exc), method)(path)
    assert response.status_code == status
    assert response.json() == {"error": message}
    assert "secret model text" not in response.text


def test_verifier_raises_on_unparseable_reply_and_budget(monkeypatch):
    claims = [{"id": "c1", "text": "t", "paper_title": "P", "embedding": [0.1, 0.2, 0.3]}]
    agent = fake(ClaimVerifierAgent)(responses=[chat_response("not json")])
    with pytest.raises(LLMResponseError):
        asyncio.run(agent.verify(statement="Model Iota wins", claims=claims))

    monkeypatch.setenv("RC_MAX_RUN_USD", "0")
    get_settings.cache_clear()
    agent = fake(ClaimVerifierAgent)()
    with pytest.raises(BudgetExceededError):
        asyncio.run(agent.verify(statement="Model Iota wins", claims=claims))


def test_literature_review_raises_llm_error_on_bad_json():
    agent = fake(LiteratureReviewAgent)(responses=[chat_response("not json")])
    with pytest.raises(LLMResponseError):
        asyncio.run(agent.generate({"papers": [{"title": "P", "authors": [], "year": 2024}]}))
