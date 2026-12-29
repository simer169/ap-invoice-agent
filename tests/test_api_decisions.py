"""POST /api/v1/invoices/{thread_id}/decision: real graph, fake tools, in-memory checkpoints."""

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from ap_agent.api import deps
from ap_agent.api.auth import expected_api_key
from ap_agent.api.main import app
from ap_agent.graph.graph import build_graph
from ap_agent.graph.runner import config_for, run_thread
from graph_fakes import FakeWorld, initial_state

KEY = "test-key-not-a-secret"
TID = "invoice-abc"
AUTH = {"X-API-Key": KEY}
BLOCK = {"code": "X", "severity": "block", "message": "m", "evidence": {}}
NO_VENDOR = {"vendor_id": None, "method": "none", "score": 0.0, "candidates": []}

Setup = Callable[..., tuple[TestClient, Any]]


@pytest.fixture
def setup() -> Iterator[Setup]:
    def make(world: FakeWorld, key: str | None = KEY) -> tuple[TestClient, Any]:
        graph = build_graph(world.deps(), InMemorySaver())
        run_thread(graph, initial_state(TID))
        app.dependency_overrides[deps.graph] = lambda: graph
        app.dependency_overrides[expected_api_key] = lambda: key
        return TestClient(app), graph

    yield make
    app.dependency_overrides.clear()


def _post(client: TestClient, body: dict[str, Any], tid: str = TID, **kw: Any) -> Any:
    headers = kw.pop("headers", AUTH)
    return client.post(f"/api/v1/invoices/{tid}/decision", json=body, headers=headers)


def test_approve_attaches_and_resumes_graph_with_decision(setup: Setup) -> None:
    w = FakeWorld()
    client, graph = setup(w)
    r = _post(client, {"decision": "approve", "user": "dana", "note": "looks right"})
    assert r.status_code == 200
    assert r.json() == {"thread_id": TID, "decision": "approve", "status": "ATTACHED"}
    assert w.attach_calls == 1
    decision = graph.get_state(config_for(TID)).values["decision"]  # the Command(resume=...)
    assert decision["user"] == "dana" and decision["note"] == "looks right"


def test_hold_then_approve(setup: Setup) -> None:
    w = FakeWorld()
    client, _ = setup(w)
    assert _post(client, {"decision": "hold", "user": "d"}).json()["status"] == "READY"
    assert w.attach_calls == 0
    assert _post(client, {"decision": "approve", "user": "d"}).json()["status"] == "ATTACHED"


def test_reject_needs_a_note(setup: Setup) -> None:
    w = FakeWorld()
    client, _ = setup(w)
    r = _post(client, {"decision": "reject", "user": "d", "note": "   "})
    assert r.status_code == 422 and "note is required" in r.json()["detail"]
    r = _post(client, {"decision": "reject", "user": "d", "note": "wrong vendor"})
    assert r.status_code == 200 and r.json()["status"] == "REJECTED"
    assert w.attach_calls == 0


def test_block_flag_needs_override_reason(setup: Setup) -> None:
    w = FakeWorld()
    w.anomaly = {"flags": [BLOCK], "similar_invoices": [], "explanation": None}
    client, _ = setup(w)
    r = _post(client, {"decision": "approve", "user": "dana"})
    assert r.status_code == 422 and "override reason" in r.json()["detail"]
    assert w.attach_calls == 0
    r = _post(client, {"decision": "approve", "user": "dana", "note": "price agreed by phone"})
    assert r.status_code == 200 and r.json()["status"] == "ATTACHED"


def test_second_approve_is_a_conflict_and_attaches_once(setup: Setup) -> None:
    w = FakeWorld()
    client, _ = setup(w)
    assert _post(client, {"decision": "approve", "user": "d"}).status_code == 200
    r = _post(client, {"decision": "approve", "user": "d"})
    assert r.status_code == 409 and "not waiting for a decision" in r.json()["detail"]
    assert w.attach_calls == 1 and len(w.mockerp) == 1


def test_waiting_for_receipt_is_a_conflict(setup: Setup) -> None:
    w = FakeWorld()
    w.fully_received = False
    client, _ = setup(w)
    r = _post(client, {"decision": "approve", "user": "d"})
    assert r.status_code == 409 and "WAITING" in r.json()["detail"]


def test_unknown_thread_is_404(setup: Setup) -> None:
    client, _ = setup(FakeWorld())
    r = _post(client, {"decision": "approve", "user": "d"}, tid="invoice-nope")
    assert r.status_code == 404


def test_exception_resolve_and_wrong_kind(setup: Setup) -> None:
    w = FakeWorld()
    w.vendor = dict(NO_VENDOR)
    client, _ = setup(w)
    r = _post(client, {"decision": "approve", "user": "d", "note": "x"})
    assert r.status_code == 422 and "must be one of" in r.json()["detail"]
    r = _post(client, {"decision": "resolve", "user": "d"})
    assert r.status_code == 422 and "vendor_id" in r.json()["detail"]
    r = _post(client, {"decision": "resolve", "user": "d", "vendor_id": 7})
    assert r.status_code == 200 and r.json()["status"] == "READY"


@pytest.mark.parametrize(
    "body",
    [
        {"decision": "pay", "user": "d"},  # not a decision
        {"decision": "approve", "user": "   "},  # blank user
        {"decision": "approve"},  # no user
        {"decision": "approve", "user": "d", "amount": 10},  # unknown field
        {"decision": "resolve", "user": "d", "vendor_id": 0},  # ids are positive
    ],
)
def test_invalid_body_is_422_and_nothing_runs(setup: Setup, body: dict[str, Any]) -> None:
    w = FakeWorld()
    client, graph = setup(w)
    assert _post(client, body).status_code == 422
    assert w.attach_calls == 0
    assert graph.get_state(config_for(TID)).values["status"] == "READY"


def test_bad_thread_id_is_rejected(setup: Setup) -> None:
    client, _ = setup(FakeWorld())
    assert _post(client, {"decision": "approve", "user": "d"}, tid="not-a-thread").status_code == (
        422
    )


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_missing_or_wrong_key_is_401(setup: Setup, headers: dict[str, str]) -> None:
    w = FakeWorld()
    client, _ = setup(w)
    r = _post(client, {"decision": "approve", "user": "d"}, headers=headers)
    assert r.status_code == 401
    assert w.attach_calls == 0


def test_no_key_configured_fails_closed(setup: Setup) -> None:
    w = FakeWorld()
    client, _ = setup(w, key=None)
    r = _post(client, {"decision": "approve", "user": "d"})
    assert r.status_code == 503
    assert w.attach_calls == 0


def test_health_needs_no_key(setup: Setup) -> None:
    client, _ = setup(FakeWorld())
    assert client.get("/health").json() == {"status": "ok"}
