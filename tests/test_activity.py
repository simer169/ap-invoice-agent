"""GET /invoices/{thread_id}/activity: real graph and in-memory checkpoints, fake tools and rows.

No LLM and no S3. One integration test checks the SQL inside a rolled-back transaction.
"""

import uuid
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from psycopg.types.json import Jsonb

from ap_agent import ui_queries as q
from ap_agent.activity import NOT_RECORDED, GraphReader, build_activity
from ap_agent.api import deps
from ap_agent.api.auth import expected_api_key
from ap_agent.api.main import app
from ap_agent.decisions import DecisionConflictError, DecisionError, submit_decision
from ap_agent.graph.graph import build_graph
from ap_agent.graph.runner import config_for, resume_thread, run_thread
from ap_agent.graph.tool_log import ToolCall, record_tools
from ap_agent.mail.watcher import ACTOR as WATCHER
from graph_fakes import FakeWorld, initial_state
from tools_seed import connect, integration

TID = "invoice-abc"
AUTH = {"X-API-Key": "k"}
WOKEN = {"event": "po_received", "at": "2026-11-15T00:00:00"}
WARNING = {"code": "X", "severity": "warning", "message": "price is high", "evidence": {}}
CLEAN_PATH = [
    None,
    "extract",
    "validate_vendor",
    "duplicate_check",
    "match_po",
    "check_receipt",
    "price_check",
    "anomaly_check",
    "ready",
    "human_review",
]


class Harness:
    """A graph whose audit rows and tool calls are kept in memory, as the database would."""

    def __init__(self, world: FakeWorld | None = None, cached: bool = False) -> None:
        self.world = world or FakeWorld()
        self.rows = q.ActivityRows()
        fakes = self.world.deps()

        def extract(h: str, key: str, received: date | None) -> dict[str, Any]:
            return {**fakes.extract(h, key, received), "cached": cached}

        def sink(c: ToolCall) -> None:
            self.rows.tool_calls.append(q.ToolCallRow.model_validate(c, from_attributes=True))

        wired = replace(
            fakes,
            extract=extract,
            audit=lambda tid, action, details: self.audit("invoice_graph", tid, action, details),
            audit_as=self.audit_as,
        )
        self.graph = build_graph(record_tools(wired, sink), InMemorySaver())
        email = {"received_at": "2026-11-02T10:00:00"}
        self.audit(WATCHER, TID, "RUN_REQUESTED", {"s3_key": "raw/a.pdf", "email": email})

    def audit(self, actor: str, tid: str, action: str, details: dict[str, Any]) -> None:
        self.rows.audits.append(
            q.AuditEvent(
                id=len(self.rows.audits) + 1,
                at=datetime.now(UTC),
                actor=actor,
                action=action,
                details=details,
            )
        )

    def audit_as(self, actor: str, tid: str, action: str, details: dict[str, Any]) -> None:
        self.audit(actor, tid, action, details)

    def run(self, *resumes: dict[str, Any]) -> "Harness":
        run_thread(self.graph, initial_state(TID))
        return self.run_more(*resumes)

    def run_more(self, *resumes: dict[str, Any]) -> "Harness":
        for payload in resumes:
            self.graph.invoke(Command(resume=payload), config_for(TID))
        return self

    def refuse(self, actor: str, tid: str, details: dict[str, Any]) -> None:
        self.audit(actor, tid, "DECISION_REFUSED", details)

    def set_extraction(self, created_at: datetime) -> None:
        self.rows.extraction = q.ExtractionMeta(
            model="m-1", tokens_in=100, tokens_out=20, cost_usd=0.01, retries=1,
            created_at=created_at,
        )  # fmt: skip


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    app.dependency_overrides[expected_api_key] = lambda: "k"
    app.dependency_overrides[deps.read_conn] = lambda: None
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def get(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Any:
    def fetch(h: Harness, tid: str = TID) -> Any:
        app.dependency_overrides[deps.graph] = lambda: h.graph
        rows = h.rows if tid == TID else q.ActivityRows()
        monkeypatch.setattr(q, "activity_rows", lambda conn, t, po: rows)
        return client.get(f"/api/v1/invoices/{tid}/activity", headers=AUTH)

    return fetch


def _step(body: dict[str, Any], node: str, visit: int = 1) -> dict[str, Any]:
    (s,) = [
        s
        for s in body["steps"]
        if s["node"] == node and s["visit"] == visit and s["status"] != "not_saved"
    ]
    return s


def _used_edges(body: dict[str, Any]) -> dict[tuple[str, str], int]:
    return {(e["source"], e["target"]): e["times"] for e in body["graph"]["edges"] if e["used"]}


# ------------------------------------------------------------------------------ the five cases
def test_clean_invoice(get: Any) -> None:
    h = Harness().run()
    h.set_extraction(datetime.now(UTC))
    r = get(h)
    assert r.status_code == 200
    body = r.json()
    assert [s["node"] for s in body["steps"]] == CLEAN_PATH
    assert [s["seq"] for s in body["steps"]] == list(range(1, 11))
    assert body["status"] == "READY"
    assert body["invoice"] == {
        "vendor_name": "Acme Ltd",
        "invoice_number": "INV-1",
        "po_number": "PO-1",
        "total": "113.00",
        "currency": "CAD",
    }

    by = {s["node"]: s["done_by"] for s in body["steps"]}
    assert by["extract"] == "ai" and by["validate_vendor"] == "code"
    assert by["duplicate_check"] == by["match_po"] == by["check_receipt"] == "sql"
    assert by["price_check"] == by["anomaly_check"] == by["ready"] == "code"

    vendor = _step(body, "validate_vendor")
    assert [c["tool"] for c in vendor["tool_calls"]] == ["find_vendor", "load_terms"]
    assert all(c["called_by"] == "python" for s in body["steps"] for c in s["tool_calls"])
    assert not any(s["tool_calls_note"] for s in body["steps"])

    ai = _step(body, "extract")["ai"]
    assert (ai["model"], ai["retries"], ai["from_cache"], ai["cost_usd"]) == ("m-1", 1, False, 0.01)
    assert body["ai_totals"] == {
        "cost_usd": 0.01, "tokens_in": 100, "tokens_out": 20, "complete": True,
    }  # fmt: skip
    rules, explanation = _step(body, "anomaly_check")["parts"]
    assert rules["done_by"] == "code"
    assert explanation["done_by"] is None and explanation["status"] == "not_needed"

    nodes = {n["id"]: n for n in body["graph"]["nodes"]}
    assert len(nodes) == 18 and nodes["human_review"]["current"] is True
    assert nodes["human_review"]["used"] and nodes["human_review"]["visits"] == 0
    assert nodes["park"]["used"] is False
    assert _used_edges(body)["ready", "human_review"] == 1
    assert body["steps"][-1]["status"] == "waiting"


def test_a_lookup_is_never_listed_twice_when_steps_share_a_clock_tick() -> None:
    world = FakeWorld()
    world.fully_received = False
    h = Harness(world).run()
    world.fully_received = True
    h.run_more(WOKEN)
    reader = GraphReader(h.graph)
    now = datetime.now(UTC)
    cps = [replace(c, created_at=now) for c in reader.checkpoints(TID)]
    for c in h.rows.tool_calls:
        c.started_at = now
    activity = build_activity(TID, cps, h.rows, reader)
    assert activity
    receipts = [s for s in activity.steps if s.node == "check_receipt"]
    assert [c.output["fully_received"] for s in receipts for c in s.tool_calls] == [False, True]
    assert [len(s.tool_calls) for s in receipts] == [1, 1]
    assert sum(len(s.tool_calls) for s in activity.steps) == len(h.rows.tool_calls)


def test_parked_then_resumed_then_approved(get: Any) -> None:
    world = FakeWorld()
    world.fully_received = False
    h = Harness(world).run()
    assert get(h).json()["steps"][-1]["title"] == "Waiting for the goods"

    world.fully_received = True
    for payload in (WOKEN, {"decision": "approve", "user": "dana", "note": "ok"}):
        h.graph.invoke(Command(resume=payload), config_for(TID))
    body = get(h).json()
    assert [(s["node"], s["status"]) for s in body["steps"][5:9]] == [
        ("check_receipt", "attention"),
        ("park", "parked"),
        ("wait", "resumed"),
        ("check_receipt", "done"),
    ]
    first, second = _step(body, "check_receipt", 1), _step(body, "check_receipt", 2)
    assert first["tool_calls"][0]["output"]["fully_received"] is False
    assert second["tool_calls"][0]["output"]["fully_received"] is True
    assert "poller" in _step(body, "wait")["reason"]
    approved = _step(body, "human_review")
    assert (approved["status"], approved["done_by"], approved["person"]) == (
        "approved", "person", "dana",
    )  # fmt: skip
    attach = _step(body, "attach_to_mockerp")
    assert attach["done_by"] == "code" and "dana" in attach["reason"]
    assert body["status"] == "ATTACHED"
    used = _used_edges(body)
    assert used["wait", "check_receipt"] == 1 and used["attach_to_mockerp", "__end__"] == 1
    times = [s["time"] for s in body["steps"]]
    assert times == sorted(times)


def test_exception_then_resolved_by_a_person(get: Any) -> None:
    world = FakeWorld()
    world.po = {"po_id": None, "method": "none", "reasons": ["no open PO"], "candidates": []}
    h = Harness(world).run()
    body = get(h).json()
    assert _step(body, "match_po")["status"] == "attention"
    assert _step(body, "exception")["status"] == "exception"
    assert "no open PO" in _step(body, "exception")["reason"]
    assert body["steps"][-1]["title"] == "Waiting for a reviewer"

    fix = {"decision": "resolve", "user": "dana", "note": "right PO", "po_id": 12}
    h.graph.invoke(Command(resume=fix), config_for(TID))
    body = get(h).json()
    again = _step(body, "match_po", 2)
    assert (again["done_by"], again["person"]) == ("person", "dana")
    assert [c["tool"] for c in again["tool_calls"]] == ["load_po"]
    assert _step(body, "exception_review")["status"] == "resolved"
    assert _used_edges(body)["exception_review", "validate_vendor"] == 1


def test_rejected_by_a_person_and_automatically(get: Any) -> None:
    body = get(Harness().run({"decision": "reject", "user": "dana", "note": "wrong goods"})).json()
    decision = _step(body, "human_review")
    assert (decision["status"], decision["reason"]) == ("rejected", "wrong goods")
    assert _step(body, "reject_decided")["done_by"] == "code"
    assert body["status"] == "REJECTED"

    world = FakeWorld()
    world.duplicate = {"kind": "exact", "existing_ref": "invoice-old"}
    body = get(Harness(world).run()).json()
    last = body["steps"][-1]
    assert (last["node"], last["status"], last["done_by"]) == ("reject", "rejected", "code")
    assert "invoice-old" in last["reason"]


def test_old_invoice_without_tool_calls(get: Any) -> None:
    h = Harness().run()
    h.rows.tool_calls.clear()
    h.set_extraction(datetime.now(UTC) - timedelta(days=2))  # before this run: from the cache
    body = get(h).json()
    assert [s["node"] for s in body["steps"]] == CLEAN_PATH
    noted = {s["node"] for s in body["steps"] if s["tool_calls_note"] == NOT_RECORDED}
    assert noted == set(CLEAN_PATH[1:8])  # not ready, which never looks anything up
    assert _step(body, "extract")["ai"]["from_cache"] is True


# --------------------------------------------------------------------------------- AI and cost
def test_cached_extraction_costs_nothing_now(get: Any) -> None:
    h = Harness(cached=True).run()
    # Written after the run was queued, so only the recorded flag can tell it was cached.
    h.set_extraction(datetime.now(UTC))
    body = get(h).json()
    ai = _step(body, "extract")["ai"]
    assert (ai["from_cache"], ai["cost_usd"], ai["original_cost_usd"]) == (True, 0.0, 0.01)
    assert body["ai_totals"]["cost_usd"] == 0 and body["ai_totals"]["complete"] is True


def _explained(h: Harness, created_at: datetime) -> None:
    h.rows.explanation = q.ExplanationMeta(
        explanation="AI text", model="m-2", tokens_in=50, tokens_out=9, cost_usd=0.002,
        created_at=created_at,
    )  # fmt: skip


def test_anomaly_step_shows_rules_and_ai_explanation(get: Any) -> None:
    world = FakeWorld()
    world.anomaly = {"flags": [WARNING], "similar_invoices": [], "explanation": "AI text"}
    h = Harness(world).run()
    h.set_extraction(datetime.now(UTC))
    price, anomaly = (
        next(a.at for a in h.rows.audits if a.action == f"NODE_{n}")
        for n in ("price_check", "anomaly_check")
    )
    _explained(h, anomaly)
    # The two rows can share a clock tick with fast fakes; keep them apart as in real life.
    for a in h.rows.audits:
        if a.action == "NODE_price_check":
            a.at = price - timedelta(seconds=1)
    body = get(h).json()
    step = _step(body, "anomaly_check")
    rules, explanation = step["parts"]
    assert step["done_by"] == rules["done_by"] == "code" and explanation["done_by"] == "ai"
    assert explanation["ai"]["from_cache"] is False and explanation["ai"]["retries"] is None
    assert body["ai_totals"]["cost_usd"] == pytest.approx(0.012)

    _explained(h, price - timedelta(days=1))
    body = get(h).json()
    ai = _step(body, "anomaly_check")["parts"][1]["ai"]
    assert (ai["from_cache"], ai["cost_usd"], ai["original_cost_usd"]) == (True, 0.0, 0.002)
    assert body["ai_totals"]["cost_usd"] == pytest.approx(0.01)


def test_failed_ai_explanation_is_shown_as_failed(get: Any) -> None:
    world = FakeWorld()
    world.anomaly = {"flags": [WARNING], "explanation": None, "explanation_error": "APITimeoutError"}
    h = Harness(world).run()
    h.set_extraction(datetime.now(UTC))
    body = get(h).json()
    _, explanation = _step(body, "anomaly_check")["parts"]
    assert (explanation["status"], explanation["done_by"]) == ("failed", "ai")
    assert "AI explanation unavailable (APITimeoutError)" in explanation["reason"]
    assert explanation["ai"]["cost_usd"] is None and body["ai_totals"]["complete"] is False
    assert [s["node"] for s in body["steps"]] == CLEAN_PATH  # the extra audit row moves nothing
    (row,) = [a for a in h.rows.audits if a.action == "AI_EXPLANATION_FAILED"]
    assert row.details == {"error_type": "APITimeoutError"}


def test_failed_extraction_cost_is_unknown_not_zero(get: Any) -> None:
    world = FakeWorld()
    world.extract_fails = True
    body = get(Harness(world).run()).json()
    step = _step(body, "extract")
    assert step["status"] == "failed" and step["ai"]["cost_usd"] is None
    assert body["ai_totals"]["complete"] is False


# ------------------------------------------------------------------------- refusals and crashes
def test_refusals_before_and_inside_the_graph_are_shown(get: Any) -> None:
    h = Harness().run()
    with pytest.raises(DecisionError):
        bad = {"decision": "reject", "user": "dana", "note": ""}
        submit_decision(TID, bad, graph=h.graph, audit=h.refuse)
    h.graph.invoke(Command(resume={"decision": "reject", "user": "lee"}), config_for(TID))
    ok = {"decision": "approve", "user": "dana", "note": "ok"}
    submit_decision(TID, ok, graph=h.graph, audit=h.refuse)
    with pytest.raises(DecisionConflictError):
        submit_decision(TID, ok, graph=h.graph, audit=h.refuse)

    steps = get(h).json()["steps"][9:]
    assert [(s["status"], s["person"]) for s in steps] == [
        ("refused", "dana"),
        ("refused", "lee"),
        ("approved", "dana"),
        ("done", None),
        ("refused", "dana"),
    ]
    assert "note is required" in steps[0]["reason"] and steps[0]["node"] == "human_review"


def test_a_failed_refusal_audit_does_not_hide_the_refusal() -> None:
    def broken(actor: str, tid: str, details: dict[str, Any]) -> None:
        raise psycopg.OperationalError("down")

    h = Harness().run()
    with pytest.raises(DecisionError, match="note is required"):
        bad = {"decision": "reject", "user": "dana", "note": ""}
        submit_decision(TID, bad, graph=h.graph, audit=broken)


def test_attach_refused_returns_to_review(get: Any) -> None:
    world = FakeWorld()
    world.attach_error = "already paid"
    body = get(Harness(world).run({"decision": "approve", "user": "dana", "note": "ok"})).json()
    attach = _step(body, "attach_to_mockerp")
    assert attach["status"] == "refused" and attach["tool_calls"][0]["status"] == "error"
    assert _step(body, "human_review", 2)["status"] == "waiting"


def test_crash_then_resume_shows_both_runs(get: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness()
    monkeypatch.setenv("AP_CRASH_AFTER", "match_po")
    h.run()
    body = get(h).json()
    assert [s["status"] for s in body["steps"][-2:]] == ["not_saved", "failed"]
    assert "RuntimeError" in body["steps"][-1]["reason"]

    monkeypatch.delenv("AP_CRASH_AFTER")
    resume_thread(h.graph, TID)
    body = get(h).json()
    runs = [s for s in body["steps"] if s["node"] == "match_po"]
    assert [s["status"] for s in runs] == ["not_saved", "done"]
    assert len(runs[1]["tool_calls"]) == 2  # both lookups really ran
    assert _used_edges(body)["match_po", "check_receipt"] == 1


# ----------------------------------------------------------------------- dates, 404, read-only
def test_simulated_dates_are_separate_and_labelled(get: Any) -> None:
    h = Harness().run()
    h.rows.receipts = [
        q.GoodsReceipt(rr_number="RR-1", received_at=datetime(2026, 11, 15, tzinfo=UTC))
    ]
    body = get(h).json()
    dates = {d["label"]: d["value"] for d in body["business_dates"]}
    assert dates["Email received"] == "2026-11-02T10:00:00"
    assert dates["Goods received"].startswith("2026-11-15") and dates["Due date"] == "2026-12-01"
    assert all(d["simulated"] is True for d in body["business_dates"])
    today = datetime.now(UTC).date().isoformat()
    assert all(s["time"].startswith(today) for s in body["steps"])


def test_unknown_thread_is_404_and_queued_one_is_not(get: Any, client: TestClient) -> None:
    h = Harness()
    assert get(h, "invoice-nope").status_code == 404
    body = get(h).json()  # queued by the watcher, never run
    assert [s["title"] for s in body["steps"]] == ["Invoice received"]
    assert not any(n["used"] for n in body["graph"]["nodes"])
    assert not any(body["invoice"].values())
    assert client.get(f"/api/v1/invoices/{TID}/activity").status_code == 401


def test_endpoint_never_runs_the_graph(get: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    world = FakeWorld()
    world.fully_received = False
    h = Harness(world).run()

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the activity endpoint must not run or change the graph")

    for name in ("invoke", "stream", "ainvoke", "astream", "update_state"):
        monkeypatch.setattr(h.graph, name, forbidden)
    before = [s.config for s in h.graph.get_state_history(config_for(TID))]
    calls = list(world.calls)
    assert get(h).status_code == 200
    assert [s.config for s in h.graph.get_state_history(config_for(TID))] == before
    assert world.calls == calls


# ---------------------------------------------------------------------------------- real SQL
@pytest.mark.integration
@pytest.mark.skipif(integration[1].args[0], reason="DATABASE_URL not set")
def test_activity_rows_sql() -> None:
    content_hash = uuid.uuid4().hex
    tid = f"invoice-{content_hash}"
    now = datetime.now(UTC)
    for c in connect():  # rolled back at the end
        c.execute(
            "INSERT INTO agent.audit_log (actor, action, ref, details) "
            "VALUES ('t', 'RUN_REQUESTED', %s, %s)",
            (tid, Jsonb({"email": {}})),
        )
        c.execute(
            "INSERT INTO agent.tool_calls "
            "(id, thread_id, node, tool, status, duration_ms, started_at) "
            "VALUES (%s, %s, 'extract', 'extract', 'ok', 5, %s)",
            (uuid.uuid4(), tid, now),
        )
        c.execute(
            "INSERT INTO agent.extractions (content_hash, model, method, extracted_json, cost_usd) "
            "VALUES (%s, 'm', 'text', '{}', 0.01)",
            (content_hash,),
        )
        c.execute(
            "INSERT INTO agent.anomaly_explanations (thread_id, flags_hash, explanation, model) "
            "VALUES (%s, 'h', 'text', 'm')",
            (tid,),
        )
        rows = q.activity_rows(c, tid)
        assert [a.action for a in rows.audits] == ["RUN_REQUESTED"]
        assert rows.tool_calls[0].tool == "extract" and rows.receipts == []
        assert rows.extraction and rows.extraction.cost_usd == 0.01
        assert rows.explanation and rows.explanation.tokens_in is None
        assert q.activity_rows(c, "invoice-nope") == q.ActivityRows()
