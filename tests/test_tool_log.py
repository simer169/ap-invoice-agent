"""Tool call recording: fakes only (no LLM, no S3); one integration test inserts a real row."""

import logging
import sys
import uuid
from collections.abc import Callable
from dataclasses import fields, replace
from datetime import date
from typing import Any, Self

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from ap_agent.graph.deps import AttachError, ExtractionError
from ap_agent.graph.graph import build_graph
from ap_agent.graph.runner import config_for
from ap_agent.graph.tool_log import (
    MAX_ITEMS,
    MAX_JSON,
    REDACTED,
    TOOL_ARGS,
    ToolCall,
    clean_value,
    db_sink,
    error_text,
    record_tools,
    tool_context,
)
from graph_fakes import FakeWorld, initial_state
from tools_seed import DATABASE_URL, integration, migrate

import reset_agent  # isort: skip  (scripts/ is put on sys.path by tools_seed)

APPROVE = {"decision": "approve", "user": "dana", "note": "ok"}


def _run(world: FakeWorld, sink: Callable[[ToolCall], None] | None, *resumes: Any) -> Any:
    deps = world.deps()
    graph = build_graph(record_tools(deps, sink) if sink else deps, InMemorySaver())
    config = config_for("invoice-abc")
    graph.invoke(initial_state(), config)
    for payload in resumes:
        graph.invoke(Command(resume=payload), config)
    return graph.get_state(config)


# ------------------------------------------------------------------------------- recording
def test_successful_calls_are_recorded_with_their_node() -> None:
    calls: list[ToolCall] = []
    _run(FakeWorld(), calls.append, APPROVE)
    assert [(c.node, c.tool) for c in calls] == [
        ("extract", "extract"),
        ("validate_vendor", "find_vendor"),
        ("validate_vendor", "load_terms"),
        ("duplicate_check", "check_duplicate"),
        ("match_po", "match_po"),
        ("check_receipt", "receipt_status"),
        ("price_check", "price_variance"),
        ("anomaly_check", "anomaly_check"),
        ("attach_to_mockerp", "attach_invoice"),
    ]
    assert all(c.status == "ok" and c.error is None and c.duration_ms >= 0 for c in calls)
    assert {c.thread_id for c in calls} == {"invoice-abc"}
    assert calls[1].input == {"vendor_name": "Acme Ltd", "from_address": "ar@acme.example"}
    assert calls[1].output == {"vendor_id": 7, "method": "exact_name", "score": 100.0}
    assert calls[2].input == {"vendor_id": 7, "invoice_date": "2026-11-01"}
    assert "history" not in calls[7].input and calls[7].input["po"]["po_id"] == 11
    assert calls[8].output == 1


def test_load_po_is_recorded_when_a_reviewer_picks_the_po() -> None:
    world = FakeWorld()
    world.po = {"po_id": None, "method": "none", "reasons": [], "candidates": []}
    calls: list[ToolCall] = []
    _run(world, calls.append, {"decision": "resolve", "user": "dana", "note": "x", "po_id": 12})
    (call,) = [c for c in calls if c.tool == "load_po"]
    assert call.node == "match_po" and call.input == {"vendor_id": 7, "po_id": 12}


def test_every_listed_tool_is_wrapped_and_nothing_else() -> None:
    deps = FakeWorld().deps()
    wrapped = record_tools(deps, lambda c: None)
    changed = {
        f.name for f in fields(deps) if getattr(deps, f.name) is not getattr(wrapped, f.name)
    }
    assert changed == set(TOOL_ARGS)
    assert len(TOOL_ARGS) == 10


def test_a_raising_tool_is_recorded_and_the_same_exception_propagates() -> None:
    boom = ValueError("bad PO")
    runs: list[int] = []

    def receipt_status(po_id: int) -> dict[str, Any]:
        runs.append(po_id)
        raise boom

    calls: list[ToolCall] = []
    deps = record_tools(replace(FakeWorld().deps(), receipt_status=receipt_status), calls.append)
    with pytest.raises(ValueError) as got, tool_context("t", "check_receipt"):
        deps.receipt_status(11)
    assert got.value is boom and runs == [11]
    (c,) = calls
    assert (c.status, c.error, c.output) == ("error", "ValueError: bad PO", None)
    assert c.node == "check_receipt" and c.input == {"po_id": 11}


def test_handled_tool_errors_still_reach_the_graph() -> None:
    world = FakeWorld()
    world.extract_fails = True
    calls: list[ToolCall] = []
    snap = _run(world, calls.append)
    assert snap.values["status"] == "EXCEPTION"
    assert [(c.tool, c.status) for c in calls] == [("extract", "error")]
    assert (calls[0].error or "").startswith(ExtractionError.__name__)

    world = FakeWorld()
    world.attach_error = "already paid"
    calls.clear()
    snap = _run(world, calls.append, APPROVE)
    assert snap.values["decision_error"] == "already paid"
    assert calls[-1].error == f"{AttachError.__name__}: already paid"


def test_calls_outside_a_node_are_not_recorded() -> None:
    calls: list[ToolCall] = []
    deps = record_tools(FakeWorld().deps(), calls.append)
    with tool_context("t", "n"):
        pass
    assert deps.receipt_status(11)["po_id"] == 11
    assert calls == []


# ------------------------------------------------------------- recording never changes a run
def _broken_sink(call: ToolCall) -> None:
    raise psycopg.OperationalError("connection to server at db.example failed")


def test_failed_insert_only_logs_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    world = FakeWorld()
    with caplog.at_level(logging.WARNING, logger="ap_agent.graph.tool_log"):
        snap = _run(world, _broken_sink, APPROVE)
    assert snap.values["status"] == "ATTACHED"
    assert world.attach_calls == 1 and world.calls.count("extract") == 1
    assert len(caplog.records) == 9
    assert "OperationalError" in caplog.text and "db.example" not in caplog.text


def test_failed_insert_does_not_hide_the_tool_error() -> None:
    world = FakeWorld()
    world.attach_error = "already paid"
    deps = record_tools(world.deps(), _broken_sink)
    with pytest.raises(AttachError), tool_context("t", "attach_to_mockerp"):
        deps.attach_invoice("t", 7, 11, {"invoice_number": "INV-1"}, "dana", "")


def _scenario(name: str) -> tuple[FakeWorld, list[Any]]:
    w, resumes = FakeWorld(), []
    if name == "waiting":
        w.fully_received = False
    elif name == "exception":
        w.vendor = {"vendor_id": None, "method": "none", "score": 0.0}
    elif name == "extract_failed":
        w.extract_fails = True
    elif name == "duplicate":
        w.duplicate = {"kind": "exact", "existing_ref": "invoice-old"}
    elif name == "approved":
        resumes = [APPROVE]
    elif name == "attach_refused":
        w.attach_error, resumes = "already paid", [APPROVE]
    return w, resumes


@pytest.mark.parametrize("sink", [lambda c: None, _broken_sink], ids=["working", "broken"])
@pytest.mark.parametrize(
    "name",
    ["ready", "waiting", "exception", "extract_failed", "duplicate", "approved", "attach_refused"],
)
def test_graph_results_are_unchanged(name: str, sink: Callable[[ToolCall], None]) -> None:
    plain_world, resumes = _scenario(name)
    recorded_world, _ = _scenario(name)
    plain = _run(plain_world, None, *resumes)
    recorded = _run(recorded_world, sink, *resumes)
    assert recorded.values == plain.values and recorded.next == plain.next
    for attr in ("calls", "audits", "parked", "notifications", "decision_audits", "mockerp"):
        assert getattr(recorded_world, attr) == getattr(plain_world, attr)


# -------------------------------------------------------------------------------- cleaning
def test_secrets_pdf_bytes_and_signed_urls_are_not_stored() -> None:
    signed = "https://b.s3.amazonaws.com/raw/a.pdf?X-Amz-Credential=c&X-Amz-Signature=abc123"
    got = clean_value(
        {
            "pdf": b"%PDF-1.7 data",
            "as_text": "%PDF-1.7 data",
            "link": f"see {signed} now",
            "late": "x" * 1990 + " " + signed,
            "dsn": "postgresql://ap:hunter2@db.example/x",
            "api_key": "abc",
            "note": "key sk-or-v1-0123456789abcdef",
            "s3_key": "raw/2026/11/abc.pdf",
            "tokens_in": 12,
            "site": "https://acme.example/pay",
        }
    )
    text = str(got)
    for leaked in ("%PDF", "X-Amz", "abc123", "hunter2", "sk-or", "amazonaws"):
        assert leaked not in text
    assert got["pdf"] == "<13 bytes>" and got["api_key"] == REDACTED
    assert got["link"] == f"see {REDACTED} now"
    assert got["s3_key"] == "raw/2026/11/abc.pdf" and got["tokens_in"] == 12
    assert got["site"] == "https://acme.example/pay"


def test_large_and_odd_values_are_made_storable() -> None:
    got = clean_value({"s": "a" * 5000, "l": list(range(80)), "nan": float("nan"), "nul": "a\x00b"})
    assert got["s"].endswith("[3000 more chars]")
    assert len(got["l"]) == MAX_ITEMS + 1 and got["l"][-1] == "[30 more items]"
    assert got["nan"] == "nan" and got["nul"] == "ab"
    big = clean_value([["b" * 1500] * 40])
    assert big["_truncated"] is True and big["chars"] > MAX_JSON and len(str(big)) < 5000
    loop: dict[str, Any] = {}
    loop["self"] = loop
    assert "nested too deep" in str(clean_value(loop))


def test_database_error_text_has_no_connection_details() -> None:
    assert error_text(psycopg.OperationalError("server at db.example")) == "OperationalError"
    assert error_text(psycopg.errors.UniqueViolation("x")) == "UniqueViolation (SQLSTATE 23505)"


# ----------------------------------------------------------------------------- reset script
class _FakeConn:
    def __init__(self, has_table: bool) -> None:
        self.has_table = has_table
        self.sql: list[str] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def transaction(self) -> "_FakeConn":
        return self

    def execute(self, sql: str, params: Any = None) -> "_FakeConn":
        self.sql.append(sql)
        return self

    def fetchone(self) -> tuple[Any]:
        return (1 if "count(*)" in self.sql[-1] else (self.has_table or None),)


@pytest.mark.parametrize("has_table", [True, False])
def test_reset_agent_clears_tool_calls(monkeypatch: pytest.MonkeyPatch, has_table: bool) -> None:
    conn = _FakeConn(has_table)  # never a real connection: the script deletes everything
    monkeypatch.setattr(reset_agent, "get_database_url", lambda: "postgresql://fake")
    monkeypatch.setattr(reset_agent.psycopg, "connect", lambda *a, **k: conn)
    monkeypatch.setattr(sys, "argv", ["reset_agent.py", "--yes"])
    assert reset_agent.main() == 0
    assert ("DELETE FROM agent.tool_calls" in conn.sql) is has_table
    assert "DELETE FROM agent.parked_invoices" in conn.sql


# -------------------------------------------------------------------------------- real table
@pytest.mark.integration
@pytest.mark.skipif(integration[1].args[0], reason="DATABASE_URL not set")
def test_db_sink_inserts_once() -> None:
    assert DATABASE_URL is not None
    thread_id = f"invoice-tool{uuid.uuid4().hex[:10]}"
    calls: list[ToolCall] = []
    with psycopg.connect(DATABASE_URL, autocommit=True) as c:
        migrate(c)
        try:
            deps = record_tools(FakeWorld().deps(), calls.append)
            with tool_context(thread_id, "validate_vendor"):
                deps.load_terms(7, date(2026, 11, 1))
            insert = db_sink(DATABASE_URL)
            insert(calls[0])
            insert(calls[0])  # same id: no second row
            rows = c.execute(
                "SELECT node, tool, input ->> 'invoice_date', output ->> 'due_date', status, "
                "error, started_at FROM agent.tool_calls WHERE thread_id = %s",
                (thread_id,),
            ).fetchall()
        finally:
            c.execute("DELETE FROM agent.tool_calls WHERE thread_id = %s", (thread_id,))
    assert rows == [
        (
            "validate_vendor",
            "load_terms",
            "2026-11-01",
            "2026-12-01",
            "ok",
            None,
            calls[0].started_at,
        )
    ]
