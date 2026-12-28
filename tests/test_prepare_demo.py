"""scripts/prepare_demo.py: readiness checks, what a reset touches, and when it refuses.

Timelines come from the real graph with fake tools. The integration tests roll back.
"""

import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest

from ap_agent.activity import GraphReader, build_activity
from ap_agent.graph.checkpointer import setup_checkpointer
from data_gen.stars import load_stars
from graph_fakes import FakeWorld
from test_activity import TID, WOKEN, Harness
from tools_seed import DATABASE_URL, connect, integration

import prepare_demo as pd  # isort: skip  (scripts/ is put on sys.path by tools_seed)

STARS = {s.story: s for s in load_stars()}
PRICE = {"code": "PRICE_OVER_TOLERANCE", "severity": "warning", "message": "m", "evidence": {}}


def _world(**attrs: Any) -> FakeWorld:
    w = FakeWorld()
    for k, v in attrs.items():
        setattr(w, k, v)
    return w


def _anomaly(explanation: str | None = "because", *flags: dict[str, Any]) -> dict[str, Any]:
    return {"flags": list(flags), "similar_invoices": [], "explanation": explanation}


def _resumed() -> Harness:
    world = _world(fully_received=False)
    h = Harness(world).run()
    world.fully_received = True
    return h.run_more(WOKEN)


def _problems(story: str, h: Harness) -> list[str]:
    reader = GraphReader(h.graph)
    cps = reader.checkpoints(TID)
    activity = build_activity(TID, cps, h.rows, reader)
    return pd.find_problems(STARS[story], cps[-1].values if cps else {}, activity, h.rows)  # type: ignore[index]


def _good(story: str) -> Harness:
    if story == "resumed":
        return _resumed()
    worlds = {
        "clean": _world(),
        "price": _world(anomaly=_anomaly("because", PRICE)),
        "reissue": _world(duplicate={"kind": "reissue", "existing_ref": "invoice-old"}),
        "unknown_vendor": _world(vendor={"vendor_id": None, "method": "none", "score": 0.0}),
    }
    return Harness(worlds[story]).run()


# ------------------------------------------------------------------------------- the star list
def test_stars_are_five_different_stories() -> None:
    stars = load_stars()
    assert [s.story for s in stars] == ["clean", "resumed", "price", "reissue", "unknown_vendor"]
    assert len({s.thread_id for s in stars}) == 5
    assert STARS["resumed"].ready_day and STARS["resumed"].po_number


def test_another_dataset_is_noticed(tmp_path: Path) -> None:
    other = tmp_path / "gt.json"
    other.write_text(json.dumps({"invoices": [{"id": "INV-052", "scenario": "reissue"}]}))
    with pytest.raises(ValueError, match="INV-052 is not a clean invoice"):
        load_stars(other)


# ----------------------------------------------------------------------------------- readiness
@pytest.mark.parametrize("story", list(STARS))
def test_each_story_is_ready_only_as_itself(story: str) -> None:
    h = _good(story)
    assert _problems(story, h) == []
    for other in STARS:
        if other != story:
            assert _problems(other, h), f"a {story} invoice passed as {other}"


def test_missing_lookups_failures_and_decisions_are_problems() -> None:
    old = _good("clean")
    old.rows.tool_calls.clear()
    assert _problems("clean", old) == ["lookup details not recorded for 7 step(s)"]

    failed = _good("clean")
    failed.rows.tool_calls[0].status = "error"
    assert _problems("clean", failed) == ["a lookup failed"]

    held = _good("clean").run_more({"decision": "hold", "user": "dana", "note": ""})
    assert "already decided on by dana" in _problems("clean", held)
    assert _problems("clean", Harness()) == ["not processed yet"]
    unexplained = Harness(_world(anomaly=_anomaly(None, PRICE))).run()
    assert _problems("price", unexplained) == ["has no AI explanation"]


# ------------------------------------------------------------------------------------ planning
@pytest.fixture
def planned(monkeypatch: pytest.MonkeyPatch) -> Any:
    """inspect() over a harness, with the database questions answered by keyword."""

    def plan(story: str, h: Harness, received: bool = False, cannot: str = "") -> pd.Plan:
        star = STARS[story].model_copy(update={"thread_id": TID})  # type: ignore[index]
        monkeypatch.setattr(pd, "activity_rows", lambda conn, t, po: h.rows)
        monkeypatch.setattr(pd, "_fully_received", lambda conn, po: received)
        monkeypatch.setattr(pd, "_undelivered", lambda conn, s: ["RR-9 on 2026-11-18"])
        monkeypatch.setattr(pd, "_cannot_rerun", lambda conn, s: cannot)
        monkeypatch.setattr(pd, "reset_counts", lambda conn, t: {"checkpoints": 9})
        return pd.inspect(None, h.graph, star)[0]  # type: ignore[arg-type]

    return plan


def test_plan_for_each_situation(planned: Any) -> None:
    assert planned("clean", _good("clean")).action == "none"

    old = _good("clean")
    old.rows.tool_calls.clear()
    plan = planned("clean", old)
    assert plan.action == "reset" and "delete 9 checkpoints" in pd.describe_change(plan)
    costly = planned("clean", old, cannot="no saved AI extraction")
    assert costly.action == "blocked" and "no saved AI extraction" in pd.describe_change(costly)

    held = _good("clean").run_more({"decision": "hold", "user": "dana", "note": ""})
    assert planned("clean", held).action == "blocked"

    parked = Harness(_world(fully_received=False)).run()
    plan = planned("resumed", parked)
    assert plan.action == "resume" and not plan.counts  # nothing to delete, only the goods
    parked.rows.tool_calls.clear()
    assert planned("resumed", parked).action == "reset"
    assert planned("resumed", parked, received=True).action == "blocked"  # it would not park


# ------------------------------------------------------------------------- asking before change
def _run(monkeypatch: pytest.MonkeyPatch, actions: list[str], **kw: Any) -> tuple[int, list[str]]:
    done: list[str] = []
    stars = list(STARS.values())[: len(actions)]
    plans = iter(
        [pd.Plan(s, [] if a == "none" else ["x"], a) for s, a in zip(stars, actions, strict=True)]
    )
    ready = ((pd.Plan(s, []), None) for s in stars)
    monkeypatch.setattr(
        pd, "inspect", lambda c, g, s: next(((p, None) for p in plans), None) or next(ready)
    )
    monkeypatch.setattr(pd, "prepare", lambda c, g, p: done.append(p.star.story))
    return pd.run(None, None, stars, **kw), done  # type: ignore[arg-type]


def test_nothing_changes_without_apply_and_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(prompt: str) -> str:
        raise AssertionError("must not ask")

    assert _run(monkeypatch, ["reset"], apply=False, ask=never) == (1, [])
    for answer in ("", "y", "no"):
        assert _run(monkeypatch, ["reset"], apply=True, ask=lambda _, a=answer: a) == (1, [])
    assert _run(monkeypatch, ["none", "none"], apply=True, ask=never) == (0, [])
    assert _run(monkeypatch, ["blocked"], apply=True, ask=never) == (1, [])
    both = _run(monkeypatch, ["reset", "blocked", "resume"], apply=True, ask=lambda _: "yes")
    assert both == (0, ["clean", "price"])  # the blocked one is left alone


def test_paid_and_outside_calls_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from ap_agent.config import get_langfuse_config, get_slack_webhook_url

    monkeypatch.setenv("OPENROUTER_API_KEY", "real")
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.example/x")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    pd.switch_off_paid_and_outside_calls()
    assert pd.os.environ["OPENROUTER_API_KEY"] != "real"
    assert get_slack_webhook_url() is None
    assert get_langfuse_config() is None


# --------------------------------------------------------------------- what the reset touches
@pytest.fixture
def conn() -> Iterator[psycopg.Connection[Any]]:
    assert DATABASE_URL
    setup_checkpointer(DATABASE_URL)
    yield from connect()


def _seed(c: psycopg.Connection[Any]) -> str:
    tid = f"invoice-demo{uuid.uuid4().hex}"
    c.execute(
        "INSERT INTO agent.parked_invoices (thread_id, content_hash, status) "
        "VALUES (%s, %s, 'READY')",
        (tid, tid.removeprefix("invoice-")),
    )
    c.execute(
        "INSERT INTO langgraph.checkpoints (thread_id, checkpoint_id, checkpoint) "
        "VALUES (%s, '1', '{}')",
        (tid,),
    )
    c.execute(
        "INSERT INTO agent.tool_calls (id, thread_id, node, tool, status, duration_ms, started_at)"
        " VALUES (%s, %s, 'extract', 'extract', 'ok', 1, now())",
        (uuid.uuid4(), tid),
    )
    c.execute(
        "INSERT INTO agent.notifications (thread_id, kind, title, body) "
        "VALUES (%s, 'PO_RECEIVED', 't', 'b')",
        (tid,),
    )
    for actor, action in (
        ("email_watcher", "RUN_REQUESTED"),
        ("invoice_graph", "NODE_extract"),
        ("poller", "NEAR_DUE_ALERT"),
    ):
        _audit(c, actor, action, tid)
    return tid


def _audit(c: psycopg.Connection[Any], actor: str, action: str, tid: str) -> None:
    c.execute(
        "INSERT INTO agent.audit_log (actor, action, ref, details) VALUES (%s, %s, %s, '{}')",
        (actor, action, tid),
    )


@pytest.mark.integration
@integration[1]
def test_reset_touches_only_the_chosen_invoice(conn: psycopg.Connection[Any]) -> None:
    chosen, other = _seed(conn), _seed(conn)
    before = pd.reset_counts(conn, other)
    assert before["checkpoints"] == before["parked row"] == 1 and before["audit rows"] == 2
    pd.reset_thread(conn, chosen)
    assert not any(pd.reset_counts(conn, chosen).values())
    assert pd.reset_counts(conn, other) == before
    kept = conn.execute("SELECT action FROM agent.audit_log WHERE ref = %s", (chosen,)).fetchall()
    assert kept == [("RUN_REQUESTED",)]  # so that it can run again


@pytest.mark.integration
@integration[1]
def test_reset_refuses_after_a_human_decision(conn: psycopg.Connection[Any]) -> None:
    tid = _seed(conn)
    _audit(conn, "dana", "DECISION_HOLD", tid)
    before = pd.reset_counts(conn, tid)
    with pytest.raises(pd.PrepareError, match="a person has decided"):
        pd.reset_thread(conn, tid)
    assert pd.reset_counts(conn, tid) == before


def test_only_this_thread_is_resumed(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext

    from ap_agent import poller
    from data_gen import simulate

    star = STARS["resumed"]
    applied: list[str] = []
    resumed: list[str] = []
    schedule = [
        {"po_number": star.po_number, "delivery_date": "2026-11-18", "rr_number": "A"},
        {"po_number": star.po_number, "delivery_date": "2026-12-30", "rr_number": "LATER"},
        {"po_number": "GEN-OTHER", "delivery_date": "2026-11-01", "rr_number": "OTHER"},
    ]
    monkeypatch.setattr(simulate, "load_schedule", lambda: schedule)
    monkeypatch.setattr(
        simulate, "apply_day", lambda c, day, todo: applied.extend(d["rr_number"] for d in todo)
    )
    waiting = [SimpleNamespace(thread_id=t) for t in ("invoice-other", star.thread_id)]
    monkeypatch.setattr(poller, "find_received", lambda c: waiting)
    monkeypatch.setattr(
        poller, "resume_one", lambda g, c, row, now, n: resumed.append(row.thread_id)
    )
    db: Any = SimpleNamespace(transaction=nullcontext)
    pd._deliver_and_resume(db, None, star)
    assert applied == ["A"] and resumed == [star.thread_id]
