"""Check that the five demo invoices are ready to show, with full activity, and print their links.

    uv run python scripts/prepare_demo.py            # check only, changes nothing
    uv run python scripts/prepare_demo.py --apply    # list what would be reset, ask, reprocess

--apply touches only invoices that are not ready. It deletes that invoice's run state (checkpoints,
parked row, tool calls, graph and poller audit rows, notifications) and runs it again. It keeps
the PDF, the email, the saved AI extraction and explanation. An invoice a person has decided on is
never reset. The OpenRouter key, Slack and Langfuse are switched off for the run, so nothing can be
spent or posted: a missing saved AI result makes the run fail instead.
"""

import argparse
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # data_gen is not an installed package
    sys.path.insert(0, str(ROOT))

import psycopg

from ap_agent.activity import GraphReader, InvoiceActivity, build_activity
from ap_agent.config import get_database_url, get_settings
from ap_agent.graph.deps import ACTOR as GRAPH_ACTOR
from ap_agent.mail.watcher import ACTOR as WATCHER_ACTOR
from ap_agent.poller import ACTOR as POLLER_ACTOR
from ap_agent.ui_queries import ActivityRows, activity_rows
from data_gen.stars import Star, load_stars

DASHBOARD_URL = "http://localhost:8501"
MACHINES = [GRAPH_ACTOR, POLLER_ACTOR, WATCHER_ACTOR]  # every other audit actor is a person
EXPECTED_STATUS = {
    "clean": "READY",
    "resumed": "READY",
    "price": "READY",
    "reissue": "EXCEPTION",
    "unknown_vendor": "EXCEPTION",
}
_BROKEN = {"failed", "not_saved", "not_finished"}
_HAS_DECISION = (
    "SELECT actor FROM agent.audit_log WHERE ref = %(t)s AND actor <> ALL(%(machines)s) LIMIT 1"
)

# What a reset deletes for one thread: label -> (table, condition).
_RESET: dict[str, tuple[str, str]] = {
    "checkpoint writes": ("langgraph.checkpoint_writes", "thread_id = %(t)s"),
    "checkpoint blobs": ("langgraph.checkpoint_blobs", "thread_id = %(t)s"),
    "checkpoints": ("langgraph.checkpoints", "thread_id = %(t)s"),
    "parked row": ("agent.parked_invoices", "thread_id = %(t)s"),
    "tool calls": ("agent.tool_calls", "thread_id = %(t)s"),
    "audit rows": ("agent.audit_log", "ref = %(t)s AND actor = ANY(%(actors)s)"),
    "notifications": ("agent.notifications", "thread_id = %(t)s"),
}


class PrepareError(RuntimeError):
    """This invoice cannot be prepared; the message says why."""


# ------------------------------------------------------------------------------ checking (pure)
def person_in(rows: ActivityRows) -> str | None:
    return next((a.actor for a in rows.audits if a.actor not in MACHINES), None)


def _story_problem(star: Star, state: dict[str, Any], activity: InvoiceActivity) -> str | None:
    report = state.get("anomaly_report") or {}
    codes = {f["code"] for f in report.get("flags") or [] if f["severity"] != "info"}
    statuses = {s.status for s in activity.steps}
    if star.story == "clean" and (codes or "parked" in statuses):
        return "should have no flags and no waiting"
    if star.story == "resumed" and not {"parked", "resumed"} <= statuses:
        return "has not been parked and then resumed"
    if star.story == "price" and "PRICE_OVER_TOLERANCE" not in codes:
        return "has no price flag"
    if star.story == "price" and not report.get("explanation"):
        return "has no AI explanation"
    if star.story == "reissue" and (state.get("duplicate") or {}).get("kind") != "reissue":
        return "was not recognised as re-issued"
    if star.story == "unknown_vendor" and (state.get("vendor") or {"vendor_id": 0}).get(
        "vendor_id"
    ):
        return "its vendor was found"
    return None


def activity_problems(activity: InvoiceActivity) -> list[str]:
    """Why the timeline is not complete enough to show."""
    out: list[str] = []
    missing = [s.node for s in activity.steps if s.tool_calls_note]
    if missing:
        out.append(f"lookup details not recorded for {len(missing)} step(s)")
    broken = [s.title for s in activity.steps if s.status in _BROKEN]
    if broken:
        out.append("; ".join(broken))
    if any(c.status != "ok" for s in activity.steps for c in s.tool_calls):
        out.append("a lookup failed")
    return out


def find_problems(
    star: Star, state: dict[str, Any], activity: InvoiceActivity | None, rows: ActivityRows
) -> list[str]:
    """Everything that stops this invoice from being shown. Empty = ready."""
    if activity is None:
        return ["the email watcher has not queued this invoice"]
    if activity.status == "NEW":
        return ["not processed yet"]
    out: list[str] = []
    if who := person_in(rows):
        out.append(f"already decided on by {who}")
    if activity.status != EXPECTED_STATUS[star.story]:
        out.append(f"status is {activity.status}, expected {EXPECTED_STATUS[star.story]}")
    if story := _story_problem(star, state, activity):
        out.append(story)
    return out + activity_problems(activity)


# ------------------------------------------------------------------------------------ planning
Action = Literal["none", "resume", "reset", "blocked"]


@dataclass
class Plan:
    star: Star
    problems: list[str]
    action: Action = "none"
    why_blocked: str = ""
    counts: dict[str, int] = field(default_factory=dict)
    deliveries: list[str] = field(default_factory=list)


def _deliveries(star: Star) -> list[dict[str, object]]:
    from data_gen.simulate import load_schedule

    if star.story != "resumed" or star.ready_day is None:
        return []
    return [
        d
        for d in load_schedule()
        if d["po_number"] == star.po_number
        and date.fromisoformat(str(d["delivery_date"])) <= star.ready_day
    ]


def reset_counts(conn: psycopg.Connection[Any], thread_id: str) -> dict[str, int]:
    params = {"t": thread_id, "actors": [GRAPH_ACTOR, POLLER_ACTOR]}
    out: dict[str, int] = {}
    for label, (table, where) in _RESET.items():
        row = conn.execute(f"SELECT count(*) FROM {table} WHERE {where}", params).fetchone()  # type: ignore[arg-type]
        assert row
        out[label] = int(row[0])
    return out


def _cannot_rerun(conn: psycopg.Connection[Any], star: Star) -> str:
    """Why a rerun would fail or cost money ("" = it is safe). Checked before anything is deleted."""
    from ap_agent.extract.cache import get_cached
    from ap_agent.mail.storage import default_storage

    row = conn.execute(
        "SELECT details ->> 's3_key', details -> 'email' ->> 'received_at' FROM agent.audit_log "
        "WHERE ref = %s AND action = 'RUN_REQUESTED' ORDER BY id LIMIT 1",
        (star.thread_id,),
    ).fetchone()
    if row is None or not row[0]:
        return "the email watcher has not queued it; run the watcher first"
    s = get_settings()
    received = date.fromisoformat(row[1][:10]) if row[1] else None
    content_hash = star.thread_id.removeprefix("invoice-")
    if get_cached(conn, content_hash, s.EXTRACT_MODEL, received, s.DATE_ORDER) is None:
        return "no saved AI extraction for the current EXTRACT_MODEL; a rerun would cost money"
    if star.story == "price":
        saved = conn.execute(
            "SELECT 1 FROM agent.anomaly_explanations WHERE thread_id = %s", (star.thread_id,)
        ).fetchone()
        if saved is None:
            return "no saved AI explanation; a rerun would cost money"
    try:
        default_storage().read(row[0])
    except Exception as exc:  # noqa: BLE001 - any storage problem means: do not delete anything
        return f"the PDF cannot be read from S3 ({type(exc).__name__})"
    return ""


def _fully_received(conn: psycopg.Connection[Any], po_number: str | None) -> bool:
    row = conn.execute(
        "SELECT fully_received FROM mockerp.po_receipt_status WHERE po_number = %s", (po_number,)
    ).fetchone()
    return bool(row and row[0])


def _undelivered(conn: psycopg.Connection[Any], star: Star) -> list[str]:
    todo = _deliveries(star)
    done = {
        r[0]
        for r in conn.execute(
            "SELECT rr_number FROM mockerp.receiving_reports WHERE rr_number = ANY(%s)",
            ([d["rr_number"] for d in todo],),
        ).fetchall()
    }
    return [f"{d['rr_number']} on {d['delivery_date']}" for d in todo if d["rr_number"] not in done]


def inspect(
    conn: psycopg.Connection[Any], graph: Any, star: Star
) -> tuple[Plan, InvoiceActivity | None]:
    """Read one invoice and decide what it needs. Read-only."""
    reader = GraphReader(graph)
    cps = reader.checkpoints(star.thread_id)
    state = cps[-1].values if cps else {}
    rows = activity_rows(conn, star.thread_id, (state.get("po") or {}).get("po_id"))
    activity = build_activity(star.thread_id, cps, rows, reader)
    plan = Plan(star, find_problems(star, state, activity, rows))
    if not plan.problems:
        return plan, activity
    if who := person_in(rows):
        plan.action, plan.why_blocked = "blocked", f"{who} decided on it; that record is kept"
        return plan, activity
    if star.story == "resumed":
        plan.deliveries = _undelivered(conn, star)
        parked = activity is not None and activity.status == "WAITING"
        if parked and activity and not activity_problems(activity):
            plan.action = "resume"  # already parked with full activity: only the goods are missing
            return plan, activity
        if _fully_received(conn, star.po_number):
            plan.action = "blocked"
            plan.why_blocked = (
                "its goods have all arrived, so a new run would not park. "
                "Rebuild the dataset (data_gen.build) to show this story again"
            )
            return plan, activity
    why = _cannot_rerun(conn, star)
    if why:
        plan.action, plan.why_blocked = "blocked", why
        return plan, activity
    plan.action = "reset"
    plan.counts = reset_counts(conn, star.thread_id)
    return plan, activity


# ------------------------------------------------------------------------------------ changing
def reset_thread(conn: psycopg.Connection[Any], thread_id: str) -> None:
    """Delete one invoice's run state, all or nothing. Refuses if a person has decided on it."""
    params = {"t": thread_id, "actors": [GRAPH_ACTOR, POLLER_ACTOR], "machines": MACHINES}
    with conn.transaction():
        # Locks the row first, so a decision cannot slip in between the check and the delete.
        parked = conn.execute(
            "SELECT decided_by FROM agent.parked_invoices WHERE thread_id = %(t)s FOR UPDATE",
            params,
        ).fetchone()
        person = conn.execute(_HAS_DECISION, params).fetchone()
        if person or (parked and parked[0]):
            raise PrepareError("a person has decided on it; not reset")
        for table, where in _RESET.values():
            conn.execute(f"DELETE FROM {table} WHERE {where}", params)  # type: ignore[arg-type]


def _run(conn: psycopg.Connection[Any], graph: Any, star: Star) -> None:
    from ap_agent.graph.runner import pending_threads, run_thread

    todo = [s for s in pending_threads(conn) if s["thread_id"] == star.thread_id]
    if not todo:
        raise PrepareError("it is no longer queued")
    result = run_thread(graph, todo[0])
    if result.error:
        raise PrepareError(f"the run stopped: {result.error}")


def _deliver_and_resume(conn: psycopg.Connection[Any], graph: Any, star: Star) -> None:
    """Only this PO's deliveries and only this thread: no other parked invoice is woken."""
    from ap_agent.notify import notify
    from ap_agent.poller import find_received, resume_one
    from data_gen.simulate import apply_day

    assert star.ready_day
    with conn.transaction():
        apply_day(conn, star.ready_day, _deliveries(star))
    row = next((r for r in find_received(conn) if r.thread_id == star.thread_id), None)
    if row is None:
        raise PrepareError(f"{star.po_number} is not fully received after its deliveries")
    resume_one(graph, conn, row, datetime.now(UTC), notify)


def prepare(conn: psycopg.Connection[Any], graph: Any, plan: Plan) -> None:
    if plan.action == "reset":
        reset_thread(conn, plan.star.thread_id)
        _run(conn, graph, plan.star)
    if plan.action in ("reset", "resume") and plan.star.story == "resumed":
        _deliver_and_resume(conn, graph, plan.star)


def switch_off_paid_and_outside_calls() -> None:
    """For this process only. Must run before the settings are first read."""
    os.environ["OPENROUTER_API_KEY"] = "switched-off-by-prepare-demo"
    os.environ["SLACK_WEBHOOK_URL"] = ""
    os.environ["LANGFUSE_PUBLIC_KEY"] = os.environ["LANGFUSE_SECRET_KEY"] = ""  # no traces


# ------------------------------------------------------------------------------------ printing
def describe(plan: Plan, activity: InvoiceActivity | None, base_url: str) -> str:
    s = plan.star
    lines = [
        f"[{'NOT READY' if plan.problems else 'READY'}] {s.title}: {s.vendor} {s.invoice_number}"
    ]
    if activity and not plan.problems:
        calls = sum(len(st.tool_calls) for st in activity.steps)
        cost = f"${activity.ai_totals.cost_usd:.4f}" if activity.ai_totals.complete else "unknown"
        lines.append(f"    {len(activity.steps)} steps, {calls} lookups, AI cost {cost}")
    lines += [f"    - {p}" for p in plan.problems]
    lines.append(f"    {base_url.rstrip('/')}/activity?thread_id={s.thread_id}")
    return "\n".join(lines)


def describe_change(plan: Plan) -> str:
    name = f"{plan.star.vendor} {plan.star.invoice_number}"
    if plan.action == "blocked":
        return f"  {name}: CANNOT be prepared: {plan.why_blocked}"
    parts: list[str] = []
    if plan.action == "reset":
        counts = ", ".join(f"{n} {label}" for label, n in plan.counts.items() if n)
        parts.append(f"delete {counts or 'nothing'}; run it again")
    if plan.deliveries:
        parts.append(f"receive {', '.join(plan.deliveries)} for {plan.star.po_number}")
    if plan.star.story == "resumed":
        parts.append("resume it")
    return f"  {name}: {'; '.join(parts)}"


def _report(conn: psycopg.Connection[Any], graph: Any, stars: list[Star], url: str) -> list[Plan]:
    plans: list[Plan] = []
    for star in stars:
        plan, activity = inspect(conn, graph, star)
        print(describe(plan, activity, url))
        plans.append(plan)
    ready = sum(not p.problems for p in plans)
    print(f"\n{ready} of {len(plans)} demo invoices are ready.")
    return plans


def run(
    conn: psycopg.Connection[Any],
    graph: Any,
    stars: list[Star],
    *,
    apply: bool,
    url: str = DASHBOARD_URL,
    ask: Callable[[str], str] = input,
) -> int:
    """0 when all are ready."""
    plans = _report(conn, graph, stars, url)
    todo = [p for p in plans if p.action != "none"]
    if not todo:
        return 0
    print("\nTo prepare them, this would change:" if not apply else "\nThis will change:")
    print("\n".join(describe_change(p) for p in todo))
    print("  Kept: PDFs, emails, saved AI extractions and explanations.")
    work = [p for p in todo if p.action != "blocked"]
    if not apply:
        print("\nNothing was changed. Run again with --apply to do it.")
        return 1
    if not work or ask("\nType 'yes' to continue: ").strip().lower() != "yes":
        print("Nothing was changed.")
        return 1
    for p in work:
        print(f"Preparing {p.star.vendor} {p.star.invoice_number} ...", flush=True)
        try:
            prepare(conn, graph, p)
        except PrepareError as exc:
            print(f"  FAIL: {exc}. Fix the cause and run --apply again.")
            return 1
    print()
    return 0 if all(not p.problems for p in _report(conn, graph, stars, url)) else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check or prepare the five demo invoices.")
    p.add_argument("--apply", action="store_true", help="reprocess the ones that are not ready")
    p.add_argument("--dashboard-url", default=DASHBOARD_URL, help=f"default: {DASHBOARD_URL}")
    args = p.parse_args(argv)

    switch_off_paid_and_outside_calls()
    url = get_database_url()
    if not url:
        print("FAIL: DATABASE_URL is not set (see .env.example).")
        return 1
    try:
        stars = load_stars()
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1

    from ap_agent.graph.checkpointer import make_checkpointer, make_pool
    from ap_agent.graph.deps import prod_deps
    from ap_agent.graph.graph import build_graph

    pool = make_pool(url)
    try:
        graph = build_graph(prod_deps(url), make_checkpointer(pool))
        with psycopg.connect(url, autocommit=True, connect_timeout=10) as conn:
            return run(conn, graph, stars, apply=args.apply, url=args.dashboard_url)
    except psycopg.Error as exc:
        print(f"FAIL: {type(exc).__name__}: {str(exc).splitlines()[0]}")
        return 1
    finally:
        pool.close()


if __name__ == "__main__":
    sys.exit(main())
