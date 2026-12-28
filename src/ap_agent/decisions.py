"""Human decisions: the only way the UI and the API change anything.

`submit_decision` resumes a paused invoice thread with Command(resume=...). The rules live in
graph.decision_rules and are enforced again inside the graph; checking here too gives a clear error
before anything runs. Nothing here initiates a payment.
"""

import logging
import threading
from collections.abc import Callable, Sequence
from typing import Any

import psycopg
from langgraph.types import Command
from psycopg.types.json import Jsonb

from ap_agent.config import get_database_url
from ap_agent.graph.decision_rules import validate_decision
from ap_agent.graph.runner import Graph, config_for

PAUSES = ("human_approval", "human_review")

log = logging.getLogger(__name__)

# actor, thread_id, details
RefusalAudit = Callable[[str, str, dict[str, Any]], None]

_lock = threading.Lock()
_graph: Graph | None = None


class DecisionError(ValueError):
    """The decision was refused (unknown thread, not waiting, or it breaks a rule)."""


class UnknownThreadError(DecisionError):
    """No saved state for this thread."""


class DecisionConflictError(DecisionError):
    """The thread's state does not allow a decision now (not paused, or changed under us)."""


def default_graph() -> Graph:
    """Real graph on DATABASE_URL, built once per process (pool + checkpointer)."""
    global _graph
    with _lock:
        if _graph is None:
            url = get_database_url()
            if not url:
                raise RuntimeError("DATABASE_URL is not set; see .env.example.")
            from ap_agent.graph.checkpointer import make_checkpointer, make_pool
            from ap_agent.graph.deps import prod_deps
            from ap_agent.graph.graph import build_graph

            _graph = build_graph(prod_deps(url), make_checkpointer(make_pool(url)))
        return _graph


def _write_refusal(actor: str, thread_id: str, details: dict[str, Any]) -> None:
    url = get_database_url()
    if not url:
        return
    with psycopg.connect(url, autocommit=True, connect_timeout=3) as conn:
        conn.execute(
            "INSERT INTO agent.audit_log (actor, action, ref, details) "
            "VALUES (%s, 'DECISION_REFUSED', %s, %s)",
            (actor, thread_id, Jsonb(details)),
        )


def _audit_refusal(
    audit: RefusalAudit | None,
    thread_id: str,
    decision: dict[str, Any],
    waiting: str | None,
    error: str,
) -> None:
    """Best effort: the caller still gets the refusal when the audit row cannot be written.

    `stage` tells these rows from refusals inside the graph, which have a checkpoint.
    """
    if audit is None:
        return
    actor = str(decision.get("user") or "").strip() or "unknown"
    details = {
        "decision": str(decision.get("decision") or ""),
        "note": str(decision.get("note") or "").strip(),
        "error": error,
        "waiting_for": waiting,
        "stage": "before_graph",
    }
    try:
        audit(actor, thread_id, details)
    except Exception as exc:  # noqa: BLE001
        log.warning("refusal not audited for %s: %s", thread_id, type(exc).__name__)


def submit_decision(
    thread_id: str,
    decision: dict[str, Any],
    *,
    graph: Graph | None = None,
    audit: RefusalAudit | None = None,
) -> str:
    """Resume `thread_id` with a decision and return its new status.

    approve | reject | hold for a READY invoice;
    resolve (vendor_id?, po_id?) | reject for an exception. Always with `user` and `note`.
    Raises UnknownThreadError for an unknown thread, DecisionConflictError when it is not waiting
    for a decision (or the graph refused it), and DecisionError when the decision breaks a rule
    (for example approving past a block flag without a note). Refusals of a known thread are
    audited: through `audit`, or in the database when this is the real graph.
    """
    g = graph or default_graph()
    if audit is None and g is _graph:  # a graph passed in by a test never writes to the database
        audit = _write_refusal
    snap = g.get_state(config_for(thread_id))
    if not snap.created_at:
        raise UnknownThreadError(f"unknown thread {thread_id}")
    values = dict(snap.values or {})
    waiting = next((i.value.get("waiting_for") for t in snap.tasks for i in t.interrupts), None)
    if waiting not in PAUSES:
        conflict = (
            f"thread {thread_id} is not waiting for a decision "
            f"(status {values.get('status', 'NEW')}, waiting_for {waiting})"
        )
        _audit_refusal(audit, thread_id, decision, waiting, conflict)
        raise DecisionConflictError(conflict)
    error = validate_decision(values, waiting, decision)
    if error:
        _audit_refusal(audit, thread_id, decision, waiting, error)
        raise DecisionError(error)
    g.invoke(Command(resume=decision), config_for(thread_id))
    after = dict(g.get_state(config_for(thread_id)).values or {})
    if after.get("decision_error"):  # the graph refused it (state changed under us)
        raise DecisionConflictError(str(after["decision_error"]))
    return str(after.get("status", "NEW"))


def mark_notifications_read(ids: Sequence[int] | None = None) -> int:
    """Mark notifications read (all unread when `ids` is None). Returns how many changed."""
    url = get_database_url()
    if not url:
        raise RuntimeError("DATABASE_URL is not set; see .env.example.")
    with psycopg.connect(url, autocommit=True, connect_timeout=10) as conn:
        cur = conn.execute(
            "UPDATE agent.notifications SET read_at = now() "
            "WHERE read_at IS NULL AND (%(ids)s::bigint[] IS NULL OR id = ANY(%(ids)s))",
            {"ids": list(ids) if ids is not None else None},
        )
        return cur.rowcount
