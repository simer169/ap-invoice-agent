"""Compare ground-truth outcomes with what the agent (and any human) has done so far.

    uv run python evals/outcome_check.py --split dev|eval [--as-of YYYY-MM-DD]

Time-aware: a PARK_THEN_READY invoice is expected READY once its ready_day <= as-of (default: the
latest receiving date applied in mockerp), WAITING before. Human decisions (ATTACHED, or REJECTED by a
human per agent.audit_log) count as correct for invoices that should reach READY. Exact duplicates
are scored by their own email's message_id, never by the shared content-hash thread (that thread
belongs to the original invoice). Invoices the agent has not seen yet are NOT_RUN: listed, but kept
out of the accuracy.

The DB reads live in load_observed/default_as_of; everything else is pure and unit-tested.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import psycopg

from ap_agent.config import get_database_url

GROUND_TRUTH = Path(__file__).resolve().parent / "ground_truth.json"
AGENT_ACTOR = "invoice_graph"  # ap_agent.graph.deps.ACTOR
NOT_RUN = "NOT_RUN"
STALLED = "STALLED"  # the graph started the thread but never parked or rejected it (a crash)
DUPLICATE_CONTENT = "DUPLICATE_CONTENT"
EXPECTED_FLAG = {"ANOMALY_PRICE": "PRICE_OVER_TOLERANCE", "ANOMALY_AMOUNT": "AMOUNT_OUTLIER"}
NO_PO_FLAG = "PO_MATCHED_WITHOUT_NUMBER"
CLEAN_SCENARIOS = frozenset({"clean", "partial_completes", "partial_never"})
FP_SEVERITIES = frozenset({"warning", "block"})
# Human actions that settle an invoice (hold and refused attempts do not).
HUMAN_DECISIONS = frozenset({"DECISION_APPROVE", "DECISION_REJECT", "DECISION_RESOLVE"})


@dataclass(frozen=True)
class Observed:
    """What the DB says about one ground-truth invoice."""

    status: str = NOT_RUN  # WAITING/READY/EXCEPTION/ATTACHED/REJECTED, NOT_RUN or STALLED
    last_node: str | None = None  # last NODE_* audited (for STALLED threads)
    human_decided: bool = False  # an approve/reject/resolve audit row by a non-agent actor
    rejected_by: str | None = None  # "agent" | "human" | None
    flags: tuple[tuple[str, str], ...] = ()  # (code, severity) from anomaly_report.flags
    matched_po: str | None = None  # parked_invoices.po_number
    was_exception: bool = False  # the graph audited NODE_exception on this thread
    reasons: str = ""
    email_outcome: str | None = None  # processed_emails.outcome for THIS entry's message_id
    own_thread_status: str | None = None  # status of the thread this message_id started

    def has_flag(self, code: str) -> bool:
        return any(c == code for c, _ in self.flags)


@dataclass(frozen=True)
class Verdict:
    correct: bool | None  # None = NOT_RUN or STALLED (excluded from accuracy)
    actual: str  # short label for the report
    why: str = ""


@dataclass
class Result:
    entry: dict[str, Any]
    verdict: Verdict
    false_positives: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Report:
    per_scenario: dict[str, tuple[int, int]]  # scenario -> (correct, scored)
    correct: int
    scored: int
    not_run: list[str]
    stalled: list[Result]
    mismatches: list[Result]
    false_positives: list[Result]

    @property
    def accuracy(self) -> float | None:
        return 100.0 * self.correct / self.scored if self.scored else None


# ----------------------------------------------------------------------------- pure scoring
def _human_ok(obs: Observed) -> bool:
    """ATTACHED, or REJECTED by a human: a person settled an invoice that reached the queue."""
    return obs.status == "ATTACHED" or (obs.status == "REJECTED" and obs.rejected_by == "human")


def _label(obs: Observed) -> str:
    if obs.status == "REJECTED" and obs.rejected_by:
        return f"REJECTED({obs.rejected_by})"
    return obs.status


def _expects_ready(entry: dict[str, Any], as_of: date) -> bool:
    outcome = entry["expected_outcome"]
    if outcome == "PARK_THEN_READY":
        ready = entry.get("ready_day")
        return ready is not None and date.fromisoformat(ready) <= as_of
    return outcome == "READY"


def _score_duplicate(obs: Observed) -> Verdict:
    if obs.email_outcome is None:
        return Verdict(None, NOT_RUN, "duplicate email not processed yet")
    if obs.email_outcome == DUPLICATE_CONTENT:
        return Verdict(True, DUPLICATE_CONTENT)
    if obs.own_thread_status == "REJECTED":
        return Verdict(True, "REJECTED", "its own thread was rejected")
    label = f"{obs.email_outcome}/{obs.own_thread_status or 'no thread'}"
    return Verdict(False, label, "duplicate email was not caught")


def _score_no_po(entry: dict[str, Any], obs: Observed) -> Verdict:
    if obs.status == "EXCEPTION" or (obs.was_exception and obs.human_decided):
        return Verdict(True, _label(obs), obs.reasons)
    if obs.status == "READY" or _human_ok(obs):
        if not obs.has_flag(NO_PO_FLAG):
            return Verdict(False, _label(obs), f"no {NO_PO_FLAG} flag")
        true_po = entry.get("source_po")
        if obs.matched_po and obs.matched_po == true_po:
            return Verdict(True, f"{_label(obs)}+PO_MATCHED({obs.matched_po})")
        return Verdict(False, f"WRONG_PO({obs.matched_po})", f"true PO is {true_po}")
    return Verdict(False, _label(obs), obs.reasons)


def score(entry: dict[str, Any], obs: Observed, as_of: date) -> Verdict | None:
    """Verdict for one invoice; None if its expected outcome is not evaluated."""
    outcome = entry["expected_outcome"]
    if outcome == "REJECT_DUPLICATE":
        return _score_duplicate(obs)
    if obs.status == NOT_RUN:
        return Verdict(None, NOT_RUN, "no thread yet")
    if obs.status == STALLED:
        return Verdict(None, STALLED, f"thread stopped after {obs.last_node or '?'}")

    if outcome in ("READY", "PARK_THEN_READY", "STAYS_WAITING"):
        if _expects_ready(entry, as_of):
            ok = obs.status == "READY" or _human_ok(obs)
        else:
            ok = obs.status == "WAITING"
        return Verdict(ok, _label(obs), obs.reasons)

    if outcome in EXPECTED_FLAG:
        code = EXPECTED_FLAG[outcome]
        if not (obs.status == "READY" or _human_ok(obs)):
            return Verdict(False, _label(obs), obs.reasons)
        if not obs.has_flag(code):
            return Verdict(False, "NO_FLAG", f"{code} missing; status {_label(obs)}")
        return Verdict(True, f"{_label(obs)}+{code}")

    if outcome == "EXCEPTION_NO_PO":
        return _score_no_po(entry, obs)
    if outcome.startswith("EXCEPTION_"):
        ok = obs.status == "EXCEPTION" or (obs.was_exception and obs.human_decided)
        return Verdict(ok, _label(obs), obs.reasons)
    return None


def false_positive_flags(entry: dict[str, Any], obs: Observed) -> list[tuple[str, str]]:
    """Warning/block flags on an invoice that should have none (clean or partial scenarios)."""
    scenario = entry.get("underlying_scenario") or entry.get("scenario")
    if scenario not in CLEAN_SCENARIOS:
        return []
    return [(c, s) for c, s in obs.flags if s in FP_SEVERITIES]


def expected_label(entry: dict[str, Any], as_of: date) -> str:
    outcome = entry["expected_outcome"]
    if outcome == "PARK_THEN_READY":
        state = "READY" if _expects_ready(entry, as_of) else "WAITING"
        return f"{state} (ready {entry.get('ready_day')})"
    return outcome


def evaluate(
    entries: Iterable[dict[str, Any]],
    lookup: Any,
    as_of: date,
) -> list[Result]:
    """Score each entry. lookup(entry) -> Observed."""
    results: list[Result] = []
    for e in entries:
        obs: Observed = lookup(e)
        verdict = score(e, obs, as_of)
        if verdict is None:
            continue
        results.append(Result(e, verdict, false_positive_flags(e, obs)))
    return results


def summarize(results: list[Result]) -> Report:
    correct: Counter[str] = Counter()
    scored: Counter[str] = Counter()
    not_run: list[str] = []
    stalled: list[Result] = []
    mismatches: list[Result] = []
    for r in results:
        scenario = r.entry.get("scenario") or "?"
        if r.verdict.correct is None:
            if r.verdict.actual == STALLED:
                stalled.append(r)
            else:
                not_run.append(r.entry["id"])
            continue
        scored[scenario] += 1
        if r.verdict.correct:
            correct[scenario] += 1
        else:
            mismatches.append(r)
    return Report(
        per_scenario={s: (correct[s], scored[s]) for s in sorted(scored)},
        correct=sum(correct.values()),
        scored=sum(scored.values()),
        not_run=not_run,
        stalled=stalled,
        mismatches=mismatches,
        false_positives=[r for r in results if r.false_positives],
    )


def format_report(
    report: Report, split: str, as_of: date, as_of_source: str, as_of_dates: dict[str, str]
) -> str:
    lines = [f"split={split} as_of={as_of} ({as_of_source})", ""]
    w = max([len(s) for s in report.per_scenario] + [len("scenario")])
    lines.append(f"{'scenario'.ljust(w)}  correct/total")
    for s, (c, n) in report.per_scenario.items():
        lines.append(f"{s.ljust(w)}  {c:>7}/{n}")
    acc = report.accuracy
    acc_text = f"{acc:.1f}%" if acc is not None else "n/a"
    lines.append(
        f"\noverall accuracy: {report.correct}/{report.scored} = {acc_text}"
        "   (NOT_RUN and STALLED excluded)"
    )
    lines.append(f"\nnot run ({len(report.not_run)}): {', '.join(report.not_run) or '-'}")
    lines.append(f"\nstalled: started but never parked ({len(report.stalled)}):")
    for r in report.stalled:
        lines.append(f"  {r.entry['id']} [{r.entry.get('scenario')}] {r.verdict.why}")
    lines.append(f"\nmismatches ({len(report.mismatches)}):")
    for r in report.mismatches:
        e, v = r.entry, r.verdict
        why = f": {v.why}" if v.why else ""
        lines.append(
            f"  {e['id']} [{e.get('scenario')}] expected {as_of_dates[e['id']]}, got {v.actual}{why}"
        )
    lines.append(f"\nfalse-positive flags ({len(report.false_positives)}):")
    for r in report.false_positives:
        flags = ", ".join(f"{c} ({s})" for c, s in r.false_positives)
        lines.append(f"  {r.entry['id']} [{r.entry.get('scenario')}] {flags}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=("dev", "eval"), required=True)
    p.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=None,
        metavar="YYYY-MM-DD",
        help="day to evaluate at (default: latest receiving date in mockerp)",
    )
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- DB reads
def _thread_observation(conn: psycopg.Connection[Any], thread_id: str) -> dict[str, Any]:
    """Status, flags, PO and audit facts for one graph thread."""
    audit = conn.execute(
        "SELECT actor, action FROM agent.audit_log WHERE ref = %s ORDER BY at, id", (thread_id,)
    ).fetchall()
    nodes = [a for actor, a in audit if actor == AGENT_ACTOR and a.startswith("NODE_")]
    human = {a for actor, a in audit if actor != AGENT_ACTOR and a in HUMAN_DECISIONS}
    agent_actions = {a for actor, a in audit if actor == AGENT_ACTOR}
    row = conn.execute(
        "SELECT status, po_number, anomaly_report, anomalies "
        "FROM agent.parked_invoices WHERE thread_id = %s",
        (thread_id,),
    ).fetchone()
    if row:
        status, po_number, report, anomalies = row
    elif "NODE_reject" in agent_actions:
        status, po_number, report, anomalies = "REJECTED", None, None, None
    elif nodes:  # the graph ran some nodes but never parked or rejected: it crashed
        status, po_number, report, anomalies = STALLED, None, None, None
    else:
        status, po_number, report, anomalies = NOT_RUN, None, None, None
    rejected_by = None
    if status == "REJECTED":
        rejected_by = "human" if "DECISION_REJECT" in human else "agent"
    flags = tuple(
        (str(f.get("code")), str(f.get("severity"))) for f in (report or {}).get("flags") or []
    )
    return {
        "status": status,
        "last_node": nodes[-1].removeprefix("NODE_") if nodes else None,
        "human_decided": bool(human),
        "rejected_by": rejected_by,
        "flags": flags,
        "matched_po": po_number,
        "was_exception": "NODE_exception" in agent_actions,
        "reasons": "; ".join(anomalies or []),
    }


def load_observed(conn: psycopg.Connection[Any], entry: dict[str, Any]) -> Observed:
    if entry["expected_outcome"] == "REJECT_DUPLICATE":
        msg_id = entry.get("message_id")
        row = conn.execute(
            "SELECT outcome FROM agent.processed_emails WHERE message_id = %s", (msg_id,)
        ).fetchone()
        own = conn.execute(
            "SELECT ref FROM agent.audit_log WHERE action = 'RUN_REQUESTED' "
            "AND details -> 'email' ->> 'message_id' = %s LIMIT 1",
            (msg_id,),
        ).fetchone()
        own_status = _thread_observation(conn, own[0])["status"] if own else None
        return Observed(
            email_outcome=row[0] if row else None,
            own_thread_status=None if own_status == NOT_RUN else own_status,
        )
    return Observed(**_thread_observation(conn, f"invoice-{entry['pdf_sha256']}"))


def default_as_of(conn: psycopg.Connection[Any]) -> date | None:
    row = conn.execute("SELECT max(received_at)::date FROM mockerp.receiving_reports").fetchone()
    return row[0] if row else None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    url = get_database_url()
    if not url:
        print("FAIL: DATABASE_URL is not set (see .env.example).")
        return 1
    data = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    entries = [e for e in data["invoices"] if e.get("split") == args.split]
    with psycopg.connect(url, connect_timeout=10) as conn:
        as_of, source = args.as_of, "--as-of"
        if as_of is None:
            as_of, source = default_as_of(conn), "latest receipt in mockerp"
        if as_of is None:
            as_of, source = date.fromisoformat(data["demo_today"]), "no receipts; demo_today"
        results = evaluate(entries, lambda e: load_observed(conn, e), as_of)

    report = summarize(results)
    expected = {r.entry["id"]: expected_label(r.entry, as_of) for r in results}
    print(format_report(report, args.split, as_of, source, expected))
    return 0 if not report.mismatches else 2


if __name__ == "__main__":
    sys.exit(main())
