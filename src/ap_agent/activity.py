"""One ordered timeline per invoice, for GET /invoices/{thread_id}/activity.

Pure code over rows (ui_queries.activity_rows) and saved checkpoints: no SQL, no LLM, and nothing
here can run or resume the graph. Two rules shape it:

- Checkpoints decide the order. They and the tool calls use the app's clock, audit rows use the
  database's, so audit rows are matched to node runs by sequence, not by comparing times.
- `done_by` says who really did the work. Python always chooses the tools; the LLM only reads the
  PDF and explains anomaly flags.
"""

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from itertools import pairwise
from typing import Any, Literal

from langgraph.graph import END, START
from pydantic import BaseModel

from ap_agent.graph.runner import Graph, config_for
from ap_agent.ui_queries import ActivityRows, AuditEvent, ExtractionMeta, ToolCallRow

DoneBy = Literal["ai", "sql", "code", "person"]
StepStatus = Literal[
    "done",
    "attention",  # the check worked and found something
    "failed",
    "exception",
    "parked",
    "waiting",  # paused right now
    "resumed",
    "approved",
    "rejected",
    "held",
    "resolved",
    "refused",
    "not_saved",  # ran, but crashed before its result was saved
    "not_finished",
]

NOT_RECORDED = "lookup details not recorded"
TOOL_NODES = frozenset(
    {
        "extract",
        "validate_vendor",
        "duplicate_check",
        "match_po",
        "check_receipt",
        "price_check",
        "anomaly_check",
        "attach_to_mockerp",
    }
)
_REVIEW_NODES = {"human_review", "exception_review"}
_PAUSE_NODE = {
    "human_approval": "human_review",
    "human_review": "exception_review",
    "po_fully_received": "wait",
}
_CLOCK_SLACK = timedelta(seconds=5)  # database clock against app clock


# ----------------------------------------------------------------------------------- response
class ToolCallInfo(BaseModel):
    tool: str
    called_by: Literal["python"] = "python"  # never the AI: the graph's code picks every tool
    status: str
    input: Any = None
    output: Any = None
    error: str | None = None
    duration_ms: int
    started_at: datetime


class AiUse(BaseModel):
    purpose: Literal["read_invoice", "explain_flags"]
    model: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    retries: int | None = None
    from_cache: bool | None = None  # None: cannot be told from what was recorded
    cost_usd: float | None = None  # spent by this step: 0 from cache, None when unknown
    original_cost_usd: float | None = None  # what the stored result cost when it was made
    note: str | None = None


class StepPart(BaseModel):
    title: str
    done_by: DoneBy | None  # None: this part did not run
    status: Literal["done", "attention", "failed", "not_needed"]
    reason: str
    ai: AiUse | None = None


class ActivityStep(BaseModel):
    seq: int
    time: datetime  # real run time, never a simulated business date
    finished_at: datetime | None = None
    node: str | None  # None: an event outside the graph (email intake, alerts)
    visit: int | None = None  # 1, 2, ... when a node ran more than once
    title: str
    reason: str
    done_by: DoneBy
    person: str | None = None
    status: StepStatus
    tool_calls: list[ToolCallInfo] = []
    tool_calls_note: str | None = None
    ai: AiUse | None = None
    parts: list[StepPart] = []


class GraphNode(BaseModel):
    id: str
    used: bool
    visits: int  # finished runs; a node paused right now is `current`
    current: bool


class GraphEdge(BaseModel):
    source: str
    target: str
    conditional: bool
    used: bool
    times: int


class GraphView(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class BusinessDate(BaseModel):
    label: str
    value: str
    simulated: Literal[True] = True  # demo data, not when anything really ran
    source: str


class AiTotals(BaseModel):
    """Spent by this run. Results from the cache add nothing."""

    cost_usd: float
    tokens_in: int
    tokens_out: int
    complete: bool  # False: at least one AI step has no recorded cost


class InvoiceHeader(BaseModel):
    """As read from the PDF. Empty when the invoice was not read yet, or could not be."""

    vendor_name: str | None = None
    invoice_number: str | None = None
    po_number: str | None = None
    total: Decimal | None = None
    currency: str | None = None


class InvoiceActivity(BaseModel):
    thread_id: str
    status: str
    invoice: InvoiceHeader
    steps: list[ActivityStep]
    graph: GraphView
    business_dates: list[BusinessDate]
    ai_totals: AiTotals


# ------------------------------------------------------------------------------ reading a graph
@dataclass(frozen=True)
class Checkpoint:
    created_at: datetime
    values: dict[str, Any]
    next: tuple[str, ...]
    waiting_for: str | None = None
    error: str | None = None


def _error_type(error: Any) -> str:
    """Checkpointers may give the error back as its repr, e.g. "ValueError('x')"."""
    return error.split("(")[0] if isinstance(error, str) else type(error).__name__


class GraphReader:
    """The two read-only things the timeline needs from a graph. It cannot invoke or resume."""

    def __init__(self, graph: Graph) -> None:
        self._history = graph.get_state_history
        self._drawing = graph.get_graph

    def checkpoints(self, thread_id: str) -> list[Checkpoint]:
        """Saved checkpoints, oldest first."""
        out: list[Checkpoint] = []
        for s in self._history(config_for(thread_id)):
            if not s.created_at:
                continue
            waiting = [i.value for t in s.tasks for i in t.interrupts]
            out.append(
                Checkpoint(
                    created_at=datetime.fromisoformat(s.created_at),
                    values=dict(s.values or {}),
                    next=tuple(s.next),
                    waiting_for=waiting[0].get("waiting_for") if waiting else None,
                    # The type only: database errors can name the server.
                    error=next((_error_type(t.error) for t in s.tasks if t.error), None),
                )
            )
        return out[::-1]

    def shape(self) -> tuple[list[str], list[tuple[str, str, bool]]]:
        g = self._drawing()
        return list(g.nodes), [(e.source, e.target, bool(e.conditional)) for e in g.edges]


# --------------------------------------------------------------------------------- node runs
@dataclass
class _Visit:
    """One finished run of a node: the checkpoint before it and the one it produced."""

    node: str
    number: int
    before: Checkpoint
    after: Checkpoint
    audit: AuditEvent | None = None
    unsaved: list[AuditEvent] = field(default_factory=list)  # earlier runs that crashed


def _visits(cps: list[Checkpoint]) -> list[_Visit]:
    seen: Counter[str] = Counter()
    out: list[_Visit] = []
    for before, after in pairwise(cps):
        if not before.next or before.next[0] == START:
            continue
        node = before.next[0]
        seen[node] += 1
        out.append(_Visit(node, seen[node], before, after))
    return out


def _before_graph(a: AuditEvent) -> bool:
    return a.details.get("stage") == "before_graph"


def _audit_groups(audits: list[AuditEvent]) -> list[tuple[str, list[AuditEvent]]]:
    """(node, rows) per run. No node directly follows itself without a decision row in between,
    so neighbouring rows of one node are the same step retried after a crash."""
    groups: list[tuple[str, list[AuditEvent]]] = []
    for a in audits:
        if a.action.startswith("NODE_"):
            node = a.action.removeprefix("NODE_")
            if groups and groups[-1][0] == node:
                groups[-1][1].append(a)
            else:
                groups.append((node, [a]))
        elif a.action.startswith("DECISION_") and not _before_graph(a):
            groups.append(("review", [a]))
    return groups


def _match_audits(visits: list[_Visit], audits: list[AuditEvent]) -> list[AuditEvent]:
    """Attach audit rows to runs in sequence. Returns rows of a last run that was never saved."""
    groups = _audit_groups(audits)
    pos = 0
    for v in visits:
        key = "review" if v.node in _REVIEW_NODES else v.node
        hit = next((i for i in range(pos, len(groups)) if groups[i][0] == key), None)
        if hit is None:
            continue
        *v.unsaved, v.audit = groups[hit][1]
        pos = hit + 1
    return [a for node, rows in groups[pos:] if node != "review" for a in rows]


# ------------------------------------------------------------------------------------ AI use
def _unknown_ai(purpose: Literal["read_invoice", "explain_flags"], note: str) -> AiUse:
    return AiUse(purpose=purpose, note=note)


def _extraction_ai(
    v: _Visit, run_start: datetime, meta: ExtractionMeta | None, calls: list[ToolCallRow]
) -> AiUse:
    if not v.after.values.get("extraction"):
        return _unknown_ai(
            "read_invoice", "The AI result was not usable; its tokens and cost were not recorded."
        )
    if meta is None:
        return _unknown_ai("read_invoice", "Model, tokens and cost not recorded.")
    if meta.created_at > v.after.created_at + _CLOCK_SLACK:
        return _unknown_ai(
            "read_invoice",
            "The stored AI result was replaced after this step, so this run's cost is unknown.",
        )
    flags = [
        c.output["cached"] for c in calls if isinstance(c.output, dict) and "cached" in c.output
    ]
    cached: bool | None
    if flags:
        cached = all(flags)  # a retry after a crash reads the cache, but the first call was paid
    elif meta.created_at < run_start - _CLOCK_SLACK:
        cached = True
    elif meta.created_at > run_start:
        cached = False
    else:
        cached = None
    notes = {
        True: "From the cache: this PDF was read earlier, so this step cost nothing.",
        False: None,
        None: "Not recorded whether this came from the cache.",
    }
    return AiUse(
        purpose="read_invoice",
        model=meta.model,
        tokens_in=meta.tokens_in,
        tokens_out=meta.tokens_out,
        retries=meta.retries,
        from_cache=cached,
        cost_usd={True: 0.0, False: meta.cost_usd, None: None}[cached],
        original_cost_usd=meta.cost_usd,
        note=notes[cached],
    )


def _explanation_ai(v: _Visit, price: _Visit | None, rows: ActivityRows, text: str) -> AiUse:
    meta = rows.explanation
    if meta is None or meta.explanation != text:
        return _unknown_ai("explain_flags", "Model, tokens and cost not recorded.")
    # Both ends and the explanation row carry the database clock, so this comparison is exact.
    cached: bool | None = None
    if price and price.audit and v.audit and meta.created_at <= v.audit.at:
        cached = meta.created_at <= price.audit.at
    note = "Retries not recorded."
    if cached:
        note = "From the cache: the same flags were explained earlier, so this cost nothing."
    elif cached is None:
        note = "Not recorded whether this came from the cache. Retries not recorded."
    return AiUse(
        purpose="explain_flags",
        model=meta.model,
        tokens_in=meta.tokens_in,
        tokens_out=meta.tokens_out,
        from_cache=cached,
        cost_usd=0.0 if cached else (None if cached is None else meta.cost_usd),
        original_cost_usd=meta.cost_usd,
        note=note,
    )


def _totals(steps: list[ActivityStep]) -> AiTotals:
    uses = [s.ai for s in steps if s.ai] + [p.ai for s in steps for p in s.parts if p.ai]
    paid = [u for u in uses if u.from_cache is False]
    return AiTotals(
        cost_usd=round(sum(u.cost_usd or 0.0 for u in paid), 6),
        tokens_in=sum(u.tokens_in or 0 for u in paid),
        tokens_out=sum(u.tokens_out or 0 for u in paid),
        complete=all(u.cost_usd is not None for u in uses),
    )


# -------------------------------------------------------------------------- describing a step
@dataclass
class _Text:
    title: str
    reason: str
    done_by: DoneBy
    status: StepStatus = "done"
    person: str | None = None


def _new_reasons(v: _Visit) -> str:
    old = list(v.before.values.get("reasons") or [])
    new = list(v.after.values.get("reasons") or [])
    return "; ".join(str(r) for r in (new[len(old) :] if new[: len(old)] == old else new))


def _describe_check(v: _Visit) -> _Text:
    s = v.after.values
    if v.node == "extract":
        inv = s.get("extraction") or {}
        if not inv:
            return _Text(
                "Read the invoice", _new_reasons(v) or "Extraction failed.", "ai", "failed"
            )
        reason = f"The AI read invoice {inv.get('invoice_number')} from {inv.get('vendor_name')}."
        if inv.get("date_ambiguous"):
            reason += " The date format is ambiguous."
        return _Text("Read the invoice", reason, "ai")

    if v.node == "validate_vendor":
        vendor = s.get("vendor") or {}
        if vendor.get("vendor_id") is None:
            return _Text("Find the vendor", _new_reasons(v), "code", "attention")
        how = {
            "exact_name": "its name matches exactly",
            "email_domain": "the sender's email domain matches",
            "fuzzy": f"the name is a close match ({vendor.get('score')}%)",
        }
        if vendor.get("method") == "manual":
            return _picked_by_person(v, "Find the vendor", f"vendor {vendor['vendor_id']}")
        why = how.get(str(vendor.get("method")), str(vendor.get("method")))
        return _Text("Find the vendor", f"Vendor {vendor['vendor_id']}: {why}.", "code")

    if v.node == "duplicate_check":
        if (s.get("duplicate") or {}).get("kind") == "new":
            return _Text("Check for duplicates", "No earlier copy of this invoice found.", "sql")
        return _Text("Check for duplicates", _new_reasons(v), "sql", "attention")

    if v.node == "match_po":
        po = s.get("po") or {}
        if po.get("po_id") is None:
            return _Text("Match the purchase order", _new_reasons(v), "code", "attention")
        number = po.get("po_number")
        method = po.get("method")
        if method == "manual":
            return _picked_by_person(v, "Match the purchase order", f"PO {number}")
        if method == "content_score":
            reason = f"No PO number on the invoice. PO {number} scored best on its contents."
            return _Text("Match the purchase order", reason, "code", "attention")
        where = "in the email subject" if method == "subject_hint" else "on the invoice"
        return _Text(
            "Match the purchase order", f"PO {number} was found by the number {where}.", "sql"
        )

    if v.node == "check_receipt":
        if (s.get("receipt") or {}).get("fully_received"):
            return _Text("Check goods received", "Everything on the PO was received.", "sql")
        return _Text("Check goods received", _new_reasons(v), "sql", "attention")

    if v.node == "price_check":
        lines = (s.get("pricing") or {}).get("lines") or []
        over = sum(1 for ln in lines if ln.get("exceeds_tolerance"))
        reason = f"{len(lines)} line(s) compared with the PO, {over} over tolerance."
        return _Text("Compare prices", reason, "code", "attention" if over else "done")

    assert v.node == "anomaly_check"
    flags = [f for f in _flags(v) if f.get("severity") != "info"]
    if not flags:
        return _Text("Look for anomalies", "The rules found nothing to flag.", "code")
    reason = "; ".join(str(f.get("message")) for f in flags)
    return _Text("Look for anomalies", reason, "code", "attention")


def _flags(v: _Visit) -> list[dict[str, Any]]:
    return list((v.after.values.get("anomaly_report") or {}).get("flags") or [])


def _picked_by_person(v: _Visit, title: str, what: str) -> _Text:
    user = (v.after.values.get("decision") or {}).get("user")
    return _Text(title, f"{user or 'A reviewer'} chose {what}.", "person", person=user)


_DECISION_TEXT: dict[str, tuple[str, StepStatus]] = {
    "approve": ("Approved", "approved"),
    "reject": ("Rejected", "rejected"),
    "hold": ("Put on hold", "held"),
    "resolve": ("Exception resolved", "resolved"),
}


def _decision(action: str, user: str, note: str, error: str | None) -> _Text:
    if error:
        title = f"Refused: {action or 'decision'} by {user}"
        return _Text(title, f"Not accepted: {error}.", "person", "refused", user)
    word, status = _DECISION_TEXT.get(action, (action or "Decision", "done"))
    return _Text(f"{word} by {user}", note or "No note given.", "person", status, user)


def _describe(v: _Visit) -> _Text:
    s = v.after.values
    if v.node in _REVIEW_NODES:
        d = s.get("decision") or {}
        return _decision(
            str(d.get("decision") or ""),
            str(d.get("user") or "unknown"),
            str(d.get("note") or ""),
            s.get("decision_error"),
        )
    if v.node == "wait":
        line = str((s.get("history") or [""])[-1])
        by_poller = "po_received" in line
        reason = (
            "The poller saw that the PO is fully received and woke the invoice."
            if by_poller
            else "The invoice was woken to check the receipt again."
        )
        return _Text("Resumed", reason, "code", "resumed")
    if v.node == "park":
        reason = "The PO is not fully received, so the invoice waits for the goods."
        return _Text("Parked", reason, "code", "parked")
    if v.node == "ready":
        return _Text("Ready for review", "All checks are finished; a person must decide.", "code")
    if v.node == "exception":
        reason = "; ".join(str(r) for r in s.get("reasons") or []) or "A check failed."
        return _Text("Sent to exceptions", reason, "code", "exception")
    if v.node == "reject":
        reason = "; ".join(str(r) for r in s.get("reasons") or []) or "Exact duplicate."
        return _Text("Rejected automatically", reason, "code", "rejected")
    if v.node == "reject_decided":
        user = (s.get("decision") or {}).get("user", "unknown")
        reason = f"Saved the rejection made by {user}."
        return _Text("Rejection recorded", reason, "code", "rejected")
    if v.node == "attach_to_mockerp":
        if s.get("decision_error"):
            reason = f"Not attached: {s['decision_error']}."
            return _Text("Attach to MockERP", reason, "code", "refused")
        user = (s.get("decision") or {}).get("user", "unknown")
        reason = f"Attached after approval by {user}. No payment was started."
        return _Text("Attach to MockERP", reason, "code")
    if v.node in TOOL_NODES:
        return _describe_check(v)
    return _Text(v.node.replace("_", " ").capitalize(), "", "code")


def _anomaly_parts(v: _Visit, price: _Visit | None, rows: ActivityRows) -> list[StepPart]:
    flags = _flags(v)
    report = v.after.values.get("anomaly_report") or {}
    parts = [
        StepPart(
            title="Rules",
            done_by="code",
            status="attention" if flags else "done",
            reason=f"{len(flags)} flag(s) raised by fixed rules. Similar past invoices are found "
            "with a local embedding model; it does not decide anything.",
        )
    ]
    text = report.get("explanation")
    if text:
        ai = _explanation_ai(v, price, rows, str(text))
        parts.append(
            StepPart(title="Explanation", done_by="ai", status="done", reason=str(text), ai=ai)
        )
    elif error := report.get("explanation_error"):
        note = "The AI call failed; its tokens and cost were not recorded."
        parts.append(
            StepPart(
                title="Explanation",
                done_by="ai",
                status="failed",
                reason=f"AI explanation unavailable ({error}). The flags come from the rules and "
                "are complete.",
                ai=_unknown_ai("explain_flags", note),
            )
        )
    else:
        parts.append(
            StepPart(
                title="Explanation",
                done_by=None,
                status="not_needed",
                reason="The AI was not asked: there was nothing to explain.",
            )
        )
    return parts


# ------------------------------------------------------------------------------- the timeline
@dataclass
class _Item:
    step: ActivityStep
    audit_id: int | None = None


def _calls_between(
    rows: ActivityRows, node: str, start: datetime, end: datetime | None
) -> list[ToolCallRow]:
    """Calls of one run. Both ends count: fast steps can share a clock tick, and a node never
    directly follows itself, so its neighbours cannot claim the same call."""
    return [
        c
        for c in rows.tool_calls
        if c.node == node and c.started_at >= start and (end is None or c.started_at <= end)
    ]


def _claim_calls(
    visits: list[_Visit], rows: ActivityRows, open_node: str | None, open_since: datetime
) -> tuple[list[list[ToolCallRow]], list[ToolCallRow]]:
    """Each run's calls, then those of the unfinished run. No call is ever listed twice.

    Two runs of one node can share a clock tick, so both windows hold the same calls. A run calls
    each tool once per attempt: a repeated tool that also fits the next run belongs to that one.
    """
    windows = [(v.node, v.before.created_at, v.after.created_at) for v in visits]
    if open_node:
        windows.append((open_node, open_since, None))
    claimed: set[int] = set()
    out: list[list[ToolCallRow]] = []
    for i, (node, start, end) in enumerate(windows):
        later = next((w[1] for w in windows[i + 1 :] if w[0] == node), None)
        mine: list[ToolCallRow] = []
        for c in _calls_between(rows, node, start, end):
            repeated = any(c.tool == m.tool for m in mine)
            if id(c) in claimed or (repeated and later is not None and c.started_at >= later):
                continue
            claimed.add(id(c))
            mine.append(c)
        out.append(mine)
    return (out[:-1], out[-1]) if open_node else (out, [])


def _call_info(calls: list[ToolCallRow]) -> list[ToolCallInfo]:
    return [ToolCallInfo(**c.model_dump(exclude={"node"})) for c in calls]


def _unsaved_item(node: str, visit: int, a: AuditEvent) -> _Item:
    step = ActivityStep(
        seq=0,
        time=a.at,
        node=node,
        visit=visit,
        title=f"{_label(node)}: result not saved",
        reason="The run stopped before this result was saved, so the step has to run again. "
        "Its lookups are listed with the run that finished, or the one still open.",
        done_by="code",
        status="not_saved",
    )
    return _Item(step, a.id)


def _label(node: str) -> str:
    return node.replace("_", " ").capitalize()


def _visit_items(
    visits: list[_Visit],
    cps: list[Checkpoint],
    rows: ActivityRows,
    calls_by_visit: list[list[ToolCallRow]],
) -> Iterator[_Item]:
    price: _Visit | None = None
    for v, calls in zip(visits, calls_by_visit, strict=True):
        for a in v.unsaved:
            yield _unsaved_item(v.node, v.number, a)
        text = _describe(v)
        was_paused = v.node == "wait" or v.node in _REVIEW_NODES
        step = ActivityStep(
            seq=0,
            # A pause ends when somebody acts, which is what the step is about.
            time=v.after.created_at if was_paused else v.before.created_at,
            finished_at=v.after.created_at,
            node=v.node,
            visit=v.number,
            title=text.title,
            reason=text.reason,
            done_by=text.done_by,
            person=text.person,
            status=text.status,
            tool_calls=_call_info(calls),
            tool_calls_note=NOT_RECORDED if v.node in TOOL_NODES and not calls else None,
        )
        if v.node == "extract":
            step.ai = _extraction_ai(v, cps[0].created_at, rows.extraction, calls)
        elif v.node == "price_check":
            price = v
        elif v.node == "anomaly_check":
            step.parts = _anomaly_parts(v, price, rows)
        yield _Item(step, v.audit.id if v.audit else None)


_WAITING_TEXT = {
    "po_fully_received": ("Waiting for the goods", "Paused until the PO is fully received."),
    "human_approval": ("Waiting for approval", "Paused until a person decides."),
    "human_review": ("Waiting for a reviewer", "Paused until a person fixes or rejects it."),
}


def _open_step(
    cps: list[Checkpoint],
    visits: list[_Visit],
    calls: list[ToolCallRow],
    unsaved: list[AuditEvent],
) -> Iterator[_Item]:
    """The node the thread is at now: paused, or started and never finished."""
    last = cps[-1]
    if not last.next or last.next[0] == START:
        return
    node = last.next[0]
    number = 1 + sum(1 for v in visits if v.node == node)
    if last.waiting_for:
        title, reason = _WAITING_TEXT.get(last.waiting_for, ("Waiting", last.waiting_for))
        status: StepStatus = "waiting"
        calls = []
    else:
        for a in unsaved:
            yield _unsaved_item(node, number, a)
        failed = last.error or next((c.error for c in calls if c.status == "error"), None)
        title = f"{_label(node)}: not finished"
        reason = f"Stopped with {failed}." if failed else "Still running, or stopped by a crash."
        status = "failed" if failed else "not_finished"
    step = ActivityStep(
        seq=0,
        time=last.created_at,
        node=node,
        visit=number,
        title=title,
        reason=reason,
        done_by="code",
        status=status,
        tool_calls=_call_info(calls),
        tool_calls_note=NOT_RECORDED if node in TOOL_NODES and not calls else None,
    )
    yield _Item(step)


def _event_item(a: AuditEvent) -> _Item | None:
    """Audit rows written outside the graph: intake, alerts, refusals before the graph ran."""
    node: str | None = None
    if a.action == "RUN_REQUESTED":
        text = _Text("Invoice received", "The email watcher queued this PDF.", "code")
    elif a.action == "NEAR_DUE_ALERT":
        text = _Text("Due date alert", "The invoice is still waiting and is due soon.", "code")
    elif a.action == "DISCOUNT_ALERT":
        text = _Text("Discount alert", "The early payment discount expires soon.", "code")
    elif a.action == "POLL_ERROR":
        # The type only: the stored message can name the database server.
        kind = str(a.details.get("error") or "an error").split(":")[0]
        text = _Text("Resume failed", f"The poller hit {kind}.", "code", "failed")
    elif a.action == "DECISION_REFUSED" and _before_graph(a):
        node = _PAUSE_NODE.get(str(a.details.get("waiting_for")))
        text = _decision(str(a.details.get("decision") or ""), a.actor, "", a.details.get("error"))
    else:
        return None
    step = ActivityStep(
        seq=0,
        time=a.at,
        node=node,
        title=text.title,
        reason=text.reason,
        done_by=text.done_by,
        person=text.person,
        status=text.status,
    )
    return _Item(step, a.id)


def _insert(items: list[_Item], event: _Item) -> None:
    """Place an event by audit id; steps without an audit row are compared by time."""
    assert event.audit_id is not None
    for i, it in enumerate(items):
        later = (
            it.audit_id > event.audit_id
            if it.audit_id is not None
            else it.step.time > event.step.time
        )
        if later:
            items.insert(i, event)
            return
    items.append(event)


def _graph_view(reader: GraphReader, cps: list[Checkpoint], visits: list[_Visit]) -> GraphView:
    path = [START, *(v.node for v in visits)] if cps else []
    current: str | None = None
    if cps:
        nxt = cps[-1].next
        if not nxt:
            path.append(END)
        elif nxt[0] != START:
            current = nxt[0]
            path.append(current)
    done = Counter(path)
    if current:
        done[current] -= 1
    taken = Counter(pairwise(path))
    nodes, edges = reader.shape()
    return GraphView(
        nodes=[
            GraphNode(id=n, used=n in path, visits=done[n], current=n == current) for n in nodes
        ],
        edges=[
            GraphEdge(source=a, target=b, conditional=c, used=taken[a, b] > 0, times=taken[a, b])
            for a, b, c in edges
        ],
    )


def _business_dates(state: Mapping[str, Any], rows: ActivityRows) -> list[BusinessDate]:
    queued = next((a for a in rows.audits if a.action == "RUN_REQUESTED"), None)
    email = (queued.details.get("email") if queued else None) or {}
    received = email.get("received_at") or (state.get("email_meta") or {}).get("received_at")
    found = [
        ("Email received", received, "email header"),
        ("Invoice date", (state.get("extraction") or {}).get("invoice_date"), "invoice PDF"),
        *(("Goods received", r.received_at.isoformat(), r.rr_number) for r in rows.receipts),
        ("Discount deadline", state.get("discount_deadline"), "vendor terms"),
        ("Due date", state.get("due_date"), "vendor terms"),
    ]
    return [BusinessDate(label=n, value=str(v), source=src) for n, v, src in found if v]


def _header(state: Mapping[str, Any]) -> InvoiceHeader:
    inv = state.get("extraction") or {}
    fields = {k: inv.get(k) for k in InvoiceHeader.model_fields}
    fields["po_number"] = (state.get("po") or {}).get("po_number") or inv.get("po_number")
    return InvoiceHeader.model_validate(fields)


def build_activity(
    thread_id: str, cps: list[Checkpoint], rows: ActivityRows, reader: GraphReader
) -> InvoiceActivity | None:
    """The whole timeline, or None when nothing is known about this thread."""
    if not cps and not rows.audits:
        return None
    visits = _visits(cps)
    unsaved = _match_audits(visits, rows.audits)
    running = cps[-1].next[0] if cps and cps[-1].next and not cps[-1].waiting_for else None
    since = cps[-1].created_at if cps else datetime.min
    by_visit, open_calls = _claim_calls(visits, rows, running, since)
    items = list(_visit_items(visits, cps, rows, by_visit))
    if cps:
        items.extend(_open_step(cps, visits, open_calls, unsaved))
    for a in rows.audits:
        if event := _event_item(a):
            _insert(items, event)
    steps = [it.step.model_copy(update={"seq": i}) for i, it in enumerate(items, start=1)]
    state = cps[-1].values if cps else {}
    return InvoiceActivity(
        thread_id=thread_id,
        status=str(state.get("status") or "NEW"),
        invoice=_header(state),
        steps=steps,
        graph=_graph_view(reader, cps, visits),
        business_dates=_business_dates(state, rows),
        ai_totals=_totals(steps),
    )
