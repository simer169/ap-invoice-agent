"""What the Agent activity page shows, as plain functions: no Streamlit and no I/O."""

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from itertools import pairwise

from ap_agent.activity import ActivityStep, AiUse, GraphView, InvoiceActivity

START, END = "__start__", "__end__"
SPEEDS = {"Slow": 2.0, "Normal": 1.0, "Fast": 0.4}  # seconds per step

BADGES = {
    "ai": ("AI", "violet", ":material/smart_toy:"),
    "sql": ("SQL", "blue", ":material/database:"),
    "code": ("Code", "gray", ":material/code:"),
    "person": ("Person", "green", ":material/person:"),
}
STATUS_COLOR = {
    "ATTACHED": "green",
    "READY": "blue",
    "WAITING": "orange",
    "EXCEPTION": "red",
    "REJECTED": "red",
}
_STOPPED = {"failed", "not_finished", "not_saved"}
_MARKDOWN = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$:])")


def escape(text: str) -> str:
    """Invoice text shown literally: a vendor name can't add links, images or formatting."""
    return _MARKDOWN.sub(r"\\\1", text).replace("\n", " ")


# ------------------------------------------------------------------------- header and metrics
def graph_steps(steps: list[ActivityStep]) -> list[ActivityStep]:
    """Real node runs in order: no alerts, no refusals before the graph, no unsaved attempts."""
    return [s for s in steps if s.node and s.visit and s.status != "not_saved"]


def was_processed(a: InvoiceActivity) -> bool:
    return any(s.node for s in a.steps)


def _by_person(a: InvoiceActivity, status: str) -> ActivityStep | None:
    return next((s for s in reversed(a.steps) if s.status == status and s.person), None)


def outcome(a: InvoiceActivity) -> str:
    """One sentence on where the invoice stands."""
    runs = graph_steps(a.steps)
    if not runs:
        return "Received, but the agent has not processed it yet."
    last = runs[-1]
    if last.status in _STOPPED:
        return f"Processing stopped at {last.node}: {last.reason}"
    if a.status == "ATTACHED":
        who = _by_person(a, "approved")
        by = f" by {who.person}" if who else ""
        return f"Approved{by} and attached to MockERP. No payment was started."
    if a.status == "REJECTED":
        who = _by_person(a, "rejected")
        if who:
            return f"Rejected by {who.person}: {who.reason}"
        return f"Rejected automatically: {last.reason}"
    if a.status == "READY":
        return "All checks are finished; it is waiting for a person to decide."
    if a.status == "EXCEPTION":
        why = next((s.reason for s in reversed(runs) if s.status == "exception"), "")
        return f"A reviewer has to look at it: {why}" if why else "A reviewer has to look at it."
    if a.status == "WAITING":
        po = f" on PO {a.invoice.po_number}" if a.invoice.po_number else ""
        return f"Parked until all goods{po} are received."
    return f"In progress: {last.title}."


@dataclass(frozen=True)
class Metric:
    label: str
    value: str
    help: str


def ai_uses(a: InvoiceActivity) -> list[AiUse]:
    return [s.ai for s in a.steps if s.ai] + [p.ai for s in a.steps for p in s.parts if p.ai]


def _day(value: str) -> date | None:
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        return None


def _parked(a: InvoiceActivity) -> str:
    runs = graph_steps(a.steps)
    if not any(s.node == "park" for s in runs):
        return "Not parked"
    if a.status == "WAITING":
        return "Still parked"
    found = {
        label: [d for b in a.business_dates if b.label == label and (d := _day(b.value))]
        for label in ("Email received", "Goods received")
    }
    if not found["Email received"] or not found["Goods received"]:
        return "Unknown"
    days = (max(found["Goods received"]) - min(found["Email received"])).days
    return "Unknown" if days < 0 else f"{days} day{'' if days == 1 else 's'}"


def metrics(a: InvoiceActivity) -> list[Metric]:
    # attach_invoice writes to MockERP, so it is not a lookup.
    n = sum(1 for s in a.steps for c in s.tool_calls if c.tool != "attach_invoice")
    missing = any(s.tool_calls_note for s in a.steps)
    lookups = f"at least {n}" if n and missing else "Not recorded" if missing else str(n)

    uses = ai_uses(a)
    paid = sum(1 for u in uses if u.from_cache is False)
    cached = sum(1 for u in uses if u.from_cache)
    unclear = len(uses) - paid - cached
    extra = [f"{cached} cached"] if cached else []
    extra += [f"{unclear} unclear"] if unclear else []
    calls = f"{paid} (+{', '.join(extra)})" if extra else str(paid)

    cost = f"${a.ai_totals.cost_usd:.4f}"
    if not a.ai_totals.complete:
        cost = f"at least {cost}" if a.ai_totals.cost_usd else "Unknown"
    return [
        Metric("Steps", str(len(a.steps)), "Everything recorded for this invoice"),
        Metric("Lookups", lookups, "Database and rule checks. Python chose them, not the AI."),
        Metric("AI calls", calls, "Cached results were paid for earlier and are not calls."),
        Metric("AI cost", cost, "Spent by this run. Cached results cost nothing."),
        Metric(
            "Time parked (simulated dates)",
            _parked(a),
            "Email received to last goods received. These are demo dates, not real run time.",
        ),
    ]


# ------------------------------------------------------------------------------------ diagram
@dataclass(frozen=True)
class Lit:
    """What is lit up in the diagram at one moment."""

    nodes: frozenset[str] = frozenset()
    edges: Counter[tuple[str, str]] | None = None
    focus: str | None = None  # the step being replayed
    paused: str | None = None
    stopped: str | None = None


def lit_all(a: InvoiceActivity) -> Lit:
    """The whole path, as reported by the API."""
    runs = graph_steps(a.steps)
    current = next((n.id for n in a.graph.nodes if n.current), None)
    halted = bool(runs) and runs[-1].status in ("failed", "not_finished")
    return Lit(
        nodes=frozenset(n.id for n in a.graph.nodes if n.used),
        edges=Counter({(e.source, e.target): e.times for e in a.graph.edges if e.used}),
        paused=None if halted else current,
        stopped=current if halted else None,
    )


def lit_after(a: InvoiceActivity, shown: int) -> Lit:
    """The path after the first `shown` steps; the same as lit_all once every step is shown."""
    if shown >= len(a.steps):
        return lit_all(a)
    runs = graph_steps(a.steps[:shown])
    path = [START, *(s.node for s in runs if s.node)]
    last = a.steps[shown - 1] if shown else None
    return Lit(nodes=frozenset(path), edges=Counter(pairwise(path)), focus=last and last.node)


def _quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def dot(graph: GraphView, lit: Lit) -> str:
    """Graphviz source: used path blue, unused grey, paused amber, stopped red."""
    lines = [
        "digraph {",
        'bgcolor="transparent"; rankdir=TB; nodesep=0.25; ranksep=0.35;',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];',
        'edge [fontname="Helvetica", fontsize=10];',
    ]
    for n in graph.nodes:
        if n.id == lit.paused:
            fill, line, font = "#f5b942", "#a86b00", "#2b1c00"
        elif n.id == lit.stopped:
            fill, line, font = "#e5534b", "#8e1f19", "#ffffff"
        elif n.id in lit.nodes:
            fill, line, font = "#2f6fdb", "#1b4796", "#ffffff"
        else:
            fill, line, font = "#e4e6ea", "#c3c7ce", "#6b7280"
        label = {START: "start", END: "end"}.get(n.id, n.id.replace("_", " "))
        width = 4 if n.id == lit.focus else 1
        line = "#ff8a00" if n.id == lit.focus else line
        lines.append(
            f"{_quote(n.id)} [label={_quote(label)}, fillcolor={_quote(fill)}, "
            f"color={_quote(line)}, fontcolor={_quote(font)}, penwidth={width}];"
        )
    used = lit.edges or Counter()
    for e in graph.edges:
        times = used[e.source, e.target]
        color, width = ("#2f6fdb", 2.5) if times else ("#c3c7ce", 1)
        label = f", label={_quote(f' {times}x')}, fontcolor={_quote(color)}" if times > 1 else ""
        lines.append(
            f"{_quote(e.source)} -> {_quote(e.target)} "
            f"[color={_quote(color)}, penwidth={width}{label}];"
        )
    return "\n".join([*lines, "}"])


# ------------------------------------------------------------------------------------- replay
def steps_shown(elapsed: float, seconds_per_step: float, total: int) -> int:
    """How many steps are visible. Based on time, so an extra page rerun never skips a step."""
    return max(1, min(total, 1 + int(max(elapsed, 0.0) / seconds_per_step)))


def ai_line(use: AiUse) -> str:
    """Model, tokens, cost and retries of one AI result, saying what is not known."""
    parts = [use.model or "model not recorded"]
    if use.tokens_in is not None or use.tokens_out is not None:
        parts.append(f"{use.tokens_in or 0} tokens in, {use.tokens_out or 0} out")
    if use.from_cache:
        was = f" (${use.original_cost_usd:.4f} when first run)" if use.original_cost_usd else ""
        parts.append(f"from the cache, $0{was}")
    elif use.cost_usd is not None:
        parts.append(f"${use.cost_usd:.4f}")
    else:
        parts.append("cost not known")
    if use.retries is not None:
        parts.append(f"{use.retries} retr{'y' if use.retries == 1 else 'ies'}")
    return " · ".join(parts)
