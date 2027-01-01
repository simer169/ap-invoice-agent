"""Agent activity: what happened to one invoice, from saved records only.

Opened as /activity?thread_id=invoice-...; everything comes from api_client.activity.
"""

import time

import activity_view as view
import api_client as api
import streamlit as st

from ap_agent.activity import ActivityStep, InvoiceActivity


@st.cache_data(ttl=30, show_spinner="Loading activity...")
def _activity(thread_id: str) -> InvoiceActivity:
    return api.activity(thread_id)


def _back() -> None:
    if st.button("Back", icon=":material/arrow_back:"):
        st.switch_page(st.session_state["queue_page"])


def _load(thread_id: str) -> InvoiceActivity | None:
    """The timeline, or None after telling the user what is wrong."""
    if not thread_id:
        st.info("No invoice chosen. Open this page with an Agent activity button in the queue.")
        return None
    try:
        found = _activity(thread_id)
    except api.ApiError as exc:
        if exc.status == 0:
            st.error("The API is not running, so the activity can't be loaded.")
            st.caption(view.escape(exc.detail))
            st.code("uv run uvicorn ap_agent.api.main:app --reload", language="bash")
            st.button("Retry", icon=":material/refresh:")  # any click reruns the page
        elif exc.status == 404:
            st.warning("No invoice with this id. It may have been removed, or the link is wrong.")
        else:
            st.error(f"The API could not return the activity: {view.escape(exc.detail)}")
        return None
    if not view.was_processed(found):
        st.info(
            "No activity yet: the invoice was received, but the agent has not processed it."
            if found.steps
            else "No activity is recorded for this invoice."
        )
        return None
    return found


def _header(a: InvoiceActivity) -> None:
    inv = a.invoice
    vendor = view.escape(inv.vendor_name or "Unknown vendor")
    number = view.escape(inv.invoice_number or "(no number)")
    st.subheader(f"{vendor} · {number}")
    total = f"{inv.total:,.2f} {inv.currency or ''}" if inv.total is not None else "Total unknown"
    color = view.STATUS_COLOR.get(a.status, "gray")
    st.markdown(f"**{view.escape(total.strip())}** :{color}-badge[{view.escape(a.status)}]")
    st.markdown(view.escape(view.outcome(a)))
    # Two rows, so the values are not cut off next to the sidebar.
    shown = view.metrics(a)
    for row in (shown[:3], shown[3:]):
        for column, m in zip(st.columns(3), row, strict=False):
            column.metric(m.label, m.value, help=m.help)


def _step(s: ActivityStep) -> None:
    label, color, icon = view.BADGES[s.done_by]
    with st.container(border=True):
        again = f" (run {s.visit})" if s.visit and s.visit > 1 else ""
        st.markdown(f":{color}-badge[{icon} {label}] **{s.seq}. {view.escape(s.title + again)}**")
        st.markdown(view.escape(s.reason))
        st.caption(f"{s.time:%Y-%m-%d %H:%M:%S} UTC · {view.escape(s.status.replace('_', ' '))}")
        if s.ai:
            _ai(s)
        for part in s.parts:
            if part.done_by:
                name, tint, sign = view.BADGES[part.done_by]
                badge = f":{tint}-badge[{sign} {name}]"
            else:
                badge = ":gray-badge[Not used]"
            if part.status == "failed":
                badge += " :red-badge[:material/error: Failed]"
            st.markdown(f"{badge} **{view.escape(part.title)}:** {view.escape(part.reason)}")
            if part.ai:
                st.caption(view.escape(view.ai_line(part.ai)))
        if s.tool_calls_note:
            st.caption(view.escape(s.tool_calls_note.capitalize()))
        if s.tool_calls:
            with st.expander(f"Inputs and results ({len(s.tool_calls)})", expanded=False):
                for c in s.tool_calls:
                    st.markdown(
                        f"**{view.escape(c.tool)}** · called by Python · {c.duration_ms} ms"
                    )
                    if c.error:
                        st.error(view.escape(c.error))
                    st.caption("Input")
                    st.json(c.input, expanded=1)
                    if c.status == "ok":
                        st.caption("Result")
                        st.json(c.output, expanded=1)


def _ai(s: ActivityStep) -> None:
    assert s.ai
    st.caption(view.escape(view.ai_line(s.ai)))
    if s.ai.note:
        st.caption(view.escape(s.ai.note))


def _shown_now(started: float, total: int) -> int:
    seconds = view.SPEEDS[st.session_state["replay_speed"]]
    return view.steps_shown(time.time() - started, seconds, total)


def _speed_changed(total: int, previous: str) -> None:
    """Keep the current step when the speed changes in the middle of a replay."""
    started = st.session_state.get("replay_started")
    if started is not None:
        now = time.time()
        shown = view.steps_shown(now - started, view.SPEEDS[previous], total)
        seconds = view.SPEEDS[st.session_state["replay_speed"]]
        st.session_state["replay_started"] = now - (shown - 1) * seconds


def _controls(a: InvoiceActivity) -> None:
    total = len(a.steps)
    st.session_state.setdefault("replay_speed", "Normal")
    replay, show_all, speed = st.columns([1, 1, 3], vertical_alignment="bottom")
    if replay.button("Replay", icon=":material/replay:"):
        st.session_state["replay_started"] = time.time()
        st.session_state["replay_thread"] = a.thread_id
    if show_all.button("Show all"):
        st.session_state["replay_started"] = None
    speed.radio(
        "Speed",
        list(view.SPEEDS),
        horizontal=True,
        key="replay_speed",
        on_change=_speed_changed,
        args=(total, st.session_state["replay_speed"]),
    )


def _panels(a: InvoiceActivity) -> None:
    total = len(a.steps)
    started = st.session_state.get("replay_started")
    playing = started is not None and st.session_state.get("replay_thread") == a.thread_id
    seconds = view.SPEEDS[st.session_state["replay_speed"]]

    # Only this part reruns while replaying; the data was loaded once and nothing is executed.
    @st.fragment(run_every=min(seconds, 1.0) if playing else None)
    def panels() -> None:
        shown = _shown_now(started, total) if playing else total
        if playing:
            st.info(f"Replaying saved activity · step {shown} of {total}", icon=":material/replay:")
        left, right = st.columns([2, 3])
        with left:
            st.graphviz_chart(view.dot(a.graph, view.lit_after(a, shown)), width="stretch")
            st.caption("Blue: used. Grey: not used. Amber: paused here. Red: stopped here.")
        with right:
            # The newest step comes first in a replay, so it stays in view.
            visible = a.steps[:shown]
            for s in reversed(visible) if playing else visible:
                _step(s)
        if playing and shown == total and time.time() - started > total * seconds:
            st.session_state["replay_started"] = None
            st.rerun()  # stops the timer and shows the full timeline

    panels()


st.header("Agent activity")
_back()
_found = _load(st.query_params.get("thread_id", ""))
if _found is not None:
    _header(_found)
    if _found.business_dates:
        with st.expander("Business dates (simulated demo data)"):
            for _d in _found.business_dates:
                st.markdown(view.escape(f"{_d.label}: {_d.value[:10]} (simulated, {_d.source})"))
    _controls(_found)
    _panels(_found)
