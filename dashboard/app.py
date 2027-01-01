"""AP clerk workbench. The approval queue, decisions and payment files go through the API
(api_client.py); the read-only browse pages still use ui_queries via data.py.

Run the API first:  uv run uvicorn ap_agent.api.main:app --reload
Then:               uv run streamlit run dashboard/app.py
Everything is behind the login (DASHBOARD_USERS); decisions carry the signed-in name.
Nothing here starts a payment. The pain.001 file is a download for a person to upload.
"""

import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE)):  # project root (data_gen) and this folder (data.py)
    if p not in sys.path:
        sys.path.insert(0, p)

import activity_view as view
import api_client as api
import data
import pandas as pd
import streamlit as st

from ap_agent import ui_queries as q
from ap_agent.api.schemas import InvoiceDetail
from ap_agent.config import SettingsError, get_dashboard_users
from ap_agent.login import sign_in

TTL_SECONDS = 30
CHIP_COLOR = {"info": "gray", "warning": "orange", "block": "red"}
TABS: list[tuple[q.Tab, str, tuple[str, ...]]] = [
    ("ready", "Ready for approval", ("READY",)),
    ("exceptions", "Exceptions", ("EXCEPTION",)),
    ("waiting", "Waiting for receiving", ("WAITING",)),
    ("decided", "Decided (last 50)", ("ATTACHED", "REJECTED")),
]

st.set_page_config(page_title="AP Workbench", layout="wide")


# --- cached API reads (cleared after every decision) ------------------------------------------


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def _metrics() -> q.QueueMetrics:
    return api.metrics()


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def _cards(tab: q.Tab) -> list[q.ApprovalCard]:
    return api.invoices(tab)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def _detail(thread_id: str) -> InvoiceDetail:
    return api.invoice(thread_id)  # the presigned URL lives 10 min; the cache 30 s


@st.cache_data(ttl=300, show_spinner=False)
def _vendors() -> list[q.VendorOption]:
    return api.vendors()


def _refresh() -> None:
    st.cache_data.clear()
    st.session_state["grid_version"] = st.session_state.get("grid_version", 0) + 1


# --- formatting --------------------------------------------------------------------------------


def _money(amount: Decimal | None, currency: str | None) -> str:
    return f"{amount:,.2f} {currency or ''}".strip() if amount is not None else "-"


def _amounts(by_ccy: dict[str, Decimal]) -> str:
    return " · ".join(f"{v:,.0f} {k}" for k, v in sorted(by_ccy.items())) or "0"


def _due(card: q.ApprovalCard) -> str:
    if card.due_date is None or card.days_left is None:
        return "-"
    n = card.days_left
    when = f"{abs(n)}d overdue" if n < 0 else "due today" if n == 0 else f"{n}d left"
    return f"{card.due_date.isoformat()} ({when})"


def _user() -> str:
    """The signed-in person, or "". Only the login form sets it."""
    return str(st.session_state.get("user", ""))


def _demo_enabled() -> bool:
    try:
        return data.demo_mode()
    except Exception:  # noqa: BLE001 - settings problems are reported by the pages
        return False


# --- sidebar -----------------------------------------------------------------------------------


def _sidebar() -> None:
    with st.sidebar:
        st.title("AP Workbench")
        st.caption("All data is fake. Decisions never start a payment.")
        st.markdown(f"Signed in as **{view.escape(_user())}**")
        if st.button("Sign out", icon=":material/logout:"):
            st.session_state.clear()
            st.rerun()
        try:
            notes = api.notifications()
        except api.ApiError:
            notes = None
        label = f":material/notifications: Notifications ({notes.unread if notes else '?'})"
        with st.popover(label):
            if notes is None:
                st.caption("API not reachable.")
            elif not notes.items:
                st.caption("No notifications.")
            else:
                for n in notes.items:
                    st.markdown(f"{'' if n.read else '**NEW** '}{n.title}")
                    st.caption(n.body)
                if notes.unread and st.button("Mark all read"):
                    try:
                        api.mark_all_read()
                    except api.ApiError as exc:
                        st.error(exc.detail)
                    st.rerun()
        st.divider()
        today = data.demo_today()
        if today:
            st.info(f"Demo date: {today.isoformat()}")
        if st.button("Refresh data"):
            _refresh()
            st.rerun()
        st.caption(f"API: {api.base_url()}")

        if _demo_enabled():
            st.divider()
            st.subheader("Dev only: simulate")
            day = st.date_input("Apply deliveries up to", value=today or date.today())
            if st.button("Run simulation"):
                try:
                    changes = data.simulate_day(day)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Simulation failed: {type(exc).__name__}")
                else:
                    _refresh()
                    st.success(
                        f"{len(changes)} change(s) applied" if changes else "Nothing to apply"
                    )
                    if changes:
                        st.code("\n".join(changes))


# --- login -------------------------------------------------------------------------------------


def _login() -> None:
    """The only thing a visitor sees until they sign in."""
    _, middle, _ = st.columns([1, 1, 1])
    with middle:
        st.title("AP Workbench")
        st.caption("Sign in to continue. All data is fake.")
        try:
            users = get_dashboard_users()
        except SettingsError as exc:
            st.error(str(exc))
            return
        if not users:
            st.error("No login is set up yet, so nobody can sign in.")
            st.caption("Create one, add the line it prints to .env, then reload this page:")
            st.code("uv run python scripts/make_login.py yourname", language="bash")
            return
        with st.form("login"):
            name = st.text_input("Name", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
        if submitted:
            user, problem = sign_in.check(name, password, users)
            if user is None:
                st.error(problem)
            else:
                st.session_state["user"] = user
                st.rerun()


# --- approval queue ----------------------------------------------------------------------------


def _metrics_strip(m: q.QueueMetrics) -> None:
    c = st.columns(6)
    c[0].metric("Ready", m.counts.get("READY", 0))
    c[1].metric("Exceptions", m.counts.get("EXCEPTION", 0))
    c[2].metric("Waiting", m.counts.get("WAITING", 0))
    c[3].metric("Overdue", m.overdue, help="Undecided invoices past their due date")
    c[4].metric("Due in 7 days", m.due_soon, help="Undecided invoices due within a week")
    c[5].metric("Ready to approve", _amounts(m.ready_amount), help="Per currency, never mixed")


def _decide(detail: InvoiceDetail, decision: dict[str, Any], verb: str) -> None:
    card = detail.card
    try:
        res = api.decide(card.thread_id, {**decision, "user": _user()})
    except api.ApiError as exc:
        st.error(exc.detail if exc.status else f"Could not {verb}: {exc.detail}")
        return
    st.session_state["flash"] = f"{card.invoice_number or card.thread_id}: {verb} -> {res.status}"
    _refresh()  # also resets the grid selection, so the next click can't hit another invoice
    st.rerun()


def _flags(card: q.ApprovalCard) -> None:
    if card.flags:
        st.markdown(
            " ".join(
                f":{CHIP_COLOR[f.severity]}-badge[{f.severity.upper()} {f.code}]"
                for f in card.flags
            )
        )
        for f in card.flags:
            st.caption(f"{f.code}: {f.message}")
    if card.explanation:
        st.info(card.explanation, icon=":material/smart_toy:")
        st.caption("AI explanation. The flags are decided by rules, not by the AI.")
    for reason in card.reasons:
        st.caption(f"- {reason}")


def _po_lines(detail: InvoiceDetail) -> None:
    if not detail.po_lines:
        st.caption("No PO lines to compare.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Line": ln.line_no,
                    "Part": ln.part_no,
                    "Ordered": float(ln.ordered),
                    "Received": float(ln.received),
                    "Billed": float(ln.billed) if ln.billed is not None else None,
                }
                for ln in detail.po_lines
            ]
        ),
        hide_index=True,
        width="stretch",
    )


def _ready_actions(detail: InvoiceDetail) -> None:
    tid = detail.card.thread_id
    label = "Override reason (required: block flag)" if detail.has_block_flag else "Note"
    note = st.text_area(f"{label}; always required to reject", key=f"note-{tid}", height=80)
    a, r, h, _ = st.columns([1, 1, 1, 3])
    if a.button("Approve", key=f"approve-{tid}", type="primary"):
        _decide(detail, {"decision": "approve", "note": note}, "approved")
    if r.button("Reject", key=f"reject-{tid}"):
        _decide(detail, {"decision": "reject", "note": note}, "rejected")
    if h.button("Hold", key=f"hold-{tid}"):
        _decide(detail, {"decision": "hold", "note": note}, "held")


def _exception_actions(detail: InvoiceDetail) -> None:
    card = detail.card
    tid = card.thread_id
    names = {c.id: c.label for c in card.vendor_candidates}
    try:
        for v in _vendors():
            names.setdefault(v.id, v.name)
    except api.ApiError as exc:
        st.caption(f"Vendor list unavailable: {exc.detail}")
    vendor_ids: list[int | None] = [None, *names]
    vendor_id = st.selectbox(
        "Vendor",
        vendor_ids,
        index=vendor_ids.index(card.vendor_id) if card.vendor_id in vendor_ids else 0,
        format_func=lambda i: "(keep as is)" if i is None else names[i],
        key=f"vendor-{tid}",
    )
    pos = {c.id: c.label for c in card.po_candidates}
    po_ids: list[int | None] = [None, *pos]
    po_id = st.selectbox(
        "Purchase order (candidates)",
        po_ids,
        format_func=lambda i: "(none chosen)" if i is None else pos[i],
        key=f"po-{tid}",
    )
    note = st.text_area("Note (required to reject)", key=f"note-{tid}", height=80)
    a, b, _ = st.columns([1, 1, 4])
    if a.button("Resolve", key=f"resolve-{tid}", type="primary"):
        choice: dict[str, Any] = {"decision": "resolve", "note": note}
        if vendor_id is not None:
            choice["vendor_id"] = vendor_id
        if po_id is not None:
            choice["po_id"] = po_id
        _decide(detail, choice, "resolved")
    if b.button("Reject", key=f"xreject-{tid}"):
        _decide(detail, {"decision": "reject", "note": note}, "rejected")


def _pdf(detail: InvoiceDetail) -> None:
    url = detail.pdf_url
    if url and url.startswith("https://"):
        data.show_pdf(url)
    elif detail.pdf_error:
        st.warning(detail.pdf_error)
    else:
        st.caption("No PDF stored for this invoice.")


def _open_activity(thread_id: str) -> None:
    st.switch_page(ACTIVITY, query_params={"thread_id": thread_id})


def _activity_clicked(key: str, thread_ids: list[str]) -> None:
    """Remember which invoice was clicked. `thread_ids` are the rows the user saw, so a table
    that was reloaded in the meantime can't open another invoice."""
    click = st.session_state.get(key)
    if click and click["row"] < len(thread_ids):
        st.session_state["open_activity"] = thread_ids[click["row"]]


def _detail_view(thread_id: str) -> None:
    try:
        detail = _detail(thread_id)
    except api.ApiError as exc:
        st.error(exc.detail)
        return
    card = detail.card
    with st.container(border=True):
        title, action = st.columns([4, 1], vertical_alignment="center")
        title.subheader(
            f"{card.vendor_name or 'Unknown vendor'} · {card.invoice_number or '(no #)'}"
        )
        if action.button("Agent activity", icon=":material/timeline:", key=f"act-{thread_id}"):
            _open_activity(thread_id)
        c = st.columns(4)
        c[0].metric("PO", card.po_number or "-")
        c[1].metric("Total", _money(card.total, card.currency))
        c[2].metric("Due", _due(card))
        if card.po_method:
            conf = f" ({card.po_confidence:.0%})" if card.po_confidence is not None else ""
            c[3].metric("PO match", f"{card.po_method}{conf}")
        if card.discount_deadline:
            st.caption(f"Early-payment discount ends {card.discount_deadline.isoformat()}")
        left, right = st.columns([3, 2])
        with left:
            _flags(card)
            _po_lines(detail)
            if "approve" in detail.allowed_decisions:
                _ready_actions(detail)
            elif "resolve" in detail.allowed_decisions:
                _exception_actions(detail)
            elif card.decided_at:
                color = "green" if card.status == "ATTACHED" else "red"
                when = card.decided_at.strftime("%Y-%m-%d %H:%M")
                st.markdown(f":{color}-badge[{card.status}] by {card.decided_by or '?'} at {when}")
                if card.decision_note:
                    st.caption(f"Note: {card.decision_note}")
            else:
                st.caption("No decision possible yet: waiting for receiving to complete.")
        with right:
            _pdf(detail)


def _demo_filter() -> dict[str, str]:
    """The demo invoices (thread_id -> story) while the switch is on, else empty."""
    stories = data.demo_stories() if _demo_enabled() else {}
    if not stories:
        return {}
    # Streamlit forgets a widget when another page opens, so the choice is kept separately.
    if "demo_toggle" not in st.session_state:
        st.session_state["demo_toggle"] = st.session_state.get("demo_only", False)
    on = st.toggle("Demo invoices", key="demo_toggle", help="Show only the five demo stories")
    st.session_state["demo_only"] = on
    return stories if on else {}


def _grid(tab: q.Tab, cards: list[q.ApprovalCard], stories: dict[str, str]) -> str | None:
    df = pd.DataFrame(
        [
            {
                **({"Demo story": stories[c.thread_id]} if stories else {}),
                "Vendor": c.vendor_name,
                "Invoice #": c.invoice_number,
                "PO": c.po_number,
                "Total": _money(c.total, c.currency),
                "Due": _due(c),
                "Flags": " ".join(f.code for f in c.flags),
                "Status": c.status,
                "Activity": "Agent activity",
            }
            for c in cards
        ]
    )
    # The filter is part of the key: a selected row number must not carry over to another list.
    version = f"{'demo' if stories else 'all'}-{st.session_state.get('grid_version', 0)}"
    click_key = f"activity-{tab}-{version}"
    event = st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key=f"grid-{tab}-{version}",
        column_config={
            "Activity": st.column_config.ButtonColumn(
                "Activity",
                help="What the agent did with this invoice, step by step",
                on_click=_activity_clicked,
                args=(click_key, [c.thread_id for c in cards]),
                key=click_key,
            )
        },
    )
    rows = event.selection.rows
    return cards[rows[0]].thread_id if rows and rows[0] < len(cards) else None


def queue_page() -> None:
    clicked = st.session_state.pop("open_activity", None)
    if clicked:
        _open_activity(clicked)
    st.header("Approval queue")
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)
    try:
        m = _metrics()
    except api.ApiError as exc:
        st.error(exc.detail)
        st.caption("Start it with: uv run uvicorn ap_agent.api.main:app --reload")
        return
    _metrics_strip(m)

    stories = _demo_filter()
    lists: dict[q.Tab, list[q.ApprovalCard]] = {}
    errors: dict[q.Tab, str] = {}
    for key, _label, _statuses in TABS:
        try:
            cards = _cards(key)
        except api.ApiError as exc:
            errors[key] = exc.detail
            continue
        lists[key] = [c for c in cards if c.thread_id in stories] if stories else cards

    def count(key: q.Tab, statuses: tuple[str, ...]) -> int:
        if stories:
            return len(lists.get(key, []))
        return min(sum(m.counts.get(s, 0) for s in statuses), q.DECIDED_LIMIT)

    tabs = st.tabs([f"{label} ({count(key, statuses)})" for key, label, statuses in TABS])
    for tab, (key, _label, _statuses) in zip(tabs, TABS, strict=True):
        with tab:
            if key in errors:
                st.error(errors[key])
                continue
            cards = lists[key]
            if not cards:
                st.caption("Nothing here.")
                continue
            selected = _grid(key, cards, stories)
            if selected:
                _detail_view(selected)
            else:
                st.caption("Select a row to see the invoice, its PDF and the decision buttons.")


# --- payment hand-off --------------------------------------------------------------------------


def payments_page() -> None:
    st.header("Payment file (pain.001)")
    st.caption(
        "Approved, attached invoices that are not yet paid. Building the file sends nothing: "
        "a person uploads it to the bank. All bank details are fake."
    )
    try:
        rows = api.payable()
    except api.ApiError as exc:
        st.error(exc.detail)
        return
    if not rows:
        st.info("No approved, unpaid invoices.")
        return
    event = st.dataframe(
        pd.DataFrame(
            [
                {
                    "Vendor": r.vendor_name,
                    "Invoice #": r.invoice_number,
                    "Total": _money(r.total, r.currency),
                    "Due": r.due_date,
                    "Approved by": r.approved_by,
                }
                for r in rows
            ]
        ),
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="multi-row",
        key="payable-grid",
    )
    picked = [rows[i].thread_id for i in event.selection.rows if i < len(rows)]
    when = st.date_input("Execution date", value=date.today())
    label = (
        f"Build file for {len(picked)} selected" if picked else f"Build file for all {len(rows)}"
    )
    if st.button(label, type="primary"):
        try:
            xml, msg_id = api.payment_file(picked or None, when)
        except api.ApiError as exc:
            st.error(exc.detail)
        else:
            st.session_state["pain001"] = (xml, msg_id)
    built = st.session_state.get("pain001")
    if built:
        xml, msg_id = built
        st.success(f"File {msg_id} is schema-valid. The same invoices always give the same MsgId.")
        st.download_button(
            "Download XML", xml, file_name=f"pain001-{msg_id}.xml", mime="application/xml"
        )


QUEUE = st.Page(queue_page, title="Approval queue", icon=":material/fact_check:", default=True)
# Opened for one invoice (/activity?thread_id=...), so it is not in the menu.
ACTIVITY = st.Page(
    "pages_/activity.py",
    title="Agent activity",
    icon=":material/timeline:",
    url_path="activity",
    visibility="hidden",
)
st.session_state["queue_page"] = QUEUE  # for the Back button
pages = [
    QUEUE,
    ACTIVITY,
    st.Page(payments_page, title="Payments", icon=":material/payments:", url_path="payments"),
    st.Page("pages_/inbox.py", title="Inbox", icon=":material/inbox:"),
    st.Page("pages_/invoices.py", title="Invoices", icon=":material/receipt_long:"),
    st.Page("pages_/purchase_orders.py", title="Purchase orders", icon=":material/package_2:"),
    st.Page("pages_/vendors.py", title="Vendors", icon=":material/storefront:"),
]
# Registered before the login too, so a link to one invoice still opens it after signing in.
page = st.navigation(pages, position="sidebar" if _user() else "hidden")
if not _user():
    _login()
    st.stop()
_sidebar()
page.run()
