"""The Agent activity page: view functions, and the page itself with a fake API client.

Timelines come from the real graph with fake tools. No database, no LLM, no network.
"""

import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ap_agent import ui_queries as q
from ap_agent.activity import GraphReader, InvoiceActivity, build_activity
from ap_agent.api.schemas import InvoiceDetail, NotificationList
from graph_fakes import FakeWorld
from test_activity import TID, WARNING, WOKEN, Harness
from test_api_reads import _card

DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard"
sys.path.insert(0, str(DASHBOARD))
import activity_view as view
import api_client
import data

APPROVE = {"decision": "approve", "user": "dana", "note": "ok"}


def _activity(h: Harness) -> InvoiceActivity:
    reader = GraphReader(h.graph)
    found = build_activity(TID, reader.checkpoints(TID), h.rows, reader)
    assert found
    return found


def _world(**attrs: Any) -> FakeWorld:
    w = FakeWorld()
    for k, v in attrs.items():
        setattr(w, k, v)
    return w


def _parked_then_approved() -> InvoiceActivity:
    world = _world(fully_received=False)
    h = Harness(world).run()
    world.fully_received = True
    h.run_more(WOKEN, APPROVE)
    h.rows.receipts = [q.GoodsReceipt(rr_number="RR-1", received_at="2026-11-15T00:00:00Z")]  # type: ignore[arg-type]
    return _activity(h)


# ----------------------------------------------------------------------------- view functions
def test_outcome_sentences() -> None:
    assert view.outcome(_activity(Harness())).startswith("Received, but")
    assert "waiting for a person" in view.outcome(_activity(Harness().run()))
    assert view.outcome(_parked_then_approved()).startswith("Approved by dana and attached")
    reject = {"decision": "reject", "user": "dana", "note": "wrong goods"}
    assert view.outcome(_activity(Harness().run(reject))) == "Rejected by dana: wrong goods"
    waiting = _activity(Harness(_world(fully_received=False)).run())
    assert view.outcome(waiting) == "Parked until all goods on PO PO-1 are received."
    copy = _world(duplicate={"kind": "exact", "existing_ref": "invoice-old"})
    assert "Rejected automatically" in view.outcome(_activity(Harness(copy).run()))
    assert "reviewer" in view.outcome(_activity(Harness(_world(extract_fails=True)).run()))


def test_crash_is_reported_as_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AP_CRASH_AFTER", "match_po")
    a = _activity(Harness().run())
    assert view.outcome(a).startswith("Processing stopped at match_po")
    lit = view.lit_all(a)
    assert lit.stopped == "match_po" and lit.paused is None


def _metric(a: InvoiceActivity, label: str) -> str:
    return next(m.value for m in view.metrics(a) if m.label.startswith(label))


def test_metrics() -> None:
    done = _parked_then_approved()
    assert _metric(done, "Steps") == str(len(done.steps))
    assert _metric(done, "Lookups") == "9"  # attach_invoice is a write, not a lookup
    assert _metric(done, "Time parked") == "13 days"
    assert _metric(_activity(Harness().run()), "Time parked") == "Not parked"
    waiting = _activity(Harness(_world(fully_received=False)).run())
    assert _metric(waiting, "Time parked") == "Still parked"

    old = Harness().run()
    old.rows.tool_calls.clear()
    assert _metric(_activity(old), "Lookups") == "Not recorded"


def test_cached_and_unknown_ai_use() -> None:
    from datetime import UTC, datetime

    cached = Harness(cached=True).run()
    cached.set_extraction(datetime.now(UTC))
    a = _activity(cached)
    assert (_metric(a, "AI calls"), _metric(a, "AI cost")) == ("0 (+1 cached)", "$0.0000")
    assert "from the cache, $0 ($0.0100 when first run)" in view.ai_line(view.ai_uses(a)[0])
    unknown = _activity(Harness().run())
    assert (_metric(unknown, "AI calls"), _metric(unknown, "AI cost")) == (
        "0 (+1 unclear)",
        "Unknown",
    )


@pytest.mark.parametrize("make", [_parked_then_approved, lambda: _activity(Harness().run())])
def test_replay_frames_grow_into_the_full_diagram(make: Callable[[], InvoiceActivity]) -> None:
    a = make()
    total = len(a.steps)
    full = view.lit_all(a)
    seen: frozenset[str] = frozenset()
    for n in range(1, total + 1):
        lit = view.lit_after(a, n)
        assert seen <= lit.nodes <= full.nodes
        assert lit.edges is not None and full.edges is not None and lit.edges <= full.edges
        seen = lit.nodes
    assert view.lit_after(a, total) == full
    # The path worked out from the steps agrees with the graph's own record of it.
    path = view.graph_steps(a.steps)
    assert {s.node for s in path} == full.nodes - {view.START, view.END}


def test_replay_clock() -> None:
    assert [view.steps_shown(t, 1.0, 3) for t in (0, 0.9, 1, 2, 99)] == [1, 1, 2, 3, 3]
    assert view.steps_shown(2, 0.4, 10) == 6 and view.steps_shown(-5, 1.0, 3) == 1


def test_dot_colours_and_quoting() -> None:
    a = _activity(Harness().run())
    lines = {ln.split(" [")[0]: ln for ln in view.dot(a.graph, view.lit_all(a)).splitlines()}
    assert "#2f6fdb" in lines['"extract"'] and "#e4e6ea" in lines['"park"']
    assert "#f5b942" in lines['"human_review"']
    assert "#2f6fdb" in lines['"ready" -> "human_review"']
    assert "#c3c7ce" in lines['"check_receipt" -> "park"']
    assert view._quote('a"b\\') == '"a\\"b\\\\"'


def test_escape_blocks_markdown() -> None:
    assert view.escape("![x](http://e.example)") == "\\!\\[x\\]\\(http\\://e\\.example\\)"


# -------------------------------------------------------------------------------- API client
def test_client_checks_the_id_before_calling(monkeypatch: pytest.MonkeyPatch) -> None:
    paths: list[str] = []
    body = _activity(Harness().run()).model_dump_json()

    def request(method: str, path: str, **kwargs: Any) -> httpx.Response:
        paths.append(f"{method} {path}")
        return httpx.Response(200, text=body)

    monkeypatch.setattr(api_client, "_request", request)
    assert api_client.activity(TID).thread_id == TID
    for bad in ("", "abc", "invoice-", "invoice-a/../../metrics", "invoice-a\n"):
        with pytest.raises(api_client.ApiError) as err:
            api_client.activity(bad)
        assert err.value.status == 404
    assert paths == [f"GET /api/v1/invoices/{TID}/activity"]


# --------------------------------------------------------------------------------- the page
Open = Callable[..., AppTest]


@pytest.fixture
def open_page(monkeypatch: pytest.MonkeyPatch) -> Iterator[Open]:
    st.cache_data.clear()

    def run(result: InvoiceActivity | Exception | None, tid: str | None = TID) -> AppTest:
        def fake(thread_id: str) -> InvoiceActivity:
            if isinstance(result, Exception):
                raise result
            assert result is not None, "the page must not call the API"
            return result

        monkeypatch.setattr(api_client, "activity", fake)
        at = AppTest.from_file(str(DASHBOARD / "pages_" / "activity.py"), default_timeout=40)
        if tid:
            at.query_params["thread_id"] = tid
        at.run()
        assert not at.exception, at.exception
        return at

    yield run
    st.cache_data.clear()


def _texts(at: AppTest) -> str:
    kinds = (at.markdown, at.caption, at.info, at.warning, at.error, at.subheader)
    return "\n".join(str(e.value) for k in kinds for e in k).replace("\\", "")


def test_page_shows_header_metrics_timeline_and_diagram(open_page: Open) -> None:
    at = open_page(_parked_then_approved())
    text = _texts(at)
    assert "Acme Ltd · INV-1" in text and "113.00 CAD" in text
    assert "Approved by dana and attached to MockERP." in text
    assert len(at.metric) == 5 and "simulated" in at.metric[4].label
    assert "violet-badge" in text and "blue-badge" in text and "green-badge" in text
    assert "Check goods received (run 2)" in text
    inputs = [e for e in at.expander if e.label.startswith("Inputs and results")]
    assert inputs and not any(e.proto.expanded for e in inputs)
    assert len(at.get("graphviz_chart")) == 1
    assert "Replaying" not in text


def test_page_for_an_old_and_a_flagged_invoice(open_page: Open) -> None:
    old = Harness().run()
    old.rows.tool_calls.clear()
    at = open_page(_activity(old))
    assert "Lookup details not recorded" in _texts(at)
    assert not [e for e in at.expander if e.label.startswith("Inputs")]

    st.cache_data.clear()
    flagged = {"flags": [WARNING], "similar_invoices": [], "explanation": "AI text"}
    text = _texts(open_page(_activity(Harness(_world(anomaly=flagged)).run())))
    assert "**Rules:**" in text and "**Explanation:** AI text" in text

    st.cache_data.clear()
    failed = {"flags": [WARNING], "explanation": None, "explanation_error": "APITimeoutError"}
    text = _texts(open_page(_activity(Harness(_world(anomaly=failed)).run())))
    assert "Failed] **Explanation:** AI explanation unavailable" in text
    assert "Not used" not in text


def test_replay_and_show_all(open_page: Open, monkeypatch: pytest.MonkeyPatch) -> None:
    a = _parked_then_approved()
    total = len(a.steps)
    at = open_page(a)

    def button(label: str) -> Any:
        return next(b for b in at.button if b.label == label)

    button("Replay").click().run()
    assert not at.exception
    assert f"Replaying saved activity · step 1 of {total}" in _texts(at)
    at.session_state["replay_started"] -= 3.2  # three seconds later
    at.run()
    assert f"step 4 of {total}" in _texts(at)
    at.radio[0].set_value("Slow").run()  # a new speed keeps the current step
    assert f"step 4 of {total}" in _texts(at)
    button("Show all").click().run()
    assert "Replaying" not in _texts(at) and not at.exception

    button("Replay").click().run()
    at.session_state["replay_started"] -= 1000
    at.run()
    assert "Replaying" not in _texts(at) and not at.exception  # ends by itself


def test_messages(open_page: Open) -> None:
    assert "No invoice chosen" in _texts(open_page(None, tid=None))
    down = open_page(api_client.ApiError(0, "API not reachable at http://x (ConnectError)"))
    assert "The API is not running" in _texts(down)
    assert any(b.label == "Retry" for b in down.button)
    assert "No invoice with this id" in _texts(open_page(api_client.ApiError(404, "unknown")))
    assert "could not return" in _texts(open_page(api_client.ApiError(500, "HTTP 500")))
    assert "No activity yet" in _texts(open_page(_activity(Harness())))


# ------------------------------------------------------------------------------ the queue
@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:
    st.cache_data.clear()
    card = _card(thread_id=TID, vendor_name="Acme Ltd", invoice_number="INV-1")
    detail = InvoiceDetail(card=card, po_lines=[], has_block_flag=False, allowed_decisions=[])
    counts = {"READY": 1, "EXCEPTION": 1, "WAITING": 1, "ATTACHED": 1, "REJECTED": 0}
    metrics = q.QueueMetrics(counts=counts, ready_amount={}, open_amount={}, overdue=0, due_soon=0)
    activity = _activity(Harness().run())
    monkeypatch.setattr(api_client, "metrics", lambda: metrics)
    monkeypatch.setattr(api_client, "invoices", lambda tab: [card])
    monkeypatch.setattr(api_client, "invoice", lambda tid: detail)
    monkeypatch.setattr(api_client, "activity", lambda tid: activity)
    monkeypatch.setattr(api_client, "notifications", lambda: NotificationList(unread=0, items=[]))
    monkeypatch.setattr(data, "demo_mode", lambda: False)
    at = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=40)
    at.session_state["user"] = "dana"  # signed in; the login itself is in test_login.py
    yield at
    st.cache_data.clear()


def test_every_queue_tab_has_the_button_column(app: AppTest) -> None:
    app.run()
    assert not app.exception
    assert len(app.dataframe) == 4
    for table in app.dataframe:
        assert list(table.value["Activity"]) == ["Agent activity"]
        assert '"type": "button"' in table.proto.columns or "button" in table.proto.columns


def test_clicked_invoice_opens_its_activity_and_back_returns(app: AppTest) -> None:
    app.session_state["open_activity"] = TID  # what the button column's callback stores
    app.run()
    assert not app.exception
    assert app.query_params["thread_id"] in (TID, [TID])
    assert app.header[0].value == "Agent activity"
    next(b for b in app.button if b.label == "Back").click().run()
    assert not app.exception and app.header[0].value == "Approval queue"


# ------------------------------------------------------------------------- "Demo invoices" filter
def test_demo_filter_is_hidden_outside_demo_mode(app: AppTest) -> None:
    app.run()
    assert not app.exception and not app.toggle
    assert data.demo_stories() == {}


def test_demo_filter_shows_only_demo_invoices(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    cards = [_card(thread_id="invoice-other", invoice_number="INV-2")]
    cards.append(_card(thread_id=TID, invoice_number="INV-1"))
    monkeypatch.setattr(data, "demo_mode", lambda: True)
    monkeypatch.setattr(data, "demo_stories", lambda: {TID: "Clean invoice"})
    monkeypatch.setattr(api_client, "invoices", lambda tab: cards if tab == "ready" else [])
    app.run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 2 and "Demo story" not in app.dataframe[0].value

    app.toggle(key="demo_toggle").set_value(True).run()
    assert not app.exception
    table = app.dataframe[0].value
    assert list(table["Invoice #"]) == ["INV-1"]
    assert list(table["Demo story"]) == ["Clean invoice"]
    assert app.tabs[0].label == "Ready for approval (1)"

    # Still on after a visit to the activity page.
    app.session_state["open_activity"] = TID
    app.run()
    next(b for b in app.button if b.label == "Back").click().run()
    assert app.toggle(key="demo_toggle").value is True
    app.toggle(key="demo_toggle").set_value(False).run()
    assert len(app.dataframe[0].value) == 2
