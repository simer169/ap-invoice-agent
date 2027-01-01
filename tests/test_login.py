"""The dashboard login: password checks, settings, and the screen itself with a fake API."""

import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ap_agent import login
from ap_agent import ui_queries as q
from ap_agent.api.schemas import DecisionResponse, InvoiceDetail, NotificationList
from ap_agent.config import SettingsError, get_dashboard_users
from ap_agent.login import LOCK_SECONDS, LOCKED, MAX_ATTEMPTS, WRONG, SignIn, hash_password
from test_activity import TID
from test_api_reads import _card

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "dashboard"), str(ROOT / "scripts")]
import api_client
import data

import make_login

PASSWORD = "correct horse 1"
HASH = hash_password(PASSWORD)
USERS = {"Dana": HASH}


# ------------------------------------------------------------------------------------ checking
def test_hash_is_salted_and_hides_the_password() -> None:
    assert hash_password(PASSWORD) != HASH and PASSWORD not in HASH
    assert login.verify_password(PASSWORD, HASH)
    assert not login.verify_password(PASSWORD + "x", HASH)


def test_right_password_gives_the_configured_name() -> None:
    assert SignIn().check(" dana ", PASSWORD, USERS) == ("Dana", "")


@pytest.mark.parametrize(
    ("name", "password"),
    [("Dana", "wrong"), ("lee", PASSWORD), ("", ""), ("Dana", ""), ("Dana", "x" * 9999)],
)
def test_every_failure_gives_the_same_answer(name: str, password: str) -> None:
    assert SignIn().check(name, password, USERS) == (None, WRONG)
    assert SignIn().check(name, password, {}) == (None, WRONG)


def test_too_many_wrong_tries_lock_the_name_for_a_while() -> None:
    now = [0.0]
    s = SignIn(clock=lambda: now[0])
    for _ in range(MAX_ATTEMPTS):
        assert s.check("dana", "wrong", USERS) == (None, WRONG)
    assert s.check("DANA", PASSWORD, USERS) == (None, LOCKED)  # even the right password
    assert s.check("lee", PASSWORD, {"lee": HASH}) == ("lee", "")  # other people are not locked
    now[0] = LOCK_SECONDS + 1
    assert s.check("dana", PASSWORD, USERS) == ("Dana", "")


# ------------------------------------------------------------------------------------ settings
def test_users_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHBOARD_USERS", "")
    assert get_dashboard_users() == {}
    monkeypatch.setenv("DASHBOARD_USERS", f"Dana:{HASH}, lee r:{HASH},")
    assert get_dashboard_users() == {"Dana": HASH, "lee r": HASH}


@pytest.mark.parametrize("value", ["dana:plain-password", "dana", f"dana:{HASH},DANA:{HASH}"])
def test_bad_entries_are_refused_without_showing_them(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("DASHBOARD_USERS", value)
    with pytest.raises(SettingsError) as err:
        get_dashboard_users()
    assert "plain-password" not in str(err.value) and HASH not in str(err.value)


def test_make_login_prints_a_working_entry_and_no_password(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(make_login, "getpass", lambda prompt: PASSWORD)
    assert make_login.main(["dana"]) == 0
    out = capsys.readouterr().out
    assert PASSWORD not in out
    line = next(ln for ln in out.splitlines() if ln.startswith("DASHBOARD_USERS="))
    monkeypatch.setenv("DASHBOARD_USERS", line.partition("=")[2])
    assert SignIn().check("dana", PASSWORD, get_dashboard_users()) == ("dana", "")

    monkeypatch.setattr(make_login, "getpass", lambda prompt: "short")
    assert make_login.main(["dana"]) == 1 and make_login.main(["a:b,c"]) == 1


# ---------------------------------------------------------------------------------- the screen
@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Every API call the dashboard makes."""
    made: list[str] = []
    metrics = q.QueueMetrics(counts={}, ready_amount={}, open_amount={}, overdue=0, due_soon=0)
    replies: dict[str, Any] = {
        "metrics": metrics,
        "invoices": [],
        "notifications": NotificationList(unread=0, items=[]),
        "payable": [],
    }
    for name, reply in replies.items():

        def fake(*args: Any, _name: str = name, _reply: Any = reply) -> Any:
            made.append(_name)
            return _reply

        monkeypatch.setattr(api_client, name, fake)
    monkeypatch.setattr(data, "demo_mode", lambda: True)
    monkeypatch.setattr(data, "demo_stories", dict)
    monkeypatch.setattr(data, "demo_today", lambda: date(2026, 11, 18))
    monkeypatch.setattr(login.sign_in, "_attempts", {})
    monkeypatch.setenv("DASHBOARD_USERS", f"Dana:{HASH}")
    st.cache_data.clear()
    yield made
    st.cache_data.clear()


def _app() -> AppTest:
    return AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=40)


def _sign_in(at: AppTest, name: str, password: str) -> AppTest:
    at.text_input[0].set_value(name)
    at.text_input[1].set_value(password)
    return at.button[0].click().run()


def test_nothing_is_shown_or_loaded_before_signing_in(calls: list[str]) -> None:
    at = _app().run()
    assert not at.exception
    assert [t.label for t in at.text_input] == ["Name", "Password"]
    assert [b.label for b in at.button] == ["Sign in"]  # no simulate, refresh or decisions
    assert not at.header and not at.dataframe and not at.sidebar.button
    assert calls == []


def test_wrong_then_right_password_then_sign_out(calls: list[str]) -> None:
    at = _sign_in(_app().run(), "dana", "wrong password")
    assert at.error[0].value == WRONG and not at.header and calls == []

    _sign_in(at, "dana", PASSWORD)
    assert not at.exception and at.header[0].value == "Approval queue"
    assert "Signed in as **Dana**" in [m.value for m in at.sidebar.markdown]
    assert not at.text_input  # there is no name to type any more

    next(b for b in at.button if b.label == "Sign out").click().run()
    assert not at.header and [b.label for b in at.button] == ["Sign in"]
    assert "user" not in at.session_state


@pytest.mark.parametrize(("value", "message"), [("", "No login is set up"), ("x", "malformed")])
def test_without_a_valid_login_nobody_gets_in(
    calls: list[str], monkeypatch: pytest.MonkeyPatch, value: str, message: str
) -> None:
    monkeypatch.setenv("DASHBOARD_USERS", value)
    at = _app().run()
    assert not at.exception and message in at.error[0].value
    assert not at.button and not at.header and calls == []


def test_decisions_carry_the_signed_in_name(
    calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[dict[str, Any]] = []

    def decide(thread_id: str, decision: dict[str, Any]) -> DecisionResponse:
        sent.append(decision)
        return DecisionResponse(
            thread_id=thread_id, decision=decision["decision"], status="ATTACHED"
        )

    card = _card(thread_id=TID, vendor_name="Acme Ltd", invoice_number="INV-1")
    detail = InvoiceDetail(
        card=card, po_lines=[], has_block_flag=False, allowed_decisions=["approve"]
    )
    monkeypatch.setattr(api_client, "invoices", lambda tab: [card] if tab == "ready" else [])
    monkeypatch.setattr(api_client, "invoice", lambda tid: detail)
    monkeypatch.setattr(api_client, "decide", decide)
    # AppTest cannot click a table row, so every table reports its first row as selected.
    picked = SimpleNamespace(selection=SimpleNamespace(rows=[0]))
    monkeypatch.setattr(st, "dataframe", lambda *args, **kwargs: picked)
    at = _sign_in(_app().run(), "dana", PASSWORD)
    at.button(key=f"approve-{TID}").click().run()
    assert not at.exception
    assert sent == [{"decision": "approve", "note": "", "user": "Dana"}]
