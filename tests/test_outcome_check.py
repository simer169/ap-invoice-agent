"""Scoring rules of evals/outcome_check.py (pure: no DB)."""

from datetime import date
from typing import Any

import pytest

from evals.outcome_check import (
    NOT_RUN,
    STALLED,
    Observed,
    evaluate,
    expected_label,
    false_positive_flags,
    format_report,
    parse_args,
    score,
    summarize,
)

AS_OF = date(2026, 11, 20)
PRICE = ("PRICE_OVER_TOLERANCE", "warning")
OUTLIER = ("AMOUNT_OUTLIER", "warning")
NO_PO = ("PO_MATCHED_WITHOUT_NUMBER", "info")


def entry(outcome: str, inv_id: str = "INV-X", **kw: Any) -> dict[str, Any]:
    return {
        "id": inv_id,
        "scenario": kw.pop("scenario", "s"),
        "underlying_scenario": kw.pop("underlying_scenario", None),
        "expected_outcome": outcome,
        "ready_day": kw.pop("ready_day", None),
        "source_po": kw.pop("source_po", None),
        "pdf_sha256": kw.pop("pdf_sha256", "h"),
        "message_id": kw.pop("message_id", "<m@x>"),
        **kw,
    }


def ok(e: dict[str, Any], obs: Observed, as_of: date = AS_OF) -> bool | None:
    v = score(e, obs, as_of)
    assert v is not None
    return v.correct


HUMAN_REJECT = Observed(status="REJECTED", rejected_by="human", human_decided=True)
AGENT_REJECT = Observed(status="REJECTED", rejected_by="agent")
ATTACHED = Observed(status="ATTACHED", human_decided=True)


# ---------------------------------------------------------------- 1. time-aware
def test_park_then_ready_before_ready_day_expects_waiting() -> None:
    e = entry("PARK_THEN_READY", ready_day="2026-11-25")
    assert ok(e, Observed(status="WAITING")) is True
    assert ok(e, Observed(status="READY")) is False
    assert ok(e, ATTACHED) is False


def test_park_then_ready_on_or_after_ready_day_expects_ready() -> None:
    for ready in ("2026-11-12", "2026-11-20"):  # 2026-11-20 == as_of: boundary
        e = entry("PARK_THEN_READY", ready_day=ready)
        assert ok(e, Observed(status="READY")) is True
        assert ok(e, Observed(status="WAITING")) is False


def test_expected_label_shows_time_aware_state() -> None:
    e = entry("PARK_THEN_READY", ready_day="2026-11-25")
    assert expected_label(e, AS_OF) == "WAITING (ready 2026-11-25)"
    assert expected_label(e, date(2026, 11, 25)) == "READY (ready 2026-11-25)"


def test_as_of_argument_parses_to_a_date() -> None:
    assert parse_args(["--split", "dev", "--as-of", "2026-11-05"]).as_of == date(2026, 11, 5)
    assert parse_args(["--split", "eval"]).as_of is None
    with pytest.raises(SystemExit):
        parse_args(["--split", "dev", "--as-of", "05/11/2026"])


# ---------------------------------------------------------------- 2. human decisions
def test_attached_or_human_reject_count_for_invoices_that_should_reach_ready() -> None:
    cases = [
        (entry("READY"), Observed()),
        (entry("PARK_THEN_READY", ready_day="2026-11-12"), Observed()),
        (entry("ANOMALY_PRICE"), Observed(flags=(PRICE,))),
        (entry("ANOMALY_AMOUNT"), Observed(flags=(OUTLIER,))),
    ]
    for e, base in cases:
        flags = base.flags
        assert ok(e, Observed(status="ATTACHED", human_decided=True, flags=flags)) is True
        human = Observed(status="REJECTED", rejected_by="human", human_decided=True, flags=flags)
        assert ok(e, human) is True
        assert ok(e, Observed(status="REJECTED", rejected_by="agent", flags=flags)) is False


def test_stays_waiting_must_still_be_waiting() -> None:
    e = entry("STAYS_WAITING")
    assert ok(e, Observed(status="WAITING")) is True
    assert ok(e, ATTACHED) is False
    assert ok(e, Observed(status="READY")) is False


def test_not_run_is_neither_right_nor_wrong() -> None:
    v = score(entry("READY"), Observed(), AS_OF)
    assert v is not None and v.correct is None and v.actual == NOT_RUN


# ---------------------------------------------------------------- 3. exact duplicates
def test_duplicate_scored_by_its_own_email_not_the_shared_thread() -> None:
    e = entry("REJECT_DUPLICATE")
    # The shared hash thread (original invoice) is READY; that must not matter.
    caught = Observed(status="READY", email_outcome="DUPLICATE_CONTENT")
    assert ok(e, caught) is True
    missed = Observed(status="READY", email_outcome="PROCESSED", own_thread_status="READY")
    assert ok(e, missed) is False


def test_duplicate_with_its_own_rejected_thread_is_correct() -> None:
    e = entry("REJECT_DUPLICATE")
    assert ok(e, Observed(email_outcome="PROCESSED", own_thread_status="REJECTED")) is True


def test_duplicate_email_not_processed_is_not_run() -> None:
    v = score(entry("REJECT_DUPLICATE"), Observed(status="READY"), AS_OF)
    assert v is not None and v.correct is None and v.actual == NOT_RUN


# ---------------------------------------------------------------- 4. no PO
def test_no_po_exception_is_correct() -> None:
    assert ok(entry("EXCEPTION_NO_PO"), Observed(status="EXCEPTION")) is True


def test_no_po_ready_needs_flag_and_the_true_po() -> None:
    e = entry("EXCEPTION_NO_PO", source_po="GEN-PO-0011")
    right = Observed(status="READY", flags=(NO_PO,), matched_po="GEN-PO-0011")
    assert ok(e, right) is True
    wrong_po = Observed(status="READY", flags=(NO_PO,), matched_po="GEN-PO-0012")
    v = score(e, wrong_po, AS_OF)
    assert v is not None and v.correct is False and v.actual == "WRONG_PO(GEN-PO-0012)"
    assert ok(e, Observed(status="READY", matched_po="GEN-PO-0011")) is False  # no flag
    attached = Observed(
        status="ATTACHED", human_decided=True, flags=(NO_PO,), matched_po="GEN-PO-0011"
    )
    assert ok(e, attached) is True


def test_exception_resolved_by_a_human_still_counts() -> None:
    resolved = Observed(status="ATTACHED", human_decided=True, was_exception=True)
    assert ok(entry("EXCEPTION_NO_PO", source_po="P"), resolved) is True
    assert ok(entry("EXCEPTION_REISSUE"), resolved) is True
    assert ok(entry("EXCEPTION_UNKNOWN_VENDOR"), Observed(status="READY")) is False


# ---------------------------------------------------------------- 5. anomalies
def test_anomaly_needs_its_flag_code() -> None:
    e = entry("ANOMALY_PRICE")
    v = score(e, Observed(status="READY"), AS_OF)
    assert v is not None and v.correct is False and v.actual == "NO_FLAG"
    assert ok(e, Observed(status="READY", flags=(OUTLIER,))) is False  # wrong code
    assert ok(e, Observed(status="READY", flags=(PRICE,))) is True
    assert ok(e, Observed(status="EXCEPTION", flags=(PRICE,))) is False


def test_false_positive_flags() -> None:
    warn = Observed(status="READY", flags=(OUTLIER, NO_PO))
    assert false_positive_flags(entry("READY", scenario="clean"), warn) == [OUTLIER]
    info_only = Observed(status="READY", flags=(NO_PO,))
    assert false_positive_flags(entry("READY", scenario="clean"), info_only) == []
    block = Observed(status="WAITING", flags=(("QTY_OVER_RECEIVED", "block"),))
    e = entry("STAYS_WAITING", scenario="partial_never")
    assert false_positive_flags(e, block) == [("QTY_OVER_RECEIVED", "block")]
    scanned = entry("READY", scenario="scanned", underlying_scenario="clean")
    assert false_positive_flags(scanned, warn) == [OUTLIER]
    anomaly = entry("ANOMALY_PRICE", scenario="price_above_po")
    assert false_positive_flags(anomaly, Observed(status="READY", flags=(PRICE,))) == []


# ---------------------------------------------------------------- 6. summary / output
def test_summary_excludes_not_run_and_lists_false_positives() -> None:
    entries = [
        entry("READY", "A", scenario="clean"),
        entry("READY", "B", scenario="clean"),
        entry("READY", "C", scenario="clean"),
        entry("STAYS_WAITING", "D", scenario="partial_never"),
        entry("IGNORED_OUTCOME", "E"),
    ]
    observed = {
        "A": Observed(status="READY", flags=(OUTLIER,)),
        "B": Observed(status="WAITING"),
        "C": Observed(),  # NOT_RUN
        "D": Observed(status="WAITING"),
        "E": Observed(status="READY"),
    }
    results = evaluate(entries, lambda e: observed[e["id"]], AS_OF)
    report = summarize(results)
    assert report.per_scenario == {"clean": (1, 2), "partial_never": (1, 1)}
    assert (report.correct, report.scored) == (2, 3)
    assert report.accuracy == pytest.approx(66.666, abs=0.01)
    assert report.not_run == ["C"]
    assert [r.entry["id"] for r in report.mismatches] == ["B"]
    assert [r.entry["id"] for r in report.false_positives] == ["A"]

    expected = {r.entry["id"]: expected_label(r.entry, AS_OF) for r in results}
    text = format_report(report, "dev", AS_OF, "--as-of", expected)
    assert "overall accuracy: 2/3 = 66.7%" in text
    assert "not run (1): C" in text
    assert "B [clean] expected READY, got WAITING" in text
    assert "A [clean] AMOUNT_OUTLIER (warning)" in text


def test_stalled_thread_is_listed_apart_from_not_run_and_excluded() -> None:
    entries = [entry("READY", "A", scenario="clean"), entry("READY", "B", scenario="clean")]
    observed = {
        "A": Observed(status="READY"),
        "B": Observed(status=STALLED, last_node="price_check"),
    }
    results = evaluate(entries, lambda e: observed[e["id"]], AS_OF)
    report = summarize(results)
    assert (report.correct, report.scored, report.not_run) == (1, 1, [])
    assert [r.entry["id"] for r in report.stalled] == ["B"]
    text = format_report(report, "dev", AS_OF, "--as-of", {"A": "READY", "B": "READY"})
    assert "B [clean] thread stopped after price_check" in text


def test_accuracy_is_none_when_nothing_scored() -> None:
    report = summarize(evaluate([entry("READY")], lambda e: Observed(), AS_OF))
    assert report.accuracy is None and report.not_run == ["INV-X"]
