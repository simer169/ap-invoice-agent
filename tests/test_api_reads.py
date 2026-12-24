"""Read and payment-file endpoints with stubbed queries (no DB, no S3), plus the metrics fold."""

from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ap_agent import ui_queries as q
from ap_agent.api import deps
from ap_agent.api.auth import expected_api_key
from ap_agent.api.main import app
from ap_agent.eft.build_pain001 import validate_pain001

AUTH = {"X-API-Key": "k"}
TODAY = date(2026, 11, 20)


def _card(**over: Any) -> q.ApprovalCard:
    base: dict[str, Any] = dict.fromkeys(q.ApprovalCard.model_fields)
    base.update(
        thread_id="invoice-a",
        status="READY",
        s3_key="raw/a.pdf",
        reasons=[],
        flags=[q.FlagChip(code="X", severity="block", message="m")],
        vendor_candidates=[],
        po_candidates=[],
        billed_by_part={},
    )
    return q.ApprovalCard(**{**base, **over})


def _payable(tid: str) -> q.PayableInvoice:
    return q.PayableInvoice(
        thread_id=tid,
        vendor_id=1,
        vendor_code="V001",
        vendor_name="Acme",
        invoice_number=f"N-{tid}",
        invoice_date=None,
        po_number=None,
        due_date=None,
        currency="CAD",
        total=Decimal("10.00"),
        approved_by="d",
        approved_at=None,
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    app.dependency_overrides[expected_api_key] = lambda: "k"
    app.dependency_overrides[deps.read_conn] = lambda: None
    app.dependency_overrides[deps.today] = lambda: TODAY
    app.dependency_overrides[deps.pdf_signer] = lambda: lambda key: f"https://signed.example/{key}"
    monkeypatch.setattr(q, "card_po_lines", lambda conn, po, billed: [])
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_detail_has_pdf_url_and_allowed_decisions(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(q, "get_approval_card", lambda conn, tid, today: _card(thread_id=tid))
    body = client.get("/api/v1/invoices/invoice-a", headers=AUTH).json()
    assert body["pdf_url"] == "https://signed.example/raw/a.pdf"
    assert body["allowed_decisions"] == ["approve", "reject", "hold"]
    assert body["has_block_flag"] is True


def test_detail_reports_pdf_failure_without_details(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(key: str) -> str:
        raise RuntimeError("secret-ish detail")

    app.dependency_overrides[deps.pdf_signer] = lambda: boom
    monkeypatch.setattr(q, "get_approval_card", lambda conn, tid, today: _card(status="WAITING"))
    body = client.get("/api/v1/invoices/invoice-a", headers=AUTH).json()
    assert body["pdf_url"] is None and body["pdf_error"] == "PDF link unavailable (RuntimeError)"
    assert body["allowed_decisions"] == []


def test_detail_unknown_is_404(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(q, "get_approval_card", lambda conn, tid, today: None)
    assert client.get("/api/v1/invoices/invoice-x", headers=AUTH).status_code == 404


def test_reads_need_the_key(client: TestClient) -> None:
    assert client.get("/api/v1/metrics").status_code == 401


def test_pain001_endpoint_returns_valid_xml(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        q, "payable_invoices", lambda conn, ids=None: [_payable("invoice-a"), _payable("invoice-b")]
    )
    r = client.post("/api/v1/payments/pain001", json={"execution_date": "2026-12-21"}, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/xml")
    validate_pain001(r.content)
    assert r.headers["x-message-id"] in r.text


def test_pain001_endpoint_refuses_unapproved_and_empty(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(q, "payable_invoices", lambda conn, ids=None: [_payable("invoice-a")])
    r = client.post(
        "/api/v1/payments/pain001",
        json={"thread_ids": ["invoice-a", "invoice-ready"]},
        headers=AUTH,
    )
    assert r.status_code == 409 and "invoice-ready" in r.json()["detail"]
    monkeypatch.setattr(q, "payable_invoices", lambda conn, ids=None: [])
    assert client.post("/api/v1/payments/pain001", json={}, headers=AUTH).status_code == 404


def test_summarize_metrics_keeps_currencies_apart() -> None:
    m = q.summarize_metrics(
        [
            ("READY", "CAD", 2, Decimal("100.00"), 1, 0),
            ("READY", "USD", 1, Decimal("40.00"), 0, 1),
            ("WAITING", "CAD", 3, Decimal("300.00"), 0, 2),
            ("EXCEPTION", None, 1, Decimal(0), 0, 0),
            ("ATTACHED", "CAD", 5, Decimal("999.00"), 4, 0),  # decided: not overdue/open
        ]
    )
    assert m.counts == {"READY": 3, "EXCEPTION": 1, "WAITING": 3, "ATTACHED": 5, "REJECTED": 0}
    assert m.ready_amount == {"CAD": Decimal("100.00"), "USD": Decimal("40.00")}
    assert m.open_amount == {"CAD": Decimal("400.00"), "USD": Decimal("40.00")}
    assert (m.overdue, m.due_soon) == (1, 3)
