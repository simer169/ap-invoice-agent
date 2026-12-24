"""pain.001.001.03 builder: schema validity (official XSD), totals, grouping, idempotent MsgId."""

import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import xmlschema
from pydantic import ValidationError

from ap_agent.eft.build_pain001 import (
    NS,
    XSD_PATH,
    Pain001Error,
    PaymentInstruction,
    build_for_invoices,
    build_pain001,
    fake_creditor,
    instructions_from_invoices,
    message_id,
    validate_pain001,
    write_pain001,
)
from ap_agent.ui_queries import PayableInvoice

N = {"p": NS}
CREATED = datetime(2026, 12, 19, 10, 0, tzinfo=UTC)
EXEC = date(2026, 12, 21)


def _inv(**over: Any) -> PayableInvoice:
    base: dict[str, Any] = {
        "thread_id": "invoice-a",
        "vendor_id": 1,
        "vendor_code": "V001",
        "vendor_name": "Acme Fasteners Ltd",
        "invoice_number": "INV-1",
        "invoice_date": date(2026, 11, 1),
        "po_number": "PO-1",
        "due_date": date(2026, 12, 1),
        "currency": "CAD",
        "total": Decimal("113.00"),
        "approved_by": "dana",
        "approved_at": None,
    }
    return PayableInvoice(**{**base, **over})


INVOICES = [
    _inv(),
    _inv(thread_id="invoice-b", invoice_number="INV-2", total=Decimal("886.50")),
    _inv(
        thread_id="invoice-c",
        vendor_id=2,
        vendor_code="V002",
        vendor_name="Beta Tools Inc",
        invoice_number="B-9",
        po_number=None,
        due_date=None,
        currency="USD",
        total=Decimal("50.25"),
    ),
]


def _build(invoices: list[PayableInvoice] = INVOICES) -> bytes:
    return build_for_invoices(invoices, execution_date=EXEC, created_at=CREATED)


def _root(xml: bytes) -> ET.Element:
    return ET.fromstring(xml)


def test_output_is_valid_against_official_xsd() -> None:
    xml = _build()
    assert xmlschema.XMLSchema(str(XSD_PATH)).is_valid(xml.decode())  # independent of builder
    validate_pain001(xml)
    assert _root(xml).tag == f"{{{NS}}}Document"


def test_header_and_one_batch_per_currency() -> None:
    root = _root(_build())
    hdr = root.find("p:CstmrCdtTrfInitn/p:GrpHdr", N)
    assert hdr is not None
    assert hdr.findtext("p:NbOfTxs", namespaces=N) == "3"
    assert hdr.findtext("p:CtrlSum", namespaces=N) == "1049.75"
    assert hdr.findtext("p:CreDtTm", namespaces=N) == "2026-12-19T10:00:00+00:00"

    batches = root.findall("p:CstmrCdtTrfInitn/p:PmtInf", N)
    by_ccy = {b.findtext("p:PmtInfId", namespaces=N)[-3:]: b for b in batches}  # type: ignore[index]
    assert sorted(by_ccy) == ["CAD", "USD"]
    cad = by_ccy["CAD"]
    assert cad.findtext("p:NbOfTxs", namespaces=N) == "2"
    assert cad.findtext("p:CtrlSum", namespaces=N) == "999.50"
    assert cad.findtext("p:ReqdExctnDt", namespaces=N) == "2026-12-21"
    amounts = cad.findall("p:CdtTrfTxInf/p:Amt/p:InstdAmt", N)
    assert [(a.get("Ccy"), a.text) for a in amounts] == [("CAD", "113.00"), ("CAD", "886.50")]
    usd_tx = by_ccy["USD"].find("p:CdtTrfTxInf", N)
    assert usd_tx is not None
    assert usd_tx.findtext("p:PmtId/p:EndToEndId", namespaces=N) == "V002-B-9"
    assert usd_tx.findtext("p:Cdtr/p:Nm", namespaces=N) == "Beta Tools Inc"
    assert usd_tx.findtext("p:RmtInf/p:Ustrd", namespaces=N) == "INV B-9"


def test_remittance_names_invoice_po_and_due_date() -> None:
    tx = _root(_build([_inv()])).find(".//p:CdtTrfTxInf", N)
    assert tx is not None
    assert tx.findtext("p:RmtInf/p:Ustrd", namespaces=N) == "INV INV-1 PO PO-1 DUE 2026-12-01"


def test_same_invoices_give_same_msg_id_and_bytes() -> None:
    assert _build() == _build()
    assert _build(list(reversed(INVOICES))).count(b"<MsgId>") == 1
    one = message_id(instructions_from_invoices(INVOICES))
    assert one == message_id(instructions_from_invoices(list(reversed(INVOICES))))
    assert one != message_id(instructions_from_invoices(INVOICES[:2]))
    assert len(one) <= 35


def test_special_characters_and_long_names_stay_valid() -> None:
    long_name = 'Smith & <Sons> "Quoted" ' + "x" * 300
    xml = _build([_inv(vendor_name=long_name, invoice_number="A&B/" + "9" * 40)])
    validate_pain001(xml)
    tx = _root(xml).find(".//p:CdtTrfTxInf", N)
    assert tx is not None
    name = tx.findtext("p:Cdtr/p:Nm", namespaces=N) or ""
    assert name.startswith("Smith & <Sons>") and len(name) == 140
    assert len(tx.findtext("p:PmtId/p:EndToEndId", namespaces=N) or "") == 35


def test_empty_and_duplicate_payments_are_refused() -> None:
    with pytest.raises(Pain001Error, match="no payments"):
        build_pain001([], execution_date=EXEC)
    with pytest.raises(Pain001Error, match="unique"):
        _build([_inv(), _inv(thread_id="invoice-z")])  # same vendor + invoice number


@pytest.mark.parametrize("amount", ["0", "-5.00", "10.001"])
def test_bad_amounts_are_refused(amount: str) -> None:
    with pytest.raises(ValidationError):
        PaymentInstruction(
            end_to_end_id="E1",
            amount=Decimal(amount),
            currency="CAD",
            creditor=fake_creditor("V1", "Acme"),
        )


def test_validator_rejects_broken_files() -> None:
    xml = _build().decode()
    with pytest.raises(Pain001Error, match="schema validation"):
        validate_pain001(xml.replace('Ccy="CAD"', 'Ccy="cad"').encode())
    with pytest.raises(Pain001Error, match="schema validation"):
        validate_pain001(xml.replace("<PmtMtd>TRF</PmtMtd>", "").encode())


def test_fake_creditor_is_deterministic_and_well_formed() -> None:
    a, b = fake_creditor("V001", "Acme"), fake_creditor("V001", "Acme")
    assert a == b and a != fake_creditor("V002", "Acme")
    assert a.clearing_member_id is not None
    assert len(a.clearing_member_id) == 9 and a.clearing_member_id.startswith("0999")
    assert a.account_id.startswith("FAKE")


def test_write_pain001(tmp_path: Path) -> None:
    out = write_pain001(tmp_path / "out" / "pay.xml", _build())
    validate_pain001(out.read_bytes())
