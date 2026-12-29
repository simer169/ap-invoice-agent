"""ISO 20022 pain.001.001.03 (customer credit transfer initiation) for approved invoices.

Building the file moves no money. It is a hand-off that a person uploads to the bank. Only
invoices a human approved are put in it (see ui_queries.payable_invoices: parked status ATTACHED,
decision approve, MockERP invoice still ATTACHED, not PAID).

Every debtor and creditor bank detail here is FAKE. Vendors in MockERP hold only a masked bank
reference, so creditor accounts are derived deterministically from the vendor code.

Every file is checked against the official XSD (schemas/pain.001.001.03.xsd) before it is
returned. The MsgId is derived from the set of invoices, so exporting the same invoices twice
gives the same MsgId, which banks reject as a duplicate upload.

Run: uv run python -m ap_agent.eft.build_pain001 --out payments.xml [--thread invoice-<sha>]
"""

import argparse
import hashlib
import io
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import xmlschema
from pydantic import BaseModel, Field, StringConstraints

from ap_agent.ui_queries import PayableInvoice

NS = "urn:iso:std:iso:20022:tech:xsd:pain.001.001.03"
XSD_PATH = Path(__file__).resolve().parent / "schemas" / "pain.001.001.03.xsd"
CHARGE_BEARER = "SHAR"  # charges shared: the usual choice for domestic and cross-border EFT

Bic = Annotated[str, StringConstraints(pattern=r"^[A-Z]{6}[A-Z2-9][A-NP-Z0-9]([A-Z0-9]{3})?$")]


class Pain001Error(ValueError):
    """The payments cannot be turned into a valid pain.001 file."""


class Party(BaseModel):
    """A debtor or creditor with its account and bank (agent). All values in this repo are fake."""

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    country: Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")] = "CA"
    account_id: Annotated[str, StringConstraints(min_length=1, max_length=34)]
    bic: Bic | None = None
    clearing_system: Annotated[str, StringConstraints(min_length=1, max_length=5)] = "CACPA"
    clearing_member_id: Annotated[str, StringConstraints(min_length=1, max_length=35)] | None = None


class PaymentInstruction(BaseModel):
    """One credit transfer: pays one invoice."""

    end_to_end_id: Annotated[str, StringConstraints(min_length=1, max_length=35)]
    amount: Annotated[Decimal, Field(gt=0, max_digits=15, decimal_places=2)]
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
    creditor: Party
    remittance: str = ""


FAKE_DEBTOR = Party(
    name="Northwind Demo Manufacturing Inc (FAKE)",
    country="CA",
    account_id="FAKE000123456789",
    bic="FAKECATTXXX",
)


def _clip(text: str, n: int) -> str:
    """Single line, printable, at most n characters (ISO MaxNText limits)."""
    clean = " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())
    return clean[:n]


def fake_creditor(vendor_code: str, vendor_name: str) -> Party:
    """Deterministic FAKE Canadian bank details for a vendor (bank 999, which does not exist)."""
    digits = str(int(hashlib.sha256(f"fake-creditor:{vendor_code}".encode()).hexdigest(), 16))
    transit, account = digits[:5], digits[5:17]
    return Party(
        name=_clip(vendor_name, 140) or vendor_code,
        country="CA",
        account_id=f"FAKE{account}",
        clearing_system="CACPA",
        clearing_member_id=f"0999{transit}",  # CPA routing: 0 + institution (3) + transit (5)
    )


def instructions_from_invoices(invoices: Sequence[PayableInvoice]) -> list[PaymentInstruction]:
    """One payment per approved invoice, to the vendor's (fake) account."""
    out: list[PaymentInstruction] = []
    for inv in invoices:
        remittance = f"INV {inv.invoice_number}"
        if inv.po_number:
            remittance += f" PO {inv.po_number}"
        if inv.due_date:
            remittance += f" DUE {inv.due_date.isoformat()}"
        out.append(
            PaymentInstruction(
                end_to_end_id=_clip(f"{inv.vendor_code}-{inv.invoice_number}", 35),
                amount=inv.total,
                currency=inv.currency,
                creditor=fake_creditor(inv.vendor_code, inv.vendor_name),
                remittance=remittance,
            )
        )
    return out


def message_id(payments: Sequence[PaymentInstruction]) -> str:
    """Same set of payments -> same MsgId (order does not matter), so a re-export is detectable."""
    key = "|".join(sorted(p.end_to_end_id for p in payments))
    return "AP" + hashlib.sha256(key.encode()).hexdigest()[:24].upper()


def _amount(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01')):.2f}"


def _sub(parent: ET.Element, tag: str, text: str | None = None, **attrib: str) -> ET.Element:
    el = ET.SubElement(parent, tag, attrib)  # unprefixed: the root declares xmlns=NS
    if text is not None:
        el.text = text
    return el


def _party(parent: ET.Element, tag: str, party: Party) -> None:
    el = _sub(parent, tag)
    _sub(el, "Nm", _clip(party.name, 140))
    _sub(_sub(el, "PstlAdr"), "Ctry", party.country)


def _account(parent: ET.Element, tag: str, party: Party) -> None:
    _sub(_sub(_sub(_sub(parent, tag), "Id"), "Othr"), "Id", party.account_id)


def _agent(parent: ET.Element, tag: str, party: Party) -> None:
    fin = _sub(_sub(parent, tag), "FinInstnId")
    if party.bic:
        _sub(fin, "BIC", party.bic)
    if party.clearing_member_id:
        clr = _sub(fin, "ClrSysMmbId")
        _sub(_sub(clr, "ClrSysId"), "Cd", party.clearing_system)
        _sub(clr, "MmbId", party.clearing_member_id)
    if not party.bic and not party.clearing_member_id:
        _sub(_sub(fin, "Othr"), "Id", "NOTPROVIDED")


@lru_cache(maxsize=1)
def _schema() -> xmlschema.XMLSchema:
    return xmlschema.XMLSchema(str(XSD_PATH))


def validate_pain001(xml: bytes) -> None:
    """Raise Pain001Error unless `xml` is valid against the pain.001.001.03 XSD."""
    try:
        _schema().validate(io.BytesIO(xml))
    except xmlschema.XMLSchemaException as exc:
        reason = str(getattr(exc, "reason", None) or exc).splitlines()[0]
        raise Pain001Error(f"pain.001 failed schema validation: {reason}") from exc


def build_pain001(
    payments: Sequence[PaymentInstruction],
    *,
    execution_date: date,
    debtor: Party = FAKE_DEBTOR,
    created_at: datetime | None = None,
    msg_id: str | None = None,
) -> bytes:
    """Schema-valid pain.001.001.03 XML (UTF-8 bytes): one PmtInf per currency."""
    if not payments:
        raise Pain001Error("no payments to put in the file")
    ids = [p.end_to_end_id for p in payments]
    if len(set(ids)) != len(ids):
        raise Pain001Error("end-to-end ids must be unique (one payment per invoice)")
    created = (created_at or datetime.now(UTC)).replace(microsecond=0)
    mid = msg_id or message_id(payments)

    root = ET.Element("Document", {"xmlns": NS})
    init = _sub(root, "CstmrCdtTrfInitn")
    hdr = _sub(init, "GrpHdr")
    _sub(hdr, "MsgId", _clip(mid, 35))
    _sub(hdr, "CreDtTm", created.isoformat())
    _sub(hdr, "NbOfTxs", str(len(payments)))
    _sub(hdr, "CtrlSum", _amount(sum((p.amount for p in payments), Decimal(0))))
    _sub(_sub(hdr, "InitgPty"), "Nm", _clip(debtor.name, 140))

    by_currency: dict[str, list[PaymentInstruction]] = {}
    for p in payments:
        by_currency.setdefault(p.currency, []).append(p)
    for currency in sorted(by_currency):
        batch = by_currency[currency]
        info = _sub(init, "PmtInf")
        _sub(info, "PmtInfId", _clip(f"{mid}-{currency}", 35))
        _sub(info, "PmtMtd", "TRF")
        _sub(info, "NbOfTxs", str(len(batch)))
        _sub(info, "CtrlSum", _amount(sum((p.amount for p in batch), Decimal(0))))
        _sub(info, "ReqdExctnDt", execution_date.isoformat())
        _party(info, "Dbtr", debtor)
        _account(info, "DbtrAcct", debtor)
        _agent(info, "DbtrAgt", debtor)
        _sub(info, "ChrgBr", CHARGE_BEARER)
        for p in batch:
            tx = _sub(info, "CdtTrfTxInf")
            _sub(_sub(tx, "PmtId"), "EndToEndId", p.end_to_end_id)
            _sub(_sub(tx, "Amt"), "InstdAmt", _amount(p.amount), Ccy=p.currency)
            _agent(tx, "CdtrAgt", p.creditor)
            _party(tx, "Cdtr", p.creditor)
            _account(tx, "CdtrAcct", p.creditor)
            if p.remittance.strip():
                _sub(_sub(tx, "RmtInf"), "Ustrd", _clip(p.remittance, 140))

    ET.indent(root)
    xml = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
    validate_pain001(xml)
    return xml


def build_for_invoices(
    invoices: Sequence[PayableInvoice], *, execution_date: date, **kwargs: Any
) -> bytes:
    return build_pain001(
        instructions_from_invoices(invoices), execution_date=execution_date, **kwargs
    )


def message_id_for(invoices: Sequence[PayableInvoice]) -> str:
    return message_id(instructions_from_invoices(invoices))


def write_pain001(path: Path, xml: bytes) -> Path:
    """Write the file. Same invoices -> same MsgId, so rewriting it is harmless."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(xml)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    import psycopg

    from ap_agent.config import get_ui_database_url
    from ap_agent.ui_queries import payable_invoices

    ap = argparse.ArgumentParser(description="Write a pain.001 file for approved invoices.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thread", action="append", help="only this thread (repeatable)")
    ap.add_argument("--date", type=date.fromisoformat, default=date.today(), help="execution date")
    args = ap.parse_args(argv)

    url = get_ui_database_url()
    if not url:
        raise SystemExit("DATABASE_URL is not set; see .env.example.")
    with psycopg.connect(url, connect_timeout=10) as conn:
        conn.read_only = True
        invoices = payable_invoices(conn, args.thread)
    if not invoices:
        print("No approved, unpaid invoices to pay.")
        return 1
    xml = build_for_invoices(invoices, execution_date=args.date)
    write_pain001(args.out, xml)
    print(f"Wrote {len(invoices)} payment(s) to {args.out} (MsgId {message_id_for(invoices)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
