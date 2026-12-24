"""Request and response models of the API. Read models are reused from ui_queries."""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ap_agent.ui_queries import ApprovalCard, CardLine, Notification

DecisionKind = Literal["approve", "reject", "hold", "resolve"]

ALLOWED_BY_STATUS: dict[str, list[DecisionKind]] = {
    "READY": ["approve", "reject", "hold"],
    "EXCEPTION": ["resolve", "reject"],
}


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class DecisionRequest(BaseModel):
    """A human decision. The graph's rules decide whether it is accepted (note required to
    reject, override reason required to approve past a block flag, resolve needs vendor/PO)."""

    model_config = ConfigDict(extra="forbid")

    decision: DecisionKind
    user: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""
    vendor_id: Annotated[int, Field(gt=0)] | None = None
    po_id: Annotated[int, Field(gt=0)] | None = None


class DecisionResponse(BaseModel):
    thread_id: str
    decision: DecisionKind
    status: str  # the invoice's status after the decision (ATTACHED, REJECTED, READY, ...)


class InvoiceDetail(BaseModel):
    card: ApprovalCard
    po_lines: list[CardLine]
    has_block_flag: bool
    allowed_decisions: list[DecisionKind]
    pdf_url: str | None = None  # presigned, valid 10 minutes: do not log or store it
    pdf_error: str | None = None


class NotificationList(BaseModel):
    unread: int
    items: list[Notification]


class MarkReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ids: list[int] | None = None  # None: every unread notification


class MarkReadResponse(BaseModel):
    updated: int


class PaymentFileRequest(BaseModel):
    """Which approved invoices to put in the pain.001 file (all payable ones when omitted)."""

    model_config = ConfigDict(extra="forbid")

    thread_ids: list[str] | None = Field(default=None, min_length=1)
    execution_date: date | None = None
