"""FastAPI layer over ui_queries (reads), decisions (the only writes) and the pain.001 builder.

Run: uv run uvicorn ap_agent.api.main:app --reload
Every /api/v1 route needs the X-API-Key header. Nothing here initiates a payment: decisions only
resume the graph, and the pain.001 file is a hand-off a person uploads to the bank.
"""

from collections.abc import Callable
from datetime import date
from typing import Annotated, Any

import psycopg
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Path, Query, Response, status

from ap_agent import ui_queries as q
from ap_agent.activity import GraphReader, InvoiceActivity, build_activity
from ap_agent.api import deps
from ap_agent.api.auth import require_api_key
from ap_agent.api.schemas import (
    ALLOWED_BY_STATUS,
    DecisionRequest,
    DecisionResponse,
    Health,
    InvoiceDetail,
    MarkReadRequest,
    MarkReadResponse,
    NotificationList,
    PaymentFileRequest,
)
from ap_agent.decisions import (
    DecisionConflictError,
    DecisionError,
    UnknownThreadError,
    submit_decision,
)
from ap_agent.eft.build_pain001 import Pain001Error, build_for_invoices, message_id_for
from ap_agent.graph.runner import Graph

app = FastAPI(
    title="AP Invoice Tracking Agent",
    description="Demo API (all data is fake). Decisions never start a payment.",
    version="0.1.0",
)

Conn = Annotated[psycopg.Connection[Any], Depends(deps.read_conn)]
Today = Annotated[date, Depends(deps.today)]
ThreadId = Annotated[str, Path(pattern=r"^invoice-[0-9A-Za-z]+$", max_length=200)]

api = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])


@app.get("/health", response_model=Health, tags=["meta"])
def health() -> Health:
    return Health()


@api.get("/metrics", response_model=q.QueueMetrics, tags=["queue"])
def metrics(conn: Conn, today: Today) -> q.QueueMetrics:
    return q.queue_metrics(conn, today)


@api.get("/invoices", response_model=list[q.ApprovalCard], tags=["queue"])
def list_invoices(
    conn: Conn, today: Today, tab: Annotated[q.Tab, Query()] = "ready"
) -> list[q.ApprovalCard]:
    """Invoices in one queue tab: ready | exceptions | waiting | decided (last 50)."""
    return q.list_approval_cards(conn, tab, today)


@api.get("/invoices/{thread_id}", response_model=InvoiceDetail, tags=["queue"])
def get_invoice(
    thread_id: ThreadId,
    conn: Conn,
    today: Today,
    sign: Annotated[Callable[[str], str], Depends(deps.pdf_signer)],
) -> InvoiceDetail:
    card = q.get_approval_card(conn, thread_id, today)
    if card is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"unknown invoice {thread_id}")
    url: str | None = None
    error: str | None = None
    if card.s3_key:
        try:
            url = sign(card.s3_key)
        except Exception as exc:  # noqa: BLE001 - the class name only, never credentials
            error = f"PDF link unavailable ({type(exc).__name__})"
    return InvoiceDetail(
        card=card,
        po_lines=q.card_po_lines(conn, card.po_number, card.billed_by_part),
        has_block_flag=card.has_block_flag,
        allowed_decisions=ALLOWED_BY_STATUS.get(card.status, []),
        pdf_url=url,
        pdf_error=error,
    )


@api.get(
    "/invoices/{thread_id}/activity",
    response_model=InvoiceActivity,
    tags=["queue"],
    responses={404: {"description": "Unknown thread"}},
)
def invoice_activity(
    thread_id: ThreadId,
    conn: Conn,
    reader: Annotated[GraphReader, Depends(deps.graph_reader)],
) -> InvoiceActivity:
    """Everything that happened to one invoice, in order. Read-only: never runs the graph."""
    checkpoints = reader.checkpoints(thread_id)
    po = (checkpoints[-1].values.get("po") if checkpoints else None) or {}
    rows = q.activity_rows(conn, thread_id, po.get("po_id"))
    activity = build_activity(thread_id, checkpoints, rows, reader)
    if activity is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"unknown invoice {thread_id}")
    return activity


@api.post(
    "/invoices/{thread_id}/decision",
    response_model=DecisionResponse,
    tags=["queue"],
    responses={
        404: {"description": "Unknown thread"},
        409: {"description": "The invoice is not waiting for a decision"},
        422: {"description": "The decision breaks a rule (e.g. reject without a note)"},
    },
)
def decide(
    thread_id: ThreadId,
    body: DecisionRequest,
    graph: Annotated[Graph, Depends(deps.graph)],
) -> DecisionResponse:
    """Resume the paused invoice thread with Command(resume=decision)."""
    try:
        new_status = submit_decision(thread_id, body.model_dump(exclude_none=True), graph=graph)
    except UnknownThreadError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None
    except DecisionConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    except DecisionError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
    return DecisionResponse(thread_id=thread_id, decision=body.decision, status=new_status)


@api.get("/vendors", response_model=list[q.VendorOption], tags=["lookups"])
def vendors(conn: Conn) -> list[q.VendorOption]:
    return q.list_vendor_options(conn)


@api.get("/notifications", response_model=NotificationList, tags=["notifications"])
def notifications(conn: Conn, limit: Annotated[int, Query(ge=1, le=200)] = 20) -> NotificationList:
    return NotificationList(
        unread=q.unread_notification_count(conn), items=q.list_notifications(conn, limit)
    )


@api.post("/notifications/read", response_model=MarkReadResponse, tags=["notifications"])
def notifications_read(
    body: MarkReadRequest,
    mark: Annotated[Callable[[list[int] | None], int], Depends(deps.mark_read)],
) -> MarkReadResponse:
    return MarkReadResponse(updated=mark(body.ids))


@api.get("/payments/payable", response_model=list[q.PayableInvoice], tags=["payments"])
def payable(conn: Conn) -> list[q.PayableInvoice]:
    """Human-approved, attached invoices that MockERP has not marked paid."""
    return q.payable_invoices(conn)


@api.post(
    "/payments/pain001",
    response_class=Response,
    tags=["payments"],
    responses={200: {"content": {"application/xml": {}}, "description": "pain.001.001.03 file"}},
)
def payment_file(body: PaymentFileRequest, conn: Conn) -> Response:
    """Build (not send) a schema-valid pain.001.001.03 file for approved invoices."""
    invoices = q.payable_invoices(conn, body.thread_ids)
    if body.thread_ids:
        missing = sorted(set(body.thread_ids) - {i.thread_id for i in invoices})
        if missing:
            raise HTTPException(
                status.HTTP_409_CONFLICT, f"not approved or already paid: {', '.join(missing)}"
            )
    if not invoices:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no approved, unpaid invoices to pay")
    try:
        xml = build_for_invoices(invoices, execution_date=body.execution_date or date.today())
    except Pain001Error as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
    msg_id = message_id_for(invoices)
    return Response(
        content=xml,
        media_type="application/xml",
        headers={
            "Content-Disposition": f'attachment; filename="pain001-{msg_id}.xml"',
            "X-Message-Id": msg_id,
        },
    )


app.include_router(api)
