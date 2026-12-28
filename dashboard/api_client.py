"""HTTP client for the AP API. The approval queue, decisions, notifications and payment files
go through here only. The key is sent in the X-API-Key header and never displayed."""

import re
from datetime import date
from typing import Any

import httpx
from pydantic import TypeAdapter

from ap_agent import ui_queries as q
from ap_agent.activity import InvoiceActivity
from ap_agent.api.schemas import DecisionResponse, InvoiceDetail, NotificationList
from ap_agent.config import get_api_key, get_api_url

TIMEOUT = httpx.Timeout(10.0, read=90.0)  # a decision runs graph nodes; give it time


class ApiError(RuntimeError):
    """The API refused the request (status > 0) or could not be reached (status 0)."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def base_url() -> str:
    return get_api_url()


def _detail(r: httpx.Response) -> str:
    try:
        detail = r.json().get("detail")
    except ValueError:
        return f"HTTP {r.status_code}"
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(str(e.get("msg", e)) for e in detail)
    return str(detail or f"HTTP {r.status_code}")


def _request(method: str, path: str, **kwargs: Any) -> httpx.Response:
    key = get_api_key()
    headers = {"X-API-Key": key} if key else {}
    try:
        with httpx.Client(base_url=base_url(), headers=headers, timeout=TIMEOUT) as client:
            r = client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError(0, f"API not reachable at {base_url()} ({type(exc).__name__})") from None
    if r.status_code >= 400:
        raise ApiError(r.status_code, _detail(r))
    return r


_THREAD_ID = re.compile(r"invoice-[0-9A-Za-z]{1,190}")

_cards = TypeAdapter(list[q.ApprovalCard])
_vendors = TypeAdapter(list[q.VendorOption])
_payable = TypeAdapter(list[q.PayableInvoice])


def metrics() -> q.QueueMetrics:
    return q.QueueMetrics.model_validate(_request("GET", "/api/v1/metrics").json())


def invoices(tab: q.Tab) -> list[q.ApprovalCard]:
    return _cards.validate_python(_request("GET", "/api/v1/invoices", params={"tab": tab}).json())


def invoice(thread_id: str) -> InvoiceDetail:
    return InvoiceDetail.model_validate(_request("GET", f"/api/v1/invoices/{thread_id}").json())


def activity(thread_id: str) -> InvoiceActivity:
    """The saved timeline of one invoice. The id comes from the page URL, so check it first."""
    if not _THREAD_ID.fullmatch(thread_id):
        raise ApiError(404, "not a valid invoice id")
    r = _request("GET", f"/api/v1/invoices/{thread_id}/activity")
    return InvoiceActivity.model_validate(r.json())


def decide(thread_id: str, decision: dict[str, Any]) -> DecisionResponse:
    r = _request("POST", f"/api/v1/invoices/{thread_id}/decision", json=decision)
    return DecisionResponse.model_validate(r.json())


def vendors() -> list[q.VendorOption]:
    return _vendors.validate_python(_request("GET", "/api/v1/vendors").json())


def notifications() -> NotificationList:
    return NotificationList.model_validate(_request("GET", "/api/v1/notifications").json())


def mark_all_read() -> int:
    return int(_request("POST", "/api/v1/notifications/read", json={}).json()["updated"])


def payable() -> list[q.PayableInvoice]:
    return _payable.validate_python(_request("GET", "/api/v1/payments/payable").json())


def payment_file(thread_ids: list[str] | None, execution_date: date) -> tuple[bytes, str]:
    """(pain.001 XML, MsgId). Builds a file only; nothing is sent to a bank."""
    body: dict[str, Any] = {"execution_date": execution_date.isoformat()}
    if thread_ids:
        body["thread_ids"] = thread_ids
    r = _request("POST", "/api/v1/payments/pain001", json=body)
    return r.content, r.headers.get("x-message-id", "pain001")
