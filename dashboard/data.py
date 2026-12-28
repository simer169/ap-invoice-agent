"""Read-only data for the browse pages: cached wrappers around ap_agent.ui_queries (no SQL here).

The approval queue, decisions and notifications go through the API (api_client.py).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date

import psycopg
import streamlit as st

from ap_agent import ui_queries as q
from ap_agent.config import get_database_url, get_settings, get_ui_database_url
from ap_agent.extract.normalize import DateOrder

TTL_SECONDS = 30


@contextmanager
def _conn() -> Iterator[psycopg.Connection]:
    url = get_ui_database_url()
    if not url:
        raise RuntimeError("DATABASE_URL (or UI_DATABASE_URL) is not set; see .env.example.")
    with psycopg.connect(url, connect_timeout=10) as conn:
        conn.read_only = True  # the dashboard never writes through this connection
        yield conn


def _date_order() -> DateOrder:
    return get_settings().DATE_ORDER


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def inbox_counts() -> dict[str, int]:
    with _conn() as c:
        return q.inbox_counts(c)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def list_inbox(outcome: str | None = None) -> list[q.InboxRow]:
    with _conn() as c:
        return q.list_inbox(c, outcome)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def list_extracted_invoices() -> list[q.InvoiceRow]:
    with _conn() as c:
        return q.list_extracted_invoices(c, _date_order())


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def list_po_statuses() -> list[str]:
    with _conn() as c:
        return q.list_po_statuses(c)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def list_vendor_options() -> list[q.VendorOption]:
    with _conn() as c:
        return q.list_vendor_options(c)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def list_purchase_orders(
    status: str | None = None, vendor_id: int | None = None
) -> list[q.POSummary]:
    with _conn() as c:
        return q.list_purchase_orders(c, status, vendor_id)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def get_po_detail(po_number: str) -> q.PODetail | None:
    with _conn() as c:
        return q.get_po_detail(c, po_number, _date_order())


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False)
def list_vendors() -> list[q.VendorRow]:
    with _conn() as c:
        return q.list_vendors(c)


def pdf_url(s3_key: str) -> str:
    """Fresh 10-minute presigned URL. Deliberately not cached, never displayed as text."""
    return q.presigned_pdf_url(s3_key, expires=600)


MAX_PDF_PAGES = 10


@st.cache_data(ttl=600, max_entries=20, show_spinner="Loading PDF...")
def pdf_page_images(url: str, zoom: float = 1.5) -> list[bytes]:
    """Download the PDF and render each page as PNG.

    Streamlit iframes are sandboxed, and Chrome's PDF viewer refuses to run in a sandboxed
    frame ("This page has been blocked by Chrome"), so the dashboard shows images instead.
    """
    import httpx
    import pymupdf

    resp = httpx.get(url, timeout=20, follow_redirects=True)
    resp.raise_for_status()
    with pymupdf.open(stream=resp.content, filetype="pdf") as doc:
        matrix = pymupdf.Matrix(zoom, zoom)
        return [
            page.get_pixmap(matrix=matrix).tobytes("png")
            for page in doc.pages(0, min(doc.page_count, MAX_PDF_PAGES))
        ]


def show_pdf(url: str) -> None:
    """Render a PDF inline as page images, with a fallback link to open it in a new tab."""
    st.link_button("Open PDF in a new tab", url)
    try:
        pages = pdf_page_images(url)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not render the PDF preview ({type(exc).__name__}); use the link.")
        return
    for png in pages:
        st.image(png, width="stretch")
    st.caption(f"Showing {len(pages)} page(s). Link valid 10 minutes.")


def demo_mode() -> bool:
    return get_settings().DEMO_MODE


def demo_today() -> date | None:
    try:
        from data_gen.generate import DEMO_TODAY
    except ImportError:
        return None
    return DEMO_TODAY


@st.cache_data(ttl=300, show_spinner=False)
def demo_stories() -> dict[str, str]:
    """thread_id -> story title of the demo invoices. Empty outside demo mode."""
    if not demo_mode():
        return {}
    from data_gen.stars import load_stars

    try:
        return {s.thread_id: s.title for s in load_stars()}
    except (OSError, ValueError):  # no dataset, or another seed: there is nothing to filter
        return {}


def simulate_day(day: date) -> list[str]:
    """Dev only (DEMO_MODE): apply scheduled deliveries up to `day`. The one writing path."""
    if not demo_mode():
        raise PermissionError("DEMO_MODE is not enabled")
    from data_gen.simulate import apply_day, load_schedule

    url = get_database_url()
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    with psycopg.connect(url, connect_timeout=10) as conn:
        return apply_day(conn, day, load_schedule())
