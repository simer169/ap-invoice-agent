"""Injectable dependencies. Tests override these with fakes (in-memory graph, no DB, no S3)."""

from collections.abc import Callable, Iterator
from datetime import date
from typing import Annotated, Any

import psycopg
from fastapi import Depends, HTTPException, status

from ap_agent.activity import GraphReader
from ap_agent.config import get_ui_database_url
from ap_agent.graph.runner import Graph


def read_conn() -> Iterator[psycopg.Connection[Any]]:
    """Read-only connection (UI_DATABASE_URL if set, else DATABASE_URL) for one request."""
    url = get_ui_database_url()
    if not url:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "database is not configured")
    with psycopg.connect(url, connect_timeout=10) as conn:
        conn.read_only = True
        yield conn


def graph() -> Graph:
    """The invoice graph on DATABASE_URL (built once per process)."""
    from ap_agent.decisions import default_graph

    return default_graph()


def graph_reader(g: Annotated[Graph, Depends(graph)]) -> GraphReader:
    """Checkpoints and drawing only: a route with this cannot run or resume the graph."""
    return GraphReader(g)


def today() -> date:
    """The demo date when the data generator is importable (as in the dashboard), else today."""
    try:
        from data_gen.generate import DEMO_TODAY
    except ImportError:
        return date.today()
    return DEMO_TODAY


def pdf_signer() -> Callable[[str], str]:
    """s3_key -> 10-minute presigned URL."""
    from ap_agent.ui_queries import presigned_pdf_url

    return lambda key: presigned_pdf_url(key, expires=600)


def mark_read() -> Callable[[list[int] | None], int]:
    from ap_agent.decisions import mark_notifications_read

    return mark_notifications_read
