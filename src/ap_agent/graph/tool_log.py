"""Record every tool call the graph makes in agent.tool_calls, so a UI can show it later.

`record_tools` wraps the tool callables of `Deps`; `step()` in nodes.py says which thread and node
is running through `tool_context`. Recording is best effort: the tool runs exactly once, its result
or exception passes through untouched, and any recording failure is only a logged warning.
"""

import json
import logging
import math
import re
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

import psycopg
from psycopg.types.json import Jsonb

if TYPE_CHECKING:
    from ap_agent.graph.deps import Deps

log = logging.getLogger(__name__)

# Deps field -> names of its positional arguments (the keys of the recorded input).
TOOL_ARGS: dict[str, tuple[str, ...]] = {
    "extract": ("content_hash", "s3_key", "received_date"),
    "find_vendor": ("vendor_name", "from_address"),
    "check_duplicate": ("vendor_id", "invoice_number", "content_hash"),
    "load_terms": ("vendor_id", "invoice_date"),
    "match_po": ("vendor_id", "subject", "invoice"),
    "load_po": ("vendor_id", "po_id"),
    "receipt_status": ("po_id",),
    "price_variance": ("po_id", "invoice"),
    "anomaly_check": ("state",),
    "attach_invoice": ("thread_id", "vendor_id", "po_id", "invoice", "user", "note"),
}
# anomaly_check gets the whole graph state; keep only what the tool reads.
_ANOMALY_KEYS = ("thread_id", "extraction", "vendor", "po", "pricing", "email_meta")

MAX_STRING = 2_000
MAX_ITEMS = 50
MAX_DEPTH = 8
MAX_JSON = 32_000  # characters of one cleaned input or output
MAX_ERROR = 500
REDACTED = "[redacted]"

_SECRET_KEY = re.compile(
    r"passw(or)?d|secret|api_?key|access_?key|private_?key|authorization|credential|signature"
    r"|presigned|(^|_)token$|database_url",
    re.IGNORECASE,
)
_URL = re.compile(r"\b\w{1,20}(?:\+\w{1,20})?://\S+")
_SIGNED = re.compile(
    r"X-Amz-|Signature=|AWSAccessKeyId|[?&](?:sig|token|key|api_?key)=|://[^/\s]*@", re.IGNORECASE
)
_INLINE_SECRET = re.compile(
    r"\bsk-[\w-]{8,}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\bBearer\s+\S+|\bpassword\s*=\s*\S+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ToolCall:
    id: uuid.UUID
    thread_id: str
    node: str
    tool: str
    input: Any
    output: Any
    status: Literal["ok", "error"]
    error: str | None
    duration_ms: int
    started_at: datetime


Sink = Callable[[ToolCall], None]

_current: ContextVar[tuple[str, str] | None] = ContextVar("ap_tool_context", default=None)


@contextmanager
def tool_context(thread_id: str, node: str) -> Iterator[None]:
    """Tool calls made inside this block belong to this thread and node."""
    token = _current.set((thread_id, node))
    try:
        yield
    finally:
        _current.reset(token)


# ---------------------------------------------------------------------------------- cleaning
def _clean_str(text: str, limit: int = MAX_STRING) -> str:
    if text.startswith(("%PDF-", "JVBERi0")):  # raw or base64 PDF
        return f"<PDF, {len(text)} chars>"
    # Redact before cutting: a cut could hide the part that marks a URL as signed.
    text = _URL.sub(lambda m: REDACTED if _SIGNED.search(m[0]) else m[0], text)
    text = _INLINE_SECRET.sub(REDACTED, text)
    # Postgres jsonb/text reject NUL and lone surrogates.
    text = text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")
    if len(text) > limit:
        return f"{text[:limit]}... [{len(text) - limit} more chars]"
    return text


def _clean(value: Any, depth: int = 0) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return _clean_str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(value)} bytes>"
    if isinstance(value, (Mapping, list, tuple)) and depth >= MAX_DEPTH:
        return "[nested too deep]"
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for i, (k, v) in enumerate(value.items()):
            if i >= MAX_ITEMS:
                out["_more"] = f"[{len(value) - MAX_ITEMS} more keys]"
                break
            key = _clean_str(str(k), 200)
            out[key] = REDACTED if _SECRET_KEY.search(key) else _clean(v, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        items = [_clean(v, depth + 1) for v in value[:MAX_ITEMS]]
        if len(value) > MAX_ITEMS:
            items.append(f"[{len(value) - MAX_ITEMS} more items]")
        return items
    return _clean_str(str(value))  # dates, Decimals


def clean_value(value: Any) -> Any:
    """A JSON-safe copy without secrets, PDF bytes or signed URLs, cut to a sensible size."""
    cleaned = _clean(value)
    text = json.dumps(cleaned, ensure_ascii=False)
    if len(text) > MAX_JSON:
        return {"_truncated": True, "chars": len(text), "preview": text[:MAX_STRING]}
    return cleaned


def error_text(exc: Exception) -> str:
    """Type and message. Database errors keep only the SQLSTATE: their text can name the server."""
    name = type(exc).__name__
    if isinstance(exc, psycopg.Error):
        return f"{name} (SQLSTATE {exc.sqlstate})" if exc.sqlstate else name
    return _clean_str(f"{name}: {exc}", MAX_ERROR)


# --------------------------------------------------------------------------------- recording
def _input(tool: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    named = {**dict(zip(TOOL_ARGS[tool], args, strict=False)), **kwargs}
    if tool == "anomaly_check":
        named = {k: named["state"][k] for k in _ANOMALY_KEYS if k in named["state"]}
    return clean_value(named)


def _best_effort[T](tool: str, thread_id: str, action: Callable[[], T]) -> T | None:
    try:
        return action()
    except Exception as exc:  # noqa: BLE001 - recording must never stop an invoice
        log.warning("tool call not recorded (%s, %s): %s", tool, thread_id, type(exc).__name__)
        return None


def _wrap(tool: str, fn: Callable[..., Any], sink: Sink) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        context = _current.get()
        if context is None:  # called directly, not by a graph node
            return fn(*args, **kwargs)
        thread_id, node = context
        # Copied before the call, so the record shows what the tool was really given.
        tool_input = _best_effort(tool, thread_id, lambda: _input(tool, args, kwargs))
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()

        def record(status: Literal["ok", "error"], result: Any, exc: Exception | None) -> None:
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _best_effort(
                tool,
                thread_id,
                lambda: sink(
                    ToolCall(
                        id=uuid.uuid4(),
                        thread_id=thread_id,
                        node=node,
                        tool=tool,
                        input=tool_input,
                        output=clean_value(result),
                        status=status,
                        error=error_text(exc) if exc else None,
                        duration_ms=duration_ms,
                        started_at=started_at,
                    )
                ),
            )

        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            record("error", None, exc)
            raise
        record("ok", result, None)
        return result

    return call


def record_tools(deps: "Deps", sink: Sink) -> "Deps":
    """A copy of `deps` whose tools report each call to `sink`. Audit/persistence are untouched."""
    return replace(deps, **{t: _wrap(t, getattr(deps, t), sink) for t in TOOL_ARGS})


_INSERT = """
INSERT INTO agent.tool_calls
    (id, thread_id, node, tool, input, output, status, error, duration_ms, started_at)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (id) DO NOTHING
"""


def _jsonb(value: Any) -> Jsonb | None:
    return Jsonb(value) if value is not None else None


def db_sink(url: str) -> Sink:
    """Insert on a separate short connection, with tight timeouts so a slow DB can't stall a run."""

    def insert(c: ToolCall) -> None:
        with psycopg.connect(url, connect_timeout=3) as conn:
            conn.execute("SET LOCAL statement_timeout = '3s'")
            conn.execute(
                _INSERT,
                (
                    c.id,
                    c.thread_id,
                    c.node,
                    c.tool,
                    _jsonb(c.input),
                    _jsonb(c.output),
                    c.status,
                    c.error,
                    c.duration_ms,
                    c.started_at,
                ),
            )

    return insert
