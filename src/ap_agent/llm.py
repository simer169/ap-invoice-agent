"""OpenRouter LLM client. Used only for invoice extraction and anomaly explanation.

OpenAI SDK pointed at OpenRouter, wrapped with instructor for validated structured output.
Token usage, cost and retry count are captured per call via `track_usage()`.

Call sites use `llm_call(node, model)`: `track_usage()` plus, when the LANGFUSE keys are set, a
Langfuse span around the call. Without keys Langfuse is never imported and nothing is sent.
A tracing problem is logged and never fails the LLM call.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

import instructor
from instructor.core import InstructorRetryException
from openai import DefaultHttpxClient, OpenAI

from ap_agent.config import get_langfuse_config, get_settings

if TYPE_CHECKING:
    import httpx2  # the HTTP library openai>=3 is built on (not httpx)

log = logging.getLogger(__name__)
# Instructor logs the full error text, which can quote the AI's answer. Callers log the type.
logging.getLogger("instructor.v2.retry").setLevel(logging.CRITICAL)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
TIMEOUT_SECONDS = 60.0

# Mode preference for OpenRouter: TOOLS -> JSON_SCHEMA -> JSON. TOOLS is the default; the right
# value depends on the configured model, so it is overridable via get_client(mode=...).
LLM_MODE = instructor.Mode.TOOLS

# Ask OpenRouter to include usage accounting (tokens and cost) in every response.
USAGE_EXTRA_BODY: dict[str, Any] = {"usage": {"include": True}}


@dataclass
class LLMUsage:
    """Accumulated over every attempt (including validation retries) of one call."""

    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float | None = None  # None when OpenRouter did not return a cost
    attempts: int = 0
    failed_attempts: int = 0  # responses that failed validation
    http_retries: int = 0  # requests the OpenAI SDK re-sent after an HTTP or network error

    @property
    def retries(self) -> int:
        return max(self.attempts - 1, 0)

    def add_response(self, response: Any) -> None:
        self.attempts += 1
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        self.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
        self.tokens_out += getattr(usage, "completion_tokens", 0) or 0
        cost = getattr(usage, "cost", None)
        if cost is None:
            extra = getattr(usage, "model_extra", None) or {}
            cost = extra.get("cost")
        if cost is not None:
            self.cost_usd = (self.cost_usd or 0.0) + float(cost)


_current: ContextVar[LLMUsage | None] = ContextVar("llm_usage", default=None)


@contextmanager
def track_usage() -> Iterator[LLMUsage]:
    """Collect usage for all LLM calls made inside the `with` block."""
    usage = LLMUsage()
    token = _current.set(usage)
    try:
        yield usage
    finally:
        _current.reset(token)


def _on_response(response: Any) -> None:
    usage = _current.get()
    if usage is not None:
        usage.add_response(response)


def _on_parse_error(_error: Exception) -> None:
    usage = _current.get()
    if usage is not None:
        usage.failed_attempts += 1


def _on_request(request: "httpx2.Request") -> None:
    """The SDK retries inside one call; this header is the only sign of it."""
    usage = _current.get()
    if usage is not None and request.headers.get("x-stainless-retry-count", "0") != "0":
        usage.http_retries += 1


def error_type(exc: BaseException) -> str:
    """Type name only, safe to store. Looks inside instructor's wrapper for the real error."""
    if isinstance(exc, InstructorRetryException) and exc.__cause__ is not None:
        exc = exc.__cause__
    return type(exc).__name__


# ------------------------------------------------------------------------------------- tracing
Split = Literal["dev", "eval"]

_session: ContextVar[str | None] = ContextVar("trace_session", default=None)
_split: ContextVar[Split | None] = ContextVar("trace_split", default=None)


@contextmanager
def trace_session(thread_id: str) -> Iterator[None]:
    """Group the LLM calls made inside the block under this LangGraph thread id."""
    token = _session.set(thread_id)
    try:
        yield
    finally:
        _session.reset(token)


@contextmanager
def trace_split(split: Split) -> Iterator[None]:
    """Tag the LLM calls made inside the block with the eval split (for eval runners)."""
    token = _split.set(split)
    try:
        yield
    finally:
        _split.reset(token)


@lru_cache
def _langfuse() -> Any | None:
    """The Langfuse client, or None when tracing is off."""
    cfg = get_langfuse_config()
    if cfg is None:
        return None
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=cfg.public_key.get_secret_value(),
            secret_key=cfg.secret_key.get_secret_value(),
            base_url=cfg.host,
        )
        # Patches the OpenAI SDK for the whole process, so only once the client exists.
        import langfuse.openai  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - tracing is optional
        log.warning("Langfuse tracing disabled: %s", type(exc).__name__)
        return None
    return client


@contextmanager
def _span(client: Any, node: str, model: str) -> Iterator[Any]:
    from langfuse import propagate_attributes

    tags = [f"node:{node}", f"model:{model}"]
    if split := _split.get():
        tags.append(f"split:{split}")
    with (
        propagate_attributes(session_id=_session.get(), tags=tags, trace_name=node),
        client.start_as_current_observation(name=node, as_type="span") as span,
    ):
        yield span


def _finish_span(span: Any, usage: LLMUsage, error: BaseException | None) -> None:
    retried = usage.retries or usage.failed_attempts or usage.http_retries
    if error is not None:
        level, message = "ERROR", type(error).__name__
    elif retried:
        level, message = "WARNING", "succeeded after a retry"
    else:
        level, message = "DEFAULT", None
    span.update(
        level=level,
        status_message=message,
        metadata={
            "attempts": usage.attempts,
            "validation_failures": usage.failed_attempts,
            "http_retries": usage.http_retries,
            "cost_usd": usage.cost_usd,
        },
    )


@contextmanager
def llm_call(node: str, model: str) -> Iterator[LLMUsage]:
    """`track_usage()` for one LLM call, traced to Langfuse when it is configured."""
    with track_usage() as usage:
        client = _langfuse()
        if client is None:
            yield usage
            return
        cm = _span(client, node, model)
        span: Any | None = None
        try:
            span = cm.__enter__()
        except Exception as exc:  # noqa: BLE001
            log.warning("Langfuse span not started: %s", type(exc).__name__)
        error: BaseException | None = None
        try:
            yield usage
        except BaseException as exc:
            error = exc
            raise
        finally:
            if span is not None:
                try:
                    try:
                        _finish_span(span, usage, error)
                    finally:
                        cm.__exit__(None, None, None)
                except Exception as exc:  # noqa: BLE001
                    log.warning("Langfuse span not finished: %s", type(exc).__name__)


def flush_traces() -> None:
    """Send buffered traces; call at the end of CLI commands. Safe when tracing is off."""
    if not _langfuse.cache_info().currsize:
        return  # tracing was never set up, so there is nothing to send
    client = _langfuse()
    if client is None:
        return
    try:
        client.flush()
    except Exception as exc:  # noqa: BLE001
        log.warning("Langfuse flush failed: %s", type(exc).__name__)


# -------------------------------------------------------------------------------------- client
def build_client(
    api_key: str,
    mode: instructor.Mode = LLM_MODE,
    base_url: str = OPENROUTER_BASE_URL,
    transport: "httpx2.BaseTransport | None" = None,
) -> instructor.Instructor:
    """`transport` replaces the network in tests."""
    _langfuse()  # must patch the SDK first: instructor keeps the `create` method it sees here
    http_client = DefaultHttpxClient(
        transport=transport, timeout=TIMEOUT_SECONDS, event_hooks={"request": [_on_request]}
    )
    client = instructor.from_openai(
        OpenAI(
            base_url=base_url, api_key=api_key, timeout=TIMEOUT_SECONDS, http_client=http_client
        ),
        mode=mode,
    )
    client.on("completion:response", _on_response)
    client.on("parse:error", _on_parse_error)
    return client


@lru_cache
def get_client() -> instructor.Instructor:
    """Instructor client for OpenRouter. The key comes from config only."""
    return build_client(get_settings().OPENROUTER_API_KEY.get_secret_value())
