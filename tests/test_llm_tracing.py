"""Langfuse tracing: optional, never sent without keys, never able to break an LLM call.

Each scenario runs in its own Python process, because importing langfuse.openai patches the OpenAI
SDK for the rest of the process. HTTP goes to a fake transport and spans to memory: no network.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ap_agent import config

ROOT = Path(__file__).resolve().parents[1]

_PRELUDE = """
import json, sys
import httpx2
from pydantic import BaseModel, field_validator
from ap_agent import llm

class Answer(BaseModel):
    n: int

    @field_validator("n")
    @classmethod
    def _big(cls, v):
        if v < 5:
            raise ValueError("too small")
        return v

requests = []

def client(*replies):
    # each reply is a value for n, or an HTTP error status; the last one repeats
    def handler(request):
        requests.append(str(request.url))
        reply = replies[min(len(requests), len(replies)) - 1]
        if reply >= 400:
            return httpx2.Response(reply, json={"error": {"message": "boom"}})
        call = {"id": "t", "type": "function",
                "function": {"name": "Answer", "arguments": json.dumps({"n": reply})}}
        return httpx2.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 1, "model": "fake/m",
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                         "message": {"role": "assistant", "content": None, "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                      "cost": 0.001}})
    return llm.build_client("k", base_url="http://llm.invalid/v1",
                            transport=httpx2.MockTransport(handler))

def ask(c):
    with llm.llm_call("extract", "fake/m") as usage:
        answer = c.chat.completions.create(
            model="fake/m", response_model=Answer, max_retries=2,
            messages=[{"role": "user", "content": "hi"}])
    return answer, usage
"""

_CAPTURE = """
import functools
import langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

exporter = InMemorySpanExporter()
langfuse.Langfuse = functools.partial(langfuse.Langfuse, span_exporter=exporter)

def spans():
    llm.flush_traces()
    return [{"trace": s.context.trace_id, **dict(s.attributes)}
            for s in exporter.get_finished_spans()]
"""


def _run(body: str, *, keys: bool, capture: bool = True) -> Any:
    """Run a scenario in a new process; it prints its result as JSON on the last line."""
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "LANGFUSE_PUBLIC_KEY": "pk-fake" if keys else "",
        "LANGFUSE_SECRET_KEY": "sk-fake" if keys else "",
        "LANGFUSE_HOST": "http://127.0.0.1:9",
    }
    code = _PRELUDE + (_CAPTURE if keys and capture else "") + body
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,  # the assert below shows stderr
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _split_spans(spans: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(our parent span, the OpenAI generations)"""
    kind = "langfuse.observation.type"
    parents = [s for s in spans if s[kind] == "span"]
    assert len(parents) == 1
    return parents[0], [s for s in spans if s[kind] == "generation"]


# ------------------------------------------------------------------------------------- config
@pytest.mark.parametrize(("public", "secret"), [("", ""), ("pk", ""), ("", "sk"), (" ", "sk")])
def test_tracing_is_off_unless_both_keys_are_set(
    monkeypatch: pytest.MonkeyPatch, public: str, secret: str
) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret)
    assert config.get_langfuse_config() is None


def test_blank_host_uses_langfuse_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("LANGFUSE_HOST", "")
    cfg = config.get_langfuse_config()
    assert cfg is not None and cfg.host == config.LANGFUSE_DEFAULT_HOST
    assert "sk" not in repr(cfg)


def test_app_settings_do_not_need_langfuse_keys() -> None:
    assert not [name for name in config.Settings.model_fields if name.startswith("LANGFUSE")]


# ----------------------------------------------------------------------------------- keys unset
def test_without_keys_calls_work_and_nothing_is_sent() -> None:
    out = _run(
        """
with llm.trace_session("invoice-abc"):
    answer, usage = ask(client(1, 7))
llm.flush_traces()
print(json.dumps({"n": answer.n, "tokens": usage.tokens_in, "retries": usage.retries,
                  "cost": usage.cost_usd, "hosts": sorted(set(requests)),
                  "langfuse_imported": "langfuse" in sys.modules}))
""",
        keys=False,
    )
    assert out == {
        "n": 7,
        "tokens": 20,
        "retries": 1,
        "cost": pytest.approx(0.002),
        "hosts": ["http://llm.invalid/v1/chat/completions"],
        "langfuse_imported": False,
    }


# ------------------------------------------------------------------------------------- keys set
def test_trace_has_session_tags_tokens_and_cost() -> None:
    spans = _run(
        """
with llm.trace_session("invoice-abc"), llm.trace_split("dev"):
    ask(client(7))
print(json.dumps(spans()))
""",
        keys=True,
    )
    parent, generations = _split_spans(spans)
    assert len(generations) == 1
    for s in (parent, generations[0]):
        assert s["session.id"] == "invoice-abc"
        assert set(s["langfuse.trace.tags"]) == {"node:extract", "model:fake/m", "split:dev"}
    usage = json.loads(generations[0]["langfuse.observation.usage_details"])
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (10, 3)
    assert json.loads(generations[0]["langfuse.observation.cost_details"]) == {"total": 0.001}
    assert parent.get("langfuse.observation.level") in (None, "DEFAULT")


def test_validation_retry_is_recorded_as_a_warning() -> None:
    parent, generations = _split_spans(
        _run("ask(client(1, 7))\nprint(json.dumps(spans()))", keys=True)
    )
    assert len(generations) == 2
    assert {g["trace"] for g in generations} == {parent["trace"]}
    assert parent["langfuse.observation.level"] == "WARNING"
    meta = "langfuse.observation.metadata."
    assert int(parent[meta + "attempts"]) == 2
    assert int(parent[meta + "validation_failures"]) == 1


def test_api_failure_is_recorded_and_still_raised() -> None:
    out = _run(
        """
try:
    ask(client(500))
    raised = None
except Exception as exc:
    raised = type(exc).__name__
print(json.dumps({"raised": raised, "spans": spans()}))
""",
        keys=True,
    )
    parent, generations = _split_spans(out["spans"])
    assert out["raised"] == "InstructorRetryException"
    assert parent["langfuse.observation.level"] == "ERROR"
    assert parent["langfuse.observation.status_message"] == out["raised"]
    assert int(parent["langfuse.observation.metadata.http_retries"]) == 2
    assert [g["langfuse.observation.level"] for g in generations] == ["ERROR"]


def test_split_and_session_reset_after_the_block() -> None:
    spans = _run(
        """
with llm.trace_session("invoice-abc"), llm.trace_split("eval"):
    pass
ask(client(7))
print(json.dumps(spans()))
""",
        keys=True,
    )
    parent, _ = _split_spans(spans)
    assert set(parent["langfuse.trace.tags"]) == {"node:extract", "model:fake/m"}
    assert "session.id" not in parent


@pytest.mark.parametrize(
    "breakage",
    [
        # the client cannot be created
        "import langfuse\ndef boom(**k): raise RuntimeError('x')\nlangfuse.Langfuse = boom",
        # the client exists but every method fails
        (
            "import functools\n"
            "class Bad:\n    def __getattr__(self, name): raise RuntimeError('x')\n"
            "llm._langfuse = functools.lru_cache(lambda: Bad())"
        ),
    ],
    ids=["setup-fails", "methods-fail"],
)
def test_broken_langfuse_never_breaks_the_call(breakage: str) -> None:
    out = _run(
        breakage
        + "\nanswer, usage = ask(client(7))\nllm.flush_traces()\n"
        + "print(json.dumps([answer.n, usage.tokens_in]))",
        keys=True,
        capture=False,
    )
    assert out == [7, 10]
