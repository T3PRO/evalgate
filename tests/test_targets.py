import json
from functools import partial
from typing import Any

import anthropic
import httpx
import httpx2
import pytest

from evalgate.spec import Target
from evalgate.targets import TargetError, make_runner

SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}


def ollama(monkeypatch: pytest.MonkeyPatch, reply: httpx.Response, seen: list[Any]) -> Any:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return reply

    client = partial(httpx.Client, transport=httpx.MockTransport(handle))
    monkeypatch.setattr("evalgate.targets.httpx.Client", client)
    return make_runner(Target(kind="ollama", model="m"))


def test_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    run = ollama(monkeypatch, httpx.Response(200, json={"message": {"content": "hi"}}), seen)
    assert run("be brief", "hello", SCHEMA) == "hi"
    assert [m["role"] for m in seen[0]["messages"]] == ["system", "user"]
    assert seen[0]["format"] == SCHEMA


@pytest.mark.parametrize("reply", [httpx.Response(500), httpx.Response(200, json={"error": "x"})])
def test_ollama_errors(monkeypatch: pytest.MonkeyPatch, reply: httpx.Response) -> None:
    with pytest.raises(TargetError):
        ollama(monkeypatch, reply, [])("", "hello")


def claude(monkeypatch: pytest.MonkeyPatch, status: int, stop: str, seen: list[Any]) -> Any:
    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        if status != 200:
            return httpx2.Response(status, json={"type": "error", "error": {"message": "no"}})
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": "hi"}],
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return httpx2.Response(200, json=body)

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
    client = partial(anthropic.Anthropic, api_key="test", http_client=http, max_retries=0)
    monkeypatch.setattr("anthropic.Anthropic", client)
    return make_runner(Target(kind="claude"))


def test_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    run = claude(monkeypatch, 200, "end_turn", seen)
    assert run("", "hello") == "hi"
    assert "system" not in seen[0]
    assert "output_config" not in seen[0]
    run("be brief", "hello", SCHEMA)
    assert seen[1]["output_config"]["format"]["schema"] == SCHEMA


@pytest.mark.parametrize(("status", "stop"), [(500, ""), (200, "max_tokens"), (200, "refusal")])
def test_claude_errors(monkeypatch: pytest.MonkeyPatch, status: int, stop: str) -> None:
    with pytest.raises(TargetError):
        claude(monkeypatch, status, stop, [])("", "hello")


@pytest.mark.parametrize("function", ["nothing_here:f", "json:nothing", "json"])
def test_python_target_that_does_not_exist(function: str) -> None:
    with pytest.raises(TargetError, match="cannot load"):
        make_runner(Target(kind="python", function=function))
