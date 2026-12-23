"""Things that can be tested: a model, any command, or a Python function."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from typing import Any, Protocol

import httpx

from .spec import Target

Schema = dict[str, Any]


class TargetError(RuntimeError):
    """The target gave no output. This is reported as an error, never as a failed check."""


class Runner(Protocol):
    def __call__(self, system: str, prompt: str, schema: Schema | None = None) -> str: ...


def _ollama(target: Target) -> Runner:
    url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    http = httpx.Client(base_url=url, timeout=target.timeout)

    def run(system: str, prompt: str, schema: Schema | None = None) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        body: dict[str, Any] = {
            "model": target.model,
            "stream": False,
            "think": False,
            "messages": [*messages, {"role": "user", "content": prompt}],
            "options": {"num_predict": 1000},
        }
        if schema:
            body["format"] = schema
        try:
            response = http.post("/api/chat", json=body)
            response.raise_for_status()
            return str(response.json()["message"]["content"])
        except (httpx.HTTPError, KeyError, ValueError) as error:
            raise TargetError(f"ollama: {error}") from error

    return run


def _claude(target: Target) -> Runner:
    import anthropic

    client = anthropic.Anthropic(timeout=target.timeout)
    model = target.model or "claude-opus-5-6"

    def run(system: str, prompt: str, schema: Schema | None = None) -> str:
        try:
            response = client.beta.messages.create(
                model=model,
                max_tokens=16000,
                system=system or anthropic.omit,
                messages=[{"role": "user", "content": prompt}],
                output_config=(
                    {"format": {"type": "json_schema", "schema": schema}}
                    if schema
                    else anthropic.omit
                ),
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APIStatusError as error:
            raise TargetError(f"claude: {error.status_code} {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise TargetError("claude: no connection") from error
        if response.stop_reason != "end_turn":
            raise TargetError(f"claude: stopped with {response.stop_reason}")
        return "".join(block.text for block in response.content if block.type == "text")

    return run


def _command(target: Target) -> Runner:
    """The command reads {"system", "prompt"} as JSON on stdin and prints its answer."""

    def run(system: str, prompt: str, schema: Schema | None = None) -> str:
        assert target.command
        try:
            done = subprocess.run(
                target.command,
                input=json.dumps({"system": system, "prompt": prompt, "schema": schema}),
                capture_output=True,
                text=True,
                timeout=target.timeout,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            tail = (error.stderr or "").strip()[-300:]
            raise TargetError(f"command exited with {error.returncode}: {tail}") from error
        except (OSError, subprocess.TimeoutExpired) as error:
            raise TargetError(f"command: {error}") from error
        return done.stdout.strip()

    return run


def _python(target: Target) -> Runner:
    assert target.function
    module, _, name = target.function.partition(":")
    sys.path.insert(0, os.getcwd())
    try:
        function = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError, ValueError) as error:
        raise TargetError(f"cannot load {target.function!r}: {error}") from error

    def run(system: str, prompt: str, schema: Schema | None = None) -> str:
        try:
            return str(function(system=system, prompt=prompt))
        except Exception as error:
            raise TargetError(f"{target.function}: {error!r}") from error

    return run


def make_runner(target: Target) -> Runner:
    makers = {"ollama": _ollama, "claude": _claude, "command": _command, "python": _python}
    return makers[target.kind](target)
