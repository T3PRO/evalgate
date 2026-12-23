"""The suite file: what to run, on which target, and what a good output looks like."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_VARIABLE = re.compile(r"\{\{\s*(\w+)\s*\}\}")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Contains(Strict):
    type: Literal["contains"]
    any: list[str] = Field(min_length=1)


class Excludes(Strict):
    type: Literal["excludes"]
    values: list[str] = Field(min_length=1)


class Matches(Strict):
    type: Literal["matches"]
    pattern: str

    @field_validator("pattern")
    @classmethod
    def compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as error:
            raise ValueError(f"bad pattern {value!r}: {error}") from error
        return value


class Equals(Strict):
    type: Literal["equals"]
    value: str


class Number(Strict):
    type: Literal["number"]
    value: float
    tolerance: float = Field(default=0, ge=0)


class JsonShape(Strict):
    type: Literal["json"]
    schema_: dict[str, Any] = Field(alias="schema")


class MaxWords(Strict):
    type: Literal["max_words"]
    value: int = Field(gt=0)


class Judge(Strict):
    type: Literal["judge"]
    rubric: str = Field(min_length=10)


Check = Annotated[
    Contains | Excludes | Matches | Equals | Number | JsonShape | MaxWords | Judge,
    Field(discriminator="type"),
]


class Target(Strict):
    kind: Literal["ollama", "claude", "command", "python"]
    model: str | None = None
    command: list[str] | None = None
    function: str | None = None
    timeout: float = Field(default=120, gt=0)

    @model_validator(mode="after")
    def complete(self) -> Target:
        needed = {"ollama": "model", "command": "command", "python": "function"}.get(self.kind)
        if needed and not getattr(self, needed):
            raise ValueError(f"a {self.kind} target needs {needed!r}")
        return self


class Case(Strict):
    id: str
    vars: dict[str, str | int | float] = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list)
    critical: bool = False


class Suite(Strict):
    name: str
    target: Target
    judge: Target | None = None
    system: str = ""
    prompt: str
    samples: int = Field(default=1, ge=1, le=50)
    checks: list[Check] = Field(default_factory=list)
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> Suite:
        ids = [case.id for case in self.cases]
        if repeated := {i for i in ids if ids.count(i) > 1}:
            raise ValueError(f"case ids are repeated: {sorted(repeated)}")
        wanted = set(_VARIABLE.findall(self.prompt + self.system))
        for case in self.cases:
            if missing := wanted - set(case.vars):
                raise ValueError(f"case {case.id!r} has no value for {sorted(missing)}")
            checks = [*self.checks, *case.checks]
            if not checks:
                raise ValueError(f"case {case.id!r} has no checks")
            if self.judge is None and any(isinstance(c, Judge) for c in checks):
                raise ValueError(f"case {case.id!r} uses a judge, but the suite defines none")
        return self


def render(template: str, values: dict[str, str | int | float]) -> str:
    """Fill {{name}}. Values are inserted once, so a value cannot bring in another variable."""
    return _VARIABLE.sub(lambda match: str(values[match[1]]), template)


def load_suite(path: Path) -> Suite:
    try:
        return Suite.model_validate(yaml.safe_load(path.read_text("utf-8")))
    except yaml.YAMLError as error:
        raise ValueError(f"{path} is not valid YAML: {error}") from error
