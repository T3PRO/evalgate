"""Run a suite and keep every output, so that a result can be explained later."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from .checks import problem_with
from .spec import Case, Suite, Target, render
from .targets import Runner, Schema, TargetError, make_runner


class Sample(BaseModel):
    output: str
    problems: list[str]
    seconds: float
    error: str | None = None

    @property
    def passed(self) -> bool:
        return not self.problems and self.error is None


class CaseResult(BaseModel):
    id: str
    critical: bool
    samples: list[Sample]

    @property
    def errors(self) -> int:
        return sum(s.error is not None for s in self.samples)

    @property
    def rate(self) -> float:
        return sum(s.passed for s in self.samples) / len(self.samples)


class Results(BaseModel):
    suite: str
    target: str
    cases: list[CaseResult]

    @property
    def score(self) -> float:
        return sum(case.rate for case in self.cases) / len(self.cases)

    @property
    def errors(self) -> int:
        return sum(case.errors for case in self.cases)


def cached(runner: Runner, target: Target, folder: Path | None) -> Callable[..., str]:
    """Store outputs by their full input. Each sample number has its own entry."""

    def run(system: str, prompt: str, schema: Schema | None = None, sample: int = 0) -> str:
        if folder is None:
            return runner(system, prompt, schema)
        key = json.dumps([target.model_dump(), system, prompt, schema, sample], sort_keys=True)
        file = folder / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
        if file.exists():
            return str(json.loads(file.read_text("utf-8"))["output"])
        output = runner(system, prompt, schema)
        folder.mkdir(parents=True, exist_ok=True)
        partial = file.with_suffix(f".{time.monotonic_ns()}.tmp")
        partial.write_text(json.dumps({"output": output}), "utf-8")
        partial.replace(file)
        return output

    return run


def run_suite(
    suite: Suite,
    *,
    cache: Path | None = None,
    workers: int = 4,
    progress: Callable[[str, Sample], None] = lambda *_: None,
) -> Results:
    target = cached(make_runner(suite.target), suite.target, cache)
    judge = cached(make_runner(suite.judge), suite.judge, cache) if suite.judge else None

    def one(job: tuple[Case, int]) -> Sample:
        case, number = job
        system, prompt = render(suite.system, case.vars), render(suite.prompt, case.vars)
        started = time.perf_counter()
        output, problems, error = "", [], None
        try:
            output = target(system, prompt, sample=number)
            for check in [*suite.checks, *case.checks]:
                if problem := problem_with(check, output, prompt, judge):
                    problems.append(problem)
        except TargetError as failure:
            error = str(failure)
        seconds = round(time.perf_counter() - started, 3)
        sample = Sample(output=output, problems=problems, seconds=seconds, error=error)
        progress(case.id, sample)
        return sample

    jobs = [(case, number) for case in suite.cases for number in range(suite.samples)]
    with ThreadPoolExecutor(workers) as threads:
        samples = iter(list(threads.map(one, jobs)))
    cases = [
        CaseResult(
            id=case.id,
            critical=case.critical,
            samples=[next(samples) for _ in range(suite.samples)],
        )
        for case in suite.cases
    ]
    label = suite.target.model or suite.target.function or " ".join(suite.target.command or [])
    return Results(suite=suite.name, target=f"{suite.target.kind}: {label}", cases=cases)
