"""Decide whether a drop is real.

The same cases run before and after, so the test is paired: it looks at the change of each case.
If nothing really changed, a change of +0.2 was as likely as one of -0.2. The sign-flip test counts
how often random signs give a drop as large as the one observed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .run import Results

Floats = NDArray[np.float64]
ROUNDS = 20_000


def p_value_of_drop(changes: Floats, rng: np.random.Generator) -> float:
    """One-sided paired sign-flip test. Exact for up to 14 changed cases, sampled above that."""
    changed = changes[changes != 0]
    count = len(changed)
    if count == 0:
        return 1.0
    observed = changed.sum()
    if count <= 14:
        bits = (np.arange(2**count)[:, None] >> np.arange(count)) & 1
        totals = (bits * 2 - 1) @ np.abs(changed)
        return float(np.mean(totals <= observed + 1e-9))
    signs = rng.integers(0, 2, size=(ROUNDS, count)) * 2 - 1
    totals = signs @ np.abs(changed)
    return float((np.sum(totals <= observed + 1e-9) + 1) / (ROUNDS + 1))


def interval(changes: Floats, rng: np.random.Generator) -> tuple[float, float]:
    """95% bootstrap interval of the mean change."""
    picks = rng.integers(0, len(changes), size=(ROUNDS // 4, len(changes)))
    low, high = np.quantile(changes[picks].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reasons: list[str]
    before: float
    after: float
    low: float
    high: float
    p_value: float
    worse: list[tuple[str, float, float]] = field(default_factory=list)
    better: list[tuple[str, float, float]] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


def compare(
    before: Results, after: Results, *, tolerance: float = 0.02, alpha: float = 0.05
) -> Verdict:
    """Fail on a drop that is both larger than the tolerance and unlikely to be chance."""
    old = {case.id: case for case in before.cases}
    new = {case.id: case for case in after.cases}
    shared = [case_id for case_id in new if case_id in old]
    if not shared:
        raise ValueError("the two runs have no cases in common")
    pairs = [(case_id, old[case_id].rate, new[case_id].rate) for case_id in shared]
    changes = np.array([b - a for _, a, b in pairs], dtype=np.float64)
    rng = np.random.default_rng(0)
    p_value = p_value_of_drop(changes, rng)
    low, high = interval(changes, rng)
    change = float(changes.mean())

    reasons = []
    if change < -tolerance and p_value < alpha:
        reasons.append(f"quality dropped by {-change:.1%} (p = {p_value:.3f})")
    for case in after.cases:
        known_bad = case.id in old and old[case.id].rate < 1
        if case.critical and case.rate < 1 and not known_bad:
            reasons.append(f"critical case {case.id!r} failed")
    if after.errors:
        reasons.append(f"{after.errors} samples gave no output")
    removed = [case_id for case_id in old if case_id not in new]
    if lost := [case_id for case_id in removed if old[case_id].critical]:
        reasons.append(f"critical cases were removed: {', '.join(lost)}")
    return Verdict(
        passed=not reasons,
        reasons=reasons,
        before=float(np.mean([a for _, a, _ in pairs])),
        after=float(np.mean([b for _, _, b in pairs])),
        low=low,
        high=high,
        p_value=p_value,
        worse=sorted((p for p in pairs if p[2] < p[1]), key=lambda p: p[2] - p[1]),
        better=sorted((p for p in pairs if p[2] > p[1]), key=lambda p: p[1] - p[2]),
        added=[case_id for case_id in new if case_id not in old],
        removed=removed,
    )


def agreement(human: list[bool], judge: list[bool]) -> tuple[float, float]:
    """Share of equal labels, and Cohen's kappa, which removes the agreement expected by luck."""
    if len(human) != len(judge) or not human:
        raise ValueError("both lists need the same number of labels, at least one")
    a, b = np.array(human), np.array(judge)
    same = float(np.mean(a == b))
    luck = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return same, 1.0 if luck == 1 else (same - luck) / (1 - luck)
