from itertools import product

import numpy as np
import pytest

from evalgate.compare import agreement, compare, p_value_of_drop
from evalgate.run import CaseResult, Results, Sample

RNG = np.random.default_rng(1)


def results(rates: dict[str, float], critical: tuple[str, ...] = (), errors: int = 0) -> Results:
    cases = []
    for name, rate in rates.items():
        good = round(rate * 10)
        samples = [
            Sample(output="", problems=[] if n < good else ["x"], seconds=0) for n in range(10)
        ]
        cases.append(CaseResult(id=name, critical=name in critical, samples=samples))
    for number in range(errors):
        cases[0].samples[number].error = "down"
    return Results(suite="s", target="t", cases=cases)


def test_p_value_matches_a_hand_count() -> None:
    changes = np.array([-0.5, -0.25, 0.125])
    totals = [
        sum(s * abs(c) for s, c in zip(signs, changes, strict=True))
        for signs in product((-1, 1), repeat=3)
    ]
    assert p_value_of_drop(changes, RNG) == sum(t <= changes.sum() for t in totals) / 8


def test_sampled_and_exact_p_values_agree() -> None:
    changes = np.array(
        [-0.4, -0.3, -0.3, 0.2, 0.1, -0.1, 0.3, -0.2, -0.2, 0.1, -0.1, 0.2, -0.3, 0.1]
    )
    exact = p_value_of_drop(changes, RNG)
    sampled = p_value_of_drop(np.append(changes, 1e-12), RNG)
    assert sampled == pytest.approx(exact, abs=0.015)


def test_no_change_passes() -> None:
    same = results({"a": 1, "b": 0.5})
    verdict = compare(same, same)
    assert verdict.passed
    assert verdict.p_value == 1


def test_wide_drop_fails() -> None:
    before = results({str(n): 1 for n in range(20)})
    after = results({str(n): 0.5 if n < 10 else 1 for n in range(20)})
    verdict = compare(before, after)
    assert not verdict.passed
    assert "quality dropped by 25.0%" in verdict.reasons[0]
    assert len(verdict.worse) == 10


def test_one_unlucky_case_is_not_a_regression() -> None:
    before = results({str(n): 1 for n in range(20)})
    after = results({str(n): 0.4 if n == 0 else 1 for n in range(20)})
    assert compare(before, after).passed


def test_critical_case_needs_no_statistics() -> None:
    before = results({"a": 1, "b": 1}, critical=("a",))
    assert not compare(before, results({"a": 0.9, "b": 1}, critical=("a",))).passed
    already_bad = results({"a": 0.5, "b": 1}, critical=("a",))
    assert compare(already_bad, already_bad).passed


def test_deleting_a_critical_case_fails() -> None:
    before = results({"a": 1, "b": 1}, critical=("a",))
    verdict = compare(before, results({"b": 1}))
    assert verdict.reasons == ["critical cases were removed: a"]


def test_errors_never_pass() -> None:
    good = results({"a": 1})
    assert not compare(good, results({"a": 1}, errors=1)).passed


def test_runs_without_shared_cases() -> None:
    with pytest.raises(ValueError, match="no cases in common"):
        compare(results({"a": 1}), results({"b": 1}))


def test_agreement() -> None:
    assert agreement([True, False], [True, False]) == (1.0, 1.0)
    same, kappa = agreement([True] * 9 + [False], [True] * 10)
    assert same == 0.9
    assert kappa == pytest.approx(0)
