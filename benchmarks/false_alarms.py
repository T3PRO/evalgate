"""How often does the gate cry wolf, and how small a real drop can it catch?

Simulates pull requests with a known truth: each case has its own chance to pass, and the change
either does nothing or lowers every chance by a fixed amount.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from evalgate.compare import p_value_of_drop

RULES = ("any drop", "drop over 2%", "evalgate")


def block(seed: int, cases: int, samples: int, drop: float, rounds: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    failed = np.zeros(3)
    for _ in range(rounds):
        chance = rng.beta(6, 1.2, size=cases)
        before = rng.binomial(samples, chance) / samples
        after = rng.binomial(samples, np.clip(chance - drop, 0, 1)) / samples
        change = (after - before).mean()
        real = change < -0.02 and p_value_of_drop(after - before, rng) < 0.05
        failed += (change < 0, change < -0.02, real)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=500, help="simulated pull requests per row")
    rounds = parser.parse_args().rounds
    print(f"{'cases':>5} {'samples':>7} {'true drop':>9}  " + "  ".join(f"{r:>12}" for r in RULES))
    with ProcessPoolExecutor(2) as pool:
        for cases, samples in ((50, 1), (50, 5), (200, 3)):
            for drop in (0.0, 0.05, 0.10):
                work = partial(block, cases=cases, samples=samples, drop=drop, rounds=rounds // 2)
                rates = sum(pool.map(work, (1, 2))) / (rounds // 2 * 2)
                shown = "  ".join(f"{rate:12.1%}" for rate in rates)
                print(f"{cases:5} {samples:7} {drop:9.0%}  {shown}", flush=True)


if __name__ == "__main__":
    main()
