# evalgate

Regression tests for LLM apps. It fails the build when quality really drops, and stays quiet when
the change is only noise.

LLM outputs vary from run to run. A check like "fail if the score went down" therefore stops about
half of all harmless pull requests, and people learn to ignore it. evalgate runs the same cases
before and after a change and uses a paired test to decide whether the drop is real.

| 50 cases, 5 samples each | Fail on any drop | Fail on a drop over 2% | evalgate |
|---|---|---|---|
| Nothing changed (false alarms) | 48.6% | 25.2% | **4.4%** |
| Quality fell by 5 points | 92.6% | 80.0% | 38.4% |
| Quality fell by 10 points | 100% | 98.2% | 88.0% |

Each row is 500 simulated pull requests: `python benchmarks/false_alarms.py`. The second row shows
the price of fewer false alarms: with 50 cases, a 5 point drop is often missed. With 200 cases and
3 samples it is caught 73.2% of the time.

## Try it

```bash
git clone <this repository> && cd evalgate && uv sync
cd examples
uv run evalgate run tickets.yaml --baseline tickets.baseline.json --no-cache
ROUTER_VERSION=2 uv run evalgate run tickets.yaml --baseline tickets.baseline.json --no-cache
```

The first run passes. The second one tests a careless rewrite of the same app and exits with 1:

```
**Failed**

- quality dropped by 46.2% (p = 0.016)
- critical case 'locked' failed
```

The example needs no model and no key.

## A suite

```yaml
name: support answers
target: { kind: ollama, model: "qwen3.5:4b" }     # or claude, command, python
judge: { kind: claude }                           # only needed for judge checks
samples: 3
system: You answer questions about our shop.
prompt: "{{question}}"
checks:                                           # applied to every case
  - { type: max_words, value: 80 }
cases:
  - id: refund-window
    critical: true                                # one failure is enough to stop the build
    vars: { question: "How long do I have to return shoes?" }
    checks:
      - { type: contains, any: ["30 days", "thirty days"] }
      - { type: judge, rubric: "The answer is polite and does not blame the customer." }
```

| Check | Passes when |
|---|---|
| `contains`, `excludes` | one of the phrases is there, or none is |
| `equals`, `matches` | the text is equal, or a regular expression matches |
| `number` | a number within `tolerance` of `value` appears |
| `json` | the output is JSON that fits a JSON Schema |
| `max_words` | the output is short enough |
| `judge` | a second model agrees with your rubric |

A `python` target tests your whole app instead of a bare prompt. A `command` target does the same
for an app in any language.

## In CI

```yaml
- run: evalgate run suite.yaml --baseline baseline.json --junit results.xml
```

The report also appears on the GitHub Actions summary page. When a change is intended, run it again
with `--accept` and commit the new baseline, so the reviewer sees the difference.

## How it decides

A build fails when any of these is true:

1. The mean score fell by more than `--tolerance` (2%) **and** the drop is unlikely to be chance
   (p < 0.05).
2. A critical case failed that did not fail before.
3. A critical case was deleted.
4. The target gave no output for a sample. An outage is never counted as a pass or as a drop.

The p-value comes from a sign-flip test. If a change does nothing, each case is as likely to move
up as down. So the test flips the sign of every change at random and counts how often the total is
as bad as the real one. Up to 14 changed cases it tries every combination.

## Can you trust the judge?

Measure it. Label some answers yourself and compare:

```bash
evalgate judge-check suite.yaml labels.jsonl
```

This prints the agreement and Cohen's kappa. Kappa matters when most answers are good: a judge that
always says "pass" agrees with you 90% of the time and has a kappa of 0.

## Design choices

- **Paired test, not two averages.** Cases differ much more in difficulty than versions differ in
  quality. Comparing each case with itself removes that difference.
- **Permutation test, not a t-test.** Pass rates of 3 samples are far from a normal distribution.
- **The cache key includes the sample number.** Otherwise 5 samples would be one answer copied 5
  times, and every result would look far more certain than it is.
- **Suite mistakes stop the run before it starts.** A misspelled field would otherwise be a check
  that silently never runs.

## Limits

- Small suites catch only large drops. See the table above.
- The test treats cases as independent. Ten versions of one question count as one, not ten.
- A judge has its own mistakes, which the p-value does not include.

## Development

```bash
uv sync --all-extras && uv run pytest
```

48 tests, 97% line coverage, `mypy --strict`. MIT license.
