"""Command line: run, compare, judge-check."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .checks import ask_judge
from .compare import Verdict, agreement, compare
from .report import junit, markdown
from .run import Results, run_suite
from .spec import load_suite
from .targets import TargetError, make_runner


def _parser() -> argparse.ArgumentParser:
    limits = argparse.ArgumentParser(add_help=False)
    limits.add_argument("--tolerance", type=float, default=0.02, help="drop that is acceptable")
    limits.add_argument("--alpha", type=float, default=0.05, help="accepted false alarm rate")
    limits.add_argument("--markdown", type=Path, help="write a report for a pull request")
    parser = argparse.ArgumentParser(prog="evalgate", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", parents=[limits], help="run a suite")
    run.add_argument("suite", type=Path)
    run.add_argument("--baseline", type=Path, help="results to compare with")
    run.add_argument("--accept", action="store_true", help="save this run as the baseline")
    run.add_argument("--output", type=Path, default=Path(".evalgate/results.json"))
    run.add_argument("--junit", type=Path)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--no-cache", action="store_true", help="ask the target again for everything")
    run.add_argument("--min-score", type=float, help="fail below this score, baseline or not")
    diff = commands.add_parser("compare", parents=[limits], help="compare two result files")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    judge = commands.add_parser("judge-check", help="measure a judge against human labels")
    judge.add_argument("suite", type=Path)
    judge.add_argument(
        "labels", type=Path, help='JSON lines: {"question","answer","rubric","passed"}'
    )
    return parser


def _write(path: Path | None, text: str) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")


def _finish(results: Results, verdict: Verdict | None, report: Path | None) -> None:
    text = markdown(results, verdict)
    _write(report, text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as file:
            file.write(text)
    print("\n" + text)


def _run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    if args.accept and not args.baseline:
        raise ValueError("--accept needs --baseline, the file to write")
    results = run_suite(
        suite,
        cache=None if args.no_cache else Path(".evalgate/cache"),
        workers=args.workers,
        progress=lambda case, s: print(
            "." if s.passed else f"\n{case}: failed", end="", flush=True
        ),
    )
    _write(args.output, results.model_dump_json(indent=2))
    _write(args.junit, junit(results))
    if args.accept:
        if results.errors:
            raise ValueError(f"{results.errors} samples gave no output, not saved as the baseline")
        _write(args.baseline, results.model_dump_json(indent=2) + "\n")
    verdict = None
    if args.baseline:
        if not args.baseline.exists():
            raise ValueError(f"{args.baseline} does not exist, create it with --accept")
        before = Results.model_validate_json(args.baseline.read_text("utf-8"))
        verdict = compare(before, results, tolerance=args.tolerance, alpha=args.alpha)
    _finish(results, verdict, args.markdown)
    too_low = args.min_score is not None and results.score < args.min_score
    if too_low:
        print(f"score {results.score:.1%} is below {args.min_score:.1%}", file=sys.stderr)
    broken = verdict is None and (
        results.errors > 0 or any(c.critical and c.rate < 1 for c in results.cases)
    )
    return int(too_low or broken or (verdict is not None and not verdict.passed))


def _compare(args: argparse.Namespace) -> int:
    before, after = (
        Results.model_validate_json(path.read_text("utf-8")) for path in (args.before, args.after)
    )
    verdict = compare(before, after, tolerance=args.tolerance, alpha=args.alpha)
    _finish(after, verdict, args.markdown)
    return int(not verdict.passed)


def _judge_check(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    if suite.judge is None:
        raise ValueError("this suite defines no judge")
    judge = make_runner(suite.judge)
    lines = args.labels.read_text("utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    said = []
    for row in rows:
        grade = ask_judge(judge, row["rubric"], row["question"], row["answer"])
        said.append(grade.passed)
        if grade.passed != row["passed"]:
            print(f"disagrees: {row['answer'][:70]!r} judge={grade.passed}: {grade.reason}")
    same, kappa = agreement([bool(row["passed"]) for row in rows], said)
    print(f"{len(rows)} labels, agreement {same:.1%}, kappa {kappa:.2f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    commands = {"run": _run, "compare": _compare, "judge-check": _judge_check}
    try:
        return commands[args.command](args)
    except (OSError, ValueError, KeyError, TargetError) as error:
        print(f"evalgate: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
