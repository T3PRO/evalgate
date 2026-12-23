import json
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest
from pydantic import ValidationError

from evalgate import run as run_module
from evalgate.cli import main
from evalgate.report import junit, markdown
from evalgate.run import CaseResult, Results, Sample, run_suite
from evalgate.spec import Suite, render

EXAMPLES = Path(__file__).parent.parent / "examples"


def suite(**changes: object) -> Suite:
    base: dict[str, object] = {
        "name": "s",
        "target": {"kind": "command", "command": [sys.executable, "-c", "print('hello world')"]},
        "prompt": "{{q}}",
        "cases": [
            {"id": "a", "vars": {"q": "x"}, "checks": [{"type": "contains", "any": ["hello"]}]}
        ],
    }
    return Suite.model_validate(base | changes)


def test_command_target() -> None:
    assert run_suite(suite()).score == 1


@pytest.mark.parametrize("code", ["raise SystemExit(3)", "import time; time.sleep(30)"])
def test_broken_target_is_an_error(code: str) -> None:
    target = {"kind": "command", "command": [sys.executable, "-c", code], "timeout": 1}
    found = run_suite(suite(target=target))
    assert (found.errors, found.score) == (1, 0)


def test_samples_are_cached_one_by_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def runner(system: str, prompt: str, schema: object = None) -> str:
        calls.append(prompt)
        return f"hello {len(calls)}"

    monkeypatch.setattr(run_module, "make_runner", lambda _: runner)
    first = run_suite(suite(samples=3), cache=tmp_path, workers=1)
    second = run_suite(suite(samples=3), cache=tmp_path, workers=1)
    assert len(calls) == 3
    assert [s.output for s in first.cases[0].samples] == ["hello 1", "hello 2", "hello 3"]
    assert [s.output for s in second.cases[0].samples] == ["hello 1", "hello 2", "hello 3"]
    run_suite(suite(samples=3, system="new"), cache=tmp_path)
    assert len(calls) == 6


def test_values_cannot_bring_in_variables() -> None:
    assert render("{{a}} {{ b }}", {"a": "{{b}}", "b": 2}) == "{{b}} 2"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"cases": [{"id": "a", "checks": [{"type": "equals", "value": "x"}]}]}, "no value for"),
        ({"cases": [{"id": "a", "vars": {"q": 1}}]}, "no checks"),
        (
            {
                "cases": [
                    {
                        "id": "a",
                        "vars": {"q": 1},
                        "checks": [{"type": "judge", "rubric": "is it polite"}],
                    }
                ]
            },
            "judge",
        ),
        ({"cases": []}, "at least 1"),
        ({"target": {"kind": "ollama"}}, "needs 'model'"),
        ({"smaples": 3}, "Extra inputs"),
        ({"checks": [{"type": "matches", "pattern": "("}]}, "pattern"),
    ],
)
def test_mistakes_in_a_suite_are_found_before_it_runs(
    changes: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        suite(**changes)


def test_repeated_ids() -> None:
    case = {"id": "a", "vars": {"q": "x"}, "checks": [{"type": "equals", "value": "x"}]}
    with pytest.raises(ValidationError, match="repeated"):
        suite(cases=[case, case])


def test_reports_survive_hostile_output() -> None:
    bad = Sample(output="a | b\n<img src=x> @everyone \x00", problems=["p"], seconds=0.1)
    found = Results(
        suite="s", target="t", cases=[CaseResult(id="c", critical=False, samples=[bad])]
    )
    text = markdown(found)
    assert "<img" not in text
    assert "a \\| b" in text
    assert "@everyone" not in text
    assert ElementTree.fromstring(junit(found)).get("failures") == "1"


def test_gate_from_baseline_to_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(EXAMPLES))
    monkeypatch.delenv("ROUTER_VERSION", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    command = ["run", str(EXAMPLES / "tickets.yaml"), "--baseline", "base.json", "--no-cache"]
    assert main(command) == 2
    assert "create it with --accept" in capsys.readouterr().err
    assert main([*command, "--accept"]) == 0
    assert main([*command, "--markdown", "ok.md", "--junit", "ok.xml"]) == 0
    monkeypatch.setenv("ROUTER_VERSION", "2")
    assert main([*command, "--markdown", "bad.md"]) == 1
    report = Path("bad.md").read_text()
    assert "**Failed**" in report
    assert "critical case 'locked' failed" in report
    assert "quality dropped by" in report
    assert main(["compare", "base.json", ".evalgate/results.json"]) == 1


def test_judge_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = (
        "import json, sys; prompt = json.load(sys.stdin)['prompt'];"
        "print(json.dumps({'reason': 'r', 'passed': 'thanks' in prompt}))"
    )
    path = tmp_path / "s.yaml"
    data = suite(judge={"kind": "command", "command": [sys.executable, "-c", code]})
    path.write_text(json.dumps(data.model_dump(mode="json", by_alias=True, exclude_none=True)))
    row = {"question": "q", "rubric": "The answer is polite."}
    labels = [{**row, "answer": "thanks", "passed": True}, {**row, "answer": "no", "passed": False}]
    (tmp_path / "l.jsonl").write_text("\n".join(json.dumps(label) for label in labels))
    assert main(["judge-check", str(path), str(tmp_path / "l.jsonl")]) == 0
    assert "agreement 100.0%, kappa 1.00" in capsys.readouterr().out


def test_broken_yaml_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "s.yaml").write_text("a: {b: c? }: d")
    assert main(["run", str(tmp_path / "s.yaml")]) == 2
    assert "not valid YAML" in capsys.readouterr().err
