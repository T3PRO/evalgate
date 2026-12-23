import json

import pytest
from pydantic import TypeAdapter

from evalgate.checks import problem_with
from evalgate.spec import Check
from evalgate.targets import TargetError

CHECK: TypeAdapter[Check] = TypeAdapter(Check)
SHAPE = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}


@pytest.mark.parametrize(
    ("check", "good", "bad"),
    [
        ({"type": "contains", "any": ["Paris", "paname"]}, "It is paris.", "It is Rome."),
        ({"type": "excludes", "values": ["as an AI"]}, "Hello", "As an AI, hello"),
        ({"type": "matches", "pattern": r"^\d{4}$"}, "2026", "year 2026"),
        ({"type": "equals", "value": "Yes"}, " yes\n", "yes!"),
        ({"type": "number", "value": 1500, "tolerance": 1}, "about 1,500.5 km", "15 km"),
        ({"type": "number", "value": -3}, "It is -3 degrees", "It is 3 degrees"),
        ({"type": "json", "schema": SHAPE}, '{"a": 1}', '{"a": "1"}'),
        ({"type": "json", "schema": SHAPE}, '```json\n{"a": 1}\n```', "a: 1"),
        ({"type": "max_words", "value": 3}, "one two three", "one two three four"),
    ],
)
def test_check(check: dict[str, object], good: str, bad: str) -> None:
    parsed = CHECK.validate_python(check)
    assert problem_with(parsed, good, "", None) is None
    assert problem_with(parsed, bad, "", None)


def test_judge_sees_the_answer_and_gives_a_reason() -> None:
    seen = []

    def judge(system: str, prompt: str, schema: object = None) -> str:
        seen.append(prompt)
        return json.dumps({"reason": "It is rude.", "passed": False})

    check = CHECK.validate_python({"type": "judge", "rubric": "The tone is polite."})
    assert problem_with(check, "Go away", "Help?", judge) == "judge: It is rude."
    assert "Go away" in seen[0]
    assert "The tone is polite." in seen[0]


def test_judge_with_a_broken_reply_is_an_error_not_a_failure() -> None:
    check = CHECK.validate_python({"type": "judge", "rubric": "The tone is polite."})
    with pytest.raises(TargetError):
        problem_with(check, "x", "y", lambda *_: "sure, looks fine")
