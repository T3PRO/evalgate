"""Reports for people (Markdown) and for CI systems (JUnit XML)."""

from __future__ import annotations

from xml.etree import ElementTree

from .compare import Verdict
from .run import Results


def _cell(text: str, limit: int = 160) -> str:
    """Make model output safe inside a Markdown table."""
    flat = " ".join(text.split())
    flat = flat[: limit - 1] + "…" if len(flat) > limit else flat
    for raw, safe in (("&", "&amp;"), ("<", "&lt;"), ("|", "\\|"), ("`", "'"), ("@", "@\u200b")):
        flat = flat.replace(raw, safe)
    return flat


def markdown(results: Results, verdict: Verdict | None = None) -> str:
    failed = [case for case in results.cases if case.rate < 1]
    lines = [f"## evalgate: {_cell(results.suite)}", ""]
    if verdict:
        lines += [f"**{'Passed' if verdict.passed else 'Failed'}**", ""]
        lines += [f"- {_cell(reason)}" for reason in verdict.reasons]
        lines += [""] if verdict.reasons else []
        lines += [
            "| | Before | After | Change | 95% interval | p |",
            "|---|---|---|---|---|---|",
            f"| Score | {verdict.before:.1%} | {verdict.after:.1%} "
            f"| {verdict.after - verdict.before:+.1%} "
            f"| {verdict.low:+.1%} to {verdict.high:+.1%} | {verdict.p_value:.3f} |",
            "",
        ]
        for title, rows in (("Worse", verdict.worse), ("Better", verdict.better)):
            if rows:
                lines += [
                    f"**{title}:** "
                    + ", ".join(
                        f"{_cell(name)} ({old:.0%} → {new:.0%})" for name, old, new in rows[:15]
                    ),
                    "",
                ]
        for title, names in (("New cases", verdict.added), ("Removed cases", verdict.removed)):
            if names:
                lines += [f"**{title}:** " + ", ".join(_cell(n) for n in names[:15]), ""]
    else:
        lines += [f"Score {results.score:.1%} on {len(results.cases)} cases", ""]
    if failed:
        lines += ["| Case | Passed | Problem | Output |", "|---|---|---|---|"]
        for case in failed[:30]:
            sample = next(s for s in case.samples if not s.passed)
            problem = sample.error or "; ".join(sample.problems)
            passed = sum(s.passed for s in case.samples)
            name = f"{_cell(case.id)}{' (critical)' if case.critical else ''}"
            lines.append(
                f"| {name} | {passed}/{len(case.samples)} | {_cell(problem)} "
                f"| {_cell(sample.output)} |"
            )
        if len(failed) > 30:
            lines += ["", f"and {len(failed) - 30} more"]
        lines.append("")
    lines.append(f"Target: {_cell(results.target)}")
    return "\n".join(lines) + "\n"


def _xml_safe(text: str) -> str:
    return "".join(c for c in text if c in "\t\n\r" or 0x20 <= ord(c) < 0xD800 or ord(c) > 0xDFFF)


def junit(results: Results) -> str:
    suite = ElementTree.Element(
        "testsuite",
        name=results.suite,
        tests=str(len(results.cases)),
        failures=str(sum(c.rate < 1 and not c.errors for c in results.cases)),
        errors=str(sum(c.errors > 0 for c in results.cases)),
    )
    for case in results.cases:
        seconds = sum(s.seconds for s in case.samples)
        node = ElementTree.SubElement(suite, "testcase", name=case.id, time=f"{seconds:.3f}")
        bad = [s for s in case.samples if not s.passed]
        if bad:
            kind = "error" if case.errors else "failure"
            message = bad[0].error or "; ".join(bad[0].problems)
            detail = ElementTree.SubElement(node, kind, message=_xml_safe(message))
            detail.text = _xml_safe(bad[0].output)
    return ElementTree.tostring(suite, encoding="unicode", xml_declaration=True)
