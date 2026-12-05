"""Build the bug report from state and write it to the run's folder.

The report is assembled by code from what the run stored. No model is called here, so
the report can only say what was actually found, and it is produced even when a run
stops early.

Three kinds of output are written:

* ``report.json``: everything, for tools and for the evaluation harness;
* ``report.md``: the same content for a person to read;
* ``failing_tests/``: one runnable test file per reported bug, plus
  ``generated_tests/`` with every test the run produced.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ata.sandbox.results import generated_file_name
from ata.schemas import Claim, Finding, TestCase, TestResult
from ata.state import AgentState, total_tokens

PHASE_NOTE = (
    "Each reported bug was checked with three reruns for flakiness, an independent "
    "verifier, and test minimisation. Confirm each bug by running its test."
)
STOP_REASONS = {
    "single_pass": "one pass completed",
    "converged": "no remaining coverage gaps or new findings",
    "max_iterations": "iteration limit reached",
    "token_budget": "token budget used up",
    "wall_clock": "time budget used up",
    "max_tests": "test limit reached",
    "env_failure": "the target could not be built or imported",
    "node_failed": "a step failed after its retries",
}
SECTIONS = {
    "real_bug": "bugs",
    "ambiguous_intent": "questions",
    "incorrect_test": "discarded",
    "environment": "environment",
}


def build_report(state: AgentState, *, run_id: str, generated_at: str) -> dict[str, Any]:
    tests, results, findings = state["tests"], state["results"], state["findings"]
    spec = state["spec"]
    claims = {claim.id: claim for claim in spec.claims} if spec else {}
    sections: dict[str, list[dict[str, Any]]] = {name: [] for name in SECTIONS.values()}
    for finding in sorted(findings.values(), key=lambda item: (-item.confidence, item.signature)):
        sections[SECTIONS[finding.classification]].append(
            _finding_entry(finding, tests, results, claims)
        )

    outcomes = [result.outcome for result in results.values()]
    usage = state["usage"]
    return {
        "run_id": run_id,
        "generated_at": generated_at,
        "target": state["target"].model_dump(mode="json"),
        "repository": state["repo"].model_dump(mode="json"),
        "python_version": state["env"].python_version if state["env"] else None,
        "baseline_failures": list(state["env"].baseline_failures) if state["env"] else [],
        "stop_reason": state["stop_reason"],
        "iterations": state["iteration"],
        "phase_note": PHASE_NOTE,
        "summary": {
            "tests_generated": len(tests),
            "tests_run": len(results),
            "passed": outcomes.count("passed"),
            "failed": outcomes.count("failed") + outcomes.count("error"),
            "bugs": len(sections["bugs"]),
            "questions": len(sections["questions"]) + (len(spec.open_questions) if spec else 0),
            "discarded_tests": len(sections["discarded"]),
            "environment_problems": len(sections["environment"]),
        },
        **sections,
        "intent": {
            "summary": spec.summary if spec else None,
            "claims": [claim.model_dump(mode="json") for claim in claims.values()],
            "open_questions": list(spec.open_questions) if spec else [],
            "flagged_text": list(spec.flagged_text) if spec else [],
        },
        "coverage": state["coverage"].model_dump(mode="json") if state["coverage"] else None,
        "gaps": [gap.model_dump(mode="json") for gap in state["gaps"]],
        "usage": {
            "total_tokens": total_tokens(state),
            "by_role": {role: item.model_dump(mode="json") for role, item in sorted(usage.items())},
        },
        "agent_runs": [run.model_dump(mode="json") for run in state["agent_runs"]],
        "notes": [note.model_dump(mode="json") for note in state["errors"]],
    }


def _finding_entry(
    finding: Finding,
    tests: Mapping[str, TestCase],
    results: Mapping[str, TestResult],
    claims: Mapping[str, Claim],
) -> dict[str, Any]:
    entry = finding.model_dump(mode="json")
    related = [tests[test_id] for test_id in finding.test_ids if test_id in tests]
    claim = claims.get(related[0].claim_id) if related else None
    entry["claim"] = (
        {"id": claim.id, "statement": claim.statement, "strength": claim.strength}
        if claim
        else None
    )
    entry["tests"] = [
        {
            **test.model_dump(mode="json"),
            "file": generated_file_name(test.id),
            "outcome": results[test.id].outcome if test.id in results else None,
            "exc_type": results[test.id].exc_type if test.id in results else None,
            "message": results[test.id].message if test.id in results else None,
        }
        for test in related
    ]
    return entry


def write_report(report: Mapping[str, Any], state: AgentState, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(render_markdown(report, run_dir), encoding="utf-8")

    bug_tests = {test["id"] for bug in report["bugs"] for test in bug["tests"]}
    for folder, wanted in (("generated_tests", None), ("failing_tests", bug_tests)):
        selected = [test for test in state["tests"].values() if wanted is None or test.id in wanted]
        if selected:
            (run_dir / folder).mkdir(exist_ok=True)
        for test in selected:
            (run_dir / folder / generated_file_name(test.id)).write_text(
                test.code if test.code.endswith("\n") else test.code + "\n", encoding="utf-8"
            )


def render_markdown(report: Mapping[str, Any], run_dir: Path) -> str:
    target = report["target"]
    summary = report["summary"]
    name = f"{target['module']}:{target['qualname']}"
    stop = STOP_REASONS.get(report["stop_reason"] or "", "run did not finish")
    lines = [
        f"# Bug report: `{name}`",
        "",
        f"Run `{report['run_id']}` on {report['generated_at']}. Stopped because: {stop}.",
        "",
        f"> {report['phase_note']}",
        "",
        "## Summary",
        "",
        f"- **{_count(summary['bugs'], 'bug')}**, "
        f"{_count(summary['questions'], 'question')} for the developer, "
        f"{_count(summary['discarded_tests'], 'discarded test')}, "
        f"{_count(summary['environment_problems'], 'environment problem')}",
        f"- {_count(summary['tests_generated'], 'test')} generated across "
        f"{_count(report.get('iterations', 0), 'iteration')}, {summary['tests_run']} run: "
        f"{summary['passed']} passed, {summary['failed']} failed",
    ]
    coverage = report["coverage"]
    if coverage:
        lines.append(
            f"- The tests covered {coverage['line_percent']:g}% of the target's lines and "
            f"{coverage['branch_percent']:g}% of its branches"
        )
    usage = report["usage"]
    by_role = ", ".join(
        f"{role} {item['input_tokens'] + item['output_tokens']:,}"
        for role, item in usage["by_role"].items()
    )
    lines.append(f"- Tokens used: {usage['total_tokens']:,}" + (f" ({by_role})" if by_role else ""))
    agent_runs = report.get("agent_runs") or []
    if agent_runs:
        explorer_runs = [run for run in agent_runs if run.get("role") == "explorer"]
        if explorer_runs:
            steps = sum(int(run["steps"]) for run in explorer_runs)
            lines.append(
                f"- Explorer agent: {_count(len(explorer_runs), 'run')}, {_count(steps, 'step')}"
            )
        investigator_runs = [run for run in agent_runs if run.get("role") == "investigator"]
        if investigator_runs:
            steps = sum(int(run["steps"]) for run in investigator_runs)
            probes = sum(int(run["probes"]) for run in investigator_runs)
            lines.append(
                f"- Investigator agent: {_count(len(investigator_runs), 'run')}, "
                f"{_count(steps, 'step')}, {_count(probes, 'probe')}"
            )

    lines += ["", "## Bugs", ""]
    if not report["bugs"]:
        lines.append("No bug was found in this run. That is not proof that the code is correct.")
    for number, bug in enumerate(report["bugs"], start=1):
        lines += _bug_section(number, bug, run_dir)

    lines += ["", "## Questions for the developer", ""]
    questions = [_question(item) for item in report["questions"]] + [
        f"- {question}" for question in report["intent"]["open_questions"]
    ]
    lines += questions or ["None."]

    lines += ["", "## Discarded tests", ""]
    lines += [f"- `{_test_ids(item)}`: {item['root_cause']}" for item in report["discarded"]] or [
        "None."
    ]

    lines += ["", "## Environment notes", ""]
    env_notes = [f"- `{_test_ids(item)}`: {item['root_cause']}" for item in report["environment"]]
    for baseline in report.get("baseline_failures") or []:
        env_notes.append(f"- Baseline failure (already failing before run): `{_inline(baseline)}`")
    lines += env_notes or ["None."]

    lines += ["", "## What the agent understood", ""]
    intent = report["intent"]
    if intent["summary"]:
        lines += [intent["summary"], ""]
    for claim in intent["claims"]:
        label = f"{claim['kind']}, {claim['strength']} evidence"
        lines.append(f"- **{claim['id']}** ({label}): {claim['statement']}")
        for item in claim["evidence"]:
            mark = "found" if item["grounded"] else "NOT found, ignored"
            lines.append(
                f"    - {item['kind']} at {_where(item)} ({mark}): `{_inline(item['quote'])}`"
            )
    if not intent["claims"]:
        lines.append("No claims were produced.")
    if intent["flagged_text"]:
        lines += [
            "",
            "Text in the repository that addresses a reader or an AI instead of describing "
            "the code. It was not used as evidence:",
            "",
            *[f"- `{_inline(text)}`" for text in intent["flagged_text"]],
        ]

    gaps = report.get("gaps") or []
    if gaps:
        lines += ["", "## Remaining gaps", ""]
        for gap in gaps:
            line_note = (
                f" (lines {', '.join(str(line) for line in gap['lines'])})"
                if gap.get("lines")
                else ""
            )
            lines.append(f"- `{gap['kind']}`{line_note}: {gap['description']}")

    if report["notes"]:
        lines += ["", "## Notes from the run", ""]
        lines += [
            f"- {note['node']} ({note['error_type']}): {_inline(note['message'], 400)}"
            for note in report["notes"]
        ]
    return "\n".join(lines) + "\n"


def _bug_section(number: int, bug: Mapping[str, Any], run_dir: Path) -> list[str]:
    lines = [f"### {number}. {_first_sentence(bug['root_cause'])}", ""]
    lines.append(f"**Confidence {bug['confidence']:.2f}** / 1.00.")
    lines += [f"- {signal}" for signal in bug["confidence_signals"]]
    reruns = bug.get("reruns") or []
    verifier_agrees = bug.get("verifier_agrees")
    if reruns or verifier_agrees is not None:
        reruns_text = ", ".join(reruns) if reruns else "not run"
        verifier_text = (
            "agreed"
            if verifier_agrees is True
            else "disagreed"
            if verifier_agrees is False
            else "not run"
        )
        lines += ["", f"**Verification.** Reruns: {reruns_text}. Verifier: {verifier_text}."]
    lines += ["", f"**Root cause.** {bug['root_cause']}"]
    claim = bug["claim"]
    if claim:
        lines += [
            "",
            f"**Expected behaviour** (claim {claim['id']}, {claim['strength']} evidence). "
            f"{claim['statement']}",
        ]
    if bug["evidence"]:
        lines += ["", "**Evidence.**"]
        lines += [
            f"- {item['kind']} at {_where(item)}: `{_inline(item['quote'])}`"
            for item in bug["evidence"]
        ]
    if bug.get("minimal_test"):
        lines += [
            "",
            "**Minimised test.**",
            "",
            "```python",
            bug["minimal_test"].rstrip(),
            "```",
        ]
    for test in bug["tests"][:1]:
        path = run_dir / "failing_tests" / test["file"]
        lines += [
            "",
            f"**Failing test** (`{test['id']}`, {test['category']}, oracle: {test['oracle']}). "
            f"It fails with `{test['exc_type'] or test['outcome']}`"
            + (f": {_inline(test['message'], 200)}" if test["message"] else "")
            + ".",
            "",
            "```python",
            test["code"].rstrip(),
            "```",
            "",
            "Run it from the root of the repository under test:",
            "",
            "```",
            f'python -m pytest "{path}"',
            "```",
        ]
    others = [test["id"] for test in bug["tests"][1:]]
    if others:
        lines += ["", f"Other tests that fail the same way: {', '.join(others)}."]
    if bug["fix_suggestion"]:
        lines += ["", f"**Suggested fix.** {bug['fix_suggestion']}"]
    lines.append("")
    return lines


def _question(item: Mapping[str, Any]) -> str:
    claim = item["claim"]
    about = f" The test checks: {claim['statement']}" if claim else ""
    return f"- `{_test_ids(item)}`: {item['root_cause']}{about}"


def _test_ids(item: Mapping[str, Any]) -> str:
    return ", ".join(test["id"] for test in item["tests"]) or item["signature"]


def _where(item: Mapping[str, Any]) -> str:
    if item["kind"] == "probe":
        return "sandbox probe"
    if not item["file"]:
        return "the developer's note"
    return f"{item['file']}:{item['line_start']}" if item["line_start"] else item["file"]


def _inline(text: str, limit: int = 160) -> str:
    flat = " ".join(text.replace("`", "'").split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _first_sentence(text: str) -> str:
    flat = " ".join(text.split())
    end = flat.find(". ")
    return (flat if end == -1 else flat[:end]).rstrip(".")[:140]


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"
