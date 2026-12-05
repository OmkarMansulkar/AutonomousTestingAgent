"""generate_tests: one model call writes tests, code decides which may run.

Each accepted test names the claim it checks and where its expected result comes from
(its oracle). A test that fails the static policy, repeats another test, or names a
claim that does not exist is dropped before it reaches the sandbox, and the reason is
recorded.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from langgraph.runtime import Runtime

from ata.llm import call_structured
from ata.prompts import number_lines, wrap_data
from ata.repo.index import RepoAccessError, RepoIndex
from ata.sandbox.policy import check_test_policy, code_fingerprint, parse_declared_packages
from ata.schemas import (
    BehaviorSpec,
    ErrorRecord,
    Gap,
    GeneratedTests,
    TargetRef,
    TestCase,
    TestResult,
)
from ata.state import AgentState, RunContext

MAX_TESTS_PER_CALL = 12


async def generate_tests(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    spec = state["spec"]
    target = state["target"]
    existing = state["tests"]
    wanted = min(MAX_TESTS_PER_CALL, ctx.settings.budgets.max_tests - len(existing))
    if spec is None or not spec.claims or wanted <= 0:
        reason = "no claims to test" if wanted > 0 else "the test budget is used up"
        return {"errors": [_note("no_tests", f"No tests were generated: {reason}.")]}

    assert target.file is not None and target.line_start is not None
    source = ctx.repo_index.read_file(target.file, target.line_start, target.line_end)
    prompt = ctx.prompts.load("test_gen", ctx.models.spec("test_gen"))
    token = ctx.data_token
    answer = await call_structured(
        ctx.models,
        "test_gen",
        GeneratedTests,
        system=prompt.render_system(token=token),
        user=prompt.render_user(
            target=target.display,
            import_line=import_line(target),
            max_tests=str(wanted),
            source=wrap_data(
                number_lines(source.text, source.line_start),
                token=token,
                label="target",
                source=f"{source.file} lines {source.line_start}-{source.line_end}",
            ),
            claims=wrap_data(render_claims(spec), token=token, label="claims"),
            gaps=wrap_data(render_gaps(state["gaps"]), token=token, label="gaps"),
            existing_tests=wrap_data(
                render_existing_tests(existing, state["results"]),
                token=token,
                label="existing_tests",
            ),
            developer_note=wrap_data(
                state["user_context"] or "(none given)", token=token, label="developer_note"
            ),
        ),
    )

    claim_ids = {claim.id for claim in spec.claims}
    seen = {code_fingerprint(test.code) for test in existing.values()}
    accepted: dict[str, TestCase] = {}
    notes: list[ErrorRecord] = []
    target_pkg = {target.module.split(".")[0]}
    allowed = allowed_test_packages(ctx.repo_index)
    for draft in answer.value.tests[:wanted]:
        problems = check_test_policy(
            draft.code, target_packages=target_pkg, allowed_packages=allowed
        )
        if draft.claim_id not in claim_ids:
            problems.append(f"names a claim that does not exist ({draft.claim_id})")
        if not problems and code_fingerprint(draft.code) in seen:
            problems.append("repeats an earlier test")
        if problems:
            notes.append(
                _note("test_rejected", f"{draft.rationale} Rejected: {'; '.join(problems)}.")
            )
            continue
        seen.add(code_fingerprint(draft.code))
        test_id = f"t{len(existing) + len(accepted) + 1:03d}"
        accepted[test_id] = TestCase(
            id=test_id,
            claim_id=draft.claim_id,
            category=draft.category,
            oracle=draft.oracle,
            code=draft.code,
            rationale=draft.rationale,
        )
    return {"tests": accepted, "usage": {"test_gen": answer.usage}, "errors": notes}


def allowed_test_packages(index: RepoIndex) -> set[str]:
    """Top-level repo modules and declared dependencies a generated test may import."""
    allowed = set(index.top_level_modules())
    allowed |= parse_declared_packages(
        pyproject_text=_try_read(index, "pyproject.toml"),
        requirements_text=_try_read(index, "requirements.txt"),
    )
    return allowed


def _try_read(index: RepoIndex, path: str) -> str | None:
    try:
        return index.read_file(path).text
    except RepoAccessError:
        return None


def import_line(target: TargetRef) -> str:
    """How a test should import the target: the function, or the class for a method."""
    return f"from {target.module} import {target.qualname.split('.')[0]}"


def render_claims(spec: BehaviorSpec) -> str:
    lines: list[str] = []
    for claim in spec.claims:
        lines.append(f"{claim.id} [{claim.kind}, evidence: {claim.strength}] {claim.statement}")
        for item in claim.evidence:
            if item.grounded:
                where = f"{item.file}:{item.line_start}" if item.file else "developer note"
                lines.append(f"    {item.kind} at {where}: {item.quote}")
    return "\n".join(lines)


def render_gaps(gaps: Sequence[Gap]) -> str:
    if not gaps:
        return "(none — initial pass)"
    lines: list[str] = []
    for gap in gaps:
        line_note = f" (lines {', '.join(str(line) for line in gap.lines)})" if gap.lines else ""
        lines.append(f"- [{gap.kind}]{line_note} {gap.description}")
    return "\n".join(lines)


def render_existing_tests(tests: Mapping[str, TestCase], results: Mapping[str, TestResult]) -> str:
    if not tests:
        return "(none)"
    blocks: list[str] = []
    for test in sorted(tests.values(), key=lambda item: item.id):
        outcome = results[test.id].outcome if test.id in results else "not run"
        blocks.append(
            f"# {test.id} [claim {test.claim_id}, {test.category}, {test.oracle}, {outcome}] "
            f"{test.rationale}\n{test.code.rstrip()}"
        )
    return "\n\n".join(blocks)


def _note(error_type: str, message: str) -> ErrorRecord:
    return ErrorRecord(node="generate_tests", error_type=error_type, message=message)
