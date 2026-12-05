"""verify: trustworthiness gates for reported bug candidates.

Every finding classified as ``real_bug`` runs through three checks before it enters the
final report:

1. Three fresh reruns in the sandbox to reject flaky tests.
2. An independent verifier review that checks the grounded evidence and failing test
   without seeing the investigator's diagnosis.
3. Test minimisation followed by a sandbox run confirming the smaller test reproduces
   the same failure.
"""

import ast
import asyncio
from typing import Any, TypedDict

from langgraph.runtime import Runtime

from ata.llm import StructuredOutputError, call_structured
from ata.nodes.analyze import render_claim, render_evidence, render_failure
from ata.nodes.generate_tests import allowed_test_packages, import_line
from ata.prompts import number_lines, wrap_data
from ata.repo.index import SourceSpan
from ata.sandbox.policy import check_test_policy
from ata.sandbox.results import generated_file_name, is_repo_frame, parse_junit
from ata.schemas import (
    Claim,
    Classification,
    EnvInfo,
    ErrorRecord,
    Finding,
    MinimizedTest,
    Outcome,
    RoleUsage,
    TargetRef,
    TestCase,
    TestResult,
    VerifierOutput,
)
from ata.state import AgentState, RunContext, add_usage
from ata.triage.precheck import precheck
from ata.triage.score import RERUN_COUNT, score_confidence


class VerifyCase(TypedDict):
    """One ``real_bug`` candidate to verify."""

    finding: Finding
    test: TestCase
    result: TestResult
    claim: Claim | None
    target: TargetRef
    env: EnvInfo
    user_context: str | None


async def verify(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Run 3x reruns, independent verification, and minimisation across ``real_bug`` candidates."""
    env = state["env"]
    if env is None:
        return {}
    spec = state["spec"]
    claims = {claim.id: claim for claim in spec.claims} if spec else {}
    cases: list[VerifyCase] = []
    for signature in sorted(state["findings"]):
        finding = state["findings"][signature]
        if not _needs_verification(finding) or not finding.test_ids:
            continue
        test_id = finding.test_ids[0]
        test = state["tests"].get(test_id)
        result = state["results"].get(test_id)
        if test is None or result is None:
            continue
        cases.append(
            VerifyCase(
                finding=finding,
                test=test,
                result=result,
                claim=claims.get(test.claim_id),
                target=state["target"],
                env=env,
                user_context=state["user_context"],
            )
        )
    if not cases:
        return {}

    ctx = runtime.context
    outcomes = await asyncio.gather(*(_verify_one(case, ctx) for case in cases))
    findings: dict[str, Finding] = {}
    usage: dict[str, RoleUsage] = {}
    errors: list[ErrorRecord] = []
    for item_finding, item_usage, item_errors in outcomes:
        findings[item_finding.signature] = item_finding
        usage = add_usage(usage, item_usage)
        errors.extend(item_errors)
    payload: dict[str, Any] = {"findings": findings}
    if usage:
        payload["usage"] = usage
    if errors:
        payload["errors"] = errors
    return payload


def _needs_verification(finding: Finding) -> bool:
    return (
        finding.classification == "real_bug"
        and not finding.reruns
        and finding.verifier_agrees is None
        and finding.minimal_test is None
    )


async def _verify_one(
    state: VerifyCase, ctx: RunContext
) -> tuple[Finding, dict[str, RoleUsage], list[ErrorRecord]]:
    """Run 3x reruns, independent verification, and minimisation for one bug candidate."""
    finding = state["finding"]
    test = state["test"]
    result = state["result"]
    claim = state["claim"]
    usage: dict[str, RoleUsage] = {}
    errors: list[ErrorRecord] = []

    reruns, rerun_error = await _rerun_test(test, state["env"].image, ctx)
    if rerun_error is not None:
        errors.append(rerun_error)
    if "passed" in reruns:
        flaky = finding.model_copy(
            update={
                "classification": "incorrect_test",
                "root_cause": (
                    f"Flaky failure: test passed on rerun ({', '.join(reruns)}). "
                    f"Originally diagnosed as: {finding.root_cause}"
                ),
                "confidence": 0.0,
                "confidence_signals": (),
                "reruns": reruns,
                "verifier_agrees": None,
                "minimal_test": None,
                "fix_suggestion": None,
            }
        )
        return flaky, usage, errors

    source = _read_target_source(state["target"], ctx)
    verifier_agrees, verdict, verifier_usage, verifier_error = await _verify_with_model(
        state, source, ctx
    )
    if verifier_usage.calls:
        usage["verifier"] = verifier_usage
    if verifier_error is not None:
        errors.append(verifier_error)
    if verifier_agrees is False:
        assert verdict is not None
        new_class: Classification = (
            verdict.classification if verdict.classification != "real_bug" else "ambiguous_intent"
        )
        rejected = finding.model_copy(
            update={
                "classification": new_class,
                "root_cause": (
                    f"{verdict.reason} (Investigator originally reported: {finding.root_cause})"
                ),
                "confidence": 0.0,
                "confidence_signals": (),
                "reruns": reruns,
                "verifier_agrees": False,
                "minimal_test": None,
                "fix_suggestion": None,
            }
        )
        return rejected, usage, errors

    minimal_test, minimised_still_fails, min_usage, min_error = await _minimise_test(
        state, source, ctx
    )
    if min_usage.calls:
        usage["minimizer"] = min_usage
    if min_error is not None:
        errors.append(min_error)

    confidence, signals = score_confidence(
        "real_bug",
        claim,
        result,
        failing_tests=len(finding.test_ids),
        reruns=reruns,
        verifier_agrees=verifier_agrees,
        minimised_still_fails=minimised_still_fails,
    )
    verified = finding.model_copy(
        update={
            "confidence": confidence,
            "confidence_signals": signals,
            "reruns": reruns,
            "verifier_agrees": verifier_agrees,
            "minimal_test": minimal_test,
        }
    )
    return verified, usage, errors


async def _rerun_test(
    test: TestCase, image: str, ctx: RunContext
) -> tuple[tuple[Outcome, ...], ErrorRecord | None]:
    try:
        runs = await asyncio.gather(
            *(
                ctx.sandbox.run_pytest(
                    image,
                    test_files={generated_file_name(test.id): test.code},
                )
                for _ in range(RERUN_COUNT)
            )
        )
    except Exception as exc:
        return (), _error(exc)
    tail = ctx.settings.sandbox.log_tail_bytes
    outcomes = tuple(
        parse_junit(run.junit_xml, [test.id], tail_bytes=tail)[test.id].outcome for run in runs
    )
    return outcomes, None


async def _verify_with_model(
    state: VerifyCase, source: SourceSpan, ctx: RunContext
) -> tuple[bool | None, VerifierOutput | None, RoleUsage, ErrorRecord | None]:
    target, finding, test, result, claim = (
        state["target"],
        state["finding"],
        state["test"],
        state["result"],
        state["claim"],
    )
    token = ctx.data_token
    prompt = ctx.prompts.load("verifier", ctx.models.spec("verifier"))
    try:
        answer = await call_structured(
            ctx.models,
            "verifier",
            VerifierOutput,
            system=prompt.render_system(token=token),
            user=prompt.render_user(
                target=target.display,
                source=wrap_data(
                    number_lines(source.text, source.line_start),
                    token=token,
                    label="target",
                    source=f"{source.file} lines {source.line_start}-{source.line_end}",
                ),
                claim=wrap_data(render_claim(claim), token=token, label="claim"),
                evidence=wrap_data(
                    render_evidence(finding.evidence, empty="(none beyond the claim)"),
                    token=token,
                    label="evidence",
                ),
                developer_note=wrap_data(
                    state["user_context"] or "(none given)", token=token, label="developer_note"
                ),
                oracle=test.oracle,
                test=wrap_data(test.code, token=token, label="test"),
                failure=wrap_data(render_failure(result), token=token, label="test_output"),
            ),
        )
    except StructuredOutputError as exc:
        return None, None, exc.usage, _error(exc)
    except Exception as exc:
        return None, None, RoleUsage(), _error(exc)

    verdict = answer.value
    agrees = verdict.agrees and verdict.classification == "real_bug"
    return agrees, verdict, answer.usage, None


async def _minimise_test(
    state: VerifyCase, source: SourceSpan, ctx: RunContext
) -> tuple[str | None, bool, RoleUsage, ErrorRecord | None]:
    target, test, result, env = state["target"], state["test"], state["result"], state["env"]
    token = ctx.data_token
    prompt = ctx.prompts.load("minimizer", ctx.models.spec("minimizer"))
    try:
        answer = await call_structured(
            ctx.models,
            "minimizer",
            MinimizedTest,
            system=prompt.render_system(token=token),
            user=prompt.render_user(
                target=target.display,
                import_line=import_line(target),
                source=wrap_data(
                    number_lines(source.text, source.line_start),
                    token=token,
                    label="target",
                    source=f"{source.file} lines {source.line_start}-{source.line_end}",
                ),
                test=wrap_data(test.code, token=token, label="test"),
                failure=wrap_data(render_failure(result), token=token, label="test_output"),
            ),
        )
    except StructuredOutputError as exc:
        return None, False, exc.usage, _error(exc)
    except Exception as exc:
        return None, False, RoleUsage(), _error(exc)

    candidate = answer.value.code
    problems = check_test_policy(
        candidate,
        target_packages={target.module.split(".")[0]},
        allowed_packages=allowed_test_packages(ctx.repo_index),
    )
    if problems or not _not_larger(candidate, test.code):
        return None, False, answer.usage, None

    try:
        run = await ctx.sandbox.run_pytest(
            env.image,
            test_files={generated_file_name(test.id): candidate},
        )
    except Exception as exc:
        return None, False, answer.usage, _error(exc)

    parsed = parse_junit(run.junit_xml, [test.id], tail_bytes=ctx.settings.sandbox.log_tail_bytes)[
        test.id
    ]
    if not _same_failure(result, parsed):
        return None, False, answer.usage, None
    return candidate, True, answer.usage, None


def _read_target_source(target: TargetRef, ctx: RunContext) -> SourceSpan:
    assert target.file is not None and target.line_start is not None
    return ctx.repo_index.read_file(target.file, target.line_start, target.line_end)


def _not_larger(candidate: str, original: str) -> bool:
    try:
        cand_tree = ast.parse(candidate)
        orig_tree = ast.parse(original)
    except SyntaxError:
        return False
    return sum(1 for _ in ast.walk(cand_tree)) <= sum(1 for _ in ast.walk(orig_tree))


def _same_failure(original: TestResult, candidate: TestResult) -> bool:
    if candidate.outcome != "failed" or precheck(candidate) is not None:
        return False
    if original.exc_type != candidate.exc_type:
        return False
    orig_frame = original.failing_frame
    cand_frame = candidate.failing_frame
    orig_in_repo = orig_frame is not None and is_repo_frame(orig_frame)
    cand_in_repo = cand_frame is not None and is_repo_frame(cand_frame)
    if orig_in_repo != cand_in_repo:
        return False
    if orig_in_repo and cand_in_repo:
        assert orig_frame is not None and cand_frame is not None
        return orig_frame.file == cand_frame.file and orig_frame.function == cand_frame.function
    return True


def _error(exc: Exception) -> ErrorRecord:
    return ErrorRecord(node="verify", error_type=type(exc).__name__, message=str(exc)[:1000])
