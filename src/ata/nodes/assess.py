"""assess: enforce run budgets, compute coverage gaps, and decide whether the run continues."""

import time
from collections.abc import Mapping
from typing import Any

from langgraph.runtime import Runtime

from ata.llm import StructuredOutputError, call_structured
from ata.nodes.generate_tests import render_claims
from ata.prompts import number_lines, wrap_data
from ata.schemas import (
    CoverageSnapshot,
    ErrorRecord,
    Gap,
    GapOutput,
    RoleUsage,
    StopReason,
    TestCase,
    TestResult,
)
from ata.state import AgentState, RunContext, total_tokens
from ata.triage.signature import cluster_failures

MAX_GAPS = 8


async def assess(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    budgets = ctx.settings.budgets
    next_iteration = state["iteration"] + 1
    total_tests = len(state["tests"])
    new_tests = total_tests - state["last_assessed_tests"]

    stop_reason: StopReason | None = state["stop_reason"]
    if stop_reason is None:
        stop_reason = _budget_stop(
            now=time.time(),
            deadline_at=state["deadline_at"],
            tokens=total_tokens(state),
            max_tokens=budgets.max_tokens,
            iteration=next_iteration,
            max_iterations=budgets.max_iterations,
            tests=total_tests,
            max_tests=budgets.max_tests,
        )

    gaps: list[Gap] = []
    usage: dict[str, RoleUsage] = {}
    errors: list[ErrorRecord] = []

    if stop_reason is None:
        if new_tests <= 0:
            stop_reason = "converged"
        else:
            gaps, gaps_usage, gaps_error = await _compute_gaps(state, ctx)
            if gaps_usage.calls:
                usage["gaps"] = gaps_usage
            if gaps_error is not None:
                errors.append(gaps_error)
                stop_reason = "converged"
            else:
                post_tokens = total_tokens(state) + gaps_usage.total_tokens
                if time.time() >= state["deadline_at"]:
                    stop_reason = "wall_clock"
                elif post_tokens >= budgets.max_tokens:
                    stop_reason = "token_budget"
                elif not gaps:
                    stop_reason = "converged"

    if stop_reason is not None:
        errors.extend(
            ErrorRecord(
                node="assess",
                error_type="not_analysed",
                message=(
                    f"Failing tests {', '.join(test_ids)} were not analysed: the limit of "
                    f"{budgets.max_triage_per_iteration} analyses "
                    "per pass was reached."
                ),
            )
            for signature, test_ids in cluster_failures(state["tests"], state["results"]).items()
            if signature not in state["findings"]
        )

    update: dict[str, Any] = {
        "iteration": next_iteration,
        "last_assessed_tests": total_tests,
        "gaps": gaps,
        "stop_reason": stop_reason,
    }
    if usage:
        update["usage"] = usage
    if errors:
        update["errors"] = errors
    return update


def _budget_stop(
    *,
    now: float,
    deadline_at: float,
    tokens: int,
    max_tokens: int,
    iteration: int,
    max_iterations: int,
    tests: int,
    max_tests: int,
) -> StopReason | None:
    if now >= deadline_at:
        return "wall_clock"
    if tokens >= max_tokens:
        return "token_budget"
    if iteration >= max_iterations:
        return "max_iterations"
    if tests >= max_tests:
        return "max_tests"
    return None


async def _compute_gaps(
    state: AgentState, ctx: RunContext
) -> tuple[list[Gap], RoleUsage, ErrorRecord | None]:
    target = state["target"]
    spec = state["spec"]
    token = ctx.data_token
    if target.file is not None and target.line_start is not None:
        source = ctx.repo_index.read_file(target.file, target.line_start, target.line_end)
        source_block = wrap_data(
            number_lines(source.text, source.line_start),
            token=token,
            label="target",
            source=f"{source.file} lines {source.line_start}-{source.line_end}",
        )
    else:
        source_block = wrap_data("(source unavailable)", token=token, label="target")

    claims_text = render_claims(spec) if spec and spec.claims else "(no claims)"
    prompt = ctx.prompts.load("gaps", ctx.models.spec("gaps"))
    try:
        answer = await call_structured(
            ctx.models,
            "gaps",
            GapOutput,
            system=prompt.render_system(token=token),
            user=prompt.render_user(
                target=target.display,
                source=source_block,
                claims=wrap_data(claims_text, token=token, label="claims"),
                coverage=wrap_data(
                    render_coverage(state["coverage"]), token=token, label="coverage"
                ),
                existing_tests=wrap_data(
                    render_test_summaries(state["tests"], state["results"]),
                    token=token,
                    label="existing_tests",
                ),
            ),
        )
    except StructuredOutputError as exc:
        return [], exc.usage, _error(exc)
    except Exception as exc:
        return [], RoleUsage(), _error(exc)

    gaps = [
        Gap(kind=draft.kind, description=draft.description, lines=tuple(draft.lines))
        for draft in answer.value.gaps[:MAX_GAPS]
    ]
    return gaps, answer.usage, None


def render_coverage(coverage: CoverageSnapshot | None) -> str:
    if coverage is None:
        return "(coverage not available)"
    missing = ", ".join(str(line) for line in coverage.missing_lines) or "none"
    return (
        f"line_percent: {coverage.line_percent:g}%\n"
        f"branch_percent: {coverage.branch_percent:g}%\n"
        f"missing_lines: {missing}"
    )


def render_test_summaries(tests: Mapping[str, TestCase], results: Mapping[str, TestResult]) -> str:
    if not tests:
        return "(none)"
    lines: list[str] = []
    for test in sorted(tests.values(), key=lambda item: item.id):
        result = results.get(test.id)
        outcome = result.outcome if result is not None else "not run"
        detail = f" ({result.exc_type})" if result and result.exc_type else ""
        lines.append(
            f"- {test.id} [claim {test.claim_id}, {test.category}, {test.oracle}, "
            f"{outcome}{detail}]: {test.rationale}"
        )
    return "\n".join(lines)


def _error(exc: Exception) -> ErrorRecord:
    return ErrorRecord(node="assess", error_type=type(exc).__name__, message=str(exc)[:1000])
