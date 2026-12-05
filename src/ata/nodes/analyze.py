"""analyze_failure: decide what one distinct failure means.

Runs a code precheck first, then dispatches to either the fixed one-call analysis
(``agents.investigate.mode == "fixed"``) or the tool-calling investigator agent subgraph
(``agents.investigate.mode == "agent"``). Runs once per distinct failure, in parallel,
through ``Send``.

A failure in this step never stops the run. If the model call fails or returns nothing
usable, the finding becomes a question for the developer, which is the safe outcome: an
unexplained failure is never reported as a bug.
"""

from collections.abc import Iterable
from typing import Any, NotRequired, TypedDict

from langgraph.runtime import Runtime

from ata.llm import StructuredOutputError, call_structured
from ata.nodes.investigate import run_investigator_agent
from ata.prompts import number_lines, render, wrap_data
from ata.repo.grounding import ground_evidence
from ata.schemas import (
    Claim,
    Classification,
    ErrorRecord,
    Evidence,
    FailureAnalysis,
    Finding,
    RoleUsage,
    TargetRef,
    TestCase,
    TestResult,
)
from ata.state import RunContext
from ata.triage.precheck import precheck
from ata.triage.score import score_confidence


class FailureCase(TypedDict):
    """The input of one analysis: a ``Send`` payload, not the graph state.

    ``Send`` starts a node with its own input. Each parallel analysis gets exactly the
    failure it is responsible for and writes its finding back through a reducer.
    """

    signature: str
    test: TestCase
    result: TestResult
    claim: Claim | None
    test_ids: list[str]
    target: TargetRef
    user_context: str | None
    image: NotRequired[str | None]
    baseline_failures: NotRequired[tuple[str, ...]]


async def analyze_failure(state: FailureCase, runtime: Runtime[RunContext]) -> dict[str, Any]:
    decided = precheck(state["result"], baseline_failures=state.get("baseline_failures", ()))
    if decided is not None:
        return {"findings": {state["signature"]: _finding(state, decided[0], decided[1])}}
    ctx = runtime.context
    if ctx.settings.agents.investigate.mode == "agent":
        return await _investigate_with_agent(state, ctx)
    try:
        return await _analyze(state, ctx)
    except StructuredOutputError as exc:
        return _undecided(state, exc, exc.usage)
    except Exception as exc:  # a provider error or anything else: degrade, never crash the run
        return _undecided(state, exc, RoleUsage())


async def _analyze(state: FailureCase, ctx: RunContext) -> dict[str, Any]:
    analysis, usage = await _ask_model(state, ctx)
    proposed = [Evidence(**item.model_dump()) for item in analysis.evidence]
    # Evidence the investigator cites is looked up like any other. What cannot be
    # found in the repository is dropped before it can appear in a report.
    grounded = tuple(
        item
        for item in ground_evidence(ctx.repo_index, proposed, user_context=state["user_context"])
        if item.grounded
    )
    finding = _finding(
        state,
        analysis.classification,
        analysis.root_cause,
        evidence=grounded,
        fix_suggestion=analysis.fix_suggestion if analysis.classification == "real_bug" else None,
    )
    return {"findings": {state["signature"]: finding}, "usage": {"investigator": usage}}


async def _investigate_with_agent(state: FailureCase, ctx: RunContext) -> dict[str, Any]:
    cfg = ctx.settings.agents.investigate
    spec = ctx.models.spec("investigator")
    prompt = ctx.prompts.load("investigator", spec)
    agent_template, _ = ctx.prompts.load_file("investigator", spec, "agent.md")
    base_system = prompt.render_system(token=ctx.data_token)
    agent_instructions = render(
        agent_template,
        token=ctx.data_token,
        max_steps=str(cfg.max_steps),
        max_probes=str(cfg.max_probes),
    )
    system = f"{base_system}\n\n{agent_instructions}"
    user = _render_user_prompt(state, ctx, prompt)

    outcome = await run_investigator_agent(
        signature=state["signature"],
        target=state["target"],
        test_ids=state["test_ids"],
        image=state.get("image"),
        system=system,
        user=user,
        ctx=ctx,
    )
    if outcome.analysis is not None:
        analysis = outcome.analysis
        proposed = [Evidence(**item.model_dump()) for item in analysis.evidence]
        grounded = tuple(
            item
            for item in ground_evidence(
                ctx.repo_index,
                [*proposed, *outcome.probe_evidence],
                user_context=state["user_context"],
                probe_outputs=outcome.probe_outputs,
            )
            if item.grounded
        )
        finding = _finding(
            state,
            analysis.classification,
            analysis.root_cause,
            evidence=grounded,
            fix_suggestion=(
                analysis.fix_suggestion if analysis.classification == "real_bug" else None
            ),
        )
    else:
        if outcome.record.stopped_by == "step_cap":
            reason = (
                f"Investigation stopped at the step limit ({outcome.record.steps} steps) "
                "before concluding, so it is left as a question."
            )
        elif outcome.record.stopped_by == "token_cap":
            reason = (
                f"Investigation stopped at the token limit ({outcome.record.tokens:,} tokens) "
                "before concluding, so it is left as a question."
            )
        else:
            reason = "The failure could not be analysed automatically, so it is left as a question."
        finding = _finding(state, "ambiguous_intent", reason)

    update: dict[str, Any] = {
        "findings": {state["signature"]: finding},
        "agent_runs": [outcome.record],
    }
    if outcome.usage.calls:
        update["usage"] = {"investigator": outcome.usage}
    if outcome.errors:
        update["errors"] = list(outcome.errors)
    return update


async def _ask_model(state: FailureCase, ctx: RunContext) -> tuple[FailureAnalysis, RoleUsage]:
    prompt = ctx.prompts.load("investigator", ctx.models.spec("investigator"))
    answer = await call_structured(
        ctx.models,
        "investigator",
        FailureAnalysis,
        system=prompt.render_system(token=ctx.data_token),
        user=_render_user_prompt(state, ctx, prompt),
    )
    return answer.value, answer.usage


def _render_user_prompt(state: FailureCase, ctx: RunContext, prompt: Any) -> str:
    target, test, result, claim = state["target"], state["test"], state["result"], state["claim"]
    assert target.file is not None and target.line_start is not None
    source = ctx.repo_index.read_file(target.file, target.line_start, target.line_end)
    token = ctx.data_token
    return str(
        prompt.render_user(
            target=target.display,
            source=wrap_data(
                number_lines(source.text, source.line_start),
                token=token,
                label="target",
                source=f"{source.file} lines {source.line_start}-{source.line_end}",
            ),
            claim=wrap_data(render_claim(claim), token=token, label="claim"),
            test=wrap_data(test.code, token=token, label="test"),
            oracle=test.oracle,
            failure=wrap_data(render_failure(result), token=token, label="test_output"),
            developer_note=wrap_data(
                state["user_context"] or "(none given)", token=token, label="developer_note"
            ),
        )
    )


def _finding(
    state: FailureCase,
    classification: Classification,
    root_cause: str,
    *,
    evidence: tuple[Evidence, ...] = (),
    fix_suggestion: str | None = None,
) -> Finding:
    confidence, signals = score_confidence(
        classification, state["claim"], state["result"], failing_tests=len(state["test_ids"])
    )
    return Finding(
        signature=state["signature"],
        classification=classification,
        root_cause=root_cause,
        evidence=evidence,
        confidence=confidence,
        confidence_signals=signals,
        test_ids=tuple(state["test_ids"]),
        fix_suggestion=fix_suggestion,
    )


def _undecided(state: FailureCase, error: Exception, usage: RoleUsage) -> dict[str, Any]:
    finding = _finding(
        state,
        "ambiguous_intent",
        "The failure could not be analysed automatically, so it is left as a question.",
    )
    record = ErrorRecord(
        node="analyze_failure", error_type=type(error).__name__, message=str(error)[:1000]
    )
    update: dict[str, Any] = {"findings": {state["signature"]: finding}, "errors": [record]}
    if usage.calls:
        update["usage"] = {"investigator": usage}
    return update


def render_evidence(evidence: Iterable[Evidence], *, empty: str = "(none)") -> str:
    """Format grounded evidence items for a prompt."""
    lines: list[str] = []
    for item in evidence:
        if item.grounded:
            where = (
                "sandbox probe"
                if item.kind == "probe"
                else f"{item.file}:{item.line_start}"
                if item.file
                else "developer note"
            )
            lines.append(f"    {item.kind} at {where}: {item.quote}")
    return "\n".join(lines) if lines else empty


def render_claim(claim: Claim | None) -> str:
    """Format a claim and its grounded evidence for a prompt."""
    if claim is None:
        return "(the test names no known claim)"
    header = f"{claim.id} [{claim.kind}, evidence: {claim.strength}] {claim.statement}"
    body = render_evidence(
        claim.evidence, empty="    (no supporting text was found in the repository)"
    )
    return f"{header}\n{body}"


def render_failure(result: TestResult) -> str:
    """Format a test failure outcome and traceback tail for a prompt."""
    return (
        f"outcome: {result.outcome}\n"
        f"exception: {result.exc_type or '(none)'}\n"
        f"message: {result.message or '(none)'}\n"
        f"traceback:\n{result.traceback_tail or '(none)'}"
    )
