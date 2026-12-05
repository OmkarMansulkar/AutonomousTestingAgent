"""explore: infer intended behaviour from repository context.

Dispatches between two modes configured by ``agents.explore.mode``:

* ``fixed`` (baseline): rule-based ``seed_context`` followed by one structured call.
* ``agent`` (Phase 7): bounded tool-calling explorer agent using read-only ``RepoIndex``
  tools (``make_repo_tools``) alongside ``prompts/explorer/agent.md``.

In both modes the output is a ``BehaviorSpec`` whose claims are grounded against the
repository: ungrounded quotes count for nothing and claim strength is derived by code.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langgraph.runtime import Runtime

from ata.llm import call_structured
from ata.nodes.agent_loop import run_agent_loop, write_agent_transcript
from ata.prompts import render, wrap_data
from ata.repo.context import ContextBlock, build_context_pack, render_context, seed_context
from ata.repo.grounding import ground_evidence
from ata.repo.index import RepoAccessError, RepoIndex
from ata.schemas import (
    AgentRunRecord,
    BehaviorSpec,
    Claim,
    ClaimDraft,
    ContextPack,
    ErrorRecord,
    Evidence,
    ExploreOutput,
    RoleUsage,
    SourceRef,
    TargetRef,
    derive_strength,
)
from ata.state import AgentState, RunContext
from ata.tools.repo import make_repo_tools

MAX_CLAIMS = 12
MAX_CONTEXT_CHARS = 60_000
DEFAULT_CONTEXT_CHARS = 24_000
CONTEXT_SHARE = 0.4  # of the model's context window, at roughly four characters a token

FINALIZE_PROMPT = (
    "Exploration complete. Return the final structured ExploreOutput based only on "
    "the source files, repository evidence, and developer note you observed. "
    "Copy every evidence quote verbatim from the data blocks you read."
)


@dataclass(frozen=True)
class ExplorerOutcome:
    """Result returned by one explorer agent run."""

    output: ExploreOutput | None
    context_pack: ContextPack
    record: AgentRunRecord
    usage: RoleUsage
    errors: tuple[ErrorRecord, ...]


async def explore(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    if ctx.settings.agents.explore.mode == "agent":
        return await _explore_with_agent(state, ctx)
    return await _explore_fixed(state, ctx)


async def _explore_fixed(state: AgentState, ctx: RunContext) -> dict[str, Any]:
    target = state["target"]
    note = state["user_context"]

    blocks = seed_context(ctx.repo_index, target, max_chars=context_budget(ctx))
    prompt = ctx.prompts.load("explorer", ctx.models.spec("explorer"))
    answer = await call_structured(
        ctx.models,
        "explorer",
        ExploreOutput,
        system=prompt.render_system(token=ctx.data_token),
        user=prompt.render_user(
            target=target.display,
            context=render_context(blocks, token=ctx.data_token),
            developer_note=wrap_data(
                note or "(none given)", token=ctx.data_token, label="developer_note"
            ),
        ),
    )

    claims = _build_claims(ctx.repo_index, answer.value.claims, user_context=note)
    pack = build_context_pack(blocks)
    spec = BehaviorSpec(
        summary=answer.value.summary,
        claims=claims,
        open_questions=tuple(answer.value.open_questions),
        context_refs=pack.refs,
        flagged_text=tuple(answer.value.flagged_text),
    )
    return {"spec": spec, "context_pack": pack, "usage": {"explorer": answer.usage}}


async def _explore_with_agent(state: AgentState, ctx: RunContext) -> dict[str, Any]:
    target = state["target"]
    note = state["user_context"]
    if target.file is None or target.line_start is None or target.line_end is None:
        raise ValueError(f"target {target.display} has not been located in the repository")

    cfg = ctx.settings.agents.explore
    model_spec = ctx.models.spec("explorer")
    prompt = ctx.prompts.load("explorer", model_spec)
    agent_template, _ = ctx.prompts.load_file("explorer", model_spec, "agent.md")

    base_system = prompt.render_system(token=ctx.data_token)
    agent_instructions = render(
        agent_template,
        token=ctx.data_token,
        max_steps=str(cfg.max_steps),
    )
    system = f"{base_system}\n\n{agent_instructions}"

    target_span = ctx.repo_index.read_file(target.file, target.line_start, target.line_end)
    user = prompt.render_user(
        target=target.display,
        context=render_context([ContextBlock("target", target_span)], token=ctx.data_token),
        developer_note=wrap_data(
            note or "(none given)", token=ctx.data_token, label="developer_note"
        ),
    )

    outcome = await run_explorer_agent(
        target=target,
        target_span_chars=len(target_span.text),
        system=system,
        user=user,
        ctx=ctx,
    )

    errors = list(outcome.errors)
    if outcome.output is not None:
        claims = _build_claims(ctx.repo_index, outcome.output.claims, user_context=note)
        spec = BehaviorSpec(
            summary=outcome.output.summary,
            claims=claims,
            open_questions=tuple(outcome.output.open_questions),
            context_refs=outcome.context_pack.refs,
            flagged_text=tuple(outcome.output.flagged_text),
        )
    else:
        if outcome.record.stopped_by == "step_cap":
            reason = (
                f"Exploration stopped at the step limit ({outcome.record.steps} steps) "
                "before producing a specification."
            )
        elif outcome.record.stopped_by == "token_cap":
            reason = (
                f"Exploration stopped at the token limit ({outcome.record.tokens:,} tokens) "
                "before producing a specification."
            )
        else:
            reason = "Exploration could not produce a specification automatically."
        spec = BehaviorSpec(
            summary=reason,
            claims=(),
            open_questions=(),
            context_refs=outcome.context_pack.refs,
            flagged_text=(),
        )
        if outcome.record.stopped_by in ("step_cap", "token_cap") and not errors:
            errors.append(
                ErrorRecord(node="explore", error_type=outcome.record.stopped_by, message=reason)
            )

    update: dict[str, Any] = {
        "spec": spec,
        "context_pack": outcome.context_pack,
        "agent_runs": [outcome.record],
    }
    if outcome.usage.calls:
        update["usage"] = {"explorer": outcome.usage}
    if errors:
        update["errors"] = errors
    return update


async def run_explorer_agent(
    *,
    target: TargetRef,
    target_span_chars: int,
    system: str,
    user: str,
    ctx: RunContext,
) -> ExplorerOutcome:
    """Run the bounded tool-calling explorer subgraph for one target."""
    assert target.file is not None and target.line_start is not None and target.line_end is not None
    cfg = ctx.settings.agents.explore
    tool_max_bytes = ctx.settings.agents.tool_result_max_bytes
    tools = make_repo_tools(ctx.repo_index, token=ctx.data_token, max_bytes=tool_max_bytes)

    refs: list[SourceRef] = [
        SourceRef(
            file=target.file,
            line_start=target.line_start,
            line_end=target.line_end,
            reason="target",
        )
    ]
    seen_refs: set[tuple[str, int, int]] = {(target.file, target.line_start, target.line_end)}
    total_chars = target_span_chars

    def record_ref(file: str, line_start: int, line_end: int, text_len: int, reason: str) -> None:
        nonlocal total_chars
        key = (file, line_start, line_end)
        if key in seen_refs:
            return
        seen_refs.add(key)
        refs.append(SourceRef(file=file, line_start=line_start, line_end=line_end, reason=reason))
        total_chars += min(text_len, tool_max_bytes)

    def after_tool_call(name: str, args: dict[str, Any], content: str) -> None:
        if not content.startswith("<data-"):
            return
        if name == "read_file":
            path = args.get("path")
            start = args.get("start", 1)
            end = args.get("end")
            if (
                isinstance(path, str)
                and isinstance(start, int)
                and not isinstance(start, bool)
                and (end is None or (isinstance(end, int) and not isinstance(end, bool)))
            ):
                try:
                    span = ctx.repo_index.read_file(path, start, end)
                except RepoAccessError:
                    return
                record_ref(span.file, span.line_start, span.line_end, len(span.text), "read_file")
        elif name == "find_definition":
            symbol = args.get("symbol")
            if isinstance(symbol, str):
                for span in ctx.repo_index.find_definition(symbol):
                    record_ref(
                        span.file, span.line_start, span.line_end, len(span.text), "find_definition"
                    )

    outcome = await run_agent_loop(
        role="explorer",
        schema=ExploreOutput,
        tools=tools,
        system=system,
        user=user,
        finalize_prompt=FINALIZE_PROMPT,
        max_steps=cfg.max_steps,
        max_tokens=cfg.max_tokens,
        tool_max_bytes=tool_max_bytes,
        ctx=ctx,
        error_node="explore",
        after_tool_call=after_tool_call,
    )

    transcript_path = await asyncio.to_thread(
        write_agent_transcript,
        ctx.artifacts_dir,
        role="explorer",
        key=target.display,
        metadata={"target": target.display},
        steps=outcome.steps,
        tokens=outcome.tokens,
        probes=0,
        stopped_by=outcome.stopped_by,
        messages=outcome.messages,
        output_key="output",
        output=outcome.result,
    )
    record = AgentRunRecord(
        role="explorer",
        steps=outcome.steps,
        tokens=outcome.tokens,
        probes=0,
        stopped_by=outcome.stopped_by,
        transcript_path=str(transcript_path),
    )
    pack = ContextPack(refs=tuple(refs), token_estimate=total_chars // 4)
    return ExplorerOutcome(
        output=outcome.result,
        context_pack=pack,
        record=record,
        usage=outcome.usage,
        errors=outcome.errors,
    )


def _build_claims(
    index: RepoIndex, drafts: Sequence[ClaimDraft], *, user_context: str | None
) -> tuple[Claim, ...]:
    claims: list[Claim] = []
    for number, draft in enumerate(drafts[:MAX_CLAIMS], start=1):
        proposed = [Evidence(**item.model_dump()) for item in draft.evidence]
        evidence = ground_evidence(index, proposed, user_context=user_context)
        claims.append(
            Claim(
                id=f"c{number}",
                kind=draft.kind,
                statement=draft.statement,
                evidence=evidence,
                strength=derive_strength(evidence),
            )
        )
    return tuple(claims)


def context_budget(ctx: RunContext) -> int:
    """How many characters of repository text to show the explorer."""
    window = ctx.models.spec("explorer").context_window
    if window is None:
        return DEFAULT_CONTEXT_CHARS
    return min(MAX_CONTEXT_CHARS, int(window * 4 * CONTEXT_SHARE))
