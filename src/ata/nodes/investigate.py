"""investigate: tool-calling investigator agent subgraph (Phase 4).

Replaces the fixed one-call failure analysis when ``agents.investigate.mode == "agent"``.
The investigator inspects the repository with read-only ``RepoIndex`` tools and runs
short Python probes in the sandbox, bounded by ``max_steps``, ``max_tokens``,
``max_probes``, and ``tool_result_max_bytes``. Its private chat history stays in
``AgentLoopState`` and is written to disk as a transcript; only the structured finding,
``AgentRunRecord``, and token usage enter ``AgentState``.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ata.nodes.agent_loop import run_agent_loop, write_agent_transcript
from ata.schemas import (
    AgentRunRecord,
    ErrorRecord,
    Evidence,
    FailureAnalysis,
    RoleUsage,
    TargetRef,
)
from ata.state import RunContext
from ata.tools.probe import ProbeRecord, make_probe_tool
from ata.tools.repo import make_repo_tools

FINALIZE_PROMPT = (
    "Investigation complete. Return the final structured FailureAnalysis based only on "
    "the source files, repository evidence, developer note, and probe outputs you observed. "
    "Copy any evidence quotes verbatim from the data blocks you read."
)


@dataclass(frozen=True)
class InvestigationOutcome:
    """Result returned by one investigator agent run."""

    analysis: FailureAnalysis | None
    probe_evidence: tuple[Evidence, ...]
    probe_outputs: tuple[str, ...]
    record: AgentRunRecord
    usage: RoleUsage
    errors: tuple[ErrorRecord, ...]


async def run_investigator_agent(
    *,
    signature: str,
    target: TargetRef,
    test_ids: Sequence[str],
    image: str | None,
    system: str,
    user: str,
    ctx: RunContext,
) -> InvestigationOutcome:
    """Run the bounded tool-calling investigator subgraph for one failure cluster."""
    cfg = ctx.settings.agents.investigate
    max_probes = cfg.max_probes
    tool_max_bytes = ctx.settings.agents.tool_result_max_bytes

    probe_records: list[ProbeRecord] = []
    tools = [
        *make_repo_tools(ctx.repo_index, token=ctx.data_token, max_bytes=tool_max_bytes),
        make_probe_tool(
            ctx.sandbox,
            image=image,
            timeout_s=ctx.settings.sandbox.probe_timeout_s,
            token=ctx.data_token,
            max_bytes=tool_max_bytes,
            records=probe_records,
        ),
    ]

    def before_tool_call(name: str, _args: dict[str, Any]) -> str | None:
        if name == "run_probe" and len(probe_records) >= max_probes:
            return (
                f"Probe limit reached (max_probes={max_probes}). "
                "Do not call run_probe again; finish your analysis with the "
                "evidence you have."
            )
        return None

    outcome = await run_agent_loop(
        role="investigator",
        schema=FailureAnalysis,
        tools=tools,
        system=system,
        user=user,
        finalize_prompt=FINALIZE_PROMPT,
        max_steps=cfg.max_steps,
        max_tokens=cfg.max_tokens,
        tool_max_bytes=tool_max_bytes,
        ctx=ctx,
        error_node="analyze_failure",
        before_tool_call=before_tool_call,
        probe_count_fn=lambda: len(probe_records),
    )

    probes_executed = [
        {
            "code": p.code,
            "exit_code": p.exit_code,
            "timed_out": p.timed_out,
            "stdout_tail": p.stdout_tail,
            "stderr_tail": p.stderr_tail,
        }
        for p in probe_records
    ]
    transcript_path = await asyncio.to_thread(
        write_agent_transcript,
        ctx.artifacts_dir,
        role="investigator",
        key=signature,
        metadata={"signature": signature, "target": target.display, "test_ids": list(test_ids)},
        steps=outcome.steps,
        tokens=outcome.tokens,
        probes=outcome.probes,
        stopped_by=outcome.stopped_by,
        messages=outcome.messages,
        output_key="analysis",
        output=outcome.result,
        extra={"probes_executed": probes_executed},
    )
    record = AgentRunRecord(
        role="investigator",
        steps=outcome.steps,
        tokens=outcome.tokens,
        probes=outcome.probes,
        stopped_by=outcome.stopped_by,
        transcript_path=str(transcript_path),
    )
    probe_outputs = tuple(
        "\n".join(filter(None, [p.evidence_text, p.stdout_tail, p.stderr_tail]))
        for p in probe_records
    )
    probe_evidence = tuple(
        Evidence(
            kind="probe",
            file=None,
            line_start=None,
            line_end=None,
            quote=p.evidence_text,
            grounded=False,
        )
        for p in probe_records
    )
    return InvestigationOutcome(
        analysis=outcome.result,
        probe_evidence=probe_evidence,
        probe_outputs=probe_outputs,
        record=record,
        usage=outcome.usage,
        errors=outcome.errors,
    )
