"""Shared bounded tool-calling subgraph used by the explorer and investigator agents.

Each agent runs inside a private ``AgentLoopState`` (``agent -> tools -> agent`` until
the model stops calling tools, hits ``max_steps``, or hits ``max_tokens``), then asks
for a final structured output once the model stops calling tools on its own.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from ata.llm import StructuredOutputError, call_structured_messages, is_output_parse_error, usage_of
from ata.models import model_tag
from ata.schemas import ErrorRecord, RoleUsage, StoppedBy
from ata.settings import Role
from ata.state import AgentLoopState, RunContext


@dataclass(frozen=True)
class AgentLoopOutcome[T: BaseModel]:
    """Result returned by one bounded tool-calling agent run."""

    result: T | None
    steps: int
    tokens: int
    probes: int
    stopped_by: StoppedBy
    messages: tuple[BaseMessage, ...]
    usage: RoleUsage
    errors: tuple[ErrorRecord, ...]


async def run_agent_loop[T: BaseModel](
    *,
    role: Role,
    schema: type[T],
    tools: Sequence[BaseTool],
    system: str,
    user: str,
    finalize_prompt: str,
    max_steps: int,
    max_tokens: int,
    tool_max_bytes: int,
    ctx: RunContext,
    error_node: str,
    before_tool_call: Callable[[str, dict[str, Any]], str | None] | None = None,
    after_tool_call: Callable[[str, dict[str, Any], str], None] | None = None,
    probe_count_fn: Callable[[], int] | None = None,
) -> AgentLoopOutcome[T]:
    """Run a bounded ``AgentLoopState`` subgraph and parse its final structured output."""
    spec = ctx.models.spec(role)
    tools_by_name = {tool.name: tool for tool in tools}
    bound_runnable = cast(
        Runnable[Sequence[BaseMessage], AIMessage],
        ctx.models.get(role).bind_tools(tools),
    )

    usages: list[RoleUsage] = []
    errors: list[ErrorRecord] = []
    initial_messages: list[AnyMessage] = [SystemMessage(system), HumanMessage(user)]
    tracker: dict[str, Any] = {
        "messages": list(initial_messages),
        "steps": 0,
        "tokens": 0,
        "probes": 0,
        "stopped_by": None,
    }

    async def agent_node(state: AgentLoopState) -> dict[str, Any]:
        step = state["steps"] + 1
        config: RunnableConfig = {
            "run_name": f"{role}:step{step}",
            "tags": [f"role:{role}", model_tag(spec)],
            "metadata": {
                "ata_role": role,
                "ata_provider": spec.provider,
                "ata_model": spec.model,
            },
        }
        try:
            reply = await bound_runnable.ainvoke(state["messages"], config=config)
        except Exception as exc:
            if not is_output_parse_error(exc):
                raise
            retry_messages = [
                *state["messages"],
                HumanMessage(
                    "Your previous response could not be parsed by the tool-calling API. "
                    "Either invoke one tool using its exact parameter names or reply with a "
                    "brief plain-text summary."
                ),
            ]
            reply = await bound_runnable.ainvoke(retry_messages, config=config)
        call_usage = usage_of(reply)
        usages.append(call_usage)
        new_tokens = state["tokens"] + call_usage.total_tokens
        has_tools = bool(reply.tool_calls)

        stopped_by: StoppedBy | None = None
        if new_tokens >= max_tokens:
            stopped_by = "token_cap"
        elif not has_tools:
            stopped_by = "model"
        elif step >= max_steps:
            stopped_by = "step_cap"

        tracker["messages"] = [*state["messages"], reply]
        tracker["steps"] = step
        tracker["tokens"] = new_tokens
        tracker["stopped_by"] = stopped_by
        return {
            "messages": [reply],
            "steps": step,
            "tokens": new_tokens,
            "stopped_by": stopped_by,
        }

    async def tools_node(state: AgentLoopState) -> dict[str, Any]:
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        outputs: list[ToolMessage] = []
        for call in tool_calls:
            name = str(call.get("name", ""))
            call_id = str(call.get("id") or name)
            args = dict(call.get("args") or {})
            if before_tool_call is not None:
                blocked = before_tool_call(name, args)
                if blocked is not None:
                    outputs.append(ToolMessage(content=blocked, tool_call_id=call_id, name=name))
                    continue
            selected = tools_by_name.get(name)
            if selected is None:
                outputs.append(
                    ToolMessage(
                        content=f"Unknown tool {name!r}.",
                        tool_call_id=call_id,
                        name=name,
                    )
                )
                continue
            try:
                raw_output = await selected.ainvoke(args)
                content = str(raw_output)
                if after_tool_call is not None:
                    after_tool_call(name, args, content)
            except Exception as exc:
                content = f"Tool {name} error ({type(exc).__name__}): {exc}"
            outputs.append(ToolMessage(content=content, tool_call_id=call_id, name=name))

        if state["steps"] >= max_steps - 1 and outputs:
            notice = (
                f"{outputs[-1].content}\n"
                "[Step limit notice: you have 1 step left. "
                "Do not call more tools; state your final conclusion now.]"
            )
            if len(notice.encode("utf-8")) <= tool_max_bytes:
                outputs[-1] = ToolMessage(
                    content=notice,
                    tool_call_id=outputs[-1].tool_call_id,
                    name=outputs[-1].name,
                )

        probes = probe_count_fn() if probe_count_fn is not None else state["probes"]
        tracker["messages"] = [*state["messages"], *outputs]
        tracker["probes"] = probes
        return {"messages": outputs, "probes": probes}

    async def finalize_node(state: AgentLoopState) -> dict[str, Any]:
        finalize_messages = [*state["messages"], HumanMessage(finalize_prompt)]
        try:
            structured = await call_structured_messages(ctx.models, role, schema, finalize_messages)
        except StructuredOutputError as exc:
            usages.append(exc.usage)
            new_tokens = state["tokens"] + exc.usage.total_tokens
            tracker["tokens"] = new_tokens
            errors.append(_error(error_node, exc))
            return {"tokens": new_tokens, "result": None}
        except Exception as exc:
            errors.append(_error(error_node, exc))
            return {"result": None}

        usages.append(structured.usage)
        new_tokens = state["tokens"] + structured.usage.total_tokens
        tracker["tokens"] = new_tokens
        return {"tokens": new_tokens, "result": structured.value}

    def route_after_agent(state: AgentLoopState) -> str:
        stopped_by = state["stopped_by"]
        if stopped_by is None:
            return "tools"
        if stopped_by == "model":
            return "finalize"
        return END

    builder = StateGraph(AgentLoopState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("finalize", finalize_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["tools", "finalize", END])
    builder.add_edge("tools", "agent")
    builder.add_edge("finalize", END)
    subgraph = builder.compile()

    initial_state = AgentLoopState(
        messages=initial_messages,
        steps=0,
        tokens=0,
        probes=0,
        stopped_by=None,
        result=None,
    )
    parsed_result: T | None = None
    try:
        final_state = cast(
            AgentLoopState,
            await subgraph.ainvoke(
                initial_state,
                config={"recursion_limit": max(15, 2 * max_steps + 5)},
            ),
        )
        tracker["messages"] = list(final_state["messages"])
        tracker["steps"] = final_state["steps"]
        tracker["tokens"] = final_state["tokens"]
        tracker["probes"] = final_state["probes"]
        tracker["stopped_by"] = final_state["stopped_by"]
        if isinstance(final_state["result"], schema):
            parsed_result = final_state["result"]
    except Exception as exc:
        errors.append(_error(error_node, exc))

    stopped_by_final: StoppedBy = tracker["stopped_by"] or "model"
    return AgentLoopOutcome(
        result=parsed_result,
        steps=tracker["steps"],
        tokens=tracker["tokens"],
        probes=tracker["probes"],
        stopped_by=stopped_by_final,
        messages=tuple(tracker["messages"]),
        usage=sum(usages, RoleUsage()),
        errors=tuple(errors),
    )


def write_agent_transcript(
    artifacts_dir: Path,
    *,
    role: Role,
    key: str,
    metadata: Mapping[str, Any],
    steps: int,
    tokens: int,
    probes: int,
    stopped_by: StoppedBy,
    messages: Sequence[BaseMessage],
    output_key: str,
    output: BaseModel | None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Persist one agent run's full chat transcript under ``artifacts_dir/transcripts/``."""
    directory = artifacts_dir / "transcripts"
    directory.mkdir(parents=True, exist_ok=True)
    slug = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    path = directory / f"{role}-{slug}.json"
    if path.exists():
        # Avoid overwriting an earlier pass if the same target/signature runs again.
        index = 2
        while (candidate := directory / f"{role}-{slug}-{index}.json").exists():
            index += 1
        path = candidate
    payload: dict[str, Any] = {
        "role": role,
        **metadata,
        "steps": steps,
        "tokens": tokens,
        "probes": probes,
        "stopped_by": stopped_by,
        **(dict(extra) if extra else {}),
        "messages": [serialise_message(message) for message in messages],
        output_key: output.model_dump(mode="json") if output is not None else None,
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def serialise_message(message: BaseMessage) -> dict[str, Any]:
    """Convert a LangChain message into a JSON-serialisable dictionary."""
    entry: dict[str, Any] = {"type": message.type, "content": message.content}
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        entry["tool_calls"] = list(tool_calls)
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        entry["tool_call_id"] = tool_call_id
    name = getattr(message, "name", None)
    if name:
        entry["name"] = name
    usage = getattr(message, "usage_metadata", None)
    if usage:
        entry["usage_metadata"] = dict(usage)
    return entry


def _error(node: str, exc: Exception) -> ErrorRecord:
    return ErrorRecord(node=node, error_type=type(exc).__name__, message=str(exc)[:1000])
