"""report: write the report and the runnable test files. Always the last step."""

import asyncio
from datetime import UTC, datetime
from typing import Any

from langgraph.runtime import Runtime

from ata.reporting.render import build_report, write_report
from ata.state import AgentState, RunContext


async def report(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    run_dir = runtime.context.artifacts_dir
    document = build_report(
        state,
        run_id=run_dir.name,
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    )
    # File writes are blocking, so they run in a thread and the event loop stays free.
    await asyncio.to_thread(write_report, document, state, run_dir)
    return {}
