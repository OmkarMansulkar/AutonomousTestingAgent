"""run_tests: run the generated tests in the sandbox and read the results."""

from typing import Any

from langgraph.runtime import Runtime

from ata.sandbox.results import generated_file_name, parse_coverage, parse_junit
from ata.schemas import ErrorRecord
from ata.state import AgentState, RunContext


async def run_tests(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    env = state["env"]
    target = state["target"]
    pending = {
        test_id: test for test_id, test in state["tests"].items() if test_id not in state["results"]
    }
    if env is None or not pending:
        return {}

    # Run all non-timeout tests generated so far so coverage reflects the cumulative
    # suite across iterations, while recording results only for the new pending tests.
    suite = {
        test_id: test
        for test_id, test in state["tests"].items()
        if test_id in pending or state["results"][test_id].exc_type != "Timeout"
    }
    run = await ctx.sandbox.run_pytest(
        env.image,
        test_files={generated_file_name(test_id): test.code for test_id, test in suite.items()},
        coverage_module=target.module.split(".")[0],
    )
    results = parse_junit(run.junit_xml, pending, tail_bytes=ctx.settings.sandbox.log_tail_bytes)
    update: dict[str, Any] = {
        "results": {
            test_id: result.model_copy(update={"log_path": run.log_path})
            for test_id, result in results.items()
            if test_id in pending
        }
    }
    if target.file and target.line_start and target.line_end:
        coverage = parse_coverage(
            run.coverage_json,
            file=target.file,
            line_start=target.line_start,
            line_end=target.line_end,
        )
        if coverage is not None:
            update["coverage"] = coverage
    if run.timed_out:
        update["errors"] = [
            ErrorRecord(
                node="run_tests",
                error_type="timeout",
                message="The test run hit the container time limit; "
                "unfinished tests have no result.",
            )
        ]
    return update
