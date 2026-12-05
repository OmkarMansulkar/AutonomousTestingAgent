"""The workflow as a graph.

Each pass runs in order::

    prepare_env -> explore -> generate_tests -> run_tests -> analyze_failure (one per
    distinct failure, in parallel) -> verify (all real_bug candidates, concurrently)
    -> assess -> (generate_tests | report)

When ``assess`` finds remaining coverage gaps within the run's budgets, it loops back to
``generate_tests``; otherwise it routes to ``report``. Three things can shorten a pass,
and all of them still end at ``report``: the target cannot be built or imported, no new
tests were generated, or a step fails after its retries.
"""

from typing import Any

from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command, RetryPolicy, Send

from ata.nodes.analyze import FailureCase, analyze_failure
from ata.nodes.assess import assess
from ata.nodes.explore import explore
from ata.nodes.generate_tests import generate_tests
from ata.nodes.prepare_env import prepare_env
from ata.nodes.report import report
from ata.nodes.run_tests import run_tests
from ata.nodes.verify import verify
from ata.sandbox.docker import SandboxError
from ata.schemas import ErrorRecord
from ata.settings import Settings
from ata.state import AgentState, RunContext
from ata.triage.signature import cluster_failures

# The most graph steps one run may take. One pass needs up to seven steps and each
# subsequent iteration needs up to five; LangGraph's default is higher, and a bounded
# limit stops a runaway loop before it spends tokens.
RECURSION_LIMIT = 40


def recursion_limit(settings: Settings) -> int:
    """Step cap sized to the configured iteration budget."""
    return max(RECURSION_LIMIT, 6 * settings.budgets.max_iterations + 10)


AgentGraph = CompiledStateGraph[AgentState, RunContext, AgentState, AgentState]


def build_graph(settings: Settings, *, checkpointer: Checkpointer = None) -> AgentGraph:
    """Assemble and compile the workflow.

    Settings are needed at build time because each sandbox node's time limit is part
    of how the node is registered. Pass ``checkpointer`` to persist state after every
    superstep so interrupted runs can be resumed.
    """
    sandbox = settings.sandbox
    # A sandbox node is retried only when the sandbox itself failed (Docker unreachable,
    # an unreadable result), never because tests failed: that is a normal result.
    sandbox_retry = RetryPolicy(max_attempts=3, initial_interval=1.0, retry_on=SandboxError)

    builder = StateGraph(AgentState, context_schema=RunContext)
    builder.add_node(
        "prepare_env",
        prepare_env,
        retry_policy=sandbox_retry,
        timeout=2 * sandbox.build_timeout_s + sandbox.probe_timeout_s + 60,
        error_handler=on_node_error,
    )
    builder.add_node("explore", explore, error_handler=on_node_error)
    builder.add_node("generate_tests", generate_tests, error_handler=on_node_error)
    builder.add_node(
        "run_tests",
        run_tests,
        retry_policy=sandbox_retry,
        timeout=sandbox.test_timeout_s + 60,
        error_handler=on_node_error,
    )
    builder.add_node("analyze_failure", analyze_failure)
    builder.add_node("verify", verify, error_handler=on_node_error)
    builder.add_node("assess", assess, error_handler=on_node_error)
    # `report` has no error handler on purpose: the handler routes to `report`, and a
    # failing report must surface as an error instead of calling itself again.
    builder.add_node("report", report)

    builder.add_edge(START, "prepare_env")
    builder.add_conditional_edges("prepare_env", _after_prepare, ["explore", "report"])
    builder.add_edge("explore", "generate_tests")
    builder.add_conditional_edges("generate_tests", _after_generate, ["run_tests", "assess"])
    builder.add_conditional_edges(
        "run_tests", _plan_analysis(settings), ["analyze_failure", "assess"]
    )
    builder.add_edge("analyze_failure", "verify")
    builder.add_edge("verify", "assess")
    builder.add_conditional_edges("assess", _after_assess, ["generate_tests", "report"])
    builder.add_edge("report", END)
    return builder.compile(checkpointer=checkpointer)


async def on_node_error(state: AgentState, error: NodeError) -> Command[Any]:
    """Called when a node has failed and its retries are used up.

    Instead of ending the run with an exception, record what failed and go straight to
    the report, which then states how far the run got.
    """
    record = ErrorRecord(
        node=error.node, error_type=type(error.error).__name__, message=str(error.error)[:1000]
    )
    return Command(goto="report", update={"stop_reason": "node_failed", "errors": [record]})


def _after_prepare(state: AgentState) -> str:
    return "report" if state["stop_reason"] is not None else "explore"


def _after_generate(state: AgentState) -> str:
    return (
        "run_tests"
        if any(test_id not in state["results"] for test_id in state["tests"])
        else "assess"
    )


def _after_assess(state: AgentState) -> str:
    return "generate_tests" if state["stop_reason"] is None else "report"


def _plan_analysis(settings: Settings) -> Any:
    limit = settings.budgets.max_triage_per_iteration

    def plan(state: AgentState) -> list[Send] | str:
        """One analysis per distinct failure, up to the limit; none means go on.

        Returning ``Send`` objects from a routing function starts the named node once
        per object, each with its own input, all in the same step. Their results merge
        back into state through the reducers.
        """
        spec = state["spec"]
        claims = {claim.id: claim for claim in spec.claims} if spec else {}
        clusters = cluster_failures(state["tests"], state["results"])
        pending = [
            (signature, test_ids)
            for signature, test_ids in clusters.items()
            if signature not in state["findings"]
        ][:limit]
        if not pending:
            return "assess"
        env = state["env"]
        image = env.image if env is not None else None
        baseline_failures = env.baseline_failures if env is not None else ()
        return [
            Send(
                "analyze_failure",
                FailureCase(
                    signature=signature,
                    test=state["tests"][test_ids[0]],
                    result=state["results"][test_ids[0]],
                    claim=claims.get(state["tests"][test_ids[0]].claim_id),
                    test_ids=test_ids,
                    target=state["target"],
                    user_context=state["user_context"],
                    image=image,
                    baseline_failures=baseline_failures,
                ),
            )
            for signature, test_ids in pending
        ]

    return plan
