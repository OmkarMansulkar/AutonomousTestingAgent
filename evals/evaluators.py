"""Deterministic LangSmith evaluators for the seeded evaluation cases.

No LLM judges are used here. Bug detection and false reports are determined by running
the agent's reported failing tests against the fixed reference code; groundedness,
clean completion, token spend, and runtime come straight from stored run state.
"""

from collections.abc import Sequence
from typing import Any

from langsmith.evaluation import EvaluationResult, EvaluationResults
from langsmith.schemas import Example, Run


def evaluate_bug_detection(run: Run, example: Example | None = None) -> EvaluationResults:
    """Score seeded bug detection and absence of false bug reports for one case."""
    outputs = run.outputs or {}
    ref = (example.outputs if example else None) or {}
    has_bug = bool(ref.get("has_bug", outputs.get("has_bug", False)))
    found = bool(outputs.get("found", False))
    false_reports = int(outputs.get("false_reports", 0))
    confirmed = list(outputs.get("confirmed_test_ids", ()))

    results: list[EvaluationResult] = []
    if has_bug:
        results.append(
            EvaluationResult(
                key="bug_found",
                score=1.0 if found else 0.0,
                comment=(
                    f"confirmed by {', '.join(confirmed)}"
                    if found
                    else "seeded bug was not confirmed on fixed code"
                ),
            )
        )
    results.append(
        EvaluationResult(
            key="no_false_reports",
            score=1.0 if false_reports == 0 else 0.0,
            comment=(
                "no false bug reports"
                if false_reports == 0
                else f"{false_reports} bug report(s) failed on fixed code"
            ),
        )
    )
    results.append(EvaluationResult(key="false_reports", score=false_reports))
    return {"results": results}


def evaluate_groundedness(run: Run, example: Example | None = None) -> EvaluationResult:
    """Fraction of reported ``real_bug`` findings backed by grounded evidence."""
    outputs = run.outputs or {}
    bugs_count = int(outputs.get("bugs_count", 0))
    grounded_bugs = int(outputs.get("grounded_bugs", 0))
    if bugs_count == 0:
        return EvaluationResult(
            key="grounded_evidence",
            score=1.0,
            comment="no bug reports emitted",
        )
    score = round(grounded_bugs / bugs_count, 3)
    return EvaluationResult(
        key="grounded_evidence",
        score=score,
        comment=f"{grounded_bugs}/{bugs_count} bug report(s) carry grounded evidence",
    )


def evaluate_efficiency(run: Run, example: Example | None = None) -> EvaluationResults:
    """Record clean completion, token spend, generated tests, and runtime."""
    outputs = run.outputs or {}
    stop_reason = outputs.get("stop_reason")
    clean = stop_reason not in ("env_failure", "node_failed", None)
    return {
        "results": [
            EvaluationResult(
                key="clean_stop",
                score=1.0 if clean else 0.0,
                comment=f"stop_reason={stop_reason}",
            ),
            EvaluationResult(key="total_tokens", score=int(outputs.get("total_tokens", 0))),
            EvaluationResult(key="tests_generated", score=int(outputs.get("tests_generated", 0))),
            EvaluationResult(key="iterations", score=int(outputs.get("iterations", 0))),
            EvaluationResult(key="duration_s", score=float(outputs.get("seconds", 0.0))),
        ]
    }


def summarize_experiment(runs: Sequence[Run], examples: Sequence[Example]) -> EvaluationResults:
    """Aggregate case metrics into experiment-level summary scores."""
    buggy_total = 0
    buggy_found = 0
    clean_total = 0
    clean_passed = 0
    total_false_reports = 0
    total_bugs = 0
    total_grounded_bugs = 0
    tokens = 0
    duration_s = 0.0

    for run, example in zip(runs, examples, strict=True):
        outputs = run.outputs or {}
        ref = example.outputs or {}
        has_bug = bool(ref.get("has_bug", outputs.get("has_bug", False)))
        false_reports = int(outputs.get("false_reports", 0))
        total_false_reports += false_reports

        if has_bug:
            buggy_total += 1
            if outputs.get("found"):
                buggy_found += 1
        else:
            clean_total += 1
            if false_reports == 0:
                clean_passed += 1

        total_bugs += int(outputs.get("bugs_count", 0))
        total_grounded_bugs += int(outputs.get("grounded_bugs", 0))
        tokens += int(outputs.get("total_tokens", 0))
        duration_s += float(outputs.get("seconds", 0.0))

    results: list[EvaluationResult] = [
        EvaluationResult(
            key="seeded_bug_recall",
            score=round(buggy_found / buggy_total, 4) if buggy_total else 1.0,
            comment=f"{buggy_found}/{buggy_total} seeded bugs found",
        ),
        EvaluationResult(
            key="total_false_reports",
            score=total_false_reports,
        ),
        EvaluationResult(
            key="grounded_evidence_rate",
            score=round(total_grounded_bugs / total_bugs, 4) if total_bugs else 1.0,
            comment=(
                f"{total_grounded_bugs}/{total_bugs} bug reports grounded"
                if total_bugs
                else "no bug reports"
            ),
        ),
        EvaluationResult(key="total_tokens", score=tokens),
        EvaluationResult(key="total_duration_s", score=round(duration_s, 2)),
    ]
    if clean_total:
        results.insert(
            2,
            EvaluationResult(
                key="clean_case_pass_rate",
                score=round(clean_passed / clean_total, 4),
                comment=f"{clean_passed}/{clean_total} clean cases had zero false reports",
            ),
        )
    return {"results": results}


def default_evaluators() -> list[Any]:
    """Per-example evaluators used by Phase 2 experiment runs."""
    return [evaluate_bug_detection, evaluate_groundedness, evaluate_efficiency]


def default_summary_evaluators() -> list[Any]:
    """Summary evaluators used by Phase 2 experiment runs."""
    return [summarize_experiment]
