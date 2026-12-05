"""Run the agent on the seeded cases as a LangSmith experiment (or locally offline).

    python -m evals.run_cases                 # every case
    python -m evals.run_cases --case median_even --case clamp_clean
    python -m evals.run_cases --local         # force offline mode (no LangSmith upload)
    python -m evals.run_cases --sync-only     # sync the LangSmith dataset and exit

Each case under ``evals/dataset/cases/<id>/`` is a small module in two versions:
``buggy.py`` with one seeded bug and ``fixed.py`` without it (a correct case has only
``fixed.py``). The agent is shown one version, under a neutral file name, and never
sees the other, the case description or the witness test.

A reported bug is checked by running its failing test against the fixed version. If the
test passes there, the report is *confirmed*: the test fails on the buggy code and
passes on the correct code, so it found the seeded bug. If it still fails, the test
itself is wrong and the report is counted as false. No model judges anything here.
"""

import argparse
import asyncio
import sys
import tempfile
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client
from langsmith.evaluation import EvaluationResult, aevaluate

from ata.models import ModelRegistry
from ata.runner import RunResult, run_agent
from ata.sandbox.base import Sandbox
from ata.sandbox.docker import DockerSandbox
from ata.sandbox.results import generated_file_name, parse_junit
from ata.settings import Settings, SettingsError, load_settings
from ata.state import total_tokens
from ata.tracing import tracing_enabled
from evals.cases import CASES_DIR, Case, load_cases, materialise
from evals.evaluators import default_evaluators, default_summary_evaluators
from evals.langsmith_dataset import (
    DEFAULT_DATASET_NAME,
    OfflineLangSmithClient,
    langsmith_api_key_present,
    local_examples,
    sync_dataset,
)

__all__ = [
    "CASES_DIR",
    "Case",
    "CaseOutcome",
    "ExperimentRun",
    "format_table",
    "load_cases",
    "materialise",
    "outcome_to_eval_output",
    "passes_on_fixed",
    "run_case",
    "run_experiment",
]


@dataclass(frozen=True)
class CaseOutcome:
    case: Case
    result: RunResult
    reported: tuple[str, ...]
    """Ids of the tests behind every reported bug."""
    confirmed: tuple[str, ...]
    """Those that pass on the fixed version: they caught the seeded bug."""
    seconds: float

    @property
    def found(self) -> bool:
        return self.case.has_bug and bool(self.confirmed)

    @property
    def false_reports(self) -> int:
        """Bug reports whose every test still fails on correct code."""
        findings = [
            f for f in self.result.state["findings"].values() if f.classification == "real_bug"
        ]
        return len([f for f in findings if not set(f.test_ids) & set(self.confirmed)])


@dataclass(frozen=True)
class ExperimentRun:
    experiment_name: str
    dataset_name: str
    uploaded: bool
    outcomes: tuple[CaseOutcome, ...]
    summary_scores: dict[str, float]
    model_summary: dict[str, str]
    config_hash: str
    experiment_url: str | None = None


async def passes_on_fixed(
    case: Case, tests: Mapping[str, str], sandbox: Sandbox, work_dir: Path
) -> dict[str, bool]:
    """Run tests (id -> source) against the fixed version; True where a test passes."""
    if not tests:
        return {}
    build = await sandbox.build(materialise(case, "fixed", work_dir / f"{case.id}-fixed"))
    if not build.ok or build.image is None:
        raise RuntimeError(f"could not build the fixed version of {case.id}: {build.log_tail}")
    run = await sandbox.run_pytest(
        build.image, test_files={generated_file_name(i): code for i, code in tests.items()}
    )
    results = parse_junit(run.junit_xml, tests)
    return {test_id: results[test_id].outcome == "passed" for test_id in tests}


async def run_case(
    case: Case,
    settings: Settings,
    work_dir: Path,
    *,
    models: ModelRegistry | None = None,
    sandbox: Sandbox | None = None,
    tags: Sequence[str] = (),
) -> CaseOutcome:
    started = time.monotonic()
    repo = materialise(case, "under_test", work_dir / f"{case.id}-under-test")
    result = await run_agent(
        repo,
        f"{case.module}:{case.target}",
        settings=settings,
        models=models,
        sandbox=sandbox,
        tags=[f"case:{case.id}", "phase2-evals", *tags],
    )
    elapsed = time.monotonic() - started
    state = result.state
    reported = sorted(
        {
            test_id
            for finding in state["findings"].values()
            if finding.classification == "real_bug"
            for test_id in finding.test_ids
        }
    )
    checker = sandbox or DockerSandbox(settings.sandbox, artifacts_dir=result.run_dir)
    verdicts = await passes_on_fixed(
        case, {test_id: state["tests"][test_id].code for test_id in reported}, checker, work_dir
    )
    return CaseOutcome(
        case=case,
        result=result,
        reported=tuple(reported),
        confirmed=tuple(test_id for test_id in reported if verdicts[test_id]),
        seconds=elapsed,
    )


def outcome_to_eval_output(outcome: CaseOutcome) -> dict[str, Any]:
    """Serialise one ``CaseOutcome`` for LangSmith experiment evaluation."""
    state = outcome.result.state
    bug_findings = [
        finding for finding in state["findings"].values() if finding.classification == "real_bug"
    ]
    return {
        "case_id": outcome.case.id,
        "has_bug": outcome.case.has_bug,
        "run_id": outcome.result.run_id,
        "stop_reason": state["stop_reason"],
        "iterations": state["iteration"],
        "gaps_remaining": len(state["gaps"]),
        "reported_test_ids": list(outcome.reported),
        "confirmed_test_ids": list(outcome.confirmed),
        "found": outcome.found,
        "false_reports": outcome.false_reports,
        "bugs_count": len(bug_findings),
        "verified_bugs": sum(1 for finding in bug_findings if finding.verifier_agrees is True),
        "minimized_bugs": sum(1 for finding in bug_findings if finding.minimal_test is not None),
        "grounded_bugs": sum(
            1
            for finding in bug_findings
            if any(item.grounded and item.kind != "probe" for item in finding.evidence)
        ),
        "tests_generated": len(state["tests"]),
        "tests_run": len(state["results"]),
        "agent_runs": len(state["agent_runs"]),
        "agent_steps": sum(run.steps for run in state["agent_runs"]),
        "agent_probes": sum(run.probes for run in state["agent_runs"]),
        "total_tokens": total_tokens(state),
        "usage_by_role": {
            role: {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "calls": usage.calls,
            }
            for role, usage in state["usage"].items()
        },
        "seconds": round(outcome.seconds, 3),
        "report_markdown": str(outcome.result.report_markdown),
    }


async def run_experiment(
    cases: Sequence[Case],
    settings: Settings,
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    experiment_prefix: str | None = None,
    tags: Sequence[str] = (),
    models: ModelRegistry | None = None,
    sandbox: Sandbox | None = None,
    client: Client | None = None,
    local: bool = False,
    max_concurrency: int = 0,
    metadata: Mapping[str, Any] | None = None,
    work_dir: Path | None = None,
) -> ExperimentRun:
    """Run ``cases`` through ``langsmith.evaluation.aevaluate`` and score them."""
    cases_by_id = {case.id: case for case in cases}
    registry = models or ModelRegistry(settings.models)
    model_summary = registry.describe()
    default_spec = settings.models.default
    prefix = experiment_prefix or f"ata-{default_spec.provider}-{default_spec.model}"

    upload = not local and (client is not None or langsmith_api_key_present())
    if upload:
        ls_client = client or Client()
        all_cases = load_cases()
        sync_dataset(ls_client, all_cases, dataset_name=dataset_name)
        data: Any = [
            example
            for example in ls_client.list_examples(dataset_name=dataset_name)
            if (example.inputs or {}).get("case_id") in cases_by_id
        ]
    else:
        ls_client = OfflineLangSmithClient()
        data = local_examples(cases, dataset_name=dataset_name)

    exp_metadata: dict[str, Any] = {
        "ata_config_hash": settings.config_hash(),
        "explore_mode": settings.agents.explore.mode,
        "investigate_mode": settings.agents.investigate.mode,
        "models": model_summary,
        "dataset": dataset_name,
        **(dict(metadata) if metadata else {}),
    }

    outcomes_by_id: dict[str, CaseOutcome] = {}

    async def evaluate_with_root(root_dir: Path) -> ExperimentRun:
        async def target(inputs: dict[str, Any]) -> dict[str, Any]:
            case_id = str(inputs["case_id"])
            case = cases_by_id[case_id]
            outcome = await run_case(
                case,
                settings,
                root_dir,
                models=models,
                sandbox=sandbox,
                tags=tags,
            )
            outcomes_by_id[case_id] = outcome
            return outcome_to_eval_output(outcome)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*upload_results.*")
            results = await aevaluate(
                target,
                data=data,
                evaluators=default_evaluators(),
                summary_evaluators=default_summary_evaluators(),
                experiment_prefix=prefix,
                metadata=exp_metadata,
                max_concurrency=max_concurrency,
                client=ls_client,
                upload_results=upload,
            )

        summary_scores: dict[str, float] = {}
        raw_summary = getattr(results, "_summary_results", None) or {}
        for item in raw_summary.get("results", []):
            if isinstance(item, EvaluationResult) and isinstance(item.score, int | float):
                summary_scores[item.key] = float(item.score)

        experiment_url: str | None = None
        if upload:
            try:
                experiment_url = results.url
            except Exception:
                experiment_url = None

        ordered_outcomes = tuple(
            outcomes_by_id[case.id] for case in cases if case.id in outcomes_by_id
        )
        return ExperimentRun(
            experiment_name=results.experiment_name,
            dataset_name=dataset_name,
            uploaded=upload,
            outcomes=ordered_outcomes,
            summary_scores=summary_scores,
            model_summary=model_summary,
            config_hash=settings.config_hash(),
            experiment_url=experiment_url,
        )

    if work_dir is not None:
        return await evaluate_with_root(work_dir)
    with tempfile.TemporaryDirectory(prefix="ata-cases-") as tmp:
        return await evaluate_with_root(Path(tmp))


def format_table(outcomes: Sequence[CaseOutcome]) -> str:
    header = (
        f"{'case':<20} {'seeded':<7} {'bugs':>4} {'found':<6} "
        f"{'false':>5} {'iters':>5} {'tests':>5} {'tokens':>8} {'sec':>5}"
    )
    lines = [header, "-" * len(header)]
    for outcome in outcomes:
        state = outcome.result.state
        bugs = len([f for f in state["findings"].values() if f.classification == "real_bug"])
        found = "-" if not outcome.case.has_bug else "yes" if outcome.found else "NO"
        lines.append(
            f"{outcome.case.id:<20} {'yes' if outcome.case.has_bug else 'no':<7} {bugs:>4} "
            f"{found:<6} {outcome.false_reports:>5} {state['iteration']:>5} "
            f"{len(state['tests']):>5} {total_tokens(state):>8,} {outcome.seconds:>5.0f}"
        )
    seeded = [o for o in outcomes if o.case.has_bug]
    clean = [o for o in outcomes if not o.case.has_bug]
    lines += [
        "",
        f"Seeded bugs found: {len([o for o in seeded if o.found])} of {len(seeded)}",
        f"False reports: {sum(o.false_reports for o in outcomes)} "
        f"({len([o for o in clean if o.false_reports])} of {len(clean)} correct cases drew a report)",
        f"Tokens: {sum(total_tokens(o.result.state) for o in outcomes):,}",
        "",
        "Reports:",
        *[f"  {o.case.id}: {o.result.report_markdown}" for o in outcomes],
    ]
    return "\n".join(lines)


def format_experiment_summary(experiment: ExperimentRun) -> str:
    lines = [
        format_table(experiment.outcomes),
        "",
        f"Experiment: {experiment.experiment_name} "
        f"({'uploaded to LangSmith' if experiment.uploaded else 'local offline'})",
        f"Dataset:    {experiment.dataset_name}",
    ]
    if experiment.experiment_url:
        lines.append(f"URL:        {experiment.experiment_url}")
    if experiment.summary_scores:
        scores = ", ".join(f"{k}={v:g}" for k, v in sorted(experiment.summary_scores.items()))
        lines.append(f"Scores:     {scores}")
    return "\n".join(lines)


async def _main(arguments: argparse.Namespace, settings: Settings) -> int:
    cases = load_cases(arguments.case or ())
    if arguments.sync_only:
        if not langsmith_api_key_present():
            print(
                "LANGSMITH_API_KEY is not set; cannot sync dataset to LangSmith.",
                file=sys.stderr,
            )
            return 2
        sync = sync_dataset(Client(), load_cases(), dataset_name=arguments.dataset)
        print(
            f"Dataset '{sync.dataset_name}' ({sync.dataset_id}): "
            f"{sync.created} created, {sync.updated} updated, {sync.unchanged} unchanged."
        )
        return 0

    experiment = await run_experiment(
        cases,
        settings,
        dataset_name=arguments.dataset,
        experiment_prefix=arguments.experiment,
        local=arguments.local,
        max_concurrency=arguments.max_concurrency,
    )
    print()
    print(format_experiment_summary(experiment))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the agent on the seeded cases")
    parser.add_argument("--config", help="path to the YAML config (default: config/default.yaml)")
    parser.add_argument("--case", action="append", help="a case id; repeat for several")
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help=f"LangSmith dataset name (default: {DEFAULT_DATASET_NAME})",
    )
    parser.add_argument("--experiment", help="LangSmith experiment prefix")
    parser.add_argument(
        "--local",
        action="store_true",
        help="run offline without syncing or uploading results to LangSmith",
    )
    parser.add_argument(
        "--sync-only",
        action="store_true",
        help="sync the seeded cases to the LangSmith dataset and exit",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=0,
        help="max concurrent case evaluations (0 = sequential)",
    )
    arguments = parser.parse_args(argv)
    try:
        settings = load_settings(arguments.config)
    except SettingsError as exc:
        print(f"Configuration problem: {exc}", file=sys.stderr)
        return 2
    try:
        return asyncio.run(_main(arguments, settings))
    finally:
        if tracing_enabled():
            wait_for_all_tracers()


if __name__ == "__main__":
    sys.exit(main())
