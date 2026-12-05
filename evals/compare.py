"""Compare two or more models or configurations on the seeded evaluation cases.

    python -m evals.compare --variant config/default.yaml --variant config/groq.yaml
    python -m evals.compare --variant strong=openai:gpt-6.1-sol --variant mini=openai:gpt-6-luna
    python -m evals.compare --variant fixed=explore:fixed --variant agent=explore:agent
    python -m evals.compare --variant fixed=investigate:fixed --variant agent=investigate:agent
    python -m evals.compare --variant default=config/default.yaml --variant groq=config/groq.yaml --local

Each variant runs through the same LangSmith dataset and deterministic evaluators, so
recall, false-report rate, groundedness, probe usage, token spend, and runtime sit side by side.
"""

import argparse
import asyncio
import json
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client

from ata.models import ModelRegistry
from ata.sandbox.base import Sandbox
from ata.settings import (
    CONFIG_ENV_VAR,
    DEFAULT_CONFIG_PATH,
    Settings,
    SettingsError,
    load_settings,
)
from ata.state import total_tokens
from ata.tracing import tracing_enabled
from evals.cases import Case, load_cases
from evals.langsmith_dataset import DEFAULT_DATASET_NAME
from evals.run_cases import CaseOutcome, ExperimentRun, run_experiment


@dataclass(frozen=True)
class ModelVariant:
    """One candidate configuration or model override to compare."""

    label: str
    config_path: Path | None = None
    provider: str | None = None
    model: str | None = None
    overrides: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class VariantResult:
    variant: ModelVariant
    experiment: ExperimentRun
    explore_mode: str = "fixed"
    investigate_mode: str = "fixed"


@dataclass(frozen=True)
class ComparisonResult:
    dataset_name: str
    variants: tuple[VariantResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "variants": [
                {
                    "label": item.variant.label,
                    "explore_mode": item.explore_mode,
                    "investigate_mode": item.investigate_mode,
                    "experiment_name": item.experiment.experiment_name,
                    "experiment_url": item.experiment.experiment_url,
                    "uploaded": item.experiment.uploaded,
                    "config_hash": item.experiment.config_hash,
                    "models": item.experiment.model_summary,
                    "summary_scores": item.experiment.summary_scores,
                    "cases": [
                        {
                            "case_id": outcome.case.id,
                            "has_bug": outcome.case.has_bug,
                            "found": outcome.found,
                            "false_reports": outcome.false_reports,
                            "reported_test_ids": list(outcome.reported),
                            "confirmed_test_ids": list(outcome.confirmed),
                            "iterations": outcome.result.state["iteration"],
                            "agent_steps": sum(
                                run.steps for run in outcome.result.state["agent_runs"]
                            ),
                            "agent_probes": sum(
                                run.probes for run in outcome.result.state["agent_runs"]
                            ),
                            "tokens": total_tokens(outcome.result.state),
                            "seconds": round(outcome.seconds, 3),
                            "stop_reason": outcome.result.state["stop_reason"],
                        }
                        for outcome in item.experiment.outcomes
                    ],
                }
                for item in self.variants
            ],
        }


def parse_variant(spec: str) -> ModelVariant:
    """Parse a variant specification into a ``ModelVariant``.

    Accepted forms:
    * ``[label=]path/to/config.yaml`` (or ``.yml``)
    * ``[label=]explore:fixed`` or ``[label=]explore:agent``
    * ``[label=]investigate:fixed`` or ``[label=]investigate:agent``
    * ``[label=]provider:model`` (e.g. ``openai:gpt-5`` or ``ollama:llama3.1:8b``)
    * ``[label=]model_name`` (overrides ``models.default.model`` on the base config)
    """
    label: str | None = None
    target = spec.strip()
    if "=" in target:
        raw_label, _, rest = target.partition("=")
        label = raw_label.strip()
        target = rest.strip()
    if not target:
        raise ValueError(f"empty variant specification: {spec!r}")

    if target.endswith((".yaml", ".yml")) or Path(target).is_file():
        path = Path(target)
        return ModelVariant(label=label or path.stem, config_path=path)

    if target.startswith("explore:"):
        _, _, mode = target.partition(":")
        if mode not in ("fixed", "agent"):
            raise ValueError(f"invalid explore mode variant: {spec!r}")
        return ModelVariant(
            label=label or mode,
            overrides={"agents": {"explore": {"mode": mode}}},
        )

    if target.startswith("investigate:"):
        _, _, mode = target.partition(":")
        if mode not in ("fixed", "agent"):
            raise ValueError(f"invalid investigate mode variant: {spec!r}")
        return ModelVariant(
            label=label or mode,
            overrides={"agents": {"investigate": {"mode": mode}}},
        )

    if ":" in target and not re.match(r"^[A-Za-z]:[\\/]", target):
        provider, _, model = target.partition(":")
        if not provider or not model:
            raise ValueError(f"invalid provider:model variant: {spec!r}")
        return ModelVariant(
            label=label or f"{provider}:{model}",
            provider=provider,
            model=model,
            overrides={"models": {"default": {"provider": provider, "model": model}}},
        )

    return ModelVariant(
        label=label or target,
        model=target,
        overrides={"models": {"default": {"model": target}}},
    )


def resolve_variant_settings(
    variant: ModelVariant,
    *,
    base_config: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Settings:
    """Load validated ``Settings`` for one variant."""
    if variant.config_path is not None:
        return load_settings(variant.config_path, overrides=variant.overrides, env=env)

    config_path = Path(base_config or DEFAULT_CONFIG_PATH)
    if variant.provider is not None:
        resolved_path = (
            Path(base_config)
            if base_config is not None
            else Path((env or {}).get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)
        )
        raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            default_cfg = raw.get("models", {}).get("default", {})
            base_provider = default_cfg.get("provider")
            if base_provider != variant.provider and default_cfg.get("extra"):
                # Provider-specific `extra` (such as OpenAI's `use_responses_api`) does not
                # carry over when comparing a different provider on the same base file.
                raw["models"]["default"]["extra"] = {}
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".yaml", encoding="utf-8", delete=False
                ) as handle:
                    yaml.safe_dump(raw, handle)
                    temp_path = Path(handle.name)
                try:
                    return load_settings(temp_path, overrides=variant.overrides, env=env)
                finally:
                    temp_path.unlink(missing_ok=True)
    return load_settings(config_path if base_config else None, overrides=variant.overrides, env=env)


async def compare_variants(
    variants: Sequence[ModelVariant],
    cases: Sequence[Case],
    *,
    base_config: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    dataset_name: str = DEFAULT_DATASET_NAME,
    models_by_label: Mapping[str, ModelRegistry] | None = None,
    sandbox: Sandbox | None = None,
    client: Client | None = None,
    local: bool = False,
    max_concurrency: int = 0,
) -> ComparisonResult:
    """Run each variant over ``cases`` and collect side-by-side results."""
    if not variants:
        raise ValueError("at least one variant is required")

    results: list[VariantResult] = []
    for variant in variants:
        settings = resolve_variant_settings(variant, base_config=base_config, env=env)
        models = (models_by_label or {}).get(variant.label)
        prefix = f"ata-{_safe_prefix(variant.label)}"
        experiment = await run_experiment(
            cases,
            settings,
            dataset_name=dataset_name,
            experiment_prefix=prefix,
            tags=[f"variant:{variant.label}"],
            models=models,
            sandbox=sandbox,
            client=client,
            local=local,
            max_concurrency=max_concurrency,
            metadata={"variant": variant.label},
        )
        results.append(
            VariantResult(
                variant=variant,
                experiment=experiment,
                explore_mode=settings.agents.explore.mode,
                investigate_mode=settings.agents.investigate.mode,
            )
        )
    return ComparisonResult(dataset_name=dataset_name, variants=tuple(results))


def format_comparison(comparison: ComparisonResult) -> str:
    """Render a side-by-side model comparison table and per-case outcome matrix."""
    header = (
        f"{'variant':<18} {'modes':<12} {'default model':<26} {'recall':<8} {'false':>5} "
        f"{'clean':<7} {'ground':>6} {'iters':>5} {'probes':>6} {'tokens':>9} {'sec':>6}"
    )
    lines = [f"Dataset: {comparison.dataset_name}", "", header, "-" * len(header)]

    for item in comparison.variants:
        exp = item.experiment
        scores = exp.summary_scores
        seeded = [o for o in exp.outcomes if o.case.has_bug]
        clean = [o for o in exp.outcomes if not o.case.has_bug]
        found_count = len([o for o in seeded if o.found])
        recall_str = f"{found_count}/{len(seeded)}" if seeded else "-"
        false_count = sum(o.false_reports for o in exp.outcomes)
        clean_ok = len([o for o in clean if o.false_reports == 0])
        clean_str = f"{clean_ok}/{len(clean)}" if clean else "-"
        ground = scores.get("grounded_evidence_rate", 1.0)
        iters = sum(o.result.state["iteration"] for o in exp.outcomes)
        probes = sum(run.probes for o in exp.outcomes for run in o.result.state["agent_runs"])
        tokens = sum(total_tokens(o.result.state) for o in exp.outcomes)
        seconds = sum(o.seconds for o in exp.outcomes)
        model_label = exp.model_summary.get("explorer", "-")
        modes_label = f"{item.explore_mode}/{item.investigate_mode}"
        lines.append(
            f"{item.variant.label:<18} {modes_label:<12} {model_label:<26} "
            f"{recall_str:<8} {false_count:>5} {clean_str:<7} {ground:>6.2f} "
            f"{iters:>5} {probes:>6} {tokens:>9,} {seconds:>6.1f}"
        )

    all_case_ids: list[str] = []
    for item in comparison.variants:
        for outcome in item.experiment.outcomes:
            if outcome.case.id not in all_case_ids:
                all_case_ids.append(outcome.case.id)

    if all_case_ids:
        lines += ["", "Per-case outcomes:", ""]
        labels = [item.variant.label for item in comparison.variants]
        col_widths = [max(10, len(lbl) + 2) for lbl in labels]
        matrix_header = f"{'case':<20} " + " ".join(
            f"{lbl:<{w}}" for lbl, w in zip(labels, col_widths, strict=True)
        )
        lines.append(matrix_header)
        lines.append("-" * len(matrix_header))
        by_variant = [
            {o.case.id: o for o in item.experiment.outcomes} for item in comparison.variants
        ]
        for case_id in all_case_ids:
            cells = [
                f"{_case_status(lookup.get(case_id)):<{w}}"
                for lookup, w in zip(by_variant, col_widths, strict=True)
            ]
            lines.append(f"{case_id:<20} " + " ".join(cells))

    lines += ["", "Experiments:"]
    for item in comparison.variants:
        exp = item.experiment
        suffix = f" -> {exp.experiment_url}" if exp.experiment_url else " (local)"
        lines.append(f"  {item.variant.label}: {exp.experiment_name}{suffix}")
    return "\n".join(lines)


def _case_status(outcome: CaseOutcome | None) -> str:
    if outcome is None:
        return "-"
    stop = outcome.result.state["stop_reason"]
    if stop in ("env_failure", "node_failed"):
        return "ERROR"
    if not outcome.case.has_bug:
        return "CLEAN" if outcome.false_reports == 0 else f"FALSE({outcome.false_reports})"
    if outcome.found and outcome.false_reports == 0:
        return "FOUND"
    if outcome.found:
        return f"FOUND+F({outcome.false_reports})"
    if outcome.false_reports:
        return f"FALSE({outcome.false_reports})"
    return "MISS"


def _safe_prefix(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-") or "variant"


async def _main(arguments: argparse.Namespace) -> int:
    try:
        variants = [parse_variant(spec) for spec in arguments.variant]
        for variant in variants:
            resolve_variant_settings(variant, base_config=arguments.config)
    except (ValueError, SettingsError) as exc:
        print(f"Configuration problem: {exc}", file=sys.stderr)
        return 2

    cases = load_cases(arguments.case or ())
    comparison = await compare_variants(
        variants,
        cases,
        base_config=arguments.config,
        dataset_name=arguments.dataset,
        local=arguments.local,
        max_concurrency=arguments.max_concurrency,
    )
    print()
    print(format_comparison(comparison))
    if arguments.json_out:
        out_path = Path(arguments.json_out)
        await asyncio.to_thread(_write_json, out_path, comparison.to_dict())
        print(f"\nSaved comparison JSON to {out_path}")
    return 0


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare models or configs on the seeded cases")
    parser.add_argument(
        "--config", help="base YAML config for model overrides (default: config/default.yaml)"
    )
    parser.add_argument(
        "--variant",
        action="append",
        required=True,
        help="variant to run: [label=]config.yaml | [label=]provider:model | [label=]model",
    )
    parser.add_argument("--case", action="append", help="a case id; repeat for several")
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help=f"LangSmith dataset name (default: {DEFAULT_DATASET_NAME})",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="run offline without syncing or uploading results to LangSmith",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=0,
        help="max concurrent case evaluations per variant (0 = sequential)",
    )
    parser.add_argument("--json-out", help="optional path to write comparison JSON")
    arguments = parser.parse_args(argv)
    try:
        return asyncio.run(_main(arguments))
    finally:
        if tracing_enabled():
            wait_for_all_tracers()


if __name__ == "__main__":
    sys.exit(main())
