"""Sync seeded cases to a LangSmith dataset and construct offline examples.

The LangSmith dataset holds only neutral inputs (``case_id``, ``module``, ``target``)
and reference metadata (``has_bug``, ``bug_class``, ``bug_lines``, ``description``).
It never puts the fixed source or witness test into ``inputs``.
"""

import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from langsmith import Client
from langsmith.schemas import Dataset, Example

from evals.cases import Case

DEFAULT_DATASET_NAME = "ata-seeded-cases"
DEFAULT_DATASET_DESCRIPTION = (
    "Seeded Python bug-detection cases for the Autonomous Testing Agent "
    "(5 with a seeded defect, 1 clean reference)."
)
_NAMESPACE = uuid.UUID("7f3b8f6a-9b4a-4b47-9d1a-6a1f2c5b7c10")


@dataclass(frozen=True)
class DatasetSyncResult:
    dataset_name: str
    dataset_id: str
    created: int
    updated: int
    unchanged: int

    @property
    def total(self) -> int:
        return self.created + self.updated + self.unchanged


class OfflineLangSmithClient(Client):
    """A LangSmith client whose write calls are no-ops, for offline evaluation runs."""

    def __init__(self) -> None:
        super().__init__(
            api_key="lsv2-offline-eval",
            api_url="http://127.0.0.1:9",
            auto_batch_tracing=False,
        )

    def create_run(self, name: str, inputs: dict[str, Any], run_type: str, **kwargs: Any) -> None:
        return None

    def update_run(self, run_id: Any, **kwargs: Any) -> None:
        return None


def langsmith_api_key_present() -> bool:
    """Whether a LangSmith API key is configured for dataset sync and uploads."""
    return bool(os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY"))


def case_example_payload(case: Case) -> dict[str, dict[str, Any]]:
    """Build ``inputs``, ``outputs`` and ``metadata`` for one case."""
    return {
        "inputs": {
            "case_id": case.id,
            "module": case.module,
            "target": case.target,
        },
        "outputs": {
            "has_bug": case.has_bug,
            "bug_class": case.bug_class,
            "bug_lines": list(case.bug_lines),
            "description": case.description,
        },
        "metadata": {
            "case_id": case.id,
            "module": case.module,
            "target": case.target,
            "has_bug": case.has_bug,
            "bug_class": case.bug_class,
        },
    }


def deterministic_example_id(
    case_id: str, *, dataset_name: str = DEFAULT_DATASET_NAME
) -> uuid.UUID:
    """Stable UUID for a case within a dataset."""
    return uuid.uuid5(_NAMESPACE, f"{dataset_name}:{case_id}")


def local_examples(
    cases: Sequence[Case], *, dataset_name: str = DEFAULT_DATASET_NAME
) -> list[Example]:
    """Create in-memory LangSmith ``Example`` objects for offline runs and tests."""
    dataset_id = uuid.uuid5(_NAMESPACE, f"dataset:{dataset_name}")
    now = datetime.now(UTC)
    examples: list[Example] = []
    for case in cases:
        payload = case_example_payload(case)
        examples.append(
            Example(
                id=deterministic_example_id(case.id, dataset_name=dataset_name),
                dataset_id=dataset_id,
                inputs=payload["inputs"],
                outputs=payload["outputs"],
                metadata=payload["metadata"],
                created_at=now,
            )
        )
    return examples


def sync_dataset(
    client: Client,
    cases: Sequence[Case],
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    description: str | None = DEFAULT_DATASET_DESCRIPTION,
) -> DatasetSyncResult:
    """Create or update the LangSmith dataset to match ``cases`` idempotently."""
    dataset = _ensure_dataset(client, dataset_name=dataset_name, description=description)
    existing_by_case: dict[str, Example] = {}
    for example in client.list_examples(dataset_id=dataset.id):
        case_id = (example.inputs or {}).get("case_id")
        if isinstance(case_id, str):
            existing_by_case[case_id] = example

    to_create: list[dict[str, Any]] = []
    updated = 0
    unchanged = 0
    for case in cases:
        payload = case_example_payload(case)
        existing = existing_by_case.get(case.id)
        if existing is None:
            to_create.append(
                {
                    "id": deterministic_example_id(case.id, dataset_name=dataset_name),
                    "inputs": payload["inputs"],
                    "outputs": payload["outputs"],
                    "metadata": payload["metadata"],
                }
            )
        elif _example_needs_update(existing, payload):
            client.update_example(
                existing.id,
                inputs=payload["inputs"],
                outputs=payload["outputs"],
                metadata=payload["metadata"],
            )
            updated += 1
        else:
            unchanged += 1

    if to_create:
        client.create_examples(dataset_id=dataset.id, examples=to_create)

    return DatasetSyncResult(
        dataset_name=dataset_name,
        dataset_id=str(dataset.id),
        created=len(to_create),
        updated=updated,
        unchanged=unchanged,
    )


def _ensure_dataset(client: Client, *, dataset_name: str, description: str | None) -> Dataset:
    if client.has_dataset(dataset_name=dataset_name):
        return cast(Dataset, client.read_dataset(dataset_name=dataset_name))
    return client.create_dataset(dataset_name=dataset_name, description=description)


def _example_needs_update(existing: Example, payload: dict[str, dict[str, Any]]) -> bool:
    if existing.inputs != payload["inputs"] or existing.outputs != payload["outputs"]:
        return True
    current_meta = existing.metadata or {}
    return any(current_meta.get(key) != value for key, value in payload["metadata"].items())
