"""Seeded evaluation cases loaded from ``evals/dataset/cases/``.

Each case is a small Python module in two versions: ``buggy.py`` with one seeded bug
and ``fixed.py`` without it (a clean case has only ``fixed.py``). The agent is shown one
version under a neutral file name and never sees the other, the case description, or the
witness test.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

CASES_DIR = Path(__file__).parent / "dataset" / "cases"


@dataclass(frozen=True)
class Case:
    id: str
    module: str
    target: str
    has_bug: bool
    bug_class: str | None
    bug_lines: tuple[int, ...]
    description: str
    directory: Path

    def source(self, version: str) -> str:
        """``under_test`` is what the agent sees; ``fixed`` is the reference."""
        name = "buggy.py" if version == "under_test" and self.has_bug else "fixed.py"
        return (self.directory / name).read_text(encoding="utf-8")

    @property
    def witness(self) -> str:
        return (self.directory / "witness.py").read_text(encoding="utf-8")


def load_cases(ids: Sequence[str] = ()) -> list[Case]:
    """Load seeded cases in stable order, optionally filtering by case id."""
    cases = []
    for meta_file in sorted(CASES_DIR.glob("*/meta.yaml")):
        meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
        if ids and meta["id"] not in ids:
            continue
        cases.append(
            Case(
                id=meta["id"],
                module=meta["module"],
                target=meta["target"],
                has_bug=meta["has_bug"],
                bug_class=meta["bug_class"],
                bug_lines=tuple(meta["bug_lines"]),
                description=meta["description"],
                directory=meta_file.parent,
            )
        )
    unknown = set(ids) - {case.id for case in cases}
    if unknown:
        raise SystemExit(f"unknown case: {', '.join(sorted(unknown))}")
    return cases


def materialise(case: Case, version: str, destination: Path) -> Path:
    """Write one version of a case as a tiny repository: a single module file."""
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"{case.module}.py").write_text(case.source(version), encoding="utf-8")
    return destination
