"""Run configuration for LangSmith: names, tags and metadata.

Tracing itself needs no code. LangChain and LangGraph trace every model call, tool call
and node when ``LANGSMITH_TRACING=true`` and ``LANGSMITH_API_KEY`` are set, and stay
silent otherwise. What this module adds is attribution, so that any run can be found
again and its cost assigned:

* the root run carries the run id, repository, commit, target, config hash and the model
  behind each role, and child runs inherit that metadata;
* each model carries ``role:<role>`` and ``model:<provider>:<model>`` tags, set once in
  the model factory;
* LangGraph adds ``langgraph_node`` and ``langgraph_step`` to every run on its own.
"""

import os
import secrets
import time
from collections.abc import Sequence

from langchain_core.runnables import RunnableConfig
from langsmith import utils as langsmith_utils

from ata.models import ModelRegistry
from ata.schemas import RepoRef, TargetRef
from ata.settings import Settings

ROOT_TAG = "ata"


def new_run_id() -> str:
    """A run id that sorts by start time and is safe as a folder name on every platform."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def run_config(
    *,
    run_id: str,
    repo: RepoRef,
    target: TargetRef,
    settings: Settings,
    models: ModelRegistry,
    recursion_limit: int,
    prompt_version: str | None = None,
    tags: Sequence[str] = (),
) -> RunnableConfig:
    """The config for the root ``graph.ainvoke`` call of one run.

    Args:
        run_id: Identifies the run everywhere: trace metadata, the ``runs/<run_id>/``
            folder, and the checkpoint thread.
        recursion_limit: Maximum number of graph steps. LangGraph's default is far above
            what a run needs, so the caller derives a limit from the iteration budget
            and passes it; a runaway loop then stops early instead of spending tokens.
        prompt_version: Hash of the prompt files in use, when known.
        tags: Extra tags for this run, such as an experiment name.
    """
    metadata: dict[str, str] = {
        "ata_run_id": run_id,
        "ata_repo": repo.url,
        "ata_target": target.display,
        "ata_config_hash": settings.config_hash(),
    }
    if repo.commit:
        metadata["ata_commit"] = repo.commit
    if prompt_version:
        metadata["ata_prompt_version"] = prompt_version
    for role, name in models.describe().items():
        metadata[f"ata_model_{role}"] = name

    return RunnableConfig(
        run_name=f"ata:{target.display}",
        tags=[ROOT_TAG, *tags],
        metadata=metadata,
        recursion_limit=recursion_limit,
        # thread_id is what a checkpointer files state under. Using the run id means a
        # killed run can be resumed by passing the same id again.
        configurable={"thread_id": run_id},
    )


def tracing_enabled() -> bool:
    """Whether runs will be sent to LangSmith in this process."""
    return bool(langsmith_utils.tracing_is_enabled())


def tracing_problem() -> str | None:
    """A message when tracing is switched on but cannot work, else ``None``."""
    env = os.environ
    if env.get("LANGSMITH_TRACING", "").lower() == "true" and not tracing_enabled():
        # LangSmith reads the older *_TRACING_V2 variables first, so a leftover
        # LANGCHAIN_TRACING_V2=false silently wins over LANGSMITH_TRACING=true.
        return (
            "LANGSMITH_TRACING is true but tracing is off: remove LANGSMITH_TRACING_V2 "
            "and LANGCHAIN_TRACING_V2 from the environment, which take precedence"
        )
    if tracing_enabled() and not (env.get("LANGSMITH_API_KEY") or env.get("LANGCHAIN_API_KEY")):
        return (
            "LANGSMITH_TRACING is on but LANGSMITH_API_KEY is not set, so runs will not be recorded"
        )
    return None
