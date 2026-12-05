import json
import re

import pytest

from ata.models import ModelRegistry
from ata.schemas import RepoRef, TargetRef
from ata.settings import Settings
from ata.tracing import new_run_id, run_config, tracing_enabled, tracing_problem
from tests.conftest import clear_langsmith_env_cache

TARGET = TargetRef.parse("widgets.pricing:apply_discount")


def config_for(settings: Settings, repo: RepoRef, **kwargs: object) -> dict[str, object]:
    config = run_config(
        run_id="run-1",
        repo=repo,
        target=TARGET,
        settings=settings,
        models=ModelRegistry(settings.models),
        recursion_limit=40,
        **kwargs,  # type: ignore[arg-type]
    )
    return dict(config)


def test_root_config_identifies_the_run(settings: Settings) -> None:
    repo = RepoRef(url="https://example.com/acme/widgets.git", commit="abc123")
    config = config_for(settings, repo, prompt_version="p1", tags=["experiment:baseline"])

    assert config["run_name"] == "ata:widgets.pricing:apply_discount"
    assert config["tags"] == ["ata", "experiment:baseline"]
    assert config["recursion_limit"] == 40
    assert config["configurable"] == {"thread_id": "run-1"}
    assert config["metadata"] == {
        "ata_run_id": "run-1",
        "ata_repo": "https://example.com/acme/widgets.git",
        "ata_commit": "abc123",
        "ata_target": "widgets.pricing:apply_discount",
        "ata_config_hash": settings.config_hash(),
        "ata_prompt_version": "p1",
        "ata_model_explorer": "openai:strong-test-model",
        "ata_model_test_gen": "openai:strong-test-model",
        "ata_model_investigator": "openai:strong-test-model",
        "ata_model_verifier": "openai:strong-test-model",
        "ata_model_minimizer": "openai:cheap-test-model",
        "ata_model_gaps": "openai:cheap-test-model",
    }


def test_unknown_values_are_left_out_instead_of_sent_empty(settings: Settings) -> None:
    metadata = config_for(settings, RepoRef(url="https://example.com/x.git"))["metadata"]
    assert isinstance(metadata, dict)
    assert "ata_commit" not in metadata and "ata_prompt_version" not in metadata


def test_metadata_is_json_and_carries_no_credential(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-never-appear")
    config = config_for(settings, RepoRef(url="https://example.com/x.git"))
    assert "sk-should-never-appear" not in json.dumps(config)


def test_run_ids_are_unique_sortable_and_safe_as_folder_names() -> None:
    first, second = new_run_id(), new_run_id()
    assert first != second
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", first)


def test_tracing_is_off_without_configuration() -> None:
    assert tracing_enabled() is False
    assert tracing_problem() is None


def test_tracing_switched_on_without_a_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    clear_langsmith_env_cache()
    assert tracing_enabled() is True
    assert "LANGSMITH_API_KEY" in (tracing_problem() or "")

    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-not-a-real-key")
    assert tracing_problem() is None


def test_a_leftover_older_variable_that_overrides_the_switch_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    clear_langsmith_env_cache()
    assert tracing_enabled() is False
    assert "LANGCHAIN_TRACING_V2" in (tracing_problem() or "")
