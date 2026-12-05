from pathlib import Path
from typing import Any

import pytest
import yaml

from ata.settings import ROLES, Settings, SettingsError, _expand, load_settings
from tests.conftest import DEFAULT_CONFIG, TEST_ENV


def write_config(tmp_path: Path, patch: dict[str, Any] | None = None) -> Path:
    """A copy of the shipped config with literal model names and an optional patch."""
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    config["models"]["default"]["model"] = "base-model"
    config["models"]["roles"] = {}
    for section, values in (patch or {}).items():
        config[section] = {**config.get(section, {}), **values}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_shipped_config_loads_and_takes_model_names_from_the_environment(
    settings: Settings,
) -> None:
    assert settings.models.default.provider == "openai"
    assert settings.models.resolve("explorer").model == "strong-test-model"
    assert settings.models.resolve("minimizer").model == "cheap-test-model"
    assert settings.models.resolve("gaps").model == "cheap-test-model"
    assert settings.budgets.max_iterations == 4
    assert settings.agents.investigate.max_probes == 3


def test_every_role_resolves_to_a_complete_spec(settings: Settings) -> None:
    for role in ROLES:
        spec = settings.models.resolve(role)
        assert spec.provider and spec.model


@pytest.mark.parametrize("cheap", [None, ""])
def test_cheap_model_falls_back_to_the_default_model(cheap: str | None) -> None:
    env = {"ATA_DEFAULT_MODEL": "only-model"}
    if cheap is not None:
        env["ATA_CHEAP_MODEL"] = cheap
    settings = load_settings(DEFAULT_CONFIG, env=env)
    assert settings.models.resolve("minimizer").model == "only-model"


def test_unset_model_variable_names_the_variable_and_the_setting() -> None:
    with pytest.raises(SettingsError) as error:
        load_settings(DEFAULT_CONFIG, env={})
    assert "ATA_DEFAULT_MODEL" in str(error.value)
    assert "models.default.model" in str(error.value)


def test_role_override_changes_only_the_fields_it_names(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        {
            "models": {
                "default": {
                    "provider": "openai",
                    "model": "base-model",
                    "temperature": 0.2,
                    "max_retries": 4,
                    "extra": {"a": 1, "b": 2},
                },
                "roles": {
                    "verifier": {"provider": "anthropic", "model": "other", "extra": {"b": 3}},
                    "gaps": {"temperature": None},
                    "explorer": None,
                },
            }
        },
    )
    models = load_settings(path, env={}).models

    verifier = models.resolve("verifier")
    assert (verifier.provider, verifier.model) == ("anthropic", "other")
    assert verifier.temperature == 0.2, "not named by the override, so inherited"
    assert verifier.max_retries == 4
    assert verifier.extra == {"a": 1, "b": 3}, "extra merges key by key"

    assert models.resolve("gaps").temperature is None, "an explicit null removes the value"
    assert models.resolve("explorer") == models.default, "an empty override changes nothing"
    assert models.resolve("test_gen") == models.default, "an unlisted role uses the default"


@pytest.mark.parametrize(
    ("patch", "expected"),
    [
        ({"budgets": {"max_iteratons": 3}}, "max_iteratons"),
        (
            {"models": {"default": {"provider": "openai", "model": "m"}, "roles": {"judge": {}}}},
            "judge",
        ),
        ({"agents": {"explore": {"mode": "auto", "max_steps": 1, "max_tokens": 1}}}, "mode"),
        ({"budgets": {"max_iterations": 0}}, "max_iterations"),
        (
            {
                "models": {
                    "default": {"provider": "openai", "model": "m"},
                    "roles": {"gaps": {"model": None}},
                }
            },
            "model",
        ),
    ],
    ids=["typo in a key", "unknown role", "bad enum value", "limit out of range", "null model"],
)
def test_invalid_config_is_rejected_with_the_offending_key(
    tmp_path: Path, patch: dict[str, Any], expected: str
) -> None:
    path = write_config(tmp_path, patch)
    with pytest.raises(SettingsError) as error:
        load_settings(path, env={})
    assert expected in str(error.value)


@pytest.mark.parametrize(
    "key", ["api_key", "openai_api_key", "client_secret", "tags", "max_tokens"]
)
def test_extra_may_not_carry_credentials_or_factory_owned_arguments(
    tmp_path: Path, key: str
) -> None:
    path = write_config(
        tmp_path, {"models": {"default": {"provider": "openai", "model": "m", "extra": {key: "x"}}}}
    )
    with pytest.raises(SettingsError, match=key):
        load_settings(path, env={})


def test_overrides_are_merged_before_interpolation() -> None:
    # The override replaces every ${...} reference, so no environment is needed at all.
    literal = {"model": "eval-model"}
    settings = load_settings(
        DEFAULT_CONFIG,
        overrides={
            "models": {"default": literal, "roles": {"minimizer": literal, "gaps": literal}},
            "budgets": {"max_iterations": 2},
        },
        env={},
    )
    assert settings.models.resolve("minimizer").model == "eval-model"
    assert settings.models.default.provider == "openai", "siblings of an overridden key survive"
    assert settings.budgets.max_iterations == 2
    assert settings.budgets.max_tests == 60


def test_config_hash_is_stable_and_tracks_changes() -> None:
    first = load_settings(DEFAULT_CONFIG, env=TEST_ENV)
    same = load_settings(DEFAULT_CONFIG, env=TEST_ENV)
    other = load_settings(DEFAULT_CONFIG, env={**TEST_ENV, "ATA_CHEAP_MODEL": "different"})
    assert first.config_hash() == same.config_hash()
    assert first.config_hash() != other.config_hash()


def test_config_path_can_come_from_the_environment(tmp_path: Path) -> None:
    path = write_config(tmp_path, {"budgets": {"max_tests": 7}})
    settings = load_settings(env={"ATA_CONFIG": str(path)})
    assert settings.budgets.max_tests == 7


def test_missing_file_says_how_to_fix_it(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="ATA_CONFIG"):
        load_settings(tmp_path / "nope.yaml", env={})


def test_settings_are_immutable(settings: Settings) -> None:
    with pytest.raises(Exception, match="frozen"):
        settings.budgets.max_iterations = 99  # type: ignore[misc]


@pytest.mark.parametrize(
    ("text", "env", "expected"),
    [
        ("plain", {}, "plain"),
        ("${A}", {"A": "x"}, "x"),
        ("pre-${A}-post", {"A": "x"}, "pre-x-post"),
        ("${A:-fallback}", {}, "fallback"),
        ("${A:-fallback}", {"A": "x"}, "x"),
        ("${A:-}", {}, ""),
        ("${A:-${B}}", {"B": "y"}, "y"),
        ("${A:-${B}}", {"A": "x"}, "x"),  # B is unset but never needed
        ("${A:-${B:-z}}", {}, "z"),
        ("${A}", {"A": "${B}"}, "${B}"),  # substituted values are not rescanned
        ("cost: $5", {}, "cost: $5"),
    ],
)
def test_expand(text: str, env: dict[str, str], expected: str) -> None:
    assert _expand(text, env, where="here") == expected


@pytest.mark.parametrize("text", ["${A}", "${A:-${B}}", "${A", "${A:-x", "${}", "${A-x}"])
def test_expand_rejects_unset_and_malformed_references(text: str) -> None:
    with pytest.raises(SettingsError, match="here"):
        _expand(text, {}, where="here")
