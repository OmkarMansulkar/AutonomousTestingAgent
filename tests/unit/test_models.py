import logging
import re
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel, ModelProfile
from langchain_core.rate_limiters import InMemoryRateLimiter

import ata.models
from ata.models import ModelError, ModelRegistry, build_model, ignored_settings
from ata.settings import ROLES, ModelSpec, ModelsSettings, Settings
from tests.conftest import PROJECT_ROOT
from tests.fakes import ScriptedChatModel


class Recorder:
    """Stands in for init_chat_model and records how it was called."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, model: str, **kwargs: Any) -> BaseChatModel:
        self.calls.append((model, kwargs))
        return ScriptedChatModel()

    def kwargs_for(self, role: str) -> dict[str, Any]:
        return next(kwargs for _, kwargs in self.calls if f"role:{role}" in kwargs["tags"])


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(ata.models, "init_chat_model", recorder)
    return recorder


def models_settings(default: dict[str, Any], roles: dict[str, Any] | None = None) -> ModelsSettings:
    return ModelsSettings.model_validate(
        {"default": {"provider": "openai", "model": "m", **default}, "roles": roles or {}}
    )


def test_no_model_is_created_until_a_role_is_used(settings: Settings, recorder: Recorder) -> None:
    registry = ModelRegistry(settings.models)
    registry.describe()
    registry.spec("explorer")
    assert recorder.calls == []

    registry.get("explorer")
    assert len(recorder.calls) == 1


def test_a_role_gets_one_model_that_is_reused(settings: Settings, recorder: Recorder) -> None:
    registry = ModelRegistry(settings.models)
    assert registry.get("verifier") is registry.get("verifier")
    assert len(recorder.calls) == 1


def test_shipped_config_becomes_standard_arguments(settings: Settings, recorder: Recorder) -> None:
    ModelRegistry(settings.models).get("minimizer")
    model, kwargs = recorder.calls[0]

    assert model == "cheap-test-model"
    assert kwargs["model_provider"] == "openai"
    assert kwargs["max_tokens"] == 16000
    assert kwargs["timeout"] == 120
    assert kwargs["max_retries"] == 4
    assert "temperature" not in kwargs, "the shipped default does not send temperature"
    assert kwargs["tags"] == ["role:minimizer", "model:openai:cheap-test-model"]
    assert kwargs["metadata"] == {
        "ata_role": "minimizer",
        "ata_provider": "openai",
        "ata_model": "cheap-test-model",
    }
    assert isinstance(kwargs["rate_limiter"], InMemoryRateLimiter)
    assert not any("key" in name for name in kwargs), "the factory never passes a credential"


def test_unset_settings_are_left_out_and_extra_passes_through(recorder: Recorder) -> None:
    spec = ModelSpec(provider="ollama", model="llama3.1:8b", extra={"num_ctx": 8192})
    build_model("gaps", spec)
    model, kwargs = recorder.calls[0]

    assert model == "llama3.1:8b", "a colon in the model name must survive"
    assert kwargs["model_provider"] == "ollama"
    assert kwargs["num_ctx"] == 8192
    assert set(kwargs) == {"model_provider", "num_ctx", "tags", "metadata"}


def test_temperature_is_sent_when_configured(recorder: Recorder) -> None:
    build_model("gaps", ModelSpec(provider="openai", model="m", temperature=0))
    assert recorder.calls[0][1]["temperature"] == 0


def test_a_setting_the_provider_class_drops_is_reported(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    # The recorder returns a model class with no max_tokens or timeout field, which is
    # what ChatOllama looks like. Without the warning the limits would vanish unnoticed.
    spec = ModelSpec(provider="ollama", model="m", max_output_tokens=500, timeout_s=30)
    with caplog.at_level(logging.WARNING, logger="ata.models"):
        build_model("gaps", spec)
    assert "ignores max_output_tokens, timeout_s for role 'gaps'" in caplog.text
    assert "extra" in caplog.text


def test_openai_accepts_every_standard_setting(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    spec = settings.models.default.model_copy(update={"temperature": 0.0})
    with caplog.at_level(logging.WARNING, logger="ata.models"):
        model = build_model("explorer", spec)
    every_argument = {"temperature": 0, "max_tokens": 1, "timeout": 1, "max_retries": 1}
    assert ignored_settings(model, every_argument) == []
    assert caplog.text == ""


def test_roles_on_one_provider_share_a_limiter_at_the_strictest_rate(recorder: Recorder) -> None:
    registry = ModelRegistry(
        models_settings(
            {"requests_per_second": 5},
            {
                "verifier": {"requests_per_second": 2},
                "gaps": {"provider": "anthropic", "requests_per_second": 9},
                "minimizer": {"provider": "ollama", "requests_per_second": None},
            },
        )
    )
    for role in ROLES:
        registry.get(role)

    explorer = recorder.kwargs_for("explorer")["rate_limiter"]
    assert recorder.kwargs_for("verifier")["rate_limiter"] is explorer
    assert explorer.requests_per_second == 2
    assert recorder.kwargs_for("gaps")["rate_limiter"] is not explorer
    assert recorder.kwargs_for("gaps")["rate_limiter"].requests_per_second == 9
    assert "rate_limiter" not in recorder.kwargs_for("minimizer")


def test_structured_output_method_is_only_passed_when_configured() -> None:
    registry = ModelRegistry(
        models_settings({}, {"verifier": {"structured_output_method": "function_calling"}})
    )
    assert registry.structured_output_kwargs("explorer") == {}
    assert registry.structured_output_kwargs("verifier") == {"method": "function_calling"}


def test_configured_context_window_wins_over_the_model_profile() -> None:
    known = ScriptedChatModel(profile=ModelProfile(max_input_tokens=200_000))
    unknown = ScriptedChatModel()
    registry = ModelRegistry.from_models(
        models_settings({}, {"verifier": {"context_window": 32_000}}),
        {"verifier": known, "explorer": known, "gaps": unknown},
    )
    assert registry.context_window("verifier") == 32_000
    assert registry.context_window("explorer") == 200_000
    assert registry.context_window("gaps") is None


def test_from_models_serves_the_given_models_and_builds_nothing(settings: Settings) -> None:
    fake = ScriptedChatModel()
    registry = ModelRegistry.from_models(settings.models, {"verifier": fake})
    assert registry.get("verifier") is fake
    with pytest.raises(ModelError, match="explorer"):
        registry.get("explorer")


def test_openai_model_is_created_from_config_alone(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real factory path, offline: constructing a client makes no request."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    model = ModelRegistry(settings.models).get("explorer")

    assert type(model).__name__ == "ChatOpenAI"
    assert model.tags == ["role:explorer", "model:openai:strong-test-model"]
    assert model.metadata is not None and model.metadata["ata_role"] == "explorer"
    assert getattr(model, "model_name", None) == "strong-test-model"
    assert getattr(model, "max_tokens", None) == 16000
    assert getattr(model, "temperature", "missing") is None


def test_missing_api_key_fails_with_the_role_and_model_named(settings: Settings) -> None:
    with pytest.raises(ModelError) as error:
        ModelRegistry(settings.models).get("explorer")
    message = str(error.value)
    assert "explorer" in message and "openai:strong-test-model" in message
    assert "OPENAI_API_KEY" in message


def test_unknown_provider_fails_with_the_role_named() -> None:
    with pytest.raises(ModelError, match="role 'gaps'"):
        build_model("gaps", ModelSpec(provider="no-such-provider", model="m"))


def test_only_the_factory_knows_about_providers() -> None:
    """No module under src/ imports a provider package or the model initialiser,
    except models.py, which imports only the provider-agnostic initialiser."""
    provider_import = re.compile(
        r"^\s*(from|import)\s+(langchain_(openai|anthropic|google_genai|ollama|aws|mistralai)"
        r"|openai|anthropic)\b",
        re.MULTILINE,
    )
    offenders = []
    for path in sorted((PROJECT_ROOT / "src" / "ata").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if provider_import.search(source):
            offenders.append(path.name)
        if "init_chat_model" in source and path.name != "models.py":
            offenders.append(path.name)
    assert offenders == []


def test_no_model_name_is_hardcoded_in_source() -> None:
    model_name = re.compile(r"\b(gpt-\d|o\d-|claude-|gemini-|llama\d)", re.IGNORECASE)
    offenders = [
        f"{path.name}:{number}"
        for path in sorted(Path(PROJECT_ROOT / "src" / "ata").rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if model_name.search(line) and "llama3.1:8b" not in line
    ]
    assert offenders == []
