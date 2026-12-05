"""The only module that creates chat models.

Every node asks the registry for a role and receives a ``BaseChatModel``. No other
module imports a provider package or names a model, so switching provider is a change
to ``config/default.yaml`` (plus installing that provider's extra) and nothing else.
"""

import logging
from collections.abc import Callable, Mapping
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import BaseRateLimiter, InMemoryRateLimiter
from pydantic import AliasChoices

from ata.settings import ROLES, ModelSpec, ModelsSettings, Role

logger = logging.getLogger(__name__)

ModelBuilder = Callable[[Role, ModelSpec, BaseRateLimiter | None], BaseChatModel]

# LangChain's standard constructor arguments, and the setting each one comes from.
_STANDARD_ARGUMENTS = {
    "temperature": "temperature",
    "max_tokens": "max_output_tokens",
    "timeout": "timeout_s",
    "max_retries": "max_retries",
}


class ModelError(RuntimeError):
    """A model could not be created from its configuration."""


def model_tag(spec: ModelSpec) -> str:
    return f"model:{spec.provider}:{spec.model}"


def build_model(
    role: Role, spec: ModelSpec, rate_limiter: BaseRateLimiter | None = None
) -> BaseChatModel:
    """Create the chat model for one role.

    Only LangChain's standard parameters are passed by name (temperature, max_tokens,
    timeout, max_retries, rate_limiter); anything provider-specific travels through
    ``spec.extra``. A setting of ``None`` is left out, never sent as null, because some
    models reject a parameter outright. API keys are not passed: each provider reads its
    own environment variable.

    The provider is passed separately from the model name instead of as
    ``"provider:model"``, because model names can contain colons (``llama3.1:8b``).
    """
    kwargs: dict[str, Any] = dict(spec.extra)
    if spec.temperature is not None:
        kwargs["temperature"] = spec.temperature
    if spec.max_output_tokens is not None:
        kwargs["max_tokens"] = spec.max_output_tokens
    if spec.timeout_s is not None:
        kwargs["timeout"] = spec.timeout_s
    if spec.max_retries is not None:
        kwargs["max_retries"] = spec.max_retries
    if rate_limiter is not None:
        kwargs["rate_limiter"] = rate_limiter
    # Tags and metadata set here reach every run this model produces, including runs
    # made through with_structured_output, so cost can be attributed per role and model.
    kwargs["tags"] = [f"role:{role}", model_tag(spec)]
    kwargs["metadata"] = {"ata_role": role, "ata_provider": spec.provider, "ata_model": spec.model}

    try:
        model = init_chat_model(spec.model, model_provider=spec.provider, **kwargs)
    except Exception as exc:
        raise ModelError(
            f"cannot create the model for role '{role}' ({spec.provider}:{spec.model}): {exc}"
        ) from exc
    if not isinstance(model, BaseChatModel):  # only a configurable model would fail this
        raise ModelError(f"init_chat_model returned {type(model).__name__} for role '{role}'")

    dropped = ignored_settings(model, kwargs)
    if dropped:
        logger.warning(
            "%s (%s) ignores %s for role '%s'. Set them to null and pass that provider's "
            "own argument through `extra` instead.",
            type(model).__name__,
            spec.provider,
            ", ".join(dropped),
            role,
        )
    return model


def ignored_settings(model: BaseChatModel, kwargs: Mapping[str, Any]) -> list[str]:
    """Settings that were passed to the model but that its class does not accept.

    The standard arguments are a convention, not a guarantee. A provider class that
    lacks one drops it without an error (ChatOllama has no max_tokens, timeout or
    max_retries), so a limit that looks configured would silently not apply.
    """
    accepted: set[str] = set()
    for name, field in type(model).model_fields.items():
        accepted.add(name)
        if field.alias:
            accepted.add(field.alias)
        alias = field.validation_alias
        if isinstance(alias, str):
            accepted.add(alias)
        elif isinstance(alias, AliasChoices):
            accepted.update(choice for choice in alias.choices if isinstance(choice, str))
    return [
        setting
        for argument, setting in _STANDARD_ARGUMENTS.items()
        if argument in kwargs and argument not in accepted
    ]


class ModelRegistry:
    """Hands out one model per role, created on first use and then reused.

    Creation is lazy for two reasons. A provider client checks for its API key when it
    is constructed, so loading settings, building the graph and running unit tests must
    not construct one. And a run that never reaches a role never pays for its client.
    """

    def __init__(self, settings: ModelsSettings, *, builder: ModelBuilder = build_model) -> None:
        self._settings = settings
        self._builder = builder
        self._specs: dict[Role, ModelSpec] = {role: settings.resolve(role) for role in ROLES}
        self._models: dict[Role, BaseChatModel] = {}
        self._limiters: dict[str, BaseRateLimiter | None] = {}

    @classmethod
    def from_models(
        cls, settings: ModelsSettings, models: Mapping[Role, BaseChatModel]
    ) -> "ModelRegistry":
        """A registry over ready-made models. Tests use this to inject fakes."""
        registry = cls(settings, builder=_refuse_to_build)
        registry._models.update(models)
        return registry

    def spec(self, role: Role) -> ModelSpec:
        return self._specs[role]

    def get(self, role: Role) -> BaseChatModel:
        model = self._models.get(role)
        if model is None:
            spec = self._specs[role]
            model = self._builder(role, spec, self._limiter_for(spec.provider))
            self._models[role] = model
        return model

    def structured_output_kwargs(self, role: Role) -> dict[str, Any]:
        """Extra arguments for ``with_structured_output``; empty means the provider's default."""
        method = self._specs[role].structured_output_method
        return {} if method is None else {"method": method}

    def context_window(self, role: Role) -> int | None:
        """Input tokens we may send for this role, or ``None`` when nothing is known.

        The configured value wins. The model's own profile is only a fallback, because
        profiles are a beta feature and are missing for models LangChain does not know.
        """
        configured = self._specs[role].context_window
        if configured is not None:
            return configured
        profile = self.get(role).profile
        limit = profile.get("max_input_tokens") if profile else None
        return int(limit) if limit else None

    def describe(self) -> dict[str, str]:
        """``role -> provider:model`` for trace metadata. Creates no model."""
        return {role: f"{spec.provider}:{spec.model}" for role, spec in self._specs.items()}

    def _limiter_for(self, provider: str) -> BaseRateLimiter | None:
        """One limiter per provider, shared by every role on it.

        Six roles on one account must not multiply the request rate, so roles share a
        limiter and the strictest configured rate applies. The limiter caps requests per
        second, not tokens; token pacing comes from the run budgets.
        """
        if provider not in self._limiters:
            rates = [
                spec.requests_per_second
                for spec in self._specs.values()
                if spec.provider == provider and spec.requests_per_second is not None
            ]
            self._limiters[provider] = (
                InMemoryRateLimiter(
                    requests_per_second=min(rates),
                    check_every_n_seconds=0.05,
                    max_bucket_size=max(1.0, min(rates)),
                )
                if rates
                else None
            )
        return self._limiters[provider]


def _refuse_to_build(
    role: Role, spec: ModelSpec, rate_limiter: BaseRateLimiter | None
) -> BaseChatModel:
    raise ModelError(f"no model was supplied for role '{role}' and building is disabled here")
