"""Typed settings, loaded from YAML with environment interpolation.

Code holds no model names, limits or paths: ``config/default.yaml`` holds every value,
and ``${VAR}`` references pull the machine-specific ones (model names) from the
environment. API keys are deliberately not settings. Each provider's client reads its
own standard variable, so a key never appears in a config file, a config hash or a trace.
"""

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self, get_args

import yaml
from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

Role = Literal["explorer", "test_gen", "investigator", "verifier", "minimizer", "gaps"]
ROLES: tuple[Role, ...] = get_args(Role)

AgentMode = Literal["agent", "fixed"]
StructuredOutputMethod = Literal["json_schema", "function_calling", "json_mode"]

DEFAULT_CONFIG_PATH = Path("config/default.yaml")
CONFIG_ENV_VAR = "ATA_CONFIG"

# Arguments the model factory sets itself. Allowing them in `extra` would give two
# sources of truth for one value.
_FACTORY_OWNED = frozenset(
    {
        "model",
        "model_provider",
        "temperature",
        "max_tokens",
        "timeout",
        "max_retries",
        "rate_limiter",
        "tags",
        "metadata",
        "configurable_fields",
        "config_prefix",
    }
)


class SettingsError(ValueError):
    """The configuration could not be loaded or is invalid."""


class _Strict(BaseModel):
    """Base for settings: unknown keys are errors, so a typo cannot silently do nothing."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def _check_extra(extra: dict[str, Any]) -> dict[str, Any]:
    for key in extra:
        lowered = key.lower()
        if lowered in _FACTORY_OWNED:
            raise ValueError(
                f"extra.{key} is set by the model factory; use the matching setting instead"
            )
        if "api_key" in lowered or "secret" in lowered:
            raise ValueError(
                f"extra.{key} looks like a credential; keys come from the provider's "
                "environment variable, never from a config file"
            )
    return extra


class ModelSpec(_Strict):
    """Everything needed to create one chat model. ``None`` means "do not send"."""

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    context_window: int | None = Field(default=None, gt=0)
    requests_per_second: float | None = Field(default=None, gt=0)
    max_retries: int | None = Field(default=None, ge=0)
    timeout_s: float | None = Field(default=None, gt=0)
    structured_output_method: StructuredOutputMethod | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    _extra_is_safe = field_validator("extra")(_check_extra)


class ModelOverride(_Strict):
    """A role's changes to the default model. Only fields present in the YAML apply,
    so ``temperature: null`` (stop sending it) differs from not mentioning temperature."""

    provider: str | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1)
    temperature: float | None = Field(default=None, ge=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    context_window: int | None = Field(default=None, gt=0)
    requests_per_second: float | None = Field(default=None, gt=0)
    max_retries: int | None = Field(default=None, ge=0)
    timeout_s: float | None = Field(default=None, gt=0)
    structured_output_method: StructuredOutputMethod | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    _extra_is_safe = field_validator("extra")(_check_extra)


class ModelsSettings(_Strict):
    default: ModelSpec
    roles: dict[Role, ModelOverride] = Field(default_factory=dict)

    @field_validator("roles", mode="before")
    @classmethod
    def _empty_role_means_no_override(cls, value: Any) -> Any:
        # `explorer:` with nothing after it parses as None; treat it like `explorer: {}`.
        if isinstance(value, dict):
            return {
                role: ({} if override is None else override) for role, override in value.items()
            }
        return value

    @model_validator(mode="after")
    def _every_role_resolves(self) -> Self:
        # Resolve each role now, so a bad override fails when settings load and not
        # in the middle of a run when that role is first used.
        for role in self.roles:
            self.resolve(role)
        return self

    def resolve(self, role: Role) -> ModelSpec:
        """The default spec with the role's override applied on top."""
        override = self.roles.get(role)
        if override is None or not override.model_fields_set:
            return self.default
        merged = self.default.model_dump()
        patch = override.model_dump(exclude_unset=True)
        if "extra" in patch:
            patch["extra"] = {**merged["extra"], **patch["extra"]}
        for name in ("provider", "model"):
            if name in patch and patch[name] is None:
                raise ValueError(f"roles.{role}.{name} cannot be null")
        return ModelSpec.model_validate({**merged, **patch})


class ExploreAgentSettings(_Strict):
    mode: AgentMode
    max_steps: int = Field(gt=0)
    max_tokens: int = Field(gt=0)


class InvestigateAgentSettings(_Strict):
    mode: AgentMode
    max_steps: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    max_probes: int = Field(ge=0)


class AgentsSettings(_Strict):
    explore: ExploreAgentSettings
    investigate: InvestigateAgentSettings
    tool_result_max_bytes: int = Field(gt=0)


class Budgets(_Strict):
    max_iterations: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    max_wall_clock_s: float = Field(gt=0)
    max_tests: int = Field(gt=0)
    max_triage_per_iteration: int = Field(gt=0)


class SandboxSettings(_Strict):
    backend: Literal["docker"]
    base_image: str = Field(min_length=1)
    harness_packages: tuple[str, ...] = Field(min_length=1)
    cpus: float = Field(gt=0)
    memory: str = Field(pattern=r"^\d+[kmg]$")
    pids_limit: int = Field(gt=0)
    tmpfs_size: str = Field(pattern=r"^\d+[kmg]$")
    build_timeout_s: float = Field(gt=0)
    test_timeout_s: float = Field(gt=0)
    per_test_timeout_s: float = Field(gt=0)
    probe_timeout_s: float = Field(gt=0)
    max_concurrent_containers: int = Field(gt=0)
    max_output_bytes: int = Field(gt=0)
    log_tail_bytes: int = Field(gt=0)


class Settings(_Strict):
    models: ModelsSettings
    agents: AgentsSettings
    budgets: Budgets
    sandbox: SandboxSettings
    prompts_dir: Path
    runs_dir: Path

    def config_hash(self) -> str:
        """A short, stable fingerprint of the resolved settings, for trace metadata.

        Settings contain no secrets, so the hash is safe to attach to a trace.
        """
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def load_settings(
    path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> Settings:
    """Load, interpolate and validate settings.

    Args:
        path: The YAML file. Defaults to ``$ATA_CONFIG``, then ``config/default.yaml``
            relative to the working directory.
        overrides: Values merged over the file before interpolation, in the same nested
            shape. The evaluation runner uses this to try several models with one file.
        env: The mapping ``${VAR}`` reads from. When omitted, the ``.env`` file in the
            working directory is loaded (real environment variables win over it) and
            ``os.environ`` is used. Tests pass a dict here so that nothing on the
            machine can leak in.
    """
    if env is None:
        # Only the .env in the working directory is read, never one further up the
        # tree, so what gets loaded does not depend on what sits in a parent folder.
        load_dotenv(Path.cwd() / ".env", override=False)
        env = os.environ

    config_path = Path(path or env.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SettingsError(
            f"config file not found: {config_path}. Run from the project root, "
            f"pass a path, or set {CONFIG_ENV_VAR}."
        ) from None
    except yaml.YAMLError as exc:
        raise SettingsError(f"{config_path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise SettingsError(f"{config_path} must contain a mapping at the top level")

    if overrides:
        raw = _deep_merge(raw, overrides)
    expanded = _interpolate(raw, env, where="")
    try:
        return Settings.model_validate(expanded)
    except ValidationError as exc:
        problems = "\n".join(
            f"  {'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        raise SettingsError(f"{config_path} is invalid:\n{problems}") from exc


def _deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` with ``patch`` laid over it; nested mappings merge, the rest replace."""
    merged = dict(base)
    for key, value in patch.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _interpolate(node: Any, env: Mapping[str, str], *, where: str) -> Any:
    """Expand ``${VAR}`` references in every string value of a parsed YAML tree."""
    if isinstance(node, str):
        return _expand(node, env, where=where)
    if isinstance(node, dict):
        return {
            key: _interpolate(value, env, where=f"{where}.{key}" if where else str(key))
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_interpolate(item, env, where=f"{where}[{i}]") for i, item in enumerate(node)]
    return node


_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _expand(text: str, env: Mapping[str, str], *, where: str) -> str:
    """Expand references in one string. Substituted values are never rescanned, so an
    environment value that happens to contain ``${...}`` stays literal."""
    out: list[str] = []
    i = 0
    while i < len(text):
        if text.startswith("${", i):
            value, i = _expand_reference(text, i + 2, env, where=where, evaluate=True)
            out.append(value)
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _expand_reference(
    text: str, i: int, env: Mapping[str, str], *, where: str, evaluate: bool
) -> tuple[str, int]:
    """Parse one reference starting just after ``${``; return its value and the next index.

    ``evaluate=False`` parses without resolving, which is how the fallback of a variable
    that *is* set gets skipped: ``${A:-${B}}`` must not fail on a missing B when A exists.
    """
    match = _NAME.match(text, i)
    if match is None:
        raise SettingsError(f"{where}: expected a variable name after '${{' in {text!r}")
    name = match.group()
    i = match.end()
    value = env.get(name) or ""  # like the shell's `:-`, an empty variable counts as unset

    if text.startswith("}", i):
        if evaluate and not value:
            raise SettingsError(
                f"{where}: environment variable {name} is not set. "
                "Set it in your shell or in .env (see .env.example)."
            )
        return value, i + 1

    if not text.startswith(":-", i):
        raise SettingsError(f"{where}: expected '}}' or ':-' after ${{{name} in {text!r}")
    i += 2
    use_fallback = evaluate and not value
    fallback: list[str] = []
    while i < len(text):
        if text[i] == "}":
            return ("".join(fallback) if use_fallback else value), i + 1
        if text.startswith("${", i):
            nested, i = _expand_reference(text, i + 2, env, where=where, evaluate=use_fallback)
            fallback.append(nested)
        else:
            fallback.append(text[i])
            i += 1
    raise SettingsError(f"{where}: missing '}}' in {text!r}")
