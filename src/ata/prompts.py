"""Prompt files and their per-model overrides.

Prompts are files, not strings in code, so they can be tuned per model without a code
change::

    prompts/<role>/system.md
    prompts/<role>/user.md
    prompts/overrides/<provider>/<model>/<role>/system.md   (optional, per file)

An override replaces one file for one model; whatever it does not provide falls back to
the role's default file.
"""

import hashlib
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from ata.settings import ModelSpec, Role


class PromptError(RuntimeError):
    """A prompt file is missing or a template could not be rendered."""


@dataclass(frozen=True)
class Prompt:
    role: Role
    system: str
    user: str
    version: str
    """Short hash of both files as loaded, recorded in trace metadata so a result can be
    tied to the exact prompt text that produced it."""

    def render_system(self, **values: str) -> str:
        return render(self.system, **values)

    def render_user(self, **values: str) -> str:
        return render(self.user, **values)


_PLACEHOLDER = re.compile(r"\{\{\s*([a-z_][a-z0-9_]*)\s*\}\}")
_UNSAFE_IN_PATH = re.compile(r"[^A-Za-z0-9._-]")


def render(template: str, **values: str) -> str:
    """Fill ``{{name}}`` placeholders.

    Double braces leave single braces free for the code and JSON that prompts contain.
    Substitution is a single pass, so text inserted for one placeholder is never scanned
    for further placeholders: repository content cannot smuggle a ``{{...}}`` of its own.
    A missing value or an unused one is an error, which catches a typo on either side.
    """
    used: set[str] = set()

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in values:
            raise PromptError(f"template needs a value for '{name}'")
        used.add(name)
        return values[name]

    rendered = _PLACEHOLDER.sub(substitute, template)
    unused = sorted(set(values) - used)
    if unused:
        raise PromptError(f"values given but not used by the template: {', '.join(unused)}")
    return rendered


def new_data_token() -> str:
    """A fresh random token for one run's data delimiters."""
    return secrets.token_hex(8)


def wrap_data(text: str, *, token: str, label: str, source: str | None = None) -> str:
    """Mark text as data, not instructions, before it goes into a prompt.

    Repository files, test output and the developer's own note are all wrapped this way.
    The system prompt tells the model that nothing inside such a block is an
    instruction. The delimiter carries a token that is random per run, so text in the
    repository cannot fake the end of its block; if the token ever does appear in the
    text, it is removed first.
    """
    cleaned = text.replace(token, "[removed]")
    origin = ""
    if source:
        # A file name is repository text too, so it cannot be allowed to break out
        # of the attribute it sits in.
        safe = re.sub(r'["<>\r\n]', "_", source.replace(token, "[removed]"))
        origin = f' source="{safe}"'
    return f'<data-{token} label="{label}"{origin}>\n{cleaned}\n</data-{token}>'


def number_lines(text: str, first_line: int = 1) -> str:
    """Prefix each line with its line number, so a model can cite lines accurately."""
    return "\n".join(
        f"{number:>4} | {line}" for number, line in enumerate(text.splitlines(), start=first_line)
    )


def model_dir_name(name: str) -> str:
    """A provider or model name as a folder name that is valid on every platform.

    Model names can contain ``:`` and ``/`` (``llama3.1:8b``), which Windows rejects in
    paths, so anything outside letters, digits, dot, dash and underscore becomes ``_``.
    """
    return _UNSAFE_IN_PATH.sub("_", name)


class PromptStore:
    def __init__(self, root: Path) -> None:
        self._root = root
        self._cache: dict[tuple[Role, str, str], Prompt] = {}

    def load(self, role: Role, spec: ModelSpec) -> Prompt:
        """The prompt for a role, with any override for this provider and model applied."""
        key = (role, spec.provider, spec.model)
        cached = self._cache.get(key)
        if cached is None:
            system = self._read(role, spec, "system.md")
            user = self._read(role, spec, "user.md")
            digest = hashlib.sha256(f"{system}\x00{user}".encode()).hexdigest()[:12]
            cached = Prompt(role=role, system=system, user=user, version=digest)
            self._cache[key] = cached
        return cached

    def load_file(self, role: Role, spec: ModelSpec, filename: str) -> tuple[str, str]:
        """Load an extra prompt file for a role (such as ``agent.md``) and its short hash."""
        text = self._read(role, spec, filename)
        digest = hashlib.sha256(text.encode()).hexdigest()[:12]
        return text, digest

    def _read(self, role: Role, spec: ModelSpec, filename: str) -> str:
        override = (
            self._root
            / "overrides"
            / model_dir_name(spec.provider)
            / model_dir_name(spec.model)
            / role
            / filename
        )
        default = self._root / role / filename
        for candidate in (override, default):
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8")
        raise PromptError(f"no prompt file for role '{role}': expected {default}")
