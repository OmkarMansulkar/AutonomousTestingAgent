"""Shared fixtures.

Two autouse fixtures enforce the rule for unit tests: no API key, no network. They make
a test that would call a real provider fail loudly on any machine, including one where
a real key is set in the environment.
"""

import os
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from langsmith import utils as langsmith_utils

from ata.settings import Settings, load_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"

# What the shipped config needs from the environment. Deliberately not real model names.
TEST_ENV = {"ATA_DEFAULT_MODEL": "strong-test-model", "ATA_CHEAP_MODEL": "cheap-test-model"}


def clear_langsmith_env_cache() -> None:
    """LangSmith caches environment lookups; clear the cache after changing a variable."""
    cast(Any, langsmith_utils.get_env_var).cache_clear()


@pytest.fixture(autouse=True)
def _no_credentials_no_tracing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in list(os.environ):
        if name.endswith(("_API_KEY", "_ADMIN_KEY")) or name.startswith(
            ("ATA_", "LANGSMITH_", "LANGCHAIN_")
        ):
            monkeypatch.delenv(name)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    clear_langsmith_env_cache()
    yield
    clear_langsmith_env_cache()


@pytest.fixture(autouse=True)
def _no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") or request.node.get_closest_marker("integration"):
        return

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def check(address: Any) -> None:
        if not _is_local(address):
            raise AssertionError(f"unit test tried to open a network connection to {address!r}")

    def connect(self: socket.socket, address: Any) -> None:
        check(address)
        real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        check(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)


def _is_local(address: Any) -> bool:
    """Loopback and Unix-socket addresses stay allowed.

    The event loop needs them: on Windows, asyncio builds its internal wake-up channel by
    connecting a socket to 127.0.0.1, so refusing loopback would break every async test.
    """
    if isinstance(address, tuple) and address:
        return str(address[0]) in {"127.0.0.1", "::1", "localhost"}
    return isinstance(address, str | bytes)  # a Unix socket path


@pytest.fixture
def settings() -> Settings:
    """The shipped default configuration, so every test also checks that it still loads."""
    return load_settings(DEFAULT_CONFIG, env=TEST_ENV)
