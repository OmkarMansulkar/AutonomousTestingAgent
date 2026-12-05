"""Fixtures for tests that use real Docker.

Run them with ``pytest -m integration``. They need Docker running and, the first time,
network access to pull the base image and install the test tools.
"""

import os
import shutil
from pathlib import Path

import pytest

from ata.sandbox.docker import DockerSandbox
from ata.settings import Settings, load_settings
from tests.conftest import DEFAULT_CONFIG, PROJECT_ROOT, TEST_ENV

# Read when the module is imported: the unit-test fixtures clear ATA_* variables before
# each test. Set this to use a base image other than the one in config/default.yaml.
BASE_IMAGE = os.environ.get("ATA_TEST_BASE_IMAGE")


@pytest.fixture
def docker_settings(tmp_path: Path) -> Settings:
    if shutil.which("docker") is None:
        pytest.skip("the docker command is not installed")
    overrides: dict[str, object] = {
        "runs_dir": str(tmp_path / "runs"),
        "prompts_dir": str(PROJECT_ROOT / "prompts"),
        "sandbox": {"per_test_timeout_s": 3, **({"base_image": BASE_IMAGE} if BASE_IMAGE else {})},
    }
    return load_settings(DEFAULT_CONFIG, env=TEST_ENV, overrides=overrides)


@pytest.fixture
def sandbox(docker_settings: Settings, tmp_path: Path) -> DockerSandbox:
    return DockerSandbox(docker_settings.sandbox, artifacts_dir=tmp_path / "artifacts")
