"""The Docker sandbox against a real Docker daemon."""

import asyncio
import shutil
from pathlib import Path

import pytest

from ata.nodes.prepare_env import import_check
from ata.sandbox.docker import DockerSandbox, SandboxError
from ata.sandbox.results import parse_baseline_failures, parse_coverage, parse_junit
from ata.schemas import TargetRef
from ata.settings import Settings

pytestmark = pytest.mark.integration

PRICING = '''def apply_discount(price, percent):
    """Raises ValueError if percent is not between 0 and 100."""
    if percent > 100:
        raise ValueError("percent out of range")
    return price * (1 - percent / 100)
'''
OWN_TEST = "from pricing import apply_discount\n\n\ndef test_existing():\n    assert apply_discount(100, 10) == 90\n"


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    root = tmp_path / "snapshot"
    (root / "tests").mkdir(parents=True)
    (root / "pricing.py").write_text(PRICING, encoding="utf-8")
    (root / "tests" / "test_pricing.py").write_text(OWN_TEST, encoding="utf-8")
    return root


async def image_for(sandbox: DockerSandbox, snapshot: Path) -> str:
    build = await sandbox.build(snapshot)
    assert build.ok and build.image is not None, build.log_tail
    return build.image


def module_with(body: str, *, imports: str = "from pricing import apply_discount") -> str:
    return f"import pytest\n{imports}\n\n\n{body}\n"


async def test_docker_is_reachable(sandbox: DockerSandbox) -> None:
    assert (await sandbox.check())[0].isdigit()


async def test_an_image_is_built_once_and_rebuilt_only_when_the_code_changes(
    sandbox: DockerSandbox, snapshot: Path
) -> None:
    first = await sandbox.build(snapshot)
    again = await sandbox.build(snapshot)
    assert first.ok and first.image is not None and first.image.startswith("ata-env:")
    assert again.image == first.image and again.log_tail == "reused existing image"

    (snapshot / "pricing.py").write_text(PRICING + "\n# changed\n", encoding="utf-8")
    changed = await sandbox.build(snapshot)
    assert changed.ok and changed.image != first.image


async def test_generated_tests_run_and_every_outcome_is_reported(
    sandbox: DockerSandbox, snapshot: Path
) -> None:
    image = await image_for(sandbox, snapshot)
    tests = {
        "test_t001.py": module_with("def test_passes():\n    assert apply_discount(100, 50) == 50"),
        "test_t002.py": module_with(
            "def test_bug():\n    with pytest.raises(ValueError):\n        apply_discount(100, -5)"
        ),
        "test_t003.py": module_with(
            "def test_x():\n    pass", imports="from pricing import nothing_here"
        ),
        "test_t004.py": module_with("def test_slow():\n    import time\n    time.sleep(60)"),
        "test_t005.py": module_with("def test_crash():\n    apply_discount('a', 5)"),
    }
    run = await sandbox.run_pytest(image, test_files=tests, coverage_module="pricing")
    results = parse_junit(run.junit_xml, ["t001", "t002", "t003", "t004", "t005"])

    assert not run.timed_out and run.exit_code == 1
    assert {i: (r.outcome, r.exc_type) for i, r in results.items()} == {
        "t001": ("passed", None),
        "t002": ("failed", "Failed"),
        "t003": ("error", "ImportError"),  # and the other files still ran
        "t004": ("failed", "Timeout"),  # the per-test limit, not the container limit
        "t005": ("failed", "TypeError"),
    }
    crash = results["t005"].failing_frame
    assert crash is not None and (crash.file, crash.function) == ("pricing.py", "apply_discount")
    assert run.log_path is not None and "3 failed, 1 passed" in Path(run.log_path).read_text(
        encoding="utf-8"
    )

    coverage = parse_coverage(run.coverage_json, file="pricing.py", line_start=1, line_end=5)
    # No test passed a percent above 100, so the `raise` on line 4 was never reached.
    assert coverage is not None
    assert (coverage.line_percent, coverage.branch_percent, coverage.missing_lines) == (
        75.0,
        50.0,
        (4,),
    )


ISOLATION_TEST = """import os
import socket
import pytest
from pricing import apply_discount


def test_the_container_is_locked_down(tmp_path):
    assert os.getuid() == 10001, "not root"
    with pytest.raises(OSError):
        socket.create_connection(("1.1.1.1", 53), timeout=2)
    with pytest.raises(OSError):
        open("/workspace/repo/pricing.py", "a")
    with pytest.raises(OSError):
        open("/opt/ata/planted", "w")
    with pytest.raises(OSError):
        open("/etc/planted", "w")
    # A non-root user is refused by file permissions alone, so check the mount itself.
    with open("/proc/mounts") as mounts:
        root_options = next(line.split()[3] for line in mounts if line.split()[1] == "/")
    assert "ro" in root_options.split(","), "the root filesystem is mounted read-only"
    (tmp_path / "scratch.txt").write_text("writable")
    leaked = [name for name in os.environ if "KEY" in name or "TOKEN" in name or "SECRET" in name]
    assert leaked == [], leaked
    assert "ATA_HOST_MARKER" not in os.environ
    assert not os.path.exists("/var/run/docker.sock")
    assert apply_discount(100, 50) == 50
"""


async def test_code_under_test_has_no_network_no_secrets_and_a_read_only_filesystem(
    sandbox: DockerSandbox, snapshot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret")
    monkeypatch.setenv("ATA_HOST_MARKER", "visible-on-host")
    image = await image_for(sandbox, snapshot)
    run = await sandbox.run_pytest(image, test_files={"test_t001.py": ISOLATION_TEST})
    result = parse_junit(run.junit_xml, ["t001"])["t001"]
    assert result.outcome == "passed", result.traceback_tail


async def test_a_run_that_exceeds_the_container_limit_is_stopped_and_reported(
    sandbox: DockerSandbox, snapshot: Path
) -> None:
    image = await image_for(sandbox, snapshot)
    # Sleeping at import time happens during collection, outside any per-test timeout.
    hang = "import time\ntime.sleep(120)\nfrom pricing import apply_discount\n\n\ndef test_x():\n    pass\n"
    run = await sandbox.run_pytest(image, test_files={"test_t001.py": hang}, timeout_s=3)

    assert run.timed_out and run.junit_xml is None
    assert run.duration_s < 30
    assert parse_junit(run.junit_xml, ["t001"])["t001"].outcome == "error"


async def test_the_host_kills_a_container_that_does_not_stop_itself(
    sandbox: DockerSandbox, snapshot: Path
) -> None:
    image = await image_for(sandbox, snapshot)
    name = "ata-test-kill"
    done = await sandbox._exec(
        [
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
            image,
            "python",
            "-c",
            "import time; time.sleep(120)",
        ],
        timeout_s=3,
        kill=name,
    )
    assert done.timed_out and done.duration_s < 30
    docker = shutil.which("docker")
    assert docker is not None
    for _ in range(20):  # --rm removes the container shortly after it is killed
        listing = await asyncio.create_subprocess_exec(
            docker, "ps", "-aq", "--filter", f"name={name}", stdout=asyncio.subprocess.PIPE
        )
        out, _ = await listing.communicate()
        if not out.strip():
            break
        await asyncio.sleep(0.5)
    assert out.strip() == b"", "the container is gone"


async def test_output_beyond_the_cap_is_refused(
    docker_settings: Settings, snapshot: Path, tmp_path: Path
) -> None:
    small = docker_settings.sandbox.model_copy(update={"max_output_bytes": 2000})
    sandbox = DockerSandbox(small, artifacts_dir=tmp_path / "artifacts")
    image = await image_for(sandbox, snapshot)
    noisy = module_with("def test_noisy():\n    print('x' * 100_000)\n    assert False")
    with pytest.raises(SandboxError, match="exceeded 2000 bytes"):
        await sandbox.run_pytest(image, test_files={"test_t001.py": noisy})


async def test_the_repositorys_own_tests_can_be_run_as_a_baseline(
    sandbox: DockerSandbox, snapshot: Path
) -> None:
    image = await image_for(sandbox, snapshot)
    run = await sandbox.run_pytest(image)
    assert run.exit_code == 0
    assert run.junit_xml is not None and 'name="test_existing"' in run.junit_xml


async def test_a_probe_reports_output_errors_and_timeouts(
    sandbox: DockerSandbox, snapshot: Path
) -> None:
    image = await image_for(sandbox, snapshot)
    ok = await sandbox.run_probe(
        image, "from pricing import apply_discount\nprint(apply_discount(100, -5))"
    )
    assert (ok.exit_code, ok.stdout_tail.strip()) == (0, "105.0")

    crash = await sandbox.run_probe(
        image, "from pricing import apply_discount\napply_discount(1, 500)"
    )
    assert crash.exit_code == 1 and "ValueError: percent out of range" in crash.stdout_tail

    slow = await sandbox.run_probe(image, "import time\ntime.sleep(60)", timeout_s=2)
    assert slow.timed_out and slow.exit_code is None


async def test_a_missing_image_is_a_sandbox_error_not_a_test_result(sandbox: DockerSandbox) -> None:
    with pytest.raises(SandboxError, match="exit code 125"):
        await sandbox.run_pytest("ata-env:does-not-exist", test_files={})


async def test_many_runs_at_once_stay_within_the_concurrency_limit(
    docker_settings: Settings, snapshot: Path, tmp_path: Path
) -> None:
    limited = docker_settings.sandbox.model_copy(update={"max_concurrent_containers": 2})
    sandbox = DockerSandbox(limited, artifacts_dir=tmp_path / "artifacts")
    image = await image_for(sandbox, snapshot)
    probes = [sandbox.run_probe(image, f"print({n})") for n in range(6)]
    results = await asyncio.gather(*probes)
    assert sorted(result.stdout_tail.strip() for result in results) == [
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
    ]


async def test_a_package_in_a_src_folder_and_a_method_target_work(
    sandbox: DockerSandbox, tmp_path: Path
) -> None:
    root = tmp_path / "snapshot"
    (root / "src" / "shop").mkdir(parents=True)
    (root / "src" / "shop" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "shop" / "cart.py").write_text(
        "class Cart:\n"
        "    def __init__(self):\n"
        "        self.items = []\n"
        "\n"
        "    def total(self):\n"
        "        if not self.items:\n"
        "            return 0\n"
        "        return sum(self.items)\n",
        encoding="utf-8",
    )
    image = await image_for(sandbox, root)
    target = TargetRef(module="shop.cart", qualname="Cart.total")

    probe = await sandbox.run_probe(image, import_check(target))
    assert probe.exit_code == 0 and probe.stdout_tail.startswith("python 3."), probe.stdout_tail

    test = (
        "from shop.cart import Cart\n\n\ndef test_empty_cart():\n    assert Cart().total() == 0\n"
    )
    run = await sandbox.run_pytest(image, test_files={"test_t001.py": test}, coverage_module="shop")
    assert parse_junit(run.junit_xml, ["t001"])["t001"].outcome == "passed"
    coverage = parse_coverage(run.coverage_json, file="src/shop/cart.py", line_start=5, line_end=8)
    assert coverage is not None and coverage.missing_lines == (8,)


async def test_environment_build_installs_dependencies_and_captures_baseline_failures(
    sandbox: DockerSandbox, tmp_path: Path
) -> None:
    root = tmp_path / "snapshot"
    (root / "lib" / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    # Custom `lib/` layout is NOT on PYTHONPATH: it only works if `pip install .` runs during build.
    (root / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["setuptools"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "[project]\n"
        'name = "demo-pkg"\n'
        'version = "0.2.0"\n'
        "[tool.setuptools.packages.find]\n"
        'where = ["lib"]\n',
        encoding="utf-8",
    )
    (root / "lib" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "lib" / "pkg" / "core.py").write_text(
        "def ok():\n    return 42\n\n"
        "def broken_env():\n    raise FileNotFoundError('missing /etc/demo.conf')\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_core.py").write_text(
        "from importlib.metadata import version\n"
        "from pkg.core import broken_env, ok\n\n"
        "def test_ok():\n    assert ok() == 42\n    assert version('demo-pkg') == '0.2.0'\n\n"
        "def test_env():\n    broken_env()\n",
        encoding="utf-8",
    )

    image = await image_for(sandbox, root)
    probe = await sandbox.run_probe(
        image,
        "from importlib.metadata import version; from pkg.core import ok; print(version('demo-pkg'), ok())",
    )
    assert probe.exit_code == 0 and probe.stdout_tail.strip() == "0.2.0 42"

    baseline = await sandbox.run_pytest(image)
    assert baseline.exit_code == 1
    failures = parse_baseline_failures(baseline.junit_xml)
    assert len(failures) == 1
    assert "FileNotFoundError@" in failures[0] and "broken_env" in failures[0]
