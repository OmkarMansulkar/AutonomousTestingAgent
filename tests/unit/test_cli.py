from pathlib import Path

import pytest

from ata import cli
from ata.cli import Ping, _live_check, main
from ata.models import ModelRegistry
from ata.runner import RunResult, RunStatus
from ata.schemas import RepoRef, TargetRef
from ata.settings import Settings
from ata.state import initial_state
from tests.conftest import DEFAULT_CONFIG, PROJECT_ROOT
from tests.fakes import ScriptedChatModel, tool_call


@pytest.fixture
def config_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """What `ata` needs from the environment, without touching a real .env file."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ATA_DEFAULT_MODEL", "strong-test-model")


def test_a_missing_model_setting_is_a_usage_error_with_the_fix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["--config", str(DEFAULT_CONFIG), "doctor"]) == cli.EXIT_USAGE
    assert "ATA_DEFAULT_MODEL is not set" in capsys.readouterr().err


def test_a_missing_repository_is_a_usage_error(
    config_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["--config", str(DEFAULT_CONFIG), "run", str(tmp_path / "nowhere"), "--target", "m:f"]
    )
    assert code == cli.EXIT_USAGE
    assert "repository folder not found" in capsys.readouterr().err


@pytest.mark.parametrize("target", ["no_colon", "m:", "m:f(x)", "m; import os:f"])
def test_a_malformed_target_is_a_usage_error(
    config_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str], target: str
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    code = main(["--config", str(DEFAULT_CONFIG), "run", str(repo), "--target", target])
    assert code == cli.EXIT_USAGE
    assert "pkg.module:function" in capsys.readouterr().err


def test_a_command_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2
    assert "usage: ata" in capsys.readouterr().err


def test_doctor_reports_each_check_and_fails_without_a_key_or_docker(
    config_env: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", "")  # no docker command to be found
    code = main(["--config", str(DEFAULT_CONFIG), "doctor"])
    output = capsys.readouterr().out

    assert code == cli.EXIT_RUN_FAILED
    assert "[OK  ] configuration" in output
    assert "[OK  ] checkpointer: sqlite ready" in output
    assert "[FAIL] prompt explorer" in output, (
        "prompts are looked up relative to the working folder"
    )
    assert "[FAIL] docker" in output and "Install Docker Desktop" in output
    assert "[FAIL] model openai:strong-test-model" in output and "OPENAI_API_KEY" in output
    assert "[INFO] tracing: off" in output
    assert "problem(s) to fix" in output


async def test_the_live_check_passes_on_a_correct_answer_and_a_tool_call(
    settings: Settings,
) -> None:
    model = ScriptedChatModel(script=[Ping(word="pong", number=7), tool_call("add", a=2, b=3)])
    lines = await live_check(settings, model)
    assert lines[0][0] is True and "structured output" in lines[0][1] and "'pong', 7" in lines[0][2]
    assert lines[1] == (None, "tool calling openai:strong-test-model", "works")


async def test_the_live_check_fails_on_a_wrong_answer_but_tool_calling_only_informs(
    settings: Settings,
) -> None:
    model = ScriptedChatModel(
        script=[Ping(word="ping", number=7), RuntimeError("tools unsupported")]
    )
    lines = await live_check(settings, model)
    assert lines[0][0] is False
    assert lines[1][0] is None and "not working yet: RuntimeError" in lines[1][2]


async def test_the_live_check_requires_tool_calling_when_agent_mode_is_on(
    settings: Settings,
) -> None:
    model = ScriptedChatModel(
        script=[Ping(word="pong", number=7), RuntimeError("tools unsupported")]
    )
    lines: list[tuple[bool | None, str, str]] = []
    registry = ModelRegistry.from_models(settings.models, {"explorer": model})
    await _live_check(
        registry,
        "explorer",
        lambda ok, label, detail: lines.append((ok, label, detail)),
        require_tools=True,
    )
    assert lines[0][0] is True
    assert lines[1][0] is False and "not working yet: RuntimeError" in lines[1][2]


def test_cli_parser_accepts_investigate_mode_override() -> None:
    parsed = cli._parser().parse_args(
        ["run", "repo", "--target", "m:f", "--investigate-mode", "agent"]
    )
    assert parsed.investigate_mode == "agent"


def test_cli_parser_accepts_explore_mode_override() -> None:
    parsed = cli._parser().parse_args(["run", "repo", "--target", "m:f", "--explore-mode", "agent"])
    assert parsed.explore_mode == "agent"


def test_doctor_checks_explorer_agent_prompt_when_enabled(
    config_env: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PATH", "")
    config = tmp_path / "explore-agent.yaml"
    text = DEFAULT_CONFIG.read_text(encoding="utf-8").replace(
        "prompts_dir: prompts", f"prompts_dir: {(PROJECT_ROOT / 'prompts').as_posix()}"
    )
    text = text.replace("explore:\n    mode: fixed", "explore:\n    mode: agent")
    config.write_text(text, encoding="utf-8")
    main(["--config", str(config), "doctor"])
    output = capsys.readouterr().out
    assert "[OK  ] prompt explorer (agent): found" in output


def test_cli_parser_preserves_repo_url_and_accepts_ref() -> None:
    url = "https://github.com/acme/widgets.git"
    parsed = cli._parser().parse_args(["run", url, "--ref", "v1.2.0", "--target", "m:f"])
    assert parsed.repo == url
    assert parsed.ref == "v1.2.0"


def test_cli_rejects_ref_on_local_folder(
    config_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    code = main(
        ["--config", str(DEFAULT_CONFIG), "run", str(repo), "--ref", "main", "--target", "m:f"]
    )
    assert code == cli.EXIT_USAGE
    assert "--ref" in capsys.readouterr().err


async def live_check(
    settings: Settings, model: ScriptedChatModel
) -> list[tuple[bool | None, str, str]]:
    lines: list[tuple[bool | None, str, str]] = []
    registry = ModelRegistry.from_models(settings.models, {"explorer": model})
    await _live_check(
        registry, "explorer", lambda ok, label, detail: lines.append((ok, label, detail))
    )
    return lines


def test_a_missing_api_key_stops_a_run_before_it_starts(
    config_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    # A copy of the config that finds the shipped prompts, so only the key is missing.
    config = tmp_path / "config.yaml"
    text = DEFAULT_CONFIG.read_text(encoding="utf-8").replace(
        "prompts_dir: prompts", f"prompts_dir: {(PROJECT_ROOT / 'prompts').as_posix()}"
    )
    config.write_text(text, encoding="utf-8")
    assert main(["--config", str(config), "run", str(repo), "--target", "m:f"]) == cli.EXIT_USAGE
    error = capsys.readouterr().err
    assert "Cannot start" in error and "OPENAI_API_KEY" in error
    assert not (tmp_path / "runs").exists(), "nothing was copied for a run that cannot start"


def test_cli_parser_accepts_resume_and_runs() -> None:
    resumed = cli._parser().parse_args(
        ["resume", "20261205-000001-abc123", "--explore-mode", "agent", "--extend-wall-clock"]
    )
    assert resumed.command == "resume"
    assert resumed.run_id == "20261205-000001-abc123"
    assert resumed.explore_mode == "agent"
    assert resumed.extend_wall_clock is True

    listed = cli._parser().parse_args(["runs"])
    assert listed.command == "runs"


def test_cli_resume_missing_run_is_a_usage_error(
    config_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--config", str(DEFAULT_CONFIG), "resume", "missing-run-id"])
    assert code == cli.EXIT_USAGE
    assert "Cannot resume" in capsys.readouterr().err


def test_cli_runs_reports_empty_and_listed_runs(
    config_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--config", str(DEFAULT_CONFIG), "runs"]) == cli.EXIT_OK
    assert "No runs found" in capsys.readouterr().out

    async def fake_list_runs(_settings: Settings) -> list[RunStatus]:
        return [
            RunStatus(
                run_id="20261205-000002-abc123",
                run_dir=tmp_path / "runs" / "20261205-000002-abc123",
                target="pkg.mod:fn",
                status="interrupted",
                stop_reason=None,
                iteration=1,
                next_nodes=("generate_tests",),
                resumable=True,
            ),
            RunStatus(
                run_id="20261205-000001-def456",
                run_dir=tmp_path / "runs" / "20261205-000001-def456",
                target="pkg.mod:fn",
                status="completed",
                stop_reason="converged",
                iteration=2,
                next_nodes=(),
                resumable=False,
            ),
        ]

    monkeypatch.setattr(cli, "list_runs", fake_list_runs)
    assert main(["--config", str(DEFAULT_CONFIG), "runs"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "20261205-000002-abc123" in out and "next: generate_tests" in out
    assert "20261205-000001-def456" in out and "converged" in out


def test_cli_resume_forwards_options_and_prints_summary(
    config_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    settings: Settings,
) -> None:
    seen: dict[str, object] = {}

    async def fake_resume_agent(
        run_id: str,
        *,
        settings: Settings,
        extend_wall_clock: bool = False,
    ) -> RunResult:
        seen["run_id"] = run_id
        seen["explore_mode"] = settings.agents.explore.mode
        seen["extend_wall_clock"] = extend_wall_clock
        state = initial_state(
            RepoRef(url="https://example.com/repo.git"),
            TargetRef.parse("pkg.mod:fn"),
            settings=settings,
        )
        state["stop_reason"] = "converged"
        state["iteration"] = 1
        run_dir = tmp_path / "runs" / run_id
        return RunResult(
            run_id=run_id,
            run_dir=run_dir,
            report_markdown=run_dir / "report.md",
            report_json=run_dir / "report.json",
            state=state,
        )

    monkeypatch.setattr(cli, "resume_agent", fake_resume_agent)
    code = main(
        [
            "--config",
            str(DEFAULT_CONFIG),
            "resume",
            "20261205-000001-abc123",
            "--explore-mode",
            "agent",
            "--extend-wall-clock",
        ]
    )
    assert code == cli.EXIT_OK
    assert seen == {
        "run_id": "20261205-000001-abc123",
        "explore_mode": "agent",
        "extend_wall_clock": True,
    }
    out = capsys.readouterr().out
    assert "Target        pkg.mod:fn" in out
    assert "Stopped       converged" in out
