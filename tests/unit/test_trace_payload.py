"""What a run would upload to LangSmith, captured by a client that records instead of sending.

This goes through LangSmith's real tracing path (the LangChain tracer and the
``@traceable`` decorators on the sandbox), so it checks the shape of the actual trace:
one tree per run, sandbox calls nested under their node, and nothing sensitive in it.
"""

import json
from pathlib import Path
from typing import Any

from langsmith import Client
from langsmith.run_helpers import tracing_context

from ata.runner import run_agent
from ata.sandbox.docker import DockerSandbox, _Completed
from ata.settings import Settings
from tests.fakes import junit_xml
from tests.unit.test_pipeline import DID_NOT_RAISE, PRICING, WRONG_ROUNDING, models_for


class RecordingClient(Client):
    """A LangSmith client whose uploads go into a list. Nothing leaves the process."""

    def __init__(self) -> None:
        super().__init__(
            api_key="lsv2-not-a-real-key", api_url="http://127.0.0.1:9", auto_batch_tracing=False
        )
        self.created: list[dict[str, Any]] = []
        self.updated: dict[str, dict[str, Any]] = {}

    def create_run(self, name: str, inputs: dict[str, Any], run_type: str, **kwargs: Any) -> None:
        self.created.append({"name": name, "inputs": inputs, "run_type": run_type, **kwargs})

    def update_run(self, run_id: Any, **kwargs: Any) -> None:
        self.updated[str(run_id)] = kwargs


class DockerlessSandbox(DockerSandbox):
    """The real, traced sandbox methods with the two Docker calls replaced."""

    async def _image_exists(self, tag: str) -> bool:
        return True

    async def _run_harness(
        self, image: str, request: Any, tests: Any, limit: float
    ) -> tuple[_Completed, dict[str, bytes]]:
        done = _Completed(0, b"", b"", False, False, 0.1)
        if request["mode"] == "probe":
            return done, {"meta.json": b'{"exit_code": 0}', "probe.log": b"python 3.13.1\n"}
        all_outcomes: dict[str, Any] = {
            "test_t001.py": ("t001", "passed"),
            "test_t002.py": ("t002", ("failed", DID_NOT_RAISE)),
            "test_t003.py": ("t003", ("failed", WRONG_ROUNDING)),
        }
        outcomes = dict(all_outcomes[name] for name in tests if name in all_outcomes)
        return done, {"meta.json": b'{"exit_code": 1}', "junit.xml": junit_xml(outcomes).encode()}


async def test_a_run_is_one_trace_with_sandbox_calls_nested_and_nothing_sensitive(
    tmp_path: Path, settings: Settings, monkeypatch: Any
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pricing.py").write_text(PRICING, encoding="utf-8")
    run_settings = settings.model_copy(
        update={"runs_dir": tmp_path / "runs", "prompts_dir": Path(__file__).parents[2] / "prompts"}
    )
    models, _ = models_for(run_settings)
    client = RecordingClient()

    with tracing_context(enabled=True, client=client, project_name="unit-test"):
        result = await run_agent(
            repo,
            "pricing:apply_discount",
            settings=run_settings,
            models=models,
            sandbox=DockerlessSandbox(run_settings.sandbox, artifacts_dir=tmp_path / "artifacts"),
        )

    assert result.state["stop_reason"] == "converged"
    runs = {str(item["id"]): item for item in client.created}
    roots = [item for item in runs.values() if not item.get("parent_run_id")]
    assert [root["name"] for root in roots] == ["ata:pricing:apply_discount"], "one run, one trace"

    def node_of(item: dict[str, Any]) -> str | None:
        return (item.get("extra") or {}).get("metadata", {}).get("langgraph_node")  # type: ignore[no-any-return]

    tools = [item for item in runs.values() if item["run_type"] == "tool"]
    assert sorted((item["name"], node_of(item)) for item in tools) == [
        ("sandbox.build", "prepare_env"),
        ("sandbox.run_probe", "prepare_env"),
        ("sandbox.run_pytest", "run_tests"),
        ("sandbox.run_pytest", "verify"),
        ("sandbox.run_pytest", "verify"),
        ("sandbox.run_pytest", "verify"),
        ("sandbox.run_pytest", "verify"),
    ]
    initial_pytest = next(
        item
        for item in tools
        if item["name"] == "sandbox.run_pytest" and node_of(item) == "run_tests"
    )
    assert initial_pytest["inputs"]["test_files"] == [
        "test_t001.py",
        "test_t002.py",
        "test_t003.py",
    ], "file names are recorded, not their source"
    assert all("def test_" not in json.dumps(item["inputs"], default=str) for item in tools)
    pytest_output = client.updated[str(initial_pytest["id"])]["outputs"]
    assert pytest_output["exit_code"] == 1 and pytest_output["junit_chars"] > 0
    assert "junit_xml" not in pytest_output, "the result file itself is not uploaded"

    models_called = [item for item in runs.values() if item["run_type"] == "llm"]
    assert sorted(node_of(item) or "" for item in models_called) == [
        "analyze_failure",
        "analyze_failure",
        "assess",
        "explore",
        "generate_tests",
        "verify",
        "verify",
    ]
    for item in models_called:
        assert item["extra"]["metadata"]["ata_run_id"] == result.run_id

    everything = json.dumps(client.created, default=str) + json.dumps(client.updated, default=str)
    assert "sk-host-secret" not in everything and "lsv2-not-a-real-key" not in everything
