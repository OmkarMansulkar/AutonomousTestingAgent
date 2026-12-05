"""Unit tests for the read-only repository tools and sandbox probe tool."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from ata.repo.index import RepoAccessError
from ata.sandbox.base import ProbeResult
from ata.tools import (
    ProbeRecord,
    cap_tool_result,
    make_probe_tool,
    make_repo_tools,
    wrap_bounded_data,
)
from tests.fakes import FakeRepoIndex, FakeSandbox, probe_result

REPO = {
    "pkg/pricing.py": (
        "def apply_discount(price: float, percent: float) -> float:\n"
        '    """Return price reduced by percent."""\n'
        "    return price * (1 - percent / 100)\n"
        "\n"
        "def checkout(total: float) -> float:\n"
        "    return apply_discount(total, 10)\n"
    ),
    "tests/test_pricing.py": (
        "from pkg.pricing import apply_discount\n\n"
        "def test_basic():\n"
        "    assert apply_discount(100, 10) == 90\n"
    ),
}


def test_cap_tool_result_and_wrap_bounded_data_respect_byte_limit() -> None:
    long_text = "é" * 300 + "\nline2"
    capped = cap_tool_result(long_text, 120)
    assert len(capped.encode("utf-8")) <= 120
    assert "truncated" in capped

    wrapped = wrap_bounded_data(
        "line\n" * 200,
        token="tok123",
        label="file",
        source="pkg/pricing.py",
        max_bytes=220,
    )
    assert len(wrapped.encode("utf-8")) <= 220
    assert wrapped.startswith('<data-tok123 label="file" source="pkg/pricing.py">')
    assert wrapped.endswith("</data-tok123>")


async def test_repo_tools_wrap_results_and_handle_errors() -> None:
    tools = {
        tool.name: tool
        for tool in make_repo_tools(FakeRepoIndex(REPO), token="abc999", max_bytes=4000)
    }
    assert set(tools) == {
        "list_dir",
        "read_file",
        "search_code",
        "find_definition",
        "find_callers",
        "find_tests",
    }

    listing = await tools["list_dir"].ainvoke({"path": ""})
    assert "<data-abc999" in listing and "pkg/" in listing

    file_out = await tools["read_file"].ainvoke({"path": "pkg/pricing.py", "start": 1, "end": 3})
    assert "   1 | def apply_discount" in file_out and "</data-abc999>" in file_out

    search_out = await tools["search_code"].ainvoke({"pattern": r"percent / 100"})
    assert "pkg/pricing.py:3:" in search_out

    def_out = await tools["find_definition"].ainvoke({"symbol": "apply_discount"})
    assert "pkg/pricing.py lines 1-3" in def_out

    callers_out = await tools["find_callers"].ainvoke({"symbol": "apply_discount"})
    assert "pkg/pricing.py:6:" in callers_out

    tests_out = await tools["find_tests"].ainvoke({"symbol": "apply_discount"})
    assert "tests/test_pricing.py:4:" in tests_out

    missing = await tools["read_file"].ainvoke({"path": "nope.py"})
    assert "Error reading nope.py" in missing

    bad_range = await tools["read_file"].ainvoke({"path": "pkg/pricing.py", "start": 5, "end": 2})
    assert "Invalid line range" in bad_range

    with pytest.raises(ValidationError):
        await tools["read_file"].ainvoke({"path": "pkg/pricing.py", "line_start": 2, "line_end": 3})

    bad_regex = await tools["search_code"].ainvoke({"pattern": "[unclosed"})
    assert "Invalid search pattern" in bad_regex

    # Ensure path traversal is still blocked by RepoIndex.
    escape = await tools["read_file"].ainvoke({"path": "../secret.txt"})
    assert "leaves the snapshot" in escape
    assert isinstance(RepoAccessError(), LookupError)


async def test_probe_tool_records_execution_and_handles_edge_cases() -> None:
    records: list[ProbeRecord] = []
    sandbox = FakeSandbox(probes=[probe_result(exit_code=0, stdout="105.0\n", stderr="")])
    tool = make_probe_tool(
        sandbox,
        image="ata-env:fake",
        timeout_s=10,
        token="tok777",
        max_bytes=2000,
        records=records,
    )

    out = await tool.ainvoke({"code": "print(105.0)"})
    assert "<data-tok777" in out and "105.0" in out and "</data-tok777>" in out
    assert len(records) == 1
    assert records[0].evidence_text == "exit_code=0; stdout=105.0"

    empty = await tool.ainvoke({"code": "   "})
    assert "empty" in empty and len(records) == 1

    no_image = make_probe_tool(
        sandbox, image=None, timeout_s=10, token="tok777", max_bytes=2000, records=records
    )
    assert "unavailable" in await no_image.ainvoke({"code": "print(1)"})

    class BrokenSandbox(FakeSandbox):
        async def run_probe(
            self, image: str, code: str, *, timeout_s: float | None = None
        ) -> ProbeResult:
            raise RuntimeError("boom")

    broken_tool = make_probe_tool(
        BrokenSandbox(),
        image="ata-env:fake",
        timeout_s=10,
        token="tok777",
        max_bytes=2000,
        records=records,
    )
    err = await broken_tool.ainvoke({"code": "print(1)"})
    assert "Probe failed to run" in err and "boom" in err

    # Verify FakeSandbox didn't get extra calls from failed/empty paths
    assert len(sandbox.calls_to("run_probe")) == 1
    assert Path("pricing.py").name == "pricing.py"
