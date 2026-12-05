"""Sandbox probe tool for the investigator agent.

Probes run short Python snippets in an isolated container against the target repository
so the investigator can check hypotheses about runtime behaviour. Probe results show what
the code currently does, never what it is supposed to do.
"""

from dataclasses import dataclass

from langchain_core.tools import BaseTool, tool

from ata.sandbox.base import ProbeResult, Sandbox
from ata.tools.repo import wrap_bounded_data


@dataclass(frozen=True)
class ProbeRecord:
    """One probe executed by the investigator and its grounded summary text."""

    code: str
    exit_code: int | None
    timed_out: bool
    stdout_tail: str
    stderr_tail: str
    evidence_text: str


def format_probe_summary(result: ProbeResult) -> str:
    """Format a concise one-line summary of a probe run for grounding and reports."""
    parts = ["timed_out=True" if result.timed_out else f"exit_code={result.exit_code}"]
    stdout = " ".join(result.stdout_tail.split())
    stderr = " ".join(result.stderr_tail.split())
    if stdout:
        parts.append(f"stdout={stdout}")
    if stderr:
        parts.append(f"stderr={stderr}")
    return "; ".join(parts)


def make_probe_tool(
    sandbox: Sandbox,
    *,
    image: str | None,
    timeout_s: float,
    token: str,
    max_bytes: int,
    records: list[ProbeRecord],
) -> BaseTool:
    """Build an async ``run_probe`` tool that records every executed probe."""

    @tool
    async def run_probe(code: str) -> str:
        """Run a short Python snippet in the sandbox and return stdout/stderr."""
        if not code.strip():
            return "Probe code is empty; provide Python code to execute."
        if image is None:
            return "Sandbox image is unavailable; cannot run probes."
        try:
            result = await sandbox.run_probe(image, code, timeout_s=timeout_s)
        except Exception as exc:
            return f"Probe failed to run in sandbox ({type(exc).__name__}): {exc}"

        summary = format_probe_summary(result)
        records.append(
            ProbeRecord(
                code=code,
                exit_code=result.exit_code,
                timed_out=result.timed_out,
                stdout_tail=result.stdout_tail,
                stderr_tail=result.stderr_tail,
                evidence_text=summary,
            )
        )
        body = (
            f"exit_code: {result.exit_code}\n"
            f"timed_out: {result.timed_out}\n"
            f"stdout:\n{result.stdout_tail or '(empty)'}\n"
            f"stderr:\n{result.stderr_tail or '(empty)'}"
        )
        return wrap_bounded_data(body, token=token, label="probe_output", max_bytes=max_bytes)

    return run_probe
