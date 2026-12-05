# Autonomous Testing Agent

An agent that finds bugs before developers do. Given a Python repository and one target
function, it reads the code, works out what the function is supposed to do, writes
pytest tests, runs them in a sandbox, and reports the failures it can back with
evidence. Built on LangGraph, LangChain and LangSmith.

**Status: Phase 8 (Persistent SQLite checkpointing and resumable runs).**
The agent accepts either a local repository folder or a remote/git URL (optionally pinned
with `--ref` to a branch, tag, or commit). During `prepare_env`, building the sandbox image
installs the target repository's own dependencies (`requirements.txt`, `pyproject.toml`,
`setup.py`, `setup.cfg`) inside the build container and runs any existing repository tests
to record `baseline_failures` so triage classifies pre-existing failures as `environment`.
The `explore` and `analyze_failure` stages support bounded tool-calling agent modes
(`--explore-mode agent`, `--investigate-mode agent`). After each pass, `assess` enforces
run budgets (`max_iterations`, `max_tokens`, `max_wall_clock_s`, `max_tests`) and uses the
`gaps` role to identify untested claims, uncovered branches, and missing test categories,
looping back to `generate_tests` until coverage converges or a budget is hit. Reported
bug candidates go through three fresh sandbox reruns for flakiness, an independent
`verifier` review, and test minimisation (`minimizer`) verified in the sandbox before the
final confidence score (up to 1.00) and report are emitted. Graph state is checkpointed
to `runs/<run id>/checkpoints.sqlite` after every step so interrupted or `node_failed` runs
can be inspected (`ata runs`) and resumed (`ata resume <run id>`).

## Project Description

**Autonomous Testing Agent (`ata`)** is an evidence-grounded, sandboxed bug-discovery system for Python repositories built on **LangGraph**, **LangChain**, **Pydantic**, and **LangSmith**. Given a local repository or remote Git URL (optionally pinned with `--ref`) and a target function or method (`pkg.module:function` or `pkg.module:Class.method`), the agent snapshots the codebase, builds an isolated Docker environment with the project's dependencies and baseline test results, explores the code to extract source-verified behavioral claims, and iteratively generates policy-checked `pytest` suites to uncover potential defects.

Every generated test executes inside a network-disabled, read-only Docker container with strict resource and timeout limits, and failures are triaged through deterministic prechecks and LLM investigation (supporting both `fixed` and bounded tool-calling `agent` modes). Candidate bugs undergo three fresh sandbox reruns to filter flakiness, an independent verification pass, and test minimization before receiving a confidence score and being emitted alongside runnable `failing_tests/`, `report.md`, and `report.json`—with step-by-step SQLite checkpointing (`ata resume`), YAML-based multi-provider model configuration, and a built-in evaluation suite (`evals.run_cases`, `evals.compare`).

## Setup

You need Python 3.12 or 3.13, and Docker Desktop running.

With Anaconda, create the environment with `conda create -n ata python=3.13` and
`conda activate ata`, then run only the `pip install` and `copy` lines below.

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
copy .env.example .env
```

macOS or Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

Then put your `OPENAI_API_KEY` in `.env`. To see traces in LangSmith, also set
`LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`.

`requirements.lock` pins every transitive dependency as well. To reproduce the exact
environment these files were tested in, run `python -m pip install -r requirements.lock`
before the `-e` install.

## Run it

Run every command from this folder.

```bash
ata doctor            # is this machine ready? config, prompts, Docker, API key, tracing
ata doctor --live     # the same, plus one tiny call to each configured model
```

Test one function:

```bash
ata run path/to/repo --target package.module:function
ata run https://github.com/org/repo.git --ref main --target package.module:function
ata run path/to/repo --target package.module:Class.method --context "Amounts are in cents."
ata runs                               # list runs and their checkpoint status
ata resume <run-id>                    # resume an interrupted or node_failed run
ata resume <run-id> --extend-wall-clock
```

The first run builds a base image (it pulls Python and installs pytest), which takes a
minute or two. Later runs reuse it.

The result is a folder `runs/<run id>/`:

| File | What it is |
| --- | --- |
| `report.md` | The bug report: bugs, questions for you, discarded tests, what the agent understood |
| `report.json` | The same content for tools |
| `failing_tests/` | One runnable pytest file per reported bug |
| `generated_tests/` | Every test the run produced |
| `snapshot/` | The copy of your repository the run worked on |
| `checkpoints.sqlite` | LangGraph SQLite checkpoints after every step, for `ata resume` |
| `logs/` | Image build and pytest logs |

Your repository is only read. Files named like `.env` or `*.pem` are not copied.

Run the agent on the six bundled cases (five with a seeded bug, one correct), check
each reported bug against the fixed version of the code, and record an experiment in
LangSmith (or pass `--local` to run offline without an API key):

```bash
python -m evals.run_cases
python -m evals.run_cases --case median_even
python -m evals.run_cases --local
python -m evals.run_cases --sync-only
```

Compare models or configuration files side by side on the same dataset:

```bash
python -m evals.compare --variant default=config/default.yaml --variant groq=config/groq.yaml
python -m evals.compare --variant strong=openai:gpt-6.1-sol --variant cheap=openai:gpt-6-luna
```

## Check the code

```bash
pytest                  # unit tests: no API key, no network, no Docker
pytest -m integration   # the sandbox and the cases against real Docker (no API key)
ruff check .
ruff format --check .
mypy
```

The unit tests remove every `*_API_KEY` from their environment and block network
connections, so they pass (or fail) the same way on every machine.

## Configuration

| File | Holds |
| --- | --- |
| `config/default.yaml` | Provider, limits per role, agent limits, budgets, sandbox limits |
| `.env` | Model names (`ATA_DEFAULT_MODEL`, `ATA_CHEAP_MODEL`) and API keys |
| `prompts/` | One folder of prompt files per role, with optional per-model overrides |

To switch provider, install its extra and change `provider` in the YAML:

```bash
python -m pip install -e ".[anthropic]"    # or [google], [ollama]
```

```yaml
models:
  default:
    provider: anthropic
    extra: {}            # the shipped value is an OpenAI-only setting
```

No source file names a provider or a model. `src/ata/models.py` is the only module that
creates a model, and a unit test fails if another module tries.

## How a run works

```text
prepare_env -> explore -> generate_tests -> run_tests -> analyze_failure -> verify -> assess -> (generate_tests | report)
```

1. **prepare_env** builds a Docker image holding a copy of the repository (installing its
   declared dependencies inside the build container), checks that the target imports, and
   runs the repository's existing test suite (when present) to record baseline failures.
2. **explore** shows a model the target, its tests and its callers, and gets back
   claims about intended behaviour, each with quoted evidence. Code looks every quote
   up; evidence that is not in the files counts for nothing.
3. **generate_tests** asks a model for tests per claim (or targeting remaining coverage
   gaps on follow-up passes). Code rejects tests that break the policy, repeat an
   earlier test or name no real claim.
4. **run_tests** runs them in a container with no network, a read-only filesystem, no
   capabilities, a non-root user and nothing mounted from your machine.
5. **analyze_failure** runs once per distinct failure. Code decides the obvious cases
   (a test that cannot import, a time limit); a model classifies the rest as a real
   bug, an incorrect test, an environment problem or unclear intent.
6. **verify** runs once per `real_bug` candidate: 3x fresh sandbox reruns reject flaky
   failures, an independent **verifier** confirms the evidence and test, and a
   **minimizer** shrinks the failing test and verifies the smaller test still fails.
7. **assess** checks run budgets (`max_iterations`, `max_tokens`, `max_wall_clock_s`,
   `max_tests`) and asks the **gaps** role whether untested claims or uncovered branches
   remain, looping back to **generate_tests** or ending at **report**. **report** writes
   the files.

Whatever goes wrong, a run ends with a report that says how far it got.

## Layout

```text
config/default.yaml     every tunable value
prompts/                system and user prompt per role
src/ata/
  cli.py                the `ata` command
  runner.py             one run, from a folder to a report
  graph.py              the workflow as a LangGraph graph
  nodes/                one module per step
  llm.py                call_structured: prompt, call, re-ask once, count tokens
  settings.py           typed settings from YAML and the environment
  models.py             the model factory and per-role registry
  prompts.py            prompt loader, per-model overrides, data delimiters
  schemas.py            stored domain models and model-facing schemas
  state.py              graph state, reducers, run context
  tracing.py            LangSmith run names, tags and metadata
  repo/                 snapshot, AST index, evidence grounding, context by rule
  sandbox/              Docker backend, in-container harness, result parsing, test policy
  triage/               failure grouping, code precheck, confidence scoring
  reporting/            report building and rendering
tests/
  fakes.py              scripted chat models, fake sandbox, in-memory repository
  unit/                 fast tests, no external services
  integration/          tests against real Docker
evals/
  dataset/cases/        seeded cases: buggy.py, fixed.py, meta.yaml, witness.py
  cases.py              case loader and repository materialiser
  langsmith_dataset.py  idempotent LangSmith dataset sync and offline examples
  evaluators.py         deterministic per-case and summary evaluators
  run_cases.py          runs the agent on the cases as a LangSmith experiment
  compare.py            compares models and configs side by side
```
