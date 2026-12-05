"""A static check on generated tests, run before they reach the sandbox.

This is a quality gate, not a security boundary. It cheaply rejects tests that could
not tell us anything (they do not import the target, they skip themselves) or that reach
for things a unit test has no business touching. The sandbox is what actually contains
a test; this check only saves the cost of running bad ones.
"""

import ast
import hashlib
import re
import sys
import tomllib
from collections.abc import Collection

_ALLOWED_THIRD_PARTY = frozenset({"pytest"})
_PACKAGE_IMPORT_ALIASES = {
    "beautifulsoup4": "bs4",
    "pillow": "PIL",
    "python-dateutil": "dateutil",
    "pyyaml": "yaml",
    "scikit-learn": "sklearn",
}
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_FORBIDDEN_MODULES = frozenset(
    {
        "subprocess",
        "socket",
        "ctypes",
        "multiprocessing",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "webbrowser",
    }
)
_FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "os.system",
        "os.popen",
        "os.fork",
        "os.kill",
        "os._exit",
    }
)
_SELF_DISABLING = frozenset({"skip", "skipif", "xfail", "importorskip"})
_WRITING_METHODS = frozenset({"write_text", "write_bytes"})


def check_test_policy(
    code: str,
    *,
    target_packages: Collection[str],
    allowed_packages: Collection[str] = (),
) -> list[str]:
    """Return the reasons a generated test is not acceptable; empty means it may run.

    Args:
        code: The source of one test module.
        target_packages: Top-level package or module names that belong to the
            target under test. A test must import at least one of them.
        allowed_packages: Additional top-level repository modules or declared
            dependencies that a test may import alongside ``target_packages``.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"does not parse: {exc.msg} (line {exc.lineno})"]

    problems: list[str] = []
    imported: set[str] = set()
    uses_tmp_path = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append("uses a relative import")
            elif node.module:
                imported.add(node.module.split(".")[0])
        elif isinstance(node, ast.arg) and node.arg in ("tmp_path", "tmp_path_factory"):
            uses_tmp_path = True

    for name in sorted(imported):
        if name in _FORBIDDEN_MODULES:
            problems.append(f"imports {name}, which a unit test may not use")
        elif not (
            name in sys.stdlib_module_names
            or name in _ALLOWED_THIRD_PARTY
            or name in target_packages
            or name in allowed_packages
        ):
            problems.append(
                f"imports {name}, which is not the target, the standard library or pytest"
            )
    if not imported & set(target_packages):
        problems.append("does not import the code under test")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            called = _dotted_name(node.func)
            if called in _FORBIDDEN_CALLS:
                problems.append(f"calls {called}")
            if _writes_a_file(node, called) and not uses_tmp_path:
                problems.append("writes a file without using the tmp_path fixture")
        if isinstance(node, ast.Attribute) and node.attr in _SELF_DISABLING:
            owner = _dotted_name(node.value)
            if owner in ("pytest", "pytest.mark"):
                problems.append(
                    f"uses pytest {node.attr}, so it could pass without testing anything"
                )

    tests = _test_functions(tree)
    if len(tests) != 1:
        problems.append(f"must define exactly one test function, found {len(tests)}")
    return list(dict.fromkeys(problems))


def parse_declared_packages(
    *,
    pyproject_text: str | None = None,
    requirements_text: str | None = None,
) -> set[str]:
    """Extract likely importable package names from ``pyproject.toml`` / ``requirements.txt``."""
    names: set[str] = set()
    if pyproject_text:
        try:
            data = tomllib.loads(pyproject_text)
        except tomllib.TOMLDecodeError:
            data = {}
        project = data.get("project")
        if isinstance(project, dict):
            deps = project.get("dependencies")
            if isinstance(deps, list):
                for item in deps:
                    if isinstance(item, str):
                        _add_requirement_name(names, item)
    if requirements_text:
        for raw_line in requirements_text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or line.startswith(("-", ".")):
                continue
            _add_requirement_name(names, line)
    return names


def _add_requirement_name(names: set[str], requirement: str) -> None:
    match = _REQ_NAME_RE.match(requirement)
    if match is None:
        return
    raw = match.group(1).lower()
    alias = _PACKAGE_IMPORT_ALIASES.get(raw.replace("_", "-"))
    if alias:
        names.add(alias)
    names.add(raw.replace("-", "_").replace(".", "_"))


def code_fingerprint(code: str) -> str:
    """A hash that is equal for tests that differ only in layout, comments or the test's
    name, so the same test generated twice is run once."""
    tree = ast.parse(code)
    for function in _test_functions(tree):
        function.name = "test_"
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()[:16]


def _test_functions(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    found: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if node.name.startswith("test"):
                found.append(node)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            found.extend(
                member
                for member in node.body
                if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef)
                and member.name.startswith("test")
            )
    return found


def _dotted_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = _dotted_name(node.value)
        return f"{owner}.{node.attr}" if owner else ""
    return ""


def _writes_a_file(call: ast.Call, called: str) -> bool:
    # Checked on the attribute itself, so `Path("x").write_text(...)` is caught even
    # though the object it is called on has no simple dotted name.
    if isinstance(call.func, ast.Attribute) and call.func.attr in _WRITING_METHODS:
        return True
    if called != "open":
        return False
    mode: ast.expr | None = call.args[1] if len(call.args) > 1 else None
    for keyword in call.keywords:
        if keyword.arg == "mode":
            mode = keyword.value
    return (
        isinstance(mode, ast.Constant)
        and isinstance(mode.value, str)
        and any(flag in mode.value for flag in "wax+")
    )
