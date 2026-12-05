"""Snapshot, AST index, evidence grounding and rule-based context, on a small real tree."""

import shutil
import subprocess
from pathlib import Path

import pytest

from ata.repo.ast_index import AstRepoIndex, TargetNotFoundError, is_test_file, module_name
from ata.repo.context import build_context_pack, render_context, seed_context
from ata.repo.grounding import ground_evidence
from ata.repo.index import RepoAccessError, RepoIndex
from ata.repo.snapshot import SnapshotError, clone_repo, is_repo_url, snapshot_repo
from ata.schemas import Evidence, EvidenceKind, TargetRef

PRICING = '''"""Price helpers."""

RATE = 0.2


def apply_discount(price: float, percent: float) -> float:
    """Return price reduced by percent.

    Raises ValueError if percent is not between 0 and 100.
    """
    if percent > 100:
        raise ValueError("percent out of range")
    return round_money(price * (1 - percent / 100))


def round_money(value: float) -> float:
    return round(value, 2)


class Cart:
    """A list of prices."""

    def __init__(self) -> None:
        self.items: list[float] = []

    def total(self, percent: float = 0) -> float:
        """Sum of the items after the discount."""
        return apply_discount(sum(self.items), percent)
'''
TESTS = """from shop.pricing import apply_discount


def test_ten_percent():
    assert apply_discount(100, 10) == 90
"""


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "src" / "shop").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / ".git").mkdir()
    (root / ".venv" / "lib").mkdir(parents=True)
    (root / "src" / "shop" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "shop" / "pricing.py").write_text(PRICING, encoding="utf-8")
    (root / "src" / "shop" / "broken.py").write_text("def oops(:\n", encoding="utf-8")
    (root / "tests" / "test_pricing.py").write_text(TESTS, encoding="utf-8")
    (root / "README.md").write_text("Use apply_discount.\n", encoding="utf-8")
    (root / ".env").write_text("OPENAI_API_KEY=sk-secret\n", encoding="utf-8")
    (root / "deploy.pem").write_text("-----BEGIN PRIVATE KEY-----\n", encoding="utf-8")
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / ".git" / "refs" / "heads").mkdir(parents=True)
    (root / ".git" / "refs" / "heads" / "main").write_text("abc123def\n", encoding="utf-8")
    (root / ".venv" / "lib" / "site.py").write_text("x = 1\n", encoding="utf-8")
    return root


@pytest.fixture
def index(source: Path, tmp_path: Path) -> AstRepoIndex:
    return AstRepoIndex(snapshot_repo(source, tmp_path / "run" / "snapshot").root)


# ------------------------------------------------------------------------ snapshot


def test_snapshot_copies_source_and_leaves_out_what_must_not_travel(
    source: Path, tmp_path: Path
) -> None:
    snapshot = snapshot_repo(source, tmp_path / "run" / "snapshot")
    copied = sorted(
        p.relative_to(snapshot.root).as_posix() for p in snapshot.root.rglob("*") if p.is_file()
    )

    assert copied == [
        "README.md",
        "src/shop/__init__.py",
        "src/shop/broken.py",
        "src/shop/pricing.py",
        "tests/test_pricing.py",
    ]
    assert snapshot.file_count == 5
    assert snapshot.commit == "abc123def"
    assert any(".env" in entry and "credentials" in entry for entry in snapshot.skipped)
    assert any("deploy.pem" in entry for entry in snapshot.skipped)
    assert (source / ".env").exists(), "the original is never modified"


def test_snapshot_digest_follows_content(source: Path, tmp_path: Path) -> None:
    first = snapshot_repo(source, tmp_path / "a")
    again = snapshot_repo(source, tmp_path / "b")
    (source / "README.md").write_text("changed\n", encoding="utf-8")
    changed = snapshot_repo(source, tmp_path / "c")
    assert first.digest == again.digest != changed.digest


def test_snapshot_skips_symbolic_links(source: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("private\n", encoding="utf-8")
    try:
        (source / "link.txt").symlink_to(outside)
    except OSError:
        pytest.skip("this platform does not allow creating symbolic links here")
    snapshot = snapshot_repo(source, tmp_path / "snap")
    assert not (snapshot.root / "link.txt").exists()
    assert any("link.txt" in entry and "symbolic link" in entry for entry in snapshot.skipped)


def test_snapshot_leaves_out_excluded_folders_and_itself(source: Path) -> None:
    (source / "runs" / "old").mkdir(parents=True)
    (source / "runs" / "old" / "report.md").write_text("old\n", encoding="utf-8")
    snapshot = snapshot_repo(
        source, source / "runs" / "new" / "snapshot", exclude=[source / "runs"]
    )
    assert not (snapshot.root / "runs").exists()


def test_snapshot_refuses_a_missing_or_empty_source_and_an_existing_destination(
    source: Path, tmp_path: Path
) -> None:
    with pytest.raises(SnapshotError, match="not found"):
        snapshot_repo(tmp_path / "nowhere", tmp_path / "x")
    (tmp_path / "empty").mkdir()
    with pytest.raises(SnapshotError, match="no files"):
        snapshot_repo(tmp_path / "empty", tmp_path / "y")
    (tmp_path / "taken").mkdir()
    with pytest.raises(SnapshotError, match="already exists"):
        snapshot_repo(source, tmp_path / "taken")


# --------------------------------------------------------------------------- index


def test_index_satisfies_the_protocol_and_reads_files(index: AstRepoIndex) -> None:
    assert isinstance(index, RepoIndex)
    assert index.list_dir() == ["README.md", "src/", "tests/"]
    assert index.list_dir("src/shop") == ["__init__.py", "broken.py", "pricing.py"]
    span = index.read_file("src/shop/pricing.py", 6, 7)
    assert span.text.splitlines() == [
        "def apply_discount(price: float, percent: float) -> float:",
        '    """Return price reduced by percent.',
    ]
    assert index.read_file("README.md").line_end == 1


@pytest.mark.parametrize(
    "path",
    ["../outside.txt", "/etc/passwd", "src/../../x", "C:\\Windows\\win.ini", "src\\..\\..\\x"],
)
def test_index_refuses_paths_that_leave_the_snapshot(index: AstRepoIndex, path: str) -> None:
    with pytest.raises(RepoAccessError, match="leaves the snapshot"):
        index.read_file(path)
    with pytest.raises(RepoAccessError, match="leaves the snapshot"):
        index.list_dir(path)


def test_index_reports_missing_files(index: AstRepoIndex) -> None:
    with pytest.raises(RepoAccessError, match="no such file"):
        index.read_file("src/shop/missing.py")
    with pytest.raises(RepoAccessError, match="no such folder"):
        index.list_dir("nowhere")


def test_index_searches_with_a_glob_and_a_limit(index: AstRepoIndex) -> None:
    hits = index.search_code(r"percent / 100", glob="src/*/*.py")
    assert [(hit.file, hit.line) for hit in hits] == [("src/shop/pricing.py", 13)]
    assert len(index.search_code("apply_discount", limit=2)) == 2
    with pytest.raises(ValueError, match="invalid search pattern"):
        index.search_code("(unclosed")


def test_index_finds_definitions_by_any_spelling(index: AstRepoIndex) -> None:
    for symbol in ("apply_discount", "shop.pricing.apply_discount", "shop.pricing:apply_discount"):
        (span,) = index.find_definition(symbol)
        assert (span.file, span.line_start, span.line_end) == ("src/shop/pricing.py", 6, 13)
    (method,) = index.find_definition("Cart.total")
    assert method.line_start == 26
    assert index.find_definition("no_such_thing") == []


def test_index_separates_callers_from_tests(index: AstRepoIndex) -> None:
    callers = [(hit.file, hit.line) for hit in index.find_callers("apply_discount")]
    assert callers == [("src/shop/pricing.py", 28)]
    tests = {(hit.file, hit.line) for hit in index.find_tests("shop.pricing.apply_discount")}
    assert tests == {("tests/test_pricing.py", 1), ("tests/test_pricing.py", 5)}


def test_a_file_that_does_not_parse_is_skipped_not_fatal(index: AstRepoIndex) -> None:
    assert "src/shop/broken.py" in index.python_files()
    assert all(definition.span.file != "src/shop/broken.py" for definition in index.definitions())


def test_module_names_and_test_files() -> None:
    assert module_name("src/shop/pricing.py") == "shop.pricing"
    assert module_name("shop/__init__.py") == "shop"
    assert module_name("pricing.py") == "pricing"
    assert is_test_file("tests/helpers.py") and is_test_file("pkg/test_x.py")
    assert is_test_file("pkg/x_test.py") and not is_test_file("pkg/contest.py")


def test_top_level_modules_cover_flat_and_src_layouts(index: AstRepoIndex) -> None:
    assert index.top_level_modules() == {"shop"}


def test_target_is_located_with_its_file_and_lines(index: AstRepoIndex) -> None:
    function = index.resolve_target(TargetRef.parse("shop.pricing:apply_discount"))
    assert (function.file, function.line_start, function.line_end) == ("src/shop/pricing.py", 6, 13)
    method = index.resolve_target(TargetRef.parse("shop.pricing:Cart.total"))
    assert (method.line_start, method.line_end) == (26, 28)


def test_a_missing_target_says_what_is_there(index: AstRepoIndex) -> None:
    with pytest.raises(TargetNotFoundError, match="apply_discount, round_money"):
        index.resolve_target(TargetRef.parse("shop.pricing:apply_discont"))
    with pytest.raises(TargetNotFoundError, match=r"no module named shop\.prices"):
        index.resolve_target(TargetRef.parse("shop.prices:apply_discount"))
    with pytest.raises(TargetNotFoundError, match="is a class"):
        index.resolve_target(TargetRef.parse("shop.pricing:Cart"))


# ----------------------------------------------------------------------- grounding


def cite(quote: str, *, kind: EvidenceKind = "docstring", line: int | None = 1) -> Evidence:
    file = None if kind == "user_context" else "src/shop/pricing.py"
    return Evidence(kind=kind, file=file, line_start=line, line_end=line, quote=quote)


def test_a_real_quote_is_grounded_and_its_lines_are_corrected(index: AstRepoIndex) -> None:
    (item,) = ground_evidence(
        index, [cite("Raises ValueError if percent is not between 0 and 100.")]
    )
    assert item.grounded and (item.line_start, item.line_end) == (9, 9)


def test_a_quote_may_span_lines_and_differ_in_whitespace(index: AstRepoIndex) -> None:
    quote = 'if percent > 100:\n            raise   ValueError("percent out of range")'
    (item,) = ground_evidence(index, [cite(quote)])
    assert item.grounded and (item.line_start, item.line_end) == (11, 12)


def test_line_number_prefixes_copied_from_the_prompt_are_ignored(index: AstRepoIndex) -> None:
    quote = '  11 |     if percent > 100:\n  12 |         raise ValueError("percent out of range")'
    (item,) = ground_evidence(index, [cite(quote)])
    assert item.grounded and item.quote.startswith("if percent > 100:")


@pytest.mark.parametrize(
    "quote",
    [
        "Raises ValueError if percent is negative.",  # plausible, but not in the file
        "Raises ValueError if percent is not between 0 and 1000.",  # altered
        "if",  # too short to mean anything
        "",
    ],
)
def test_invented_altered_or_trivial_quotes_are_not_grounded(
    index: AstRepoIndex, quote: str
) -> None:
    (item,) = ground_evidence(index, [cite(quote)])
    assert item.grounded is False


def test_a_quote_in_a_missing_or_outside_file_is_not_grounded(index: AstRepoIndex) -> None:
    quote = "Return price reduced by percent."
    for file in ("src/shop/gone.py", "../../etc/passwd"):
        evidence = Evidence(kind="docstring", file=file, line_start=1, line_end=1, quote=quote)
        assert ground_evidence(index, [evidence])[0].grounded is False


def test_the_occurrence_nearest_the_cited_line_wins(index: AstRepoIndex) -> None:
    (near_top,) = ground_evidence(index, [cite("percent: float", line=6)])
    (near_end,) = ground_evidence(index, [cite("percent: float", line=26)])
    assert (near_top.line_start, near_end.line_start) == (6, 26)


def test_the_developers_note_is_grounded_against_the_note(index: AstRepoIndex) -> None:
    note = "Discounts above 100 percent are a data entry error."
    found, absent = ground_evidence(
        index,
        [
            cite("above 100 percent are a data entry error", kind="user_context"),
            cite("negative discounts are allowed", kind="user_context"),
        ],
        user_context=note,
    )
    assert found.grounded and found.file is None
    assert absent.grounded is False
    assert (
        ground_evidence(index, [cite("above 100 percent", kind="user_context")])[0].grounded
        is False
    )


def test_a_short_name_can_be_grounded_as_name_only(index: AstRepoIndex) -> None:
    (item,) = ground_evidence(index, [cite("Cart", kind="name_only")])
    assert item.grounded


def test_probe_evidence_is_grounded_only_against_recorded_probe_outputs(
    index: AstRepoIndex,
) -> None:
    found, absent = ground_evidence(
        index,
        [
            cite("exit_code=0; stdout=105.0", kind="probe"),
            cite("exit_code=0; stdout=999.0", kind="probe"),
        ],
        probe_outputs=["exit_code=0; stdout=105.0\n105.0\n"],
    )
    assert found.grounded and found.file is None
    assert found.line_start is None and found.line_end is None
    assert absent.grounded is False
    assert (
        ground_evidence(index, [cite("exit_code=0; stdout=105.0", kind="probe")])[0].grounded
        is False
    )


# ------------------------------------------------------------------------- context


def test_context_starts_with_the_target_and_adds_what_surrounds_it(index: AstRepoIndex) -> None:
    target = index.resolve_target(TargetRef.parse("shop.pricing:apply_discount"))
    blocks = seed_context(index, target, max_chars=20_000)
    kinds = [block.kind for block in blocks]

    assert kinds[0] == "target"
    assert set(kinds) == {"target", "module_top", "existing_test", "caller", "callee"}
    callee = next(block for block in blocks if block.kind == "callee")
    assert callee.span.text.startswith("def round_money")
    test = next(block for block in blocks if block.kind == "existing_test")
    assert "assert apply_discount(100, 10) == 90" in test.span.text


def test_a_method_gets_the_part_of_its_class_above_it(index: AstRepoIndex) -> None:
    target = index.resolve_target(TargetRef.parse("shop.pricing:Cart.total"))
    blocks = seed_context(index, target, max_chars=20_000)
    assert [block.kind for block in blocks][:3] == ["target", "class", "module_top"]
    head = blocks[1].span
    assert head.text.startswith("class Cart:") and "def __init__" in head.text
    assert target.line_start is not None
    assert head.line_end == target.line_start - 1, "the class head stops where the target starts"
    assert blocks[2].span.line_end < head.line_start, "the module top stops where the class starts"


def test_the_target_is_kept_even_when_the_budget_is_tiny(index: AstRepoIndex) -> None:
    target = index.resolve_target(TargetRef.parse("shop.pricing:apply_discount"))
    blocks = seed_context(index, target, max_chars=10)
    assert [block.kind for block in blocks] == ["target"]


def test_rendered_context_is_numbered_and_wrapped_as_data(index: AstRepoIndex) -> None:
    target = index.resolve_target(TargetRef.parse("shop.pricing:apply_discount"))
    blocks = seed_context(index, target, max_chars=20_000)
    text = render_context(blocks, token="tok123")

    assert text.startswith('<data-tok123 label="target" source="src/shop/pricing.py lines 6-13">')
    assert "   6 | def apply_discount(price: float, percent: float) -> float:" in text
    assert text.count("<data-tok123 ") == text.count("</data-tok123>") == len(blocks)

    pack = build_context_pack(blocks)
    assert pack.refs[0].reason == "target" and pack.refs[0].line_start == 6
    assert pack.token_estimate > 0


# ----------------------------------------------------------- Phase 6: URL & whole-repo


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("https://github.com/acme/widgets.git", True),
        ("http://localhost/repo.git", True),
        ("ssh://git@github.com/acme/widgets.git", True),
        ("git://example.com/repo.git", True),
        ("file:///tmp/repo", True),
        ("git@github.com:acme/widgets.git", True),
        (Path("/tmp/repo"), False),
        ("C:\\Users\\omkar\\repo", False),
        ("C:/Users/omkar/repo", False),
        ("./relative/repo", False),
        ("", False),
    ],
)
def test_is_repo_url_distinguishes_urls_from_local_paths(
    source: str | Path, expected: bool
) -> None:
    assert is_repo_url(source) is expected


def _git(repo: Path, *args: str) -> str:
    git_exe = shutil.which("git")
    assert git_exe is not None, "git must be installed to run git snapshot tests"
    done = subprocess.run(  # noqa: S603 - test helper driving local git repo
        [git_exe, "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def test_snapshot_clones_from_url_at_default_branch_tag_and_commit(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-b", "main")
    (origin / "pkg").mkdir()
    (origin / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (origin / "pkg" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
    )
    (origin / ".env").write_text("SECRET=123\n", encoding="utf-8")
    _git(origin, "add", "pkg/__init__.py", "pkg/math_ops.py")
    _git(origin, "commit", "-m", "v1")
    first_sha = _git(origin, "rev-parse", "HEAD")
    _git(origin, "tag", "v1.0")

    (origin / "pkg" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b + 1\n", encoding="utf-8"
    )
    _git(origin, "add", "pkg/math_ops.py")
    _git(origin, "commit", "-m", "v2")
    second_sha = _git(origin, "rev-parse", "HEAD")

    url = origin.resolve().as_uri()

    latest = snapshot_repo(url, tmp_path / "snap-latest")
    assert latest.commit == second_sha
    assert not (latest.root / ".git").exists()
    assert not (latest.root / ".env").exists()
    assert "a + b + 1" in (latest.root / "pkg" / "math_ops.py").read_text(encoding="utf-8")

    tagged = snapshot_repo(url, tmp_path / "snap-tag", ref="v1.0")
    assert tagged.commit == first_sha
    assert "return a + b\n" in (tagged.root / "pkg" / "math_ops.py").read_text(encoding="utf-8")

    pinned_full = snapshot_repo(url, tmp_path / "snap-sha-full", ref=first_sha)
    assert pinned_full.commit == first_sha
    assert pinned_full.digest == tagged.digest

    pinned_short = snapshot_repo(url, tmp_path / "snap-sha-short", ref=first_sha[:8])
    assert pinned_short.commit == first_sha

    with pytest.raises(SnapshotError, match="git"):
        snapshot_repo(url, tmp_path / "snap-missing", ref="no-such-ref")

    with pytest.raises(SnapshotError, match="--ref"):
        snapshot_repo(origin, tmp_path / "snap-local-ref", ref="main")

    with pytest.raises(SnapshotError, match="unsupported repository URL"):
        snapshot_repo("ext::echo pwned", tmp_path / "snap-unsafe")


def test_clone_repo_explains_missing_git_command(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="Install git"):
        clone_repo("https://example.com/org/repo.git", tmp_path / "snap", git="no-such-git-cmd")


def test_whole_repo_indexing_resolves_reexports_and_ranks_callers_and_callees(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    (root / "src" / "shop").mkdir(parents=True)
    (root / "src" / "other").mkdir(parents=True)
    (root / "tests").mkdir()

    (root / "src" / "shop" / "__init__.py").write_text(
        "from .pricing import apply_discount, Cart\n", encoding="utf-8"
    )
    (root / "src" / "shop" / "helpers.py").write_text(
        "def normalize_rate(rate: float) -> float:\n    return rate / 100\n", encoding="utf-8"
    )
    (root / "src" / "shop" / "pricing.py").write_text(
        "from .helpers import normalize_rate\n\n"
        "def apply_discount(price: float, percent: float) -> float:\n"
        '    """Discount price."""\n'
        "    return price * (1 - normalize_rate(percent))\n\n"
        "class Cart:\n"
        "    def total(self, amount: float) -> float:\n"
        "        return apply_discount(amount, 10)\n",
        encoding="utf-8",
    )
    (root / "src" / "other" / "a_legacy.py").write_text(
        "def normalize_rate(x: float) -> float:\n    return x\n\n"
        "def run() -> float:\n    return apply_discount(1, 2)\n",
        encoding="utf-8",
    )
    (root / "src" / "shop" / "checkout.py").write_text(
        "from shop.pricing import apply_discount\n\n"
        "def bill(subtotal: float) -> float:\n"
        "    return apply_discount(subtotal, 5)\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_unrelated.py").write_text(
        "# mentions apply_discount in passing\ndef test_noop():\n    assert 1 == 1\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_shop.py").write_text(
        "from shop.pricing import apply_discount\n\n"
        "def test_ok():\n    assert apply_discount(100, 10) == 90\n",
        encoding="utf-8",
    )

    index = AstRepoIndex(snapshot_repo(root, tmp_path / "snap").root)
    assert isinstance(index, RepoIndex)
    assert index.top_level_modules() == {"other", "shop"}
    assert "src/shop/pricing.py" in index.python_files()

    # Re-export resolution via shop/__init__.py
    reexported = index.resolve_target(TargetRef.parse("shop:apply_discount"))
    assert (reexported.file, reexported.line_start) == ("src/shop/pricing.py", 3)
    reexported_method = index.resolve_target(TargetRef.parse("shop:Cart.total"))
    assert (reexported_method.file, reexported_method.line_start) == ("src/shop/pricing.py", 8)

    # Qualified find_callers / find_tests rank files importing shop.pricing first
    callers = index.find_callers("shop.pricing.apply_discount")
    assert [c.file for c in callers][:2] == ["src/shop/pricing.py", "src/shop/checkout.py"]
    assert callers[-1].file == "src/other/a_legacy.py"
    tests = index.find_tests("shop.pricing.apply_discount")
    assert tests[0].file == "tests/test_shop.py"

    # seed_context prefers the imported shop.helpers.normalize_rate over other.a_legacy
    resolved = index.resolve_target(TargetRef.parse("shop.pricing:apply_discount"))
    blocks = seed_context(index, resolved, max_chars=20_000)
    callees = [b for b in blocks if b.kind == "callee"]
    assert len(callees) == 1
    assert callees[0].span.file == "src/shop/helpers.py"
