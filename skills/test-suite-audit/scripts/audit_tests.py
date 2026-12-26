"""Deterministic test-suite audit and optional advisory runtime profiler."""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import subprocess
import sys
import time
import tokenize
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

Severity = Literal["ERROR", "WARNING"]

_SUPPRESSION_RE = re.compile(r"#\s*(?:ruff:\s*)?(noqa|type:\s*ignore)\b", re.IGNORECASE)
_DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$")
_DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_LIFECYCLE_SKIP_NAMES = frozenset({"setUp", "tearDown", "setUpClass", "tearDownClass", "forward"})
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "assets" / "audit_rules.json"


@dataclass(frozen=True)
class AuditFinding:
    """Single deterministic audit finding with source coordinates."""

    severity: Severity
    path: str
    line: int
    rule_id: str
    message: str

    def format_line(self) -> str:
        """Render finding in grep-friendly ``severity path:line [RULE] msg`` form."""
        return f"{self.severity:<7} {self.path}:{self.line} [{self.rule_id}] {self.message}"


@dataclass(frozen=True)
class TestTiming:
    """Wall-clock timing record for a single test method."""

    file_path: str
    line: int
    test_id: str
    seconds: float


@dataclass(frozen=True)
class FileTiming:
    """Aggregated timing and summary record for one test module."""

    file_path: str
    seconds: float
    test_count: int
    docstring: str


def _rel_posix(path: Path, root: Path) -> str:
    """Return path relative to root using forward slashes."""
    return path.resolve().relative_to(root.resolve()).as_posix()


def _load_rules(rules_path: Path) -> dict[str, Any]:
    """Load and return JSON audit rule configuration."""
    return json.loads(rules_path.read_text(encoding="utf-8"))


def _read_and_parse(path: Path) -> tuple[str, ast.Module] | None:
    """Read and AST-parse a Python file, returning None on syntax errors."""
    source = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return None
    return source, tree


def _collect_test_files(test_dir: Path) -> list[Path]:
    """Return all Python files under test_dir sorted by path."""
    if not test_dir.is_dir():
        return []
    return sorted(p for p in test_dir.rglob("*.py") if "__pycache__" not in p.parts)


def _check_taxonomy(root: Path, rules: dict[str, Any]) -> list[AuditFinding]:
    """Check test directory layout and required __init__.py markers (T001, T002)."""
    findings: list[AuditFinding] = []
    test_root_name: str = rules["test_root"]
    test_dir = root / test_root_name
    if not test_dir.is_dir():
        return findings

    allowed = set(rules["allowed_subpackages"])
    if not (test_dir / "__init__.py").is_file():
        findings.append(
            AuditFinding(
                "ERROR",
                f"{test_root_name}/__init__.py",
                1,
                "T002",
                f"Missing '{test_root_name}/__init__.py' required for package-qualified discovery.",
            )
        )

    for py_file in sorted(test_dir.glob("test_*.py")):
        rel = _rel_posix(py_file, root)
        findings.append(
            AuditFinding(
                "ERROR",
                rel,
                1,
                "T001",
                f"Stray test module outside allowed subpackages {sorted(allowed)}.",
            )
        )

    dirs_with_tests = {p.parent for p in test_dir.rglob("test_*.py") if p.parent != test_dir}
    for subdir in sorted(dirs_with_tests):
        if not (subdir / "__init__.py").is_file():
            rel_init = _rel_posix(subdir / "__init__.py", root)
            findings.append(
                AuditFinding(
                    "ERROR",
                    rel_init,
                    1,
                    "T002",
                    f"Missing '{rel_init}' in test subpackage containing test modules.",
                )
            )
    return findings


def _import_top_names(node: ast.Import | ast.ImportFrom) -> list[str]:
    """Extract top-level package names referenced by an import node."""
    if isinstance(node, ast.Import):
        return [alias.name.split(".")[0] for alias in node.names]
    if node.module:
        return [node.module.split(".")[0]]
    return []


def _check_pure_compute_imports(
    rel: str,
    tree: ast.Module,
    rules: dict[str, Any],
) -> list[AuditFinding]:
    """Flag forbidden plotting imports inside pure-compute test subpackages (T003)."""
    test_root = rules["test_root"]
    pure_prefixes = tuple(f"{test_root}/{sub}/" for sub in rules["pure_compute_subpackages"])
    if not rel.startswith(pure_prefixes):
        return []
    forbidden = set(rules["forbidden_imports_in_pure_compute"])
    findings: list[AuditFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for top in _import_top_names(node):
            if top in forbidden:
                findings.append(
                    AuditFinding(
                        "ERROR",
                        rel,
                        node.lineno,
                        "T003",
                        f"Plotting import '{top}' forbidden inside pure-compute subpackage.",
                    )
                )
    return findings


def _call_func_name(node: ast.Call) -> str | None:
    """Return bare function name for Name or Attribute calls."""
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _check_heavy_rendering_calls(
    rel: str,
    tree: ast.Module,
    rules: dict[str, Any],
) -> list[AuditFinding]:
    """Warn on direct calls to heavy multi-figure diagnostic plotters in rendering tests (T004)."""
    render_prefix = f"{rules['test_root']}/{rules['rendering_subpackage']}/"
    if not rel.startswith(render_prefix):
        return []
    heavy = set(rules["heavy_rendering_calls"])
    findings: list[AuditFinding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_func_name(node)
            if name in heavy:
                findings.append(
                    AuditFinding(
                        "WARNING",
                        rel,
                        node.lineno,
                        "T004",
                        f"Direct heavy rendering call '{name}(...)' may slow down the test suite.",
                    )
                )
    return findings


def _comment_suppressions_by_line(source: str) -> dict[int, str]:
    """Map line numbers of real comment suppression tokens to the matched text."""
    hits: dict[int, str] = {}
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            match = _SUPPRESSION_RE.search(tok.string)
            if match:
                hits[tok.start[0]] = match.group(0)
    except tokenize.TokenError:
        return hits
    return hits


def _check_suppression_comments(rel: str, source: str) -> list[AuditFinding]:
    """Detect '# noqa', '# ruff: noqa', and '# type: ignore' comments via tokenize (S001)."""
    return [
        AuditFinding(
            "ERROR",
            rel,
            line_no,
            "S001",
            f"Suppression comment '{token}' is disallowed in tests.",
        )
        for line_no, token in sorted(_comment_suppressions_by_line(source).items())
    ]


def _collect_diff_added_lines(diff_text: str) -> dict[str, set[int]]:
    """Parse unified git diff output into a mapping of rel_path -> added line numbers."""
    added: dict[str, set[int]] = {}
    current_file: str | None = None
    new_line = 0
    for raw_line in diff_text.splitlines():
        if raw_line.startswith("+++ b/"):
            file_match = _DIFF_FILE_RE.match(raw_line)
            current_file = file_match.group(1) if file_match else None
            continue
        if raw_line.startswith("@@"):
            hunk_match = _DIFF_HUNK_RE.match(raw_line)
            new_line = int(hunk_match.group(1)) if hunk_match else 0
            continue
        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            if current_file is not None:
                added.setdefault(current_file, set()).add(new_line)
            new_line += 1
    return added


def _check_diff_suppressions(root: Path, diff_ref: str) -> list[AuditFinding]:
    """Check added lines across the repo vs diff_ref for real suppression comments (S001)."""
    proc = subprocess.run(
        ["git", "diff", "-U0", diff_ref, "--", "*.py"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        msg = proc.stderr.strip() or f"git diff against '{diff_ref}' failed"
        return [AuditFinding("WARNING", ".", 1, "S001", f"Skipped diff suppression check: {msg}")]

    findings: list[AuditFinding] = []
    for rel_file, added_lines in sorted(_collect_diff_added_lines(proc.stdout).items()):
        target = root / rel_file
        if not target.is_file():
            continue
        # Intersect diff line numbers with tokenize COMMENT tokens to avoid string false positives.
        comments = _comment_suppressions_by_line(target.read_text(encoding="utf-8"))
        for line_no in sorted(added_lines & set(comments)):
            findings.append(
                AuditFinding(
                    "ERROR",
                    rel_file,
                    line_no,
                    "S001",
                    f"Newly added suppression comment '{comments[line_no]}' vs '{diff_ref}'.",
                )
            )
    return findings


def _missing_annotations(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool) -> list[str]:
    """Return names of missing return or parameter annotations on a function."""
    missing: list[str] = []
    if fn.returns is None:
        missing.append("return")
    all_args = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    for idx, arg in enumerate(all_args):
        if is_method and idx == 0 and arg.arg in ("self", "cls"):
            continue
        if arg.annotation is None:
            missing.append(arg.arg)
    if fn.args.vararg is not None and fn.args.vararg.annotation is None:
        missing.append(f"*{fn.args.vararg.arg}")
    if fn.args.kwarg is not None and fn.args.kwarg.annotation is None:
        missing.append(f"**{fn.args.kwarg.arg}")
    return missing


def _check_annotations_and_docstrings(rel: str, tree: ast.Module) -> list[AuditFinding]:
    """Check annotations (S002) and test docstrings (S005) on functions and methods."""
    findings: list[AuditFinding] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_") or node.name in _LIFECYCLE_SKIP_NAMES:
                continue
            missing = _missing_annotations(node, is_method=False)
            if missing:
                findings.append(
                    AuditFinding(
                        "ERROR",
                        rel,
                        node.lineno,
                        "S002",
                        f"Public helper '{node.name}' missing annotations: {', '.join(missing)}.",
                    )
                )
        elif isinstance(node, ast.ClassDef):
            findings.extend(_check_class_methods(rel, node))
    return findings


def _check_class_methods(rel: str, cls_node: ast.ClassDef) -> list[AuditFinding]:
    """Check test_* methods inside a class for annotations (S002) and docstrings (S005)."""
    findings: list[AuditFinding] = []
    for item in cls_node.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not item.name.startswith("test_"):
            continue
        missing = _missing_annotations(item, is_method=True)
        if missing:
            findings.append(
                AuditFinding(
                    "ERROR",
                    rel,
                    item.lineno,
                    "S002",
                    f"Test '{cls_node.name}.{item.name}' missing annotations: {', '.join(missing)}.",
                )
            )
        if ast.get_docstring(item) is None:
            findings.append(
                AuditFinding(
                    "WARNING",
                    rel,
                    item.lineno,
                    "S005",
                    f"Test '{cls_node.name}.{item.name}' is missing a docstring.",
                )
            )
    return findings


def _contains_plt_call(node: ast.AST, targets: frozenset[str]) -> list[int]:
    """Return line numbers of ``plt.<target>(...)`` calls inside node."""
    lines: list[int] = []
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "plt"
            and sub.func.attr in targets
        ):
            lines.append(sub.lineno)
    return lines


def _check_figure_cleanup(rel: str, tree: ast.Module) -> list[AuditFinding]:
    """Flag test methods creating plt figures without plt.close cleanup (S003)."""
    findings: list[AuditFinding] = []
    create_names = frozenset({"figure", "subplots"})
    close_names = frozenset({"close"})
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        has_teardown_close = any(
            isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            and item.name in ("tearDown", "tearDownClass")
            and bool(_contains_plt_call(item, close_names))
            for item in node.body
        )
        if has_teardown_close:
            continue
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) or not item.name.startswith("test_"):
                continue
            created = _contains_plt_call(item, create_names)
            if created and not _contains_plt_call(item, close_names):
                findings.append(
                    AuditFinding(
                        "ERROR",
                        rel,
                        created[0],
                        "S003",
                        f"Test '{node.name}.{item.name}' creates a Matplotlib figure without plt.close().",
                    )
                )
    return findings


def _is_nn_module_class(cls_node: ast.ClassDef, suffixes: tuple[str, ...]) -> bool:
    """Return True if cls_node inherits from a base matching any nn.Module suffix."""
    for base in cls_node.bases:
        base_name = base.attr if isinstance(base, ast.Attribute) else (base.id if isinstance(base, ast.Name) else "")
        if base_name in suffixes:
            return True
    return False


def _check_nn_module_none_defaults(root: Path, rules: dict[str, Any]) -> list[AuditFinding]:
    """Flag class-body '= None' defaults on nn.Module subclasses across the repo (S004)."""
    excludes = set(rules["exclude_directories"])
    suffixes = tuple(rules["nn_module_base_suffixes"])
    findings: list[AuditFinding] = []
    for py_file in sorted(root.rglob("*.py")):
        rel_parts = py_file.relative_to(root).parts
        if any(part in excludes for part in rel_parts):
            continue
        parsed = _read_and_parse(py_file)
        if parsed is None:
            continue
        _, tree = parsed
        rel = _rel_posix(py_file, root)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or not _is_nn_module_class(node, suffixes):
                continue
            for item in node.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.value, ast.Constant)
                    and item.value.value is None
                ):
                    target_name = ast.unparse(item.target)
                    findings.append(
                        AuditFinding(
                            "ERROR",
                            rel,
                            item.lineno,
                            "S004",
                            f"Class-body '{target_name} = None' on nn.Module subclass '{node.name}' "
                            "shadows __getattr__ for submodules/buffers.",
                        )
                    )
    return findings


def _check_legacy_assertion(node: ast.Call, rel: str) -> AuditFinding | None:
    """Flag assertIn/assertNotIn checks on legacy .attrs or die_one_hot columns."""
    name = _call_func_name(node)
    if name not in ("assertIn", "assertNotIn") or len(node.args) < 2:
        return None
    first, second = node.args[0], node.args[1]
    if isinstance(second, ast.Attribute) and second.attr == "attrs":
        return AuditFinding(
            "ERROR",
            rel,
            node.lineno,
            "L001",
            f"Legacy '{name}(..., {ast.unparse(second)})' metadata-attrs assertion is retired.",
        )
    if (
        name == "assertNotIn"
        and isinstance(first, ast.Constant)
        and first.value == "die_one_hot"
        and isinstance(second, ast.Attribute)
        and second.attr == "columns"
    ):
        return AuditFinding(
            "ERROR",
            rel,
            node.lineno,
            "L001",
            "Legacy 'assertNotIn(\"die_one_hot\", ...columns)' assertion is retired.",
        )
    return None


def _check_legacy_patterns(rel: str, tree: ast.Module, rules: dict[str, Any]) -> list[AuditFinding]:
    """Detect retired legacy literals, kwarg values, and assertions via AST (L001)."""
    retired_literals = set(rules["retired_legacy_literals"])
    retired_kwargs: dict[str, list[str]] = rules["retired_legacy_kwarg_values"]
    findings: list[AuditFinding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in retired_literals:
            findings.append(
                AuditFinding(
                    "ERROR",
                    rel,
                    node.lineno,
                    "L001",
                    f"Retired legacy literal '{node.value}' found in test code.",
                )
            )
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                banned = retired_kwargs.get(kw.arg or "")
                if (
                    banned
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and kw.value.value in banned
                ):
                    findings.append(
                        AuditFinding(
                            "ERROR",
                            rel,
                            kw.lineno,
                            "L001",
                            f"Retired legacy argument {kw.arg}={kw.value.value!r} found in test code.",
                        )
                    )
            legacy_assert = _check_legacy_assertion(node, rel)
            if legacy_assert is not None:
                findings.append(legacy_assert)
    return findings


def _is_registry_vs_schema_check(node: ast.AST) -> bool:
    """Return True if node compares PlotTogglesConfig.model_fields against PLOT_REGISTRY."""
    if isinstance(node, ast.Compare):
        text = ast.unparse(node)
        return "PlotTogglesConfig.model_fields" in text and "PLOT_REGISTRY" in text
    if isinstance(node, ast.Call) and _call_func_name(node) == "assertEqual":
        text = ast.unparse(node)
        return "PlotTogglesConfig.model_fields" in text and "PLOT_REGISTRY" in text
    return False


def _check_duplicated_gates(rel: str, tree: ast.Module, rules: dict[str, Any]) -> list[AuditFinding]:
    """Flag checks inside tests/ that duplicate scripts/check_configs.py (L002)."""
    dup_calls = set(rules["duplicated_gate_calls"])
    findings: list[AuditFinding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_func_name(node) in dup_calls:
            name = _call_func_name(node)
            findings.append(
                AuditFinding(
                    "ERROR",
                    rel,
                    node.lineno,
                    "L002",
                    f"Duplicated static-gate call '{name}()' belongs in scripts/check_configs.py.",
                )
            )
        elif isinstance(node, (ast.Compare, ast.Call)) and _is_registry_vs_schema_check(node):
            findings.append(
                AuditFinding(
                    "ERROR",
                    rel,
                    node.lineno,
                    "L002",
                    "PlotTogglesConfig.model_fields vs PLOT_REGISTRY parity is already checked by check_configs.py.",
                )
            )
    return findings


def _extract_literal_assignments(tree: ast.Module, symbols: set[str]) -> dict[str, tuple[int, Any]]:
    """Extract (lineno, literal_value) for top-level assignments to symbols."""
    found: dict[str, tuple[int, Any]] = {}
    for node in tree.body:
        target_name: str | None = None
        value_node: ast.expr | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name, value_node = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            target_name, value_node = node.target.id, node.value
        if target_name in symbols and value_node is not None:
            try:
                found[target_name] = (node.lineno, ast.literal_eval(value_node))
            except (ValueError, TypeError):
                continue
    return found


def _check_single_baseline_spec(root: Path, spec: dict[str, Any], baseline_ref: str) -> list[AuditFinding]:
    """Compare one file's pinned baseline symbols against git baseline_ref."""
    rel_file: str = spec["file"]
    symbols = set(spec["symbols"])
    local_path = root / rel_file
    proc = subprocess.run(
        ["git", "show", f"{baseline_ref}:{rel_file}"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if not local_path.is_file():
        if proc.returncode == 0:
            return [
                AuditFinding(
                    "ERROR",
                    rel_file,
                    1,
                    "B001",
                    f"Pinned baseline file '{rel_file}' exists in '{baseline_ref}' but is missing locally.",
                )
            ]
        return []
    parsed = _read_and_parse(local_path)
    if parsed is None:
        return [AuditFinding("ERROR", rel_file, 1, "B001", f"Could not parse '{rel_file}' (SyntaxError).")]
    if proc.returncode != 0:
        return [
            AuditFinding(
                "WARNING",
                rel_file,
                1,
                "B001",
                f"Could not read '{baseline_ref}:{rel_file}' from git to verify baselines.",
            )
        ]
    try:
        ref_tree = ast.parse(proc.stdout)
    except SyntaxError:
        return [AuditFinding("WARNING", rel_file, 1, "B001", f"Could not parse '{baseline_ref}:{rel_file}'.")]

    _, local_tree = parsed
    local_vals = _extract_literal_assignments(local_tree, symbols)
    ref_vals = _extract_literal_assignments(ref_tree, symbols)
    findings: list[AuditFinding] = []
    for sym in sorted(symbols):
        if sym not in local_vals:
            findings.append(
                AuditFinding("ERROR", rel_file, 1, "B001", f"Pinned baseline '{sym}' was removed or non-literal.")
            )
        elif sym in ref_vals and local_vals[sym][1] != ref_vals[sym][1]:
            findings.append(
                AuditFinding(
                    "ERROR",
                    rel_file,
                    local_vals[sym][0],
                    "B001",
                    f"Pinned baseline '{sym}' differs from '{baseline_ref}'.",
                )
            )
    return findings


def _check_baselines(root: Path, rules: dict[str, Any], baseline_ref: str) -> list[AuditFinding]:
    """Compare pinned numerical baseline dicts against git baseline_ref (B001)."""
    if baseline_ref.lower() == "none":
        return []
    findings: list[AuditFinding] = []
    for spec in rules["baseline_checks"]:
        findings.extend(_check_single_baseline_spec(root, spec, baseline_ref))
    return findings


def _run_static_audit(
    root: Path,
    rules: dict[str, Any],
    *,
    baseline_ref: str,
    diff_ref: str | None,
) -> list[AuditFinding]:
    """Run all deterministic static AST, tokenize, layout, and baseline checks."""
    findings = _check_taxonomy(root, rules)
    test_dir = root / rules["test_root"]
    for py_file in _collect_test_files(test_dir):
        parsed = _read_and_parse(py_file)
        if parsed is None:
            continue
        source, tree = parsed
        rel = _rel_posix(py_file, root)
        findings.extend(_check_pure_compute_imports(rel, tree, rules))
        findings.extend(_check_heavy_rendering_calls(rel, tree, rules))
        findings.extend(_check_suppression_comments(rel, source))
        findings.extend(_check_annotations_and_docstrings(rel, tree))
        findings.extend(_check_figure_cleanup(rel, tree))
        findings.extend(_check_legacy_patterns(rel, tree, rules))
        findings.extend(_check_duplicated_gates(rel, tree, rules))

    findings.extend(_check_nn_module_none_defaults(root, rules))
    findings.extend(_check_baselines(root, rules, baseline_ref))
    if diff_ref:
        findings.extend(_check_diff_suppressions(root, diff_ref))
    return findings


def _index_test_locations(test_dir: Path, root: Path) -> tuple[dict[str, tuple[str, int]], dict[str, str]]:
    """Map test IDs to (rel_path, lineno) and module dotted names to docstrings."""
    method_locs: dict[str, tuple[str, int]] = {}
    mod_docs: dict[str, str] = {}
    for py_file in _collect_test_files(test_dir):
        if not py_file.name.startswith("test_"):
            continue
        parsed = _read_and_parse(py_file)
        if parsed is None:
            continue
        _, tree = parsed
        rel = _rel_posix(py_file, root)
        mod_name = ".".join(Path(rel).with_suffix("").parts)
        mod_docs[rel] = ((ast.get_docstring(tree) or "").splitlines() or [""])[0]
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                    method_locs[f"{mod_name}.{node.name}.{item.name}"] = (rel, item.lineno)
    return method_locs, mod_docs


def _evaluate_profile_budgets(
    test_root_name: str,
    timings: list[TestTiming],
    file_timings: list[FileTiming],
    total_s: float,
    *,
    exempt: set[str],
    max_test_s: float,
    max_file_s: float,
    max_total_s: float,
    severity: Severity,
) -> list[AuditFinding]:
    """Emit advisory P001-P003 findings for timings exceeding configured budgets."""
    findings: list[AuditFinding] = []
    for rec in timings:
        if rec.file_path not in exempt and rec.seconds > max_test_s:
            findings.append(
                AuditFinding(
                    severity,
                    rec.file_path,
                    rec.line,
                    "P001",
                    f"Test '{rec.test_id}' took {rec.seconds:.2f}s (advisory budget: {max_test_s:.2f}s).",
                )
            )
    for f_rec in file_timings:
        if f_rec.file_path not in exempt and f_rec.seconds > max_file_s:
            findings.append(
                AuditFinding(
                    severity,
                    f_rec.file_path,
                    1,
                    "P002",
                    f"Test file took {f_rec.seconds:.2f}s across {f_rec.test_count} test(s) "
                    f"(advisory budget: {max_file_s:.2f}s).",
                )
            )
    if total_s > max_total_s:
        findings.append(
            AuditFinding(
                severity,
                test_root_name,
                1,
                "P003",
                f"Full test suite took {total_s:.2f}s (advisory budget: {max_total_s:.2f}s; "
                "adjust --max-total-seconds for larger projects).",
            )
        )
    return findings


def _run_profile_audit(
    root: Path,
    rules: dict[str, Any],
    *,
    max_test_s: float,
    max_file_s: float,
    max_total_s: float,
    strict_profile: bool,
) -> tuple[list[AuditFinding], list[FileTiming], list[TestTiming], float, bool]:
    """Execute timed in-process unittest discovery and emit advisory P001-P003 findings."""
    test_root_name: str = rules["test_root"]
    test_dir = root / test_root_name
    method_locs, mod_docs = _index_test_locations(test_dir, root)
    exempt = set(rules["profile_budgets"]["exempt_files"])
    severity: Severity = "ERROR" if strict_profile else "WARNING"

    root_str = str(root.resolve())
    inserted_root = root_str not in sys.path
    if inserted_root:
        sys.path.insert(0, root_str)

    timings: list[TestTiming] = []
    file_totals: dict[str, float] = {}
    file_counts: dict[str, int] = {}

    class _TimedResult(unittest.TextTestResult):
        def startTest(self, test: unittest.TestCase) -> None:
            self._t0 = time.perf_counter()
            super().startTest(test)

        def stopTest(self, test: unittest.TestCase) -> None:
            dt = time.perf_counter() - self._t0
            tid = test.id()
            rel, lineno = method_locs.get(tid, (test_root_name, 1))
            timings.append(TestTiming(rel, lineno, tid, dt))
            file_totals[rel] = file_totals.get(rel, 0.0) + dt
            file_counts[rel] = file_counts.get(rel, 0) + 1
            super().stopTest(test)

    def _make_result(result_stream: Any, descriptions: bool, verbosity: int) -> Any:
        return _TimedResult(result_stream, descriptions, verbosity)

    try:
        suite = unittest.TestLoader().discover(start_dir=str(test_dir), top_level_dir=root_str)
        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, resultclass=_make_result, verbosity=0)
        t_all = time.perf_counter()
        result = runner.run(suite)
        total_s = time.perf_counter() - t_all
    finally:
        if inserted_root and root_str in sys.path:
            sys.path.remove(root_str)

    findings: list[AuditFinding] = []
    if not result.wasSuccessful():
        details = stream.getvalue().strip()
        if details:
            print(details)
        findings.append(
            AuditFinding(
                "ERROR",
                test_root_name,
                1,
                "P000",
                f"Unit test execution failed: {len(result.failures)} failure(s), {len(result.errors)} error(s).",
            )
        )

    file_timings = [
        FileTiming(fp, secs, file_counts[fp], mod_docs.get(fp, ""))
        for fp, secs in sorted(file_totals.items(), key=lambda kv: -kv[1])
    ]
    findings.extend(
        _evaluate_profile_budgets(
            test_root_name,
            timings,
            file_timings,
            total_s,
            exempt=exempt,
            max_test_s=max_test_s,
            max_file_s=max_file_s,
            max_total_s=max_total_s,
            severity=severity,
        )
    )
    timings.sort(key=lambda r: -r.seconds)
    return findings, file_timings, timings, total_s, result.wasSuccessful()


def _print_profile_report(file_timings: list[FileTiming], test_timings: list[TestTiming], total_s: float) -> None:
    """Print deterministic sorted per-file and top-10 test timing summary."""
    print(f"\n=== Performance Profile (total: {total_s:.2f}s, {len(file_timings)} file(s)) ===")
    for rec in file_timings:
        pct = (100.0 * rec.seconds / total_s) if total_s > 0 else 0.0
        print(f"  {rec.seconds:6.3f}s ({pct:4.1f}%) | {rec.test_count:2d} tests | {rec.file_path} | {rec.docstring}")
    print("\n--- Top 10 Slowest Tests ---")
    for test_rec in test_timings[:10]:
        print(f"  {test_rec.seconds:6.3f}s | {test_rec.file_path}:{test_rec.line} | {test_rec.test_id}")


def _run_delegated_gates(root: Path) -> list[str]:
    """Run ruff, check_architecture, check_configs, and mypy; return failed gate names."""
    py = sys.executable
    gates = (
        ("ruff", [py, "-m", "ruff", "check", "."]),
        ("architecture", [py, "skills/module-dependency-graph/scripts/check_architecture.py"]),
        ("configs", [py, "scripts/check_configs.py"]),
        ("mypy", [py, "-m", "mypy"]),
    )
    failed_gates: list[str] = []
    for label, cmd in gates:
        print(f"\n=== [gate:{label}] {' '.join(cmd)} ===")
        proc = subprocess.run(cmd, cwd=str(root), check=False)
        if proc.returncode != 0:
            print(f"--- [gate:{label}] FAILED (exit {proc.returncode}) ---")
            failed_gates.append(label)
        else:
            print(f"--- [gate:{label}] PASSED ---")
    return failed_gates


def _build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for test-suite-audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=_REPO_ROOT, help="Repository root to audit.")
    parser.add_argument("--rules", type=Path, default=_DEFAULT_RULES_PATH, help="Path to audit_rules.json.")
    parser.add_argument(
        "--baseline-ref",
        default="HEAD",
        help="Git ref used to verify pinned numerical baselines ('none' to skip).",
    )
    parser.add_argument(
        "--diff-ref",
        default=None,
        help="Optional git ref to check added '# noqa'/'# type: ignore' comments across the repo.",
    )
    parser.add_argument("--profile", action="store_true", help="Run timed unittest discovery and advisory budgets.")
    parser.add_argument("--max-test-seconds", type=float, default=None, help="Override advisory per-test budget.")
    parser.add_argument("--max-file-seconds", type=float, default=None, help="Override advisory per-file budget.")
    parser.add_argument("--max-total-seconds", type=float, default=None, help="Override advisory total-suite budget.")
    parser.add_argument(
        "--strict-profile",
        action="store_true",
        help="Treat P001-P003 performance budget findings as ERROR instead of advisory WARNING.",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Exit 1 when any WARNING finding is reported.",
    )
    parser.add_argument(
        "--with-gates",
        action="store_true",
        help="Also run ruff, check_architecture.py, check_configs.py, and mypy.",
    )
    parser.add_argument("--json", dest="json_path", type=Path, default=None, help="Write JSON report to path.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing --json file.")
    return parser


def _write_json_report(
    json_path: Path,
    overwrite: bool,
    findings: list[AuditFinding],
    file_timings: list[FileTiming],
    test_timings: list[TestTiming],
    total_s: float | None,
) -> None:
    """Write structured JSON audit report, protecting existing files by default."""
    if json_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file '{json_path}' without --overwrite.")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "findings": [asdict(f) for f in findings],
        "error_count": sum(1 for f in findings if f.severity == "ERROR"),
        "warning_count": sum(1 for f in findings if f.severity == "WARNING"),
        "profile_total_seconds": total_s,
        "file_timings": [asdict(r) for r in file_timings],
        "slowest_tests": [asdict(r) for r in test_timings[:20]],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run deterministic test-suite audit and return 0 when clean, 1 on failure."""
    args = _build_parser().parse_args(argv)
    if args.json_path is not None and args.json_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file '{args.json_path}' without --overwrite.")
    root = args.root.resolve()
    rules = _load_rules(args.rules.resolve())

    findings = _run_static_audit(root, rules, baseline_ref=args.baseline_ref, diff_ref=args.diff_ref)
    file_timings: list[FileTiming] = []
    test_timings: list[TestTiming] = []
    total_s: float | None = None

    if args.profile:
        budgets = rules["profile_budgets"]
        max_test_s = args.max_test_seconds if args.max_test_seconds is not None else float(budgets["max_test_seconds"])
        max_file_s = args.max_file_seconds if args.max_file_seconds is not None else float(budgets["max_file_seconds"])
        max_total_s = (
            args.max_total_seconds if args.max_total_seconds is not None else float(budgets["max_total_seconds"])
        )
        prof_findings, file_timings, test_timings, total_s, _ = _run_profile_audit(
            root,
            rules,
            max_test_s=max_test_s,
            max_file_s=max_file_s,
            max_total_s=max_total_s,
            strict_profile=args.strict_profile,
        )
        findings.extend(prof_findings)
        _print_profile_report(file_timings, test_timings, total_s)

    findings.sort(key=lambda f: (0 if f.severity == "ERROR" else 1, f.path, f.line, f.rule_id))
    for finding in findings:
        print(finding.format_line())

    errors = sum(1 for f in findings if f.severity == "ERROR")
    warnings = sum(1 for f in findings if f.severity == "WARNING")
    if args.json_path is not None:
        _write_json_report(args.json_path, args.overwrite, findings, file_timings, test_timings, total_s)

    failed_gates = _run_delegated_gates(root) if args.with_gates else []
    failed = errors > 0 or (args.strict_warnings and warnings > 0) or bool(failed_gates)
    status = "FAILED" if failed else "PASSED"
    gate_suffix = f" (failed gate(s): {', '.join(failed_gates)})" if failed_gates else ""
    print(f"\nTest suite audit {status}: {errors} error(s), {warnings} warning(s){gate_suffix}.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
