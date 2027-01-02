"""Unit tests for skills/audit-test-suite/scripts/audit_tests.py."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "audit_tests.py"
_RULES_PATH = Path(__file__).resolve().parents[1] / "assets" / "audit_rules.json"


def _load_audit_module() -> Any:
    """Import audit_tests.py dynamically as a standalone module."""
    spec = importlib.util.spec_from_file_location("audit_tests_module", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_AUDIT = _load_audit_module()


def _write_file(base: Path, rel: str, content: str) -> Path:
    """Create parent directories and write UTF-8 text to base/rel."""
    target = base / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _make_clean_repo(tmp: Path) -> None:
    """Populate a minimal clean test repository passing static audit."""
    _write_file(tmp, "tests/__init__.py", "")
    _write_file(tmp, "tests/scientific/__init__.py", "")
    _write_file(tmp, "tests/contracts/__init__.py", "")
    _write_file(tmp, "tests/rendering/__init__.py", "")
    _write_file(
        tmp,
        "tests/scientific/test_ok.py",
        '"""Sample clean scientific test."""\n'
        "import unittest\n\n"
        "class TestOk(unittest.TestCase):\n"
        '    """Clean test class."""\n'
        "    def test_math(self) -> None:\n"
        '        """Check basic arithmetic."""\n'
        "        self.assertEqual(1 + 1, 2)\n",
    )


class TestAuditTestsScript(unittest.TestCase):
    """Verify deterministic rule detection, output format, and advisory profiling."""

    def test_taxonomy_and_isolation_rules_t001_to_t004(self) -> None:
        """Detect stray tests, missing __init__, pure-compute mpl, and heavy plotters."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_clean_repo(root)
            _write_file(
                root,
                "tests/test_stray.py",
                'def test_noop() -> None:\n    """Noop."""\n',
            )
            (root / "tests/contracts/__init__.py").unlink()
            _write_file(
                root,
                "tests/contracts/test_c.py",
                'def test_c() -> None:\n    """Check."""\n',
            )
            _write_file(
                root,
                "tests/scientific/test_bad_imp.py",
                "import matplotlib.pyplot as plt\n"
                "def test_imp() -> None:\n"
                '    """Bad import."""\n'
                "    assert plt is not None\n",
            )
            _write_file(
                root,
                "tests/rendering/test_heavy.py",
                "def plot_energy_shift_diagnostics(x: object) -> object:\n"
                "    return x\n"
                "def test_heavy() -> None:\n"
                '    """Heavy call."""\n'
                "    plot_energy_shift_diagnostics(None)\n",
            )
            _write_file(
                root,
                "tests/misc/__init__.py",
                "",
            )
            _write_file(
                root,
                "tests/misc/test_extra.py",
                'def test_extra() -> None:\n    """Extra."""\n',
            )
            rules = _AUDIT._load_rules(_RULES_PATH)
            findings = _AUDIT._run_static_audit(root, rules, baseline_ref="none", diff_ref=None)
            by_rule = {(f.rule_id, f.path, f.line, f.severity) for f in findings}
            self.assertIn(("T001", "tests/test_stray.py", 1, "ERROR"), by_rule)
            self.assertIn(("T001", "tests/misc", 1, "ERROR"), by_rule)
            self.assertIn(("T002", "tests/contracts/__init__.py", 1, "ERROR"), by_rule)
            self.assertIn(("T003", "tests/scientific/test_bad_imp.py", 1, "ERROR"), by_rule)
            self.assertIn(("T004", "tests/rendering/test_heavy.py", 5, "WARNING"), by_rule)

    def test_style_safety_and_suppression_rules_s001_to_s005(self) -> None:
        """Detect real comment suppressions, missing hints/docs, leaks, and nn = None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_clean_repo(root)
            _write_file(
                root,
                "tests/contracts/test_style.py",
                "import unittest\n"
                "import matplotlib.pyplot as plt\n"
                "x = '# type: ignore in string literal should not fire'\n"
                "y = 1  # type: ignore\n"
                "def bad_helper(a):\n"
                "    return a\n"
                "class TestLeak(unittest.TestCase):\n"
                "    def test_leak(self) -> None:\n"
                "        plt.figure()\n",
            )
            _write_file(
                root,
                "models/bad_mod.py",
                "import torch.nn as nn\nclass BadNet(nn.Module):\n    sub: nn.Module | None = None\n",
            )
            rules = _AUDIT._load_rules(_RULES_PATH)
            findings = _AUDIT._run_static_audit(root, rules, baseline_ref="none", diff_ref=None)
            rule_lines = {(f.rule_id, f.path, f.line, f.severity) for f in findings}
            self.assertIn(("S001", "tests/contracts/test_style.py", 4, "ERROR"), rule_lines)
            # Ensure string literal on line 3 did not trigger S001.
            self.assertFalse(any(f.rule_id == "S001" and f.line == 3 for f in findings))
            self.assertIn(("S002", "tests/contracts/test_style.py", 5, "ERROR"), rule_lines)
            self.assertIn(("S003", "tests/contracts/test_style.py", 9, "ERROR"), rule_lines)
            self.assertIn(("S004", "models/bad_mod.py", 3, "ERROR"), rule_lines)
            self.assertIn(("S005", "tests/contracts/test_style.py", 8, "WARNING"), rule_lines)

    def test_diff_ref_suppression_detection(self) -> None:
        """Detect newly added '# noqa' across non-test files via --diff-ref."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_clean_repo(root)
            _write_file(root, "pkg/mod.py", "a = 1\n")
            subprocess.run(["git", "init"], cwd=str(root), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(root), check=True)
            subprocess.run(["git", "add", "."], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), check=True, capture_output=True)
            _write_file(root, "pkg/mod.py", "a = 1\nb = 2  # ruff: noqa: F841\nc = '# type: ignore in string'\n")
            rules = _AUDIT._load_rules(_RULES_PATH)
            findings = _AUDIT._run_static_audit(root, rules, baseline_ref="none", diff_ref="HEAD")
            self.assertTrue(any(f.rule_id == "S001" and f.path == "pkg/mod.py" and f.line == 2 for f in findings))
            self.assertFalse(any(f.rule_id == "S001" and f.path == "pkg/mod.py" and f.line == 3 for f in findings))

    def test_legacy_and_duplicated_gate_rules_l001_l002(self) -> None:
        """Detect retired legacy patterns and duplicated static-gate checks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_clean_repo(root)
            _write_file(
                root,
                "tests/contracts/test_legacy.py",
                "import unittest\n"
                "def split(method: str = '') -> None:\n"
                "    pass\n"
                "class TestLegacy(unittest.TestCase):\n"
                "    def test_old(self) -> None:\n"
                '        """Legacy."""\n'
                '        s = "peak_err%"\n'
                '        split(method="code_name")\n'
                "        self.assertNotIn('x', df.attrs)\n"
                "        self.assertNotIn('die_one_hot', df.columns)\n"
                "        Model.model_json_schema()\n",
            )
            _write_file(
                root,
                "tests/contracts/test_config_sync.py",
                "import unittest\n"
                "class TestSync(unittest.TestCase):\n"
                "    def test_sync(self) -> None:\n"
                '        """Canonical sync test is exempt from L002."""\n'
                "        Model.model_json_schema()\n"
                "        self.assertEqual(set(PlotTogglesConfig.model_fields), set(PLOT_REGISTRY))\n",
            )
            rules = _AUDIT._load_rules(_RULES_PATH)
            findings = _AUDIT._run_static_audit(root, rules, baseline_ref="none", diff_ref=None)
            hits = {(f.rule_id, f.line) for f in findings}
            self.assertIn(("L001", 7), hits)
            self.assertIn(("L001", 8), hits)
            self.assertIn(("L001", 9), hits)
            self.assertIn(("L001", 10), hits)
            self.assertIn(("L002", 11), hits)
            self.assertFalse(
                any(f.rule_id == "L002" and f.path == "tests/contracts/test_config_sync.py" for f in findings)
            )

    def test_baseline_integrity_rule_b001(self) -> None:
        """Pass unchanged baselines and flag tampered pinned values including nested platform dicts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_clean_repo(root)
            fit_rel = "tests/scientific/test_scientific_fitness.py"
            _write_file(
                root,
                fit_rel,
                "_SINGLE_STAGE_BASELINE = {'win32': {'x': 1.0}, 'linux': {'x': 1.1}}\n"
                "_TWO_STAGE_BASELINE = {'win32': {'y': 2.0}, 'linux': {'y': 2.1}}\n",
            )
            subprocess.run(["git", "init"], cwd=str(root), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(root), check=True)
            subprocess.run(["git", "add", "."], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), check=True, capture_output=True)

            rules = _AUDIT._load_rules(_RULES_PATH)
            clean = _AUDIT._run_static_audit(root, rules, baseline_ref="HEAD", diff_ref=None)
            self.assertFalse(any(f.rule_id == "B001" for f in clean))

            _write_file(
                root,
                fit_rel,
                "_SINGLE_STAGE_BASELINE = {'win32': {'x': 1.0}, 'linux': {'x': 9.9}}\n"
                "_TWO_STAGE_BASELINE = {'win32': {'y': 2.0}, 'linux': {'y': 2.1}}\n",
            )
            tampered = _AUDIT._run_static_audit(root, rules, baseline_ref="HEAD", diff_ref=None)
            self.assertTrue(any(f.rule_id == "B001" and f.path == fit_rel and f.line == 1 for f in tampered))
            (root / fit_rel).unlink()
            deleted = _AUDIT._run_static_audit(root, rules, baseline_ref="HEAD", diff_ref=None)
            self.assertTrue(any(f.rule_id == "B001" and f.path == fit_rel and f.severity == "ERROR" for f in deleted))

    def test_profile_budgets_advisory_by_default_and_strict_opt_in(self) -> None:
        """P001-P003 exit 0 as WARNING by default and exit 1 under --strict-profile."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_clean_repo(root)
            out_json = root / "report.json"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_adv = _AUDIT.main(
                    [
                        "--root",
                        str(root),
                        "--baseline-ref",
                        "none",
                        "--profile",
                        "--max-test-seconds",
                        "0.0",
                        "--max-file-seconds",
                        "0.0",
                        "--max-total-seconds",
                        "0.0",
                        "--json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc_adv, 0)
            text = buf.getvalue()
            self.assertIn("WARNING", text)
            self.assertIn("[P001]", text)
            self.assertIn("[P002]", text)
            self.assertIn("[P003]", text)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["error_count"], 0)
            self.assertGreaterEqual(report["warning_count"], 3)

            buf_strict = io.StringIO()
            with redirect_stdout(buf_strict):
                rc_strict = _AUDIT.main(
                    [
                        "--root",
                        str(root),
                        "--baseline-ref",
                        "none",
                        "--profile",
                        "--strict-profile",
                        "--max-total-seconds",
                        "0.0",
                    ]
                )
            self.assertEqual(rc_strict, 1)
            self.assertIn("ERROR", buf_strict.getvalue())
            self.assertIn("[P003]", buf_strict.getvalue())

            with self.assertRaises(FileExistsError):
                _AUDIT.main(["--root", str(root), "--baseline-ref", "none", "--json", str(out_json)])
            buf_ow = io.StringIO()
            with redirect_stdout(buf_ow):
                rc_ow = _AUDIT.main(
                    ["--root", str(root), "--baseline-ref", "none", "--json", str(out_json), "--overwrite"]
                )
            self.assertEqual(rc_ow, 0)

    def test_s004_ignores_parent_dirs_above_root(self) -> None:
        """S004 checks exclude_directories only relative to --root."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "output" / "repo"
            _make_clean_repo(root)
            _write_file(
                root,
                "models/bad.py",
                "import torch.nn as nn\nclass Net(nn.Module):\n    sub: nn.Module | None = None\n",
            )
            rules = _AUDIT._load_rules(_RULES_PATH)
            findings = _AUDIT._run_static_audit(root, rules, baseline_ref="none", diff_ref=None)
            self.assertTrue(any(f.rule_id == "S004" and f.path == "models/bad.py" for f in findings))

    def test_live_repository_static_audit_passes(self) -> None:
        """Current repository passes static audit with zero ERROR findings."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = _AUDIT.main(["--root", str(_REPO_ROOT)])
        self.assertEqual(rc, 0, msg=buf.getvalue())
        self.assertIn("PASSED: 0 error(s)", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
