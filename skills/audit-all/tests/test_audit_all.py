"""Unit tests for skills/audit-all/scripts/audit_all.py."""

import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "audit_all.py"


def _load_audit_all_module() -> Any:
    """Import audit_all.py dynamically as a standalone module."""
    spec = importlib.util.spec_from_file_location("audit_all_module", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_AUDIT_ALL = _load_audit_all_module()


class TestAuditAllRunner(unittest.TestCase):
    """Verify step composition, repo paths, and failure-handling flags."""

    def test_repo_root_points_to_repository(self) -> None:
        """_REPO_ROOT resolves to the repository root containing pyproject.toml."""
        self.assertEqual(_AUDIT_ALL._REPO_ROOT, _REPO_ROOT)
        self.assertTrue((_AUDIT_ALL._REPO_ROOT / "pyproject.toml").is_file())

    def test_build_steps_default_and_full(self) -> None:
        """Verify ordered labels, mode switch, and existence of referenced paths."""
        expected_prefix = [
            "ruff",
            "architecture",
            "config-sync",
            "test-audit",
            "mypy",
            "skill-tests:audit-package-dependency",
            "skill-tests:audit-test-suite",
            "skill-tests:audit-all",
            "skill-tests:visualize-model-architecture",
        ]
        default_steps = _AUDIT_ALL._build_steps(full=False)
        full_steps = _AUDIT_ALL._build_steps(full=True)
        self.assertEqual([label for label, _ in default_steps], [*expected_prefix, "fitness-tests"])
        self.assertEqual([label for label, _ in full_steps], [*expected_prefix, "full-tests"])

        for _label, cmd in default_steps:
            for token in cmd[1:]:
                if "/" in token and not token.startswith("-"):
                    self.assertTrue(
                        (_REPO_ROOT / token).exists(),
                        msg=f"Referenced path '{token}' does not exist under {_REPO_ROOT}",
                    )

    def test_main_stop_on_failure_and_keep_going(self) -> None:
        """main() stops after first failure unless --keep-going is passed."""
        called_stop: list[str] = []

        def fake_run_fail_second(label: str, _cmd: list[str]) -> bool:
            """Simulate failure on the architecture step."""
            called_stop.append(label)
            return label != "architecture"

        buf = io.StringIO()
        with patch.object(_AUDIT_ALL, "_run_step", side_effect=fake_run_fail_second), redirect_stdout(buf):
            rc_stop = _AUDIT_ALL.main([])
        self.assertEqual(rc_stop, 1)
        self.assertEqual(called_stop, ["ruff", "architecture"])

        called_keep: list[str] = []

        def fake_run_keep(label: str, _cmd: list[str]) -> bool:
            """Simulate failure on the architecture step while continuing."""
            called_keep.append(label)
            return label != "architecture"

        buf_keep = io.StringIO()
        with patch.object(_AUDIT_ALL, "_run_step", side_effect=fake_run_keep), redirect_stdout(buf_keep):
            rc_keep = _AUDIT_ALL.main(["--keep-going"])
        self.assertEqual(rc_keep, 1)
        self.assertEqual(len(called_keep), len(_AUDIT_ALL._build_steps(full=False)))
        self.assertIn("architecture", buf_keep.getvalue())

    def test_main_all_pass_returns_zero(self) -> None:
        """main() returns 0 when every step passes."""
        buf = io.StringIO()
        with patch.object(_AUDIT_ALL, "_run_step", return_value=True), redirect_stdout(buf):
            rc = _AUDIT_ALL.main(["--full"])
        self.assertEqual(rc, 0)
        self.assertIn("PASSED", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
