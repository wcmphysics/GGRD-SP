"""Whole-repository Ruff lint and formatting contract gate."""

import subprocess
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestCodeQuality(unittest.TestCase):
    """Enforce whole-repository Ruff lint and formatting rules."""

    def test_ruff_check_and_format_clean(self) -> None:
        """Whole repo passes ruff check . and ruff format --check . cleanly."""
        ruff_exe = Path(sys.executable).with_name("ruff.exe")
        base_cmd = [str(ruff_exe)] if ruff_exe.is_file() else [sys.executable, "-m", "ruff"]
        for subcmd in (["check", "."], ["format", "--check", "."]):
            proc = subprocess.run(
                [*base_cmd, *subcmd],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=(f"ruff {' '.join(subcmd)} failed:\n{proc.stdout}\n{proc.stderr}"),
            )


if __name__ == "__main__":
    unittest.main()
