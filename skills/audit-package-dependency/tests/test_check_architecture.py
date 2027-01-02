"""Behavioral tests for architecture validation."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(__file__).resolve().parents[1] / "scripts" / "check_architecture.py"


class ArchitectureCheckTests(unittest.TestCase):
    """Run the checker against isolated Python projects."""

    def setUp(self) -> None:
        """Create a project with a small tier mapping."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.write(
            "rules.json",
            json.dumps(
                {
                    "tiers": [
                        {"pattern": "^main$", "tier": 0, "label": "Entry"},
                        {"pattern": "^alpha($|\\.)", "tier": 1, "label": "Alpha"},
                        {"pattern": "^beta($|\\.)", "tier": 2, "label": "Beta"},
                        {"pattern": "^schemas($|\\.)", "tier": 3, "label": "Schemas"},
                    ]
                }
            ),
        )

    def write(self, path: str, content: str) -> None:
        """Write a fixture file."""
        destination = self.root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")

    def run_checker(self) -> subprocess.CompletedProcess[str]:
        """Run the actual command against the fixture."""
        return subprocess.run(
            [sys.executable, str(CHECKER), "--root", str(self.root), "--rules", str(self.root / "rules.json")],
            capture_output=True,
            text=True,
        )

    def test_clean_relative_and_external_imports(self) -> None:
        """Allow relative imports, same-package peers and external schema imports."""
        self.write("main.py", "import alpha.a\n")
        self.write("alpha/__init__.py", "")
        self.write("alpha/a.py", "from .b import run\nfrom beta import work\n")
        self.write("alpha/b.py", "def run(): pass\n")
        self.write("beta/__init__.py", "def work(): pass\n")
        self.write("schemas/__init__.py", "from . import data\n")
        self.write("schemas/data.py", "from typing import Any\n")
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Exit code: 0", result.stdout)

    def test_tier_schema_and_target_lines(self) -> None:
        """Report source import lines and target definition lines."""
        self.write("alpha/__init__.py", "\n\ndef run(): pass\n")
        self.write("beta/__init__.py", "\nfrom alpha import run\n")
        self.write("schemas/__init__.py", "from beta import work\n")
        result = self.run_checker()
        self.assertEqual(result.returncode, 1)
        self.assertIn("beta/__init__.py (2) -> alpha/__init__.py (3)", result.stdout)
        self.assertIn("[SCHEMA VIOLATIONS]", result.stdout)
        self.assertIn("Exit code: 1", result.stdout)

    def test_module_cycle_within_package(self) -> None:
        """Detect cycles even between same-package peers."""
        self.write("alpha/__init__.py", "")
        self.write("alpha/a.py", "from . import b\n")
        self.write("alpha/b.py", "from . import a\n")
        result = self.run_checker()
        self.assertEqual(result.returncode, 1)
        self.assertIn("[MODULE CYCLES]", result.stdout)
        self.assertIn("Package cycles: 0", result.stdout)

    def test_package_cycle_without_module_cycle(self) -> None:
        """Detect package cycles formed by distinct modules."""
        self.write("alpha/a.py", "import beta.b\n")
        self.write("alpha/c.py", "")
        self.write("beta/b.py", "")
        self.write("beta/d.py", "import alpha.c\n")
        result = self.run_checker()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Module cycles: 0", result.stdout)
        self.assertIn("[PACKAGE CYCLES]", result.stdout)

    def test_unclassified_and_excluded_files(self) -> None:
        """Fail unknown cross-package tiers while ignoring excluded directories."""
        self.write("main.py", "import unknown\n")
        self.write("unknown.py", "")
        self.write(".agents/broken.py", "invalid syntax !")
        self.write("tests/broken.py", "invalid syntax !")
        result = self.run_checker()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Missing tier: unknown", result.stdout)
        self.assertNotIn("Cannot parse", result.stderr)

    def test_invalid_root_and_rules_fail(self) -> None:
        """Reject missing roots and invalid tier patterns."""
        result = subprocess.run(
            [sys.executable, str(CHECKER), "--root", str(self.root / "missing")], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("Invalid root", result.stderr)
        self.write("rules.json", json.dumps({"tiers": [{"pattern": "[", "tier": 1, "label": "Invalid"}]}))
        result = self.run_checker()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Architecture check FAILED", result.stderr)

    def test_absolute_import_does_not_resolve_to_sibling(self) -> None:
        """Treat absolute imports as rooted at the project import root."""
        self.write("alpha/__init__.py", "")
        self.write("alpha/a.py", "import b\n")
        self.write("alpha/b.py", "")
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Module cycles: 0", result.stdout)

    def test_same_tier_inter_package_import_fails(self) -> None:
        """Reject inter-package imports between packages at the same tier."""
        self.write(
            "rules.json",
            json.dumps(
                {
                    "tiers": [
                        {"pattern": "^main$", "tier": 0, "label": "Entry"},
                        {"pattern": "^alpha($|\\.)", "tier": 1, "label": "Alpha"},
                        {"pattern": "^peer($|\\.)", "tier": 1, "label": "Peer"},
                        {"pattern": "^beta($|\\.)", "tier": 2, "label": "Beta"},
                        {"pattern": "^schemas($|\\.)", "tier": 3, "label": "Schemas"},
                    ]
                }
            ),
        )
        self.write("alpha/a.py", "import peer\n")
        self.write("peer/__init__.py", "")
        result = self.run_checker()
        self.assertEqual(result.returncode, 1)
        self.assertIn("[TIER VIOLATIONS]", result.stdout)
        self.assertIn("Exit code: 1", result.stdout)

    def test_forbidden_dependencies_enforced(self) -> None:
        """Fail when an import matches a forbidden_dependencies rule."""
        self.write(
            "rules.json",
            json.dumps(
                {
                    "tiers": [
                        {"pattern": "^alpha($|\\.)", "tier": 1, "label": "Alpha"},
                        {"pattern": "^beta($|\\.)", "tier": 2, "label": "Beta"},
                    ],
                    "forbidden_dependencies": [
                        {
                            "source": "^alpha($|\\.)",
                            "target": "^beta\\.secret($|\\.)",
                            "reason": "Alpha must not import beta.secret",
                        }
                    ],
                }
            ),
        )
        self.write("alpha/__init__.py", "")
        self.write("alpha/a.py", "import beta.secret\n")
        self.write("beta/__init__.py", "")
        self.write("beta/secret.py", "")
        result = self.run_checker()
        self.assertEqual(result.returncode, 1)
        self.assertIn("[FORBIDDEN DEPENDENCIES]", result.stdout)
        self.assertIn("alpha/a.py (1) -> beta/secret.py (1)", result.stdout)

    def test_orchestration_purity_enforced(self) -> None:
        """Detect banned imports, subscript writes, and branches in main()."""
        self.write(
            "rules.json",
            json.dumps(
                {
                    "tiers": [{"pattern": "^main$", "tier": 0, "label": "Entry"}],
                    "orchestration_only_modules": [
                        {
                            "module": "main",
                            "function": "main",
                            "banned_imports": ["numpy"],
                            "forbid_subscript_writes": True,
                            "forbid_branches_in_function": True,
                        }
                    ],
                }
            ),
        )
        self.write("main.py", "def main():\n    return 0\n")
        clean = self.run_checker()
        self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)

        self.write(
            "main.py",
            "import numpy as np\n"
            "def main():\n"
            "    data = {}\n"
            "    data['x'] = 1\n"
            "    if data:\n"
            "        return np.zeros(1)\n",
        )
        dirty = self.run_checker()
        self.assertEqual(dirty.returncode, 1)
        self.assertIn("[ORCHESTRATION PURITY VIOLATIONS]", dirty.stdout)
        self.assertIn("banned import 'numpy'", dirty.stdout)
        self.assertIn("subscript mutation", dirty.stdout)
        self.assertIn("If branch inside 'main()'", dirty.stdout)

    def test_main_unions_exclude_directories_and_skips_skills(self) -> None:
        """main() unions default exclusions with rules['exclude_directories'] and skips skills/ (S1)."""
        self.write(
            "rules.json",
            json.dumps(
                {
                    "tiers": [{"pattern": "^app$", "tier": 0, "label": "App"}],
                    "exclude_directories": ["custom_skip"],
                }
            ),
        )
        self.write("app.py", "x = 1\n")
        self.write("skills/helper_tool.py", "import os\n")
        self.write("custom_skip/ignored.py", "import sys\n")
        self.write(".venv/site_pkg.py", "import math\n")
        proc = self.run_checker()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("skills", proc.stdout)
        self.assertNotIn("custom_skip", proc.stdout)
        self.assertNotIn(".venv", proc.stdout)


if __name__ == "__main__":
    unittest.main()
