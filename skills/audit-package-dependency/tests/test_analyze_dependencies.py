"""Behavioral tests for the dependency scanner."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
_SCANNER_PATH = SKILL / "scripts" / "analyze_dependencies.py"
_SPEC = importlib.util.spec_from_file_location("analyze_dependencies", _SCANNER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
scanner = importlib.util.module_from_spec(_SPEC)
sys.modules["analyze_dependencies"] = scanner
_SPEC.loader.exec_module(scanner)


class DependencyScannerTests(unittest.TestCase):
    """Exercise graph classification and source evidence on small projects."""

    def setUp(self) -> None:
        """Create an isolated Python import root."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.rules = {
            "tiers": [
                {"pattern": "^main$", "tier": 0, "label": "Entry"},
                {"pattern": "^domain($|\\.)", "tier": 1, "label": "Domain"},
                {"pattern": "^shared($|\\.)", "tier": 3, "label": "Shared"},
            ]
        }

    def write(self, path: str, content: str) -> None:
        """Write a fixture source file."""
        destination = self.root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")

    def test_edges_include_calls_imports_and_relative_reexports(self) -> None:
        """Resolve aliases and re-exports while preserving direct import edges."""
        self.write("main.py", "from shared import run as execute\ndef main():\n    execute()\n")
        self.write("shared/__init__.py", "from .worker import run\n")
        self.write("shared/worker.py", "def run():\n    pass\n")
        graph = scanner.analyze(self.root, self.rules)
        edges = {(edge["source"], edge["target"]): edge for edge in graph["edges"]}
        self.assertEqual(edges["main", "shared"]["status"], "allowed")
        self.assertEqual(edges["main", "shared"]["imports"][0]["line"], 1)
        call = edges["main", "shared.worker"]["calls"][0]
        self.assertEqual((call["line"], call["function"], call["expression"]), (3, "main", "execute"))
        self.assertEqual(edges["shared", "shared.worker"]["status"], "allowed")

    def test_shadowing_external_and_unknown_dependencies(self) -> None:
        """Avoid resolving shadowed names and flag missing local modules."""
        self.write(
            "main.py",
            "import domain.missing\nfrom domain import run\nimport math\n"
            "def invoke(run):\n    run()\n    math.sqrt(4)\n",
        )
        self.write("domain/__init__.py", "def run():\n    pass\n")
        graph = scanner.analyze(self.root, self.rules)
        edges = {(edge["source"], edge["target"]): edge for edge in graph["edges"]}
        self.assertEqual(edges["main", "domain.missing"]["status"], "warning")
        self.assertFalse(any(edge["target"] == "math" for edge in graph["edges"]))
        self.assertFalse(edges["main", "domain"]["calls"])
        self.assertEqual(graph["unresolved_calls"][0]["function"], "invoke")

    def test_missing_module_call_is_on_warning_edge(self) -> None:
        """Attach calls to the missing imported module instead of its package."""
        self.write("main.py", "import domain.missing\ndef invoke():\n    domain.missing.run()\n")
        self.write("domain/__init__.py", "")
        edges = scanner.analyze(self.root, self.rules)["edges"]
        self.assertEqual(len(edges), 1)
        self.assertEqual((edges[0]["target"], edges[0]["status"]), ("domain.missing", "warning"))
        self.assertEqual(edges[0]["calls"][0]["function"], "invoke")

    def test_tier_order_and_unclassified_modules(self) -> None:
        """Check upward, equal, downward and unknown tier dependencies."""
        self.write("domain/a.py", "import domain.b\nimport peer\nimport main\nimport shared\nimport other\n")
        self.write("domain/b.py", "")
        self.write("main.py", "")
        self.write("peer.py", "")
        self.write("shared.py", "")
        self.write("other.py", "")
        self.rules["tiers"].append({"pattern": "^peer$", "tier": 1, "label": "Peer"})
        graph = scanner.analyze(self.root, self.rules)
        statuses = {edge["target"]: edge["status"] for edge in graph["edges"]}
        self.assertEqual(
            statuses,
            {"domain.b": "allowed", "peer": "violation", "main": "violation", "shared": "allowed", "other": "warning"},
        )

    def test_intra_package_cycle_is_violation(self) -> None:
        """Flag intra-package module imports that participate in a cycle."""
        self.write("domain/a.py", "import domain.b\n")
        self.write("domain/b.py", "import domain.a\n")
        edges = scanner.analyze(self.root, self.rules)["edges"]
        self.assertEqual(len(edges), 2)
        for edge in edges:
            self.assertEqual(edge["status"], "violation")
            self.assertIn("cycle", edge["reason"].lower())

    def test_cross_package_cycle_does_not_mislabel_intra_package_edge(self) -> None:
        """Keep acyclic intra-package edges allowed when a cycle exits the package."""
        self.write("domain/a.py", "import domain.b\n")
        self.write("domain/b.py", "import shared.x\n")
        self.write("shared/x.py", "import domain.a\n")
        edges = {(e["source"], e["target"]): e for e in scanner.analyze(self.root, self.rules)["edges"]}
        self.assertEqual(edges["domain.a", "domain.b"]["status"], "allowed")
        self.assertEqual(edges["domain.b", "shared.x"]["status"], "allowed")
        self.assertEqual(edges["shared.x", "domain.a"]["status"], "violation")

    def test_call_only_reexport_edge_not_labeled_cycle(self) -> None:
        """Flag only the direct import edges forming an intra-package cycle."""
        self.write("domain/__init__.py", "from .b import f\n")
        self.write("domain/a.py", "from domain import f\ndef run():\n    f()\n")
        self.write("domain/b.py", "import domain.a\ndef f():\n    pass\n")
        edges = {(e["source"], e["target"]): e for e in scanner.analyze(self.root, self.rules)["edges"]}
        self.assertEqual(edges["domain.a", "domain.b"]["imports"], [])
        self.assertEqual(edges["domain.a", "domain.b"]["status"], "allowed")
        for edge_key in (("domain", "domain.b"), ("domain.b", "domain.a"), ("domain.a", "domain")):
            self.assertEqual(edges[edge_key]["status"], "violation")

    def test_classify_package_ignores_init_and_submodule_only_rules(self) -> None:
        """Assign one tier per package using only the top-level package name."""
        rules = {
            "tiers": [
                {"pattern": "__init__$", "tier": 0, "label": "Init"},
                {"pattern": "^schemas($|\\.)", "tier": 3, "label": "Schemas"},
                {"pattern": "^pkg\\.a$", "tier": 1, "label": "A"},
            ]
        }
        self.assertEqual(scanner.classify_package("schemas.types", rules), (3, "Schemas"))
        self.assertEqual(scanner.classify_package("pkg.a", rules), (None, "Unclassified"))

    def test_schemas_import_unclassified_package_is_violation(self) -> None:
        """Keep schemas importing an unclassified package as a violation under GGRD-SP rules."""
        rules = scanner.read_rules(SKILL / "assets" / "ggrd_sp_rules.json")
        self.write("schemas/s.py", "import unknown_pkg.u\n")
        self.write("unknown_pkg/u.py", "")
        edge = scanner.analyze(self.root, rules)["edges"][0]
        self.assertEqual(edge["status"], "violation")
        self.assertIn("Schemas", edge["reason"])

    def test_upward_dependency_within_package_is_allowed(self) -> None:
        """Apply tier ordering across package boundaries."""
        self.write("domain/helper.py", "import domain.orchestration\n")
        self.write("domain/orchestration.py", "")
        self.rules["tiers"].insert(0, {"pattern": "^domain\\.helper$", "tier": 2, "label": "Helper"})
        edge = scanner.analyze(self.root, self.rules)["edges"][0]
        self.assertEqual(edge["status"], "allowed")

    def test_html_escapes_script_terminators(self) -> None:
        """Keep source-derived JSON inside the data script element."""
        template = SKILL / "assets" / "dependency_graph.html"
        result = scanner.render_html(template, {"value": "</script><script>&"})
        payload = result.split('type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("<", payload)
        self.assertEqual(json.loads(payload)["value"], "</script><script>&")

    def test_cli_writes_both_outputs(self) -> None:
        """Run the actual CLI with custom rules and output paths."""
        self.write("main.py", "import shared\n")
        self.write("shared.py", "")
        self.write("rules.json", json.dumps(self.rules))
        command = [
            sys.executable,
            str(SKILL / "scripts" / "analyze_dependencies.py"),
            "--root",
            str(self.root),
            "--rules",
            str(self.root / "rules.json"),
            "--json",
            str(self.root / "graph.json"),
            "--html",
            str(self.root / "graph.html"),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertIn("allowed", result.stdout)
        self.assertEqual(json.loads((self.root / "graph.json").read_text(encoding="utf-8"))["version"], 1)
        self.assertIn("application/json", (self.root / "graph.html").read_text(encoding="utf-8"))

    def test_invalid_source_fails_loudly(self) -> None:
        """Report syntax errors with their source path."""
        self.write("broken.py", "def broken(:\n")
        with self.assertRaisesRegex(ValueError, "Cannot parse broken.py"):
            scanner.analyze(self.root, self.rules)

    def test_forbidden_dependency_overrides_tier_order(self) -> None:
        """Apply explicit architectural restrictions to otherwise allowed edges."""
        self.write("domain/render.py", "import shared\n")
        self.write("shared.py", "")
        self.rules["forbidden_dependencies"] = [
            {"source": "^domain\\.render$", "target": "^shared$", "reason": "Use contracts"}
        ]
        edge = scanner.analyze(self.root, self.rules)["edges"][0]
        self.assertEqual((edge["status"], edge["reason"]), ("violation", "Use contracts"))

    def test_cli_protects_existing_files(self) -> None:
        """Require explicit overwrite and protect input files."""
        self.write("main.py", "")
        self.write("rules.json", json.dumps(self.rules))
        self.write("graph.json", "original")
        command = [
            sys.executable,
            str(SKILL / "scripts" / "analyze_dependencies.py"),
            "--root",
            str(self.root),
            "--rules",
            str(self.root / "rules.json"),
            "--json",
            str(self.root / "graph.json"),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.root / "graph.json").read_text(encoding="utf-8"), "original")
        self.assertNotEqual(subprocess.run([*command, "--overwrite"], capture_output=True).returncode, 0)
        (self.root / "graph.json").unlink()
        subprocess.run(command, check=True, capture_output=True)
        subprocess.run([*command, "--overwrite"], check=True, capture_output=True)
        command[-1] = str(self.root / "rules.json")
        self.assertNotEqual(subprocess.run([*command, "--overwrite"], capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
