"""Single deterministic local quality gate runner for GGRD-SP."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _build_steps(full: bool) -> list[tuple[str, list[str]]]:
    """Return ordered (label, command) checks for the quality gate."""
    py = sys.executable
    steps: list[tuple[str, list[str]]] = [
        ("ruff", [py, "-m", "ruff", "check", "."]),
        (
            "architecture",
            [
                py,
                "skills/audit-package-dependency/scripts/check_architecture.py",
            ],
        ),
        (
            "config-sync",
            [py, "-m", "unittest", "tests/contracts/test_config_sync.py"],
        ),
        (
            "test-audit",
            [py, "skills/audit-test-suite/scripts/audit_tests.py"],
        ),
        ("mypy", [py, "-m", "mypy"]),
        (
            "skill-tests:audit-package-dependency",
            [
                py,
                "-m",
                "unittest",
                "discover",
                "-s",
                "skills/audit-package-dependency/tests",
            ],
        ),
        (
            "skill-tests:audit-test-suite",
            [
                py,
                "-m",
                "unittest",
                "discover",
                "-s",
                "skills/audit-test-suite/tests",
            ],
        ),
        (
            "skill-tests:audit-all",
            [
                py,
                "-m",
                "unittest",
                "discover",
                "-s",
                "skills/audit-all/tests",
            ],
        ),
        (
            "skill-tests:visualize-model-architecture",
            [
                py,
                "-m",
                "unittest",
                "discover",
                "-s",
                "skills/visualize-model-architecture/tests",
            ],
        ),
    ]
    if full:
        steps.append(
            ("full-tests", [py, "-m", "unittest", "discover", "-s", "tests", "-t", "."])
        )
    else:
        steps.append(
            (
                "fitness-tests",
                [
                    py,
                    "-m",
                    "unittest",
                    "tests/contracts/test_pipeline_contracts.py",
                    "tests/scientific/test_scientific_fitness.py",
                ],
            )
        )
    return steps


def _run_step(label: str, cmd: list[str]) -> bool:
    """Execute one validation command and print a concise status banner."""
    print(f"\n=== [{label}] {' '.join(cmd)} ===")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), check=False)
    elapsed = time.perf_counter() - t0
    status = "PASSED" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
    print(f"--- [{label}] {status} in {elapsed:.2f}s ---")
    return proc.returncode == 0


def main(argv: list[str] | None = None) -> int:
    """Run all local static analysis, DAG, config, audit, and test checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue executing remaining checks after a failure.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full unittest discovery across tests/ instead of targeted fitness tests.",
    )
    args = parser.parse_args(argv)

    failed: list[str] = []
    for label, cmd in _build_steps(full=args.full):
        if not _run_step(label, cmd):
            failed.append(label)
            if not args.keep_going:
                break

    if failed:
        print(f"\nQuality gate FAILED: {', '.join(failed)}")
        return 1
    print("\nQuality gate PASSED: all checks succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
