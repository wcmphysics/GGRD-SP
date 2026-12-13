"""Per-run timestamped output directory, metadata, and log management."""

from datetime import datetime
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, TextIO, cast

import pandas as pd
import yaml


def _sanitize_run_token(value: str) -> str:
    """Sanitize experiment name for safe directory naming."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return cleaned.strip("_") or "run"


def _run_git_command(args: list[str], repo_dir: Path) -> str | None:
    """Execute a git command and return stripped stdout or None on failure."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def get_git_revision_info(repo_dir: str | Path = ".") -> dict[str, Any]:
    """Collect current git commit SHA and working-tree dirty state."""
    root = Path(repo_dir)
    full_sha = _run_git_command(["rev-parse", "HEAD"], root)
    short_sha = _run_git_command(["rev-parse", "--short", "HEAD"], root)
    status_out = _run_git_command(["status", "--porcelain"], root)
    dirty = bool(status_out) if status_out is not None else False
    if short_sha:
        version_label = f"{short_sha}-dirty" if dirty else short_sha
    else:
        version_label = "unknown"
    return {
        "git_commit": full_sha or "unknown",
        "git_commit_short": short_sha or "unknown",
        "git_dirty": dirty,
        "version_label": version_label,
    }


def create_run_output_directory(
    base_output_dir: str | Path,
    experiment_path: str | Path,
) -> tuple[Path, str]:
    """Create a unique output/YYYYMMDD_HHMMSS_<experiment> directory."""
    exp_path = Path(experiment_path)
    exp_stem = (
        "base"
        if exp_path.parent.name == "base" and exp_path.stem == "config"
        else exp_path.stem
    )
    exp_token = _sanitize_run_token(exp_stem)
    base_dir = Path(base_output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    base_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    counter = 0
    while True:
        suffix = f"_{counter}" if counter > 0 else ""
        ts_label = f"{base_ts}{suffix}"
        run_dir = base_dir / f"{ts_label}_{exp_token}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir, ts_label
        counter += 1


def bind_run_output_directory(config: dict[str, Any], run_dir: Path) -> None:
    """Point all pipeline stage output_directory fields to run_dir."""
    run_str = str(run_dir)
    for sec in ("global", "bayesian_opt", "visualization"):
        section = config.setdefault(sec, {})
        if isinstance(section, dict):
            section["output_directory"] = run_str

    denoise_cfg = config.get("denoise")
    if isinstance(denoise_cfg, dict):
        comp_cfg = denoise_cfg.get("denoise_comparison")
        if isinstance(comp_cfg, dict):
            comp_cfg["output_directory"] = run_str


def save_resolved_config_snapshot(
    config: dict[str, Any],
    run_dir: Path,
    run_metadata: dict[str, Any],
) -> Path:
    """Persist resolved config and run/git metadata to resolved_config.yaml."""
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "resolved_config.yaml"
    payload = {
        "run_metadata": dict(run_metadata),
        "config": config,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            payload, handle, sort_keys=False, default_flow_style=False
        )
    return out_path


def save_run_metric_tables(
    run_dir: Path,
    tables: dict[str, pd.DataFrame | None],
) -> list[Path]:
    """Write non-empty summary DataFrames as CSV files inside run_dir."""
    run_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, df in tables.items():
        if df is None or df.empty:
            continue
        csv_path = run_dir / f"{name}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        written.append(csv_path)
    return written


class _StreamTee:
    """Mirror writes to both original stream and log file handle."""

    def __init__(self, primary: TextIO, log_file: TextIO) -> None:
        """Initialize stream tee with console and file handles."""
        self._primary = primary
        self._log_file = log_file

    def write(self, data: str) -> int:
        """Write text to both the console stream and log file."""
        written = self._primary.write(data)
        self._log_file.write(data)
        return written

    def flush(self) -> None:
        """Flush both underlying streams."""
        self._primary.flush()
        self._log_file.flush()

    def isatty(self) -> bool:
        """Delegate TTY status to the primary stream."""
        return bool(getattr(self._primary, "isatty", lambda: False)())


class TeeTerminalLogger:
    """Context manager mirroring stdout and stderr into a run log file."""

    def __init__(self, log_path: str | Path) -> None:
        """Initialize logger targeting log_path."""
        self.log_path = Path(log_path)
        self._handle: TextIO | None = None
        self._orig_stdout: TextIO | None = None
        self._orig_stderr: TextIO | None = None

    def __enter__(self) -> "TeeTerminalLogger":
        """Open log file and redirect stdout/stderr through stream tees."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(
            self.log_path, "a", encoding="utf-8", buffering=1
        )
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = cast(TextIO, _StreamTee(self._orig_stdout, self._handle))
        sys.stderr = cast(TextIO, _StreamTee(self._orig_stderr, self._handle))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Restore original stdout/stderr and close the log file handle."""
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout
        if self._orig_stderr is not None:
            sys.stderr = self._orig_stderr
        if self._handle is not None:
            try:
                self._handle.flush()
            finally:
                self._handle.close()
                self._handle = None
