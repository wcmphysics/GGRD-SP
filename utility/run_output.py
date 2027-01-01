"""Per-run timestamped output directory, metadata, and log management."""

import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO, cast

import pandas as pd
import torch
import yaml

from schemas.contracts import RunContext
from schemas.reporting import PlotMode, is_plot_active
from schemas.stage_contracts import freeze_config, thaw_config_copy
from utility.config_loader import load_config, resolve_experiment_path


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
    exp_stem = "base" if exp_path.parent.name == "base" and exp_path.stem == "config" else exp_path.stem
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
    config: Mapping[str, Any],
    run_dir: Path,
    run_metadata: Mapping[str, Any],
) -> Path:
    """Persist resolved config and run/git metadata to resolved_config.yaml."""
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "resolved_config.yaml"
    payload = {
        "run_metadata": thaw_config_copy(run_metadata),
        "config": thaw_config_copy(config),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, default_flow_style=False)
    return out_path


def resolve_run_config_and_mode(
    default_experiment: str = "experiments/pmg_pmg_e.yaml",
    cli_args: Sequence[str] | None = None,
    *,
    base_dir: str | Path = "config",
) -> tuple[Path, list[str], dict[str, Any], PlotMode]:
    """Pure config/CLI resolution without git subprocess, mkdir, or torch side effects."""
    args = list(cli_args or ())
    experiment_path = resolve_experiment_path(default_experiment, cli_args=args)
    raw_config = load_config(experiment_path, base_dir=base_dir)
    cli_allows_plots = "--no-plots" not in args and "--headless" not in args
    raw_show_plots = raw_config["visualization"]["show_plots"]
    is_plot_active(raw_show_plots)
    show_plots: PlotMode = raw_show_plots if cli_allows_plots else False
    return experiment_path, args, raw_config, show_plots


def initialize_run(
    default_experiment: str = "experiments/pmg_pmg_e.yaml",
    cli_args: Sequence[str] | None = None,
    *,
    base_dir: str | Path = "config",
    output_directory_override: str | Path | None = None,
) -> tuple[Mapping[str, Any], RunContext]:
    """Load config, resolve plot mode, snapshot YAML, and freeze config."""
    experiment_path, args, raw_config, show_plots = resolve_run_config_and_mode(
        default_experiment=default_experiment,
        cli_args=cli_args,
        base_dir=base_dir,
    )

    if hasattr(torch.sparse, "check_sparse_tensor_invariants"):
        torch.sparse.check_sparse_tensor_invariants.enable()

    base_output_dir = (
        str(output_directory_override)
        if output_directory_override is not None
        else str(raw_config["global"]["output_directory"])
    )
    run_dir, run_timestamp = create_run_output_directory(base_output_dir, experiment_path)
    git_info = get_git_revision_info()
    run_metadata: dict[str, Any] = {
        "experiment": experiment_path.stem,
        "experiment_file": experiment_path.as_posix(),
        "timestamp": run_timestamp,
        "cli_args": args,
        **git_info,
    }
    resolved_config_path = save_resolved_config_snapshot(raw_config, run_dir, run_metadata)
    frozen_config = freeze_config(raw_config)
    run_ctx = RunContext(
        experiment_name=experiment_path.stem,
        experiment_path=experiment_path,
        run_dir=run_dir,
        run_timestamp=run_timestamp,
        log_path=run_dir / "terminal_output.log",
        resolved_config_path=resolved_config_path,
        show_plots=show_plots,
        git_info=freeze_config(git_info),
    )
    return frozen_config, run_ctx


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
        self._handle = open(self.log_path, "a", encoding="utf-8", buffering=1)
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
