"""Crash-safe per-trial disk recording for Bayesian optimization."""

import csv
import json
import math
import os
import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from schemas.protocols import TrialRecord


def _sanitize_filename_token(value: str) -> str:
    """Sanitize a string for safe inclusion in output filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return cleaned.strip("_") or "unknown"


def _json_safe_value(value: Any) -> Any:
    """Convert non-JSON-native or non-finite values to JSON-safe forms."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    return value


def _csv_cell_value(value: Any) -> str:
    """Format a parameter or metric value for CSV serialization."""
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value)
    return str(value)


def _allocate_run_paths(output_dir: Path, model_token: str, region_token: str) -> tuple[str, Path, Path]:
    """Allocate non-colliding BO JSON/CSV paths without filename timestamp."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix_name = f"{model_token}_{region_token}"
    counter = 0
    while True:
        idx_suffix = f"_{counter}" if counter > 0 else ""
        json_path = output_dir / f"bo_results_{suffix_name}{idx_suffix}.json"
        csv_path = output_dir / f"bo_trials_{suffix_name}{idx_suffix}.csv"
        if not json_path.exists() and not csv_path.exists():
            return ts, json_path, csv_path
        counter += 1


class BayesianOptTrialRecorder:
    """Persist BO trial results to JSON and CSV after each trial.

    Creates two files inside `output_directory`:
    - `bo_results_<model>_<region>.json` (atomic replace)
    - `bo_trials_<model>_<region>.csv` (flushed and fsynced)
    """

    def __init__(
        self,
        output_directory: str | Path,
        model_type: str,
        region: str = "all",
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = config or {}
        self.output_dir = Path(output_directory)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_type = str(model_type)
        self.region = str(region)
        self.fixed_parameters: dict[str, Any] = dict(cfg.get("fixed_parameters") or {})
        self.search_space: dict[str, list[Any]] = dict(cfg.get("search_space") or {})
        self.num_trials_requested = int(cfg.get("num_trials_requested", 0))
        self.total_valid_combinations = int(cfg.get("total_valid_combinations", 0))
        self.epochs_per_trial = int(cfg.get("epochs_per_trial", 0))

        # Allocate non-colliding timestamped output paths and state.
        model_tok = _sanitize_filename_token(self.model_type)
        region_tok = _sanitize_filename_token(self.region)
        self.timestamp, self.json_path, self.csv_path = _allocate_run_paths(self.output_dir, model_tok, region_tok)

        self.param_columns = sorted(set(self.fixed_parameters.keys()) | set(self.search_space.keys()))
        self.trials: list[dict[str, Any]] = []
        self.status = "running"
        self.best_parameters: dict[str, Any] = dict(self.fixed_parameters)
        self.best_val_loss: float | None = None

    def write_initial(self) -> None:
        """Write initial empty run metadata and CSV header before Trial 0."""
        self._write_json()
        self._write_csv_header()

    def on_search_start(self, meta: Mapping[str, Any]) -> None:
        """TrialObserver hook invoked before the first BO trial executes."""
        if "fixed_parameters" in meta:
            self.fixed_parameters = dict(meta["fixed_parameters"])
            self.best_parameters = dict(self.fixed_parameters)
        if "search_space" in meta:
            self.search_space = dict(meta["search_space"])
        if "fixed_parameters" in meta or "search_space" in meta:
            self.param_columns = sorted(set(self.fixed_parameters.keys()) | set(self.search_space.keys()))
        if "num_trials_requested" in meta:
            self.num_trials_requested = int(meta["num_trials_requested"])
        if "total_valid_combinations" in meta:
            self.total_valid_combinations = int(meta["total_valid_combinations"])
        if "epochs_per_trial" in meta:
            self.epochs_per_trial = int(meta["epochs_per_trial"])
        self.write_initial()

    def on_trial_complete(self, record: TrialRecord) -> None:
        """TrialObserver hook persisting one completed or failed TrialRecord."""
        raw_entry: dict[str, Any] = {
            "trial_number": record.trial_index + 1,
            "trial_id": record.trial_index,
            "status": record.status,
            "parameters": dict(record.parameters),
            "train_loss": None,
            "val_loss": record.val_loss if math.isfinite(record.val_loss) else None,
            "best_epoch": record.best_epoch,
            "is_best_so_far": False,
            "elapsed_seconds": None,
            "error": record.error_message,
        }
        cur_best = self.best_val_loss if self.best_val_loss is not None else float("inf")
        if record.status == "completed" and math.isfinite(record.val_loss) and record.val_loss < cur_best:
            raw_entry["is_best_so_far"] = True
            self.best_val_loss = float(record.val_loss)
            self.best_parameters = dict(record.parameters)
        best_loss = self.best_val_loss if self.best_val_loss is not None else float("inf")
        self.record_trial(raw_entry, self.best_parameters, best_loss)

    def record_trial(
        self,
        trial_record: dict[str, Any],
        best_parameters: dict[str, Any],
        best_val_loss: float,
    ) -> None:
        """Append one trial record and flush JSON and CSV files to disk."""
        self.trials.append(dict(trial_record))
        self.best_parameters = dict(best_parameters)
        self.best_val_loss = float(best_val_loss) if math.isfinite(float(best_val_loss)) else None
        self._write_json()
        self._append_csv_row(trial_record)

    def finalize(
        self,
        best_parameters: dict[str, Any],
        best_val_loss: float,
        status: str = "completed",
    ) -> None:
        """Update final run status and best result on disk."""
        self.status = status
        self.best_parameters = dict(best_parameters)
        self.best_val_loss = float(best_val_loss) if math.isfinite(float(best_val_loss)) else None
        self._write_json()

    def _csv_fieldnames(self) -> list[str]:
        """Return ordered CSV column names for BO trial rows."""
        return [
            "trial_number",
            "ax_trial_id",
            "status",
            "explored_valid_percentage",
            "train_loss",
            "val_loss",
            "best_epoch",
            "is_best_so_far",
            "elapsed_seconds",
            "error",
            *self.param_columns,
        ]

    def _format_csv_row(self, trial: dict[str, Any]) -> dict[str, Any]:
        """Format a single trial record dict into a CSV row mapping."""
        params = trial.get("parameters") or {}
        t_num = trial.get("trial_number")
        row_pct = (
            round(100.0 * int(t_num) / self.total_valid_combinations, 4)
            if t_num is not None and self.total_valid_combinations > 0
            else None
        )
        row = {
            "trial_number": t_num,
            "ax_trial_id": trial.get("trial_id"),
            "status": trial.get("status"),
            "explored_valid_percentage": _csv_cell_value(row_pct),
            "train_loss": _csv_cell_value(trial.get("train_loss")),
            "val_loss": _csv_cell_value(trial.get("val_loss")),
            "best_epoch": _csv_cell_value(trial.get("best_epoch")),
            "is_best_so_far": bool(trial.get("is_best_so_far", False)),
            "elapsed_seconds": _csv_cell_value(trial.get("elapsed_seconds")),
            "error": _csv_cell_value(trial.get("error")),
        }
        for col in self.param_columns:
            row[col] = _csv_cell_value(params.get(col, self.fixed_parameters.get(col)))
        return row

    def _write_csv_header(self) -> None:
        """Create CSV file with header row and fsync to disk."""
        with open(self.csv_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._csv_fieldnames())
            writer.writeheader()
            handle.flush()
            os.fsync(handle.fileno())

    def _append_csv_row(self, trial: dict[str, Any]) -> None:
        """Append one formatted trial row to CSV and fsync to disk."""
        if not self.csv_path.exists():
            self._write_csv_header()
        with open(self.csv_path, "a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._csv_fieldnames())
            writer.writerow(self._format_csv_row(trial))
            handle.flush()
            os.fsync(handle.fileno())

    def _write_json(self) -> None:
        """Atomically write full BO state to the JSON summary file."""
        executed_count = sum(1 for t in self.trials if t.get("status") != "invalid_combination")
        if self.status == "skipped_all_fixed" and self.total_valid_combinations > 0:
            explored_pct: float | None = 100.0
        elif self.total_valid_combinations > 0:
            explored_pct = round(100.0 * executed_count / self.total_valid_combinations, 4)
        else:
            explored_pct = None

        payload = {
            "model_type": self.model_type,
            "region": self.region,
            "timestamp": self.timestamp,
            "status": self.status,
            "num_trials_requested": self.num_trials_requested,
            "total_valid_combinations": self.total_valid_combinations,
            "num_trials_executed": executed_count,
            "explored_valid_percentage": explored_pct,
            "num_trials_recorded": len(self.trials),
            "epochs_per_trial": self.epochs_per_trial,
            "best_val_loss": _json_safe_value(self.best_val_loss),
            "best_parameters": _json_safe_value(self.best_parameters),
            "fixed_parameters": _json_safe_value(self.fixed_parameters),
            "search_space": _json_safe_value(self.search_space),
            "trials": _json_safe_value(self.trials),
        }
        tmp_path = self.json_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self.json_path)
