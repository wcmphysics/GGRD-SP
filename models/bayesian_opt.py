"""Bayesian optimization of neural network hyperparameters using Ax."""

from __future__ import annotations

import logging
import math
import random
import time
import warnings
from collections.abc import Callable, Sized
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from ax.service.ax_client import AxClient

from models import dataset as _dataset_mod
from models import trainer as _trainer_mod
from models.bo_search_space import (
    SearchSpaceContext,
    build_ax_search_space,
    build_canonical_defaults,
    canonical_param_key,
    canonicalize_hierarchy_params,
    check_trial_compatibility,
    enumerate_valid_combinations,
    partition_search_space,
    pick_unseen_valid_combo,
    validate_model_mode_compatibility,
)
from schemas.contracts import BayesianOptResult, RegionTrainResult
from schemas.protocols import TrialObserver, TrialRecord
from schemas.training import BayesianOptConfig


@dataclass(frozen=True)
class AxSearchContext:
    """Typed search callbacks and metadata passed to run_ax_search."""

    decode_fn: Callable[[dict[str, Any]], dict[str, Any]]
    encode_fn: Callable[[dict[str, Any]], dict[str, Any]]
    valid_pool: list[dict[str, Any]]
    tracked_keys: list[str]
    canon_defaults: dict[str, Any]
    observer: TrialObserver | None
    compatibility_fn: Callable[[dict[str, Any]], str | None] | None
    fixed_overrides: dict[str, Any]
    total_valid_combinations: int
    total_grid_combinations: int
    model_type: str | None = None
    pool_keys: list[tuple[Any, ...]] | None = None


def _notify_trial_outcome(
    observer: TrialObserver | None,
    trial_record: dict[str, Any],
    best_params: dict[str, Any],
    best_val_loss: float,
) -> None:
    """Notify an attached TrialObserver (or rich recorder) about a trial."""
    if observer is None:
        return
    record_fn = getattr(observer, "record_trial", None)
    if callable(record_fn):
        record_fn(trial_record, best_params, best_val_loss)
        return
    raw_val = trial_record.get("val_loss")
    val_loss = float("inf") if raw_val is None else float(raw_val)
    observer.on_trial_complete(
        TrialRecord(
            trial_index=int(trial_record.get("trial_number", 1)) - 1,
            parameters=dict(trial_record.get("parameters") or {}),
            val_loss=val_loss,
            best_epoch=int(trial_record.get("best_epoch", 0)),
            status=str(trial_record.get("status", "completed")),
            error_message=trial_record.get("error"),
        )
    )


def _extract_trial_train_loss(result: RegionTrainResult, best_epoch: int) -> float | None:
    """Extract training loss at best_epoch from RegionTrainResult."""
    history = result.history
    if isinstance(history, dict):
        train_losses = history.get("train_loss")
        if isinstance(train_losses, (list, tuple)) and train_losses:
            idx = best_epoch - 1 if 1 <= best_epoch <= len(train_losses) else len(train_losses) - 1
            val = float(train_losses[idx])
            return val if math.isfinite(val) else None
    return None


class _TrialTrainFn(Protocol):
    """Protocol for BO trial training callables."""

    def __call__(
        self,
        train_dataset: Any,
        val_dataset: Any,
        config: dict[str, Any],
    ) -> RegionTrainResult: ...


def _execute_trial(
    train_fn: _TrialTrainFn,
    train_dataset: Dataset,
    val_dataset: Dataset,
    trial_cfg: dict[str, Any],
    compatibility_fn: Callable[[dict[str, Any]], str | None] | None,
) -> tuple[str, float | None, float, int, str | None]:
    """Run compatibility check and training for a single BO trial."""
    if compatibility_fn is not None:
        incompat = compatibility_fn(trial_cfg)
        if incompat is not None:
            return "invalid_combination", None, float("inf"), 0, incompat
    try:
        result = train_fn(train_dataset, val_dataset, config=trial_cfg)
    except Exception as exc:
        return "failed", None, float("inf"), 0, str(exc)
    if not isinstance(result, RegionTrainResult):
        raise TypeError(f"BO train_fn must return a RegionTrainResult instance, got {type(result).__name__}.")
    try:
        val_loss = float(result.best_val_loss)
        best_epoch = int(result.best_epoch)
        train_loss = _extract_trial_train_loss(result, best_epoch)
    except Exception as exc:
        return "failed", None, float("inf"), 0, str(exc)

    if np.isnan(val_loss) or np.isinf(val_loss):
        return (
            "failed",
            train_loss,
            float("inf"),
            best_epoch,
            "Non-finite validation loss.",
        )
    return "completed", train_loss, val_loss, best_epoch, None


def _create_ax_client(
    cfg: dict[str, Any],
    search_params: list[dict[str, Any]],
    seed: int | None,
    verbose: bool,
) -> AxClient:
    """Instantiate AxClient with lazy import so non-BO runs skip Ax import."""
    from ax.service.ax_client import AxClient, ObjectiveProperties

    if not verbose:
        logging.getLogger("ax").setLevel(logging.WARNING)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        ax_client = AxClient(random_seed=seed)
        ax_client.create_experiment(
            name=str(cfg.get("experiment_name", "spectral_transfer_optimization")),
            parameters=search_params,
            objectives={"val_loss": ObjectiveProperties(minimize=True)},
        )
    return ax_client


def _build_base_train_cfg(
    cfg: dict[str, Any],
    search_params: list[dict[str, Any]],
    fixed_overrides: dict[str, Any],
) -> dict[str, Any]:
    """Strip BO-only and active search keys to form base training config."""
    active_search_keys = {p["name"] for p in search_params if isinstance(p, dict) and "name" in p}
    excluded_keys = {
        *active_search_keys,
        *fixed_overrides.keys(),
        "parameters",
        "search_space",
        "fixed_overrides",
        "num_trials",
        "max_attempts",
        "epochs_per_trial",
        "experiment_name",
        "use_bayesian_opt",
        "output_directory",
        "seed",
        "total_valid_combinations",
        "total_grid_combinations",
    }
    return {k: v for k, v in cfg.items() if k not in excluded_keys}


def _resolve_best_ax_result(
    ax_client: AxClient,
    trials_data: list[dict[str, Any]],
    decode_fn: Callable[[dict[str, Any]], dict[str, Any]],
    fixed_overrides: dict[str, Any],
    canon_defaults: dict[str, Any] | None = None,
    *,
    model_type: str | None = None,
) -> tuple[dict[str, Any], float]:
    """Extract and decode best parameters and validation loss after search."""
    best_searched: dict[str, Any] = {}
    best_val_loss = float("inf")
    try:
        best_res = ax_client.get_best_parameters(use_model_predictions=False)
        if best_res is not None:
            best_p, metrics = best_res
            if best_p is not None:
                best_searched = decode_fn(best_p)
            if metrics is not None and isinstance(metrics, (tuple, list)) and isinstance(metrics[0], dict):
                best_val_loss = float(metrics[0].get("val_loss", float("inf")))
    except Exception as exc:
        warnings.warn(
            f"ax_client.get_best_parameters() failed ({exc}); falling back to best recorded trial.",
            stacklevel=2,
        )

    if (np.isinf(best_val_loss) or np.isnan(best_val_loss)) and trials_data:
        best_trial = min(trials_data, key=lambda t: t["val_loss"])
        best_val_loss = float(best_trial["val_loss"])
        best_searched = dict(best_trial["parameters"])

    fixed_keys = frozenset(fixed_overrides.keys())
    return (
        canonicalize_hierarchy_params(
            {**fixed_overrides, **best_searched},
            fixed_keys=fixed_keys,
            canon_defaults=canon_defaults,
            model_type=model_type,
        ),
        best_val_loss,
    )


def _record_and_log_outcome(
    ax_client: AxClient,
    observer: TrialObserver | None,
    trials_data: list[dict[str, Any]],
    ctx: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Log trial outcome to Ax, update best tracking, and notify observer."""
    status = ctx["status"]
    trial_id = ctx["trial_id"]
    merged_params = ctx["merged_params"]
    train_loss = ctx.get("train_loss")
    val_loss = ctx["val_loss"]
    running_best_loss = ctx["running_best_loss"]
    running_best_params = ctx["running_best_params"]

    if status != "completed":
        warnings.warn(
            f"Ax trial {trial_id} ({status}): {ctx['err_msg']}",
            UserWarning,
            stacklevel=3,
        )
        ax_client.log_trial_failure(trial_index=trial_id)
        _notify_trial_outcome(
            observer,
            {
                "trial_number": ctx["trial_idx"] + 1,
                "trial_id": trial_id,
                "status": status,
                "parameters": merged_params,
                "train_loss": train_loss,
                "val_loss": None,
                "best_epoch": ctx["best_epoch"],
                "is_best_so_far": False,
                "elapsed_seconds": ctx["elapsed"],
                "error": ctx["err_msg"],
            },
            running_best_params,
            running_best_loss,
        )
        return running_best_loss, running_best_params

    ax_client.complete_trial(trial_index=trial_id, raw_data={"val_loss": val_loss})
    is_best = val_loss < running_best_loss
    if is_best:
        running_best_loss = val_loss
        running_best_params = dict(merged_params)

    trial_entry = {
        "trial_number": ctx["trial_idx"] + 1,
        "trial_id": trial_id,
        "status": "completed",
        "parameters": merged_params,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "best_epoch": ctx["best_epoch"],
        "is_best_so_far": is_best,
        "elapsed_seconds": ctx["elapsed"],
        "error": None,
    }
    trials_data.append(trial_entry)
    _notify_trial_outcome(observer, trial_entry, running_best_params, running_best_loss)
    if ctx["verbose"]:
        trial_num = ctx["trial_idx"] + 1
        valid_total = int(ctx.get("total_valid_combinations") or 0)
        space_info = (
            f" | {trial_num}/{valid_total} ({100.0 * trial_num / valid_total:.2f}% valid)" if valid_total > 0 else ""
        )
        train_str = f"{train_loss:.6f}" if train_loss is not None else "N/A"
        print(
            f"[Ax Trial {trial_num}/{ctx['num_trials']}{space_info}] "
            f"Params: {merged_params} => Train Loss: {train_str}, "
            f"Val Loss: {val_loss:.6f}"
        )
    return running_best_loss, running_best_params


def _acquire_unique_valid_trial(
    ax_client: AxClient,
    ctx: dict[str, Any],
) -> tuple[int, dict[str, Any], tuple[Any, ...]] | None:
    """Acquire an unseen valid trial from Ax, falling back via attach_trial."""
    try:
        raw_params, trial_id = ax_client.get_next_trial()
    except Exception as exc:
        warnings.warn(
            f"Ax stopped proposing trials: {exc}",
            UserWarning,
            stacklevel=3,
        )
        return None

    decode_fn = ctx["decode_fn"]
    fixed_overrides = ctx["fixed_overrides"]
    fixed_keys = ctx["fixed_keys"]
    tracked_keys = ctx["tracked_keys"]
    seen_keys = ctx["seen_keys"]
    compatibility_fn = ctx["compatibility_fn"]

    canon_defaults = ctx.get("canon_defaults")
    model_type = ctx.get("model_type")
    merged_params = canonicalize_hierarchy_params(
        {**fixed_overrides, **decode_fn(raw_params)},
        fixed_keys=fixed_keys,
        canon_defaults=canon_defaults,
        model_type=model_type,
    )
    key = canonical_param_key(merged_params, tracked_keys, already_canonical=True)
    trial_probe = {**ctx["base_train_cfg"], **merged_params}
    incompat = compatibility_fn(trial_probe) if compatibility_fn is not None else None

    if incompat is None and key not in seen_keys:
        return trial_id, merged_params, key

    # Abandon duplicate/invalid proposal and attach an unseen valid point.
    reason = incompat or "Duplicate parameter combination"
    ax_client.abandon_trial(trial_index=trial_id, reason=reason)
    valid_pool = ctx["valid_pool"]
    if not valid_pool:
        return None
    fallback = pick_unseen_valid_combo(
        valid_pool,
        seen_keys,
        ctx["rng"],
        SearchSpaceContext(
            tracked_keys=tracked_keys,
            fixed_keys=fixed_keys,
            canon_defaults=canon_defaults,
            model_type=model_type,
            pool_keys=ctx.get("pool_keys"),
        ),
    )
    if fallback is None:
        return None

    merged_fb = canonicalize_hierarchy_params(
        {**fixed_overrides, **fallback},
        fixed_keys=fixed_keys,
        canon_defaults=canon_defaults,
        model_type=model_type,
    )
    fb_key = canonical_param_key(merged_fb, tracked_keys, already_canonical=True)
    ax_encoded = ctx["encode_fn"](merged_fb)
    _, attached_id = ax_client.attach_trial(parameters=ax_encoded)
    return attached_id, merged_fb, fb_key


def _build_acquire_context(
    ax_context: AxSearchContext | None,
    search_params: list[dict[str, Any]],
    fixed_overrides: dict[str, Any],
    base_train_cfg: dict[str, Any],
    seen_keys: set[tuple[Any, ...]],
    seed: int | None,
) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], dict[str, Any]]:
    """Build parameter codecs and unseen-trial acquisition context."""
    if ax_context is not None:
        decode_fn = ax_context.decode_fn
        encode_fn = ax_context.encode_fn
        tracked_keys = list(ax_context.tracked_keys)
        canon_defaults: dict[str, Any] | None = ax_context.canon_defaults
        compatibility_fn = ax_context.compatibility_fn
        valid_pool = list(ax_context.valid_pool)
        pool_keys = (
            list(ax_context.pool_keys)
            if ax_context.pool_keys is not None
            else [canonical_param_key(p, tracked_keys, already_canonical=True) for p in valid_pool]
        )
    else:

        def decode_fn(p: dict[str, Any]) -> dict[str, Any]:
            return dict(p)

        def encode_fn(p: dict[str, Any]) -> dict[str, Any]:
            return dict(p)

        param_names = {p["name"] for p in search_params if "name" in p}
        tracked_keys = sorted(param_names | set(fixed_overrides.keys()))
        canon_defaults = None
        compatibility_fn = None
        valid_pool = []
        pool_keys = []

    acquire_ctx = {
        "decode_fn": decode_fn,
        "encode_fn": encode_fn,
        "fixed_overrides": fixed_overrides,
        "fixed_keys": frozenset(fixed_overrides.keys()),
        "tracked_keys": tracked_keys,
        "canon_defaults": canon_defaults,
        "seen_keys": seen_keys,
        "compatibility_fn": compatibility_fn,
        "base_train_cfg": base_train_cfg,
        "valid_pool": valid_pool,
        "pool_keys": pool_keys,
        "model_type": ax_context.model_type if ax_context is not None else None,
        "rng": random.Random(seed),
    }
    return decode_fn, acquire_ctx


def _resolve_ax_trial_budgets(
    cfg: dict[str, Any],
    ax_context: AxSearchContext | None,
    bo_defaults: BayesianOptConfig,
) -> tuple[int, int, int, int, int]:
    """Resolve (num_trials, epochs, patience, grid_total, valid_total)."""
    num_trials = int(cfg.get("num_trials", bo_defaults.num_trials))
    epochs_per_trial = int(cfg.get("epochs_per_trial", bo_defaults.epochs_per_trial))
    raw_patience = cfg.get("early_stopping_patience")
    trial_patience = epochs_per_trial if raw_patience is None else int(raw_patience)
    grid_total = (
        ax_context.total_grid_combinations if ax_context is not None else int(cfg.get("total_grid_combinations") or 0)
    )
    valid_total = (
        ax_context.total_valid_combinations if ax_context is not None else int(cfg.get("total_valid_combinations") or 0)
    )
    return num_trials, epochs_per_trial, trial_patience, grid_total, valid_total


def _init_ax_search_state(
    cfg: dict[str, Any],
    search_params: list[dict[str, Any]],
    ax_context: AxSearchContext | None = None,
) -> dict[str, Any]:
    """Resolve trial budgets, AxClient, codecs, and acquisition context."""
    bo_defaults = BayesianOptConfig()
    num_trials, epochs_per_trial, trial_patience, grid_total, valid_total = _resolve_ax_trial_budgets(
        cfg, ax_context, bo_defaults
    )
    seed = cfg.get("seed", bo_defaults.seed)
    verbose = bool(cfg.get("verbose", bo_defaults.verbose))
    ax_client = _create_ax_client(cfg, search_params, seed, verbose)

    fixed_overrides = (
        dict(ax_context.fixed_overrides) if ax_context is not None else dict(cfg.get("fixed_overrides") or {})
    )
    base_train_cfg = _build_base_train_cfg(cfg, search_params, fixed_overrides)
    raw_max_attempts = cfg.get("max_attempts", bo_defaults.max_attempts)
    seen_keys: set[tuple[Any, ...]] = set()
    decode_fn, acquire_ctx = _build_acquire_context(
        ax_context,
        search_params,
        fixed_overrides,
        base_train_cfg,
        seen_keys,
        seed,
    )

    return {
        "ax_client": ax_client,
        "num_trials": num_trials,
        "epochs_per_trial": epochs_per_trial,
        "trial_patience": trial_patience,
        "max_attempts": (int(raw_max_attempts) if raw_max_attempts is not None else max(grid_total, num_trials * 10)),
        "seed": seed,
        "verbose": verbose,
        "fixed_overrides": fixed_overrides,
        "decode_fn": decode_fn,
        "canon_defaults": (ax_context.canon_defaults if ax_context is not None else None),
        "model_type": ax_context.model_type if ax_context is not None else None,
        "compatibility_fn": (ax_context.compatibility_fn if ax_context is not None else None),
        "observer": ax_context.observer if ax_context is not None else None,
        "base_train_cfg": base_train_cfg,
        "valid_total": valid_total,
        "seen_keys": seen_keys,
        "acquire_ctx": acquire_ctx,
    }


def _finalize_ax_search_result(state: dict[str, Any], trials_data: list[dict[str, Any]]) -> BayesianOptResult:
    """Resolve best parameters from completed trials and finalize observer."""
    best_params, best_val_loss = _resolve_best_ax_result(
        state["ax_client"],
        trials_data,
        state["decode_fn"],
        state["fixed_overrides"],
        canon_defaults=state["canon_defaults"],
        model_type=state.get("model_type"),
    )
    metadata: dict[str, Any] = {
        "ax_client": state["ax_client"],
        "total_valid_combinations": state["valid_total"],
    }
    observer: TrialObserver | None = state["observer"]
    if observer is not None:
        finalize_fn = getattr(observer, "finalize", None)
        if callable(finalize_fn):
            finalize_fn(best_params, best_val_loss, status="completed")
        if hasattr(observer, "json_path") and hasattr(observer, "csv_path"):
            metadata["log_paths"] = {
                "json": str(observer.json_path),
                "csv": str(observer.csv_path),
            }
    return BayesianOptResult(
        best_params=best_params,
        best_val_loss=best_val_loss,
        trials=tuple(trials_data),
        metadata=metadata,
    )


def run_ax_search(
    train_fn: _TrialTrainFn,
    train_dataset: Dataset,
    val_dataset: Dataset,
    parameters: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
    *,
    ax_context: AxSearchContext | None = None,
) -> BayesianOptResult:
    """Execute Bayesian hyperparameter optimization search using Ax."""
    cfg = config or {}
    search_params = parameters if parameters is not None else cfg.get("parameters", [])
    if not search_params:
        raise ValueError("run_ax_search requires 'parameters' list to be specified.")

    ax_logger = logging.getLogger("ax")
    prev_ax_level = ax_logger.level
    try:
        state = _init_ax_search_state(cfg, search_params, ax_context=ax_context)
        ax_client = state["ax_client"]
        trials_data: list[dict[str, Any]] = []
        running_best_loss = float("inf")
        running_best_params = dict(state["fixed_overrides"])
        executed_trials = 0
        attempts = 0

        # Execute unique valid trials up to num_trials / max_attempts.
        while executed_trials < state["num_trials"] and attempts < state["max_attempts"]:
            if state["seed"] is not None:
                torch.manual_seed(state["seed"] + attempts)
            t0 = time.perf_counter()
            acquired = _acquire_unique_valid_trial(ax_client, state["acquire_ctx"])
            attempts += 1
            if acquired is None:
                break
            trial_id, merged_params, key = acquired
            state["seen_keys"].add(key)

            trial_cfg = {
                **state["base_train_cfg"],
                **merged_params,
                "epochs": state["epochs_per_trial"],
                "early_stopping_patience": state["trial_patience"],
                "verbose": False,
                **({"seed": state["seed"] + attempts - 1} if state["seed"] is not None else {}),
            }
            status, train_loss, val_loss, best_epoch, err_msg = _execute_trial(
                train_fn,
                train_dataset,
                val_dataset,
                trial_cfg,
                state["compatibility_fn"],
            )
            running_best_loss, running_best_params = _record_and_log_outcome(
                ax_client,
                state["observer"],
                trials_data,
                {
                    "trial_idx": executed_trials,
                    "trial_id": trial_id,
                    "num_trials": state["num_trials"],
                    "total_valid_combinations": state["valid_total"],
                    "merged_params": merged_params,
                    "status": status,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "best_epoch": best_epoch,
                    "err_msg": err_msg,
                    "elapsed": round(time.perf_counter() - t0, 4),
                    "running_best_loss": running_best_loss,
                    "running_best_params": running_best_params,
                    "verbose": state["verbose"],
                },
            )
            executed_trials += 1

        if executed_trials > 0 and not trials_data:
            raise RuntimeError(
                f"All {executed_trials} Bayesian optimization trials failed; cannot resolve best parameters."
            )
        return _finalize_ax_search_result(state, trials_data)
    finally:
        ax_logger.setLevel(prev_ax_level)


def _make_sw_cached_train_fn(
    train_fn: _TrialTrainFn,
    use_sw: bool,
    full_len: int,
) -> _TrialTrainFn:
    """Wrap train_fn to cache SpectrumPatchDataset by (window_size, stride)."""
    sw_patch_cache: dict[tuple[int, int], _dataset_mod.SpectrumPatchDataset] = {}

    def _cached_train_fn(train_dataset: Any, val_dataset: Any, config: dict[str, Any]) -> RegionTrainResult:
        eff_train = train_dataset
        if use_sw and isinstance(train_dataset, _dataset_mod.SpectrumPairDataset):
            raw_ws = config.get("window_size_choice", config.get("window_size"))
            w_size = min(full_len, 15 if raw_ws is None else int(raw_ws))
            raw_stride = config.get("stride")
            default_stride = max(1, w_size // 2)
            s_step = max(
                1,
                min(
                    w_size,
                    default_stride if raw_stride is None else int(raw_stride),
                ),
            )
            geo = (w_size, s_step)
            if geo not in sw_patch_cache:
                sw_patch_cache[geo] = _dataset_mod.SpectrumPatchDataset(
                    train_dataset, window_size=w_size, stride=s_step
                )
            eff_train = sw_patch_cache[geo]
        return train_fn(eff_train, val_dataset, config=config)

    return _cached_train_fn


def _finalize_all_fixed_bo_result(
    observer: TrialObserver | None,
    fixed_overrides: dict[str, Any],
    canon_defaults: dict[str, Any],
    model_type: str,
    valid_combos: int,
) -> BayesianOptResult:
    """Handle single-point search spaces by finalizing optional observer directly."""
    warnings.warn(
        "All active parameters in search_space have a single value; "
        "skipping Ax optimization and applying fixed overrides.",
        UserWarning,
        stacklevel=3,
    )
    canon_fixed = canonicalize_hierarchy_params(
        fixed_overrides,
        fixed_keys=frozenset(fixed_overrides.keys()),
        canon_defaults=canon_defaults,
        model_type=model_type,
    )
    meta: dict[str, Any] = {
        "ax_client": None,
        "total_valid_combinations": valid_combos,
        "status": "skipped_all_fixed",
    }
    if observer is not None:
        finalize_fn = getattr(observer, "finalize", None)
        if callable(finalize_fn):
            finalize_fn(canon_fixed, float("nan"), status="skipped_all_fixed")
        if hasattr(observer, "json_path") and hasattr(observer, "csv_path"):
            meta["log_paths"] = {
                "json": str(observer.json_path),
                "csv": str(observer.csv_path),
            }
    return BayesianOptResult(
        best_params=canon_fixed,
        best_val_loss=float("nan"),
        trials=(),
        metadata=meta,
    )


def optimize_model_hyperparameters(
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: dict[str, Any] | None = None,
    *,
    observer: TrialObserver | None = None,
) -> BayesianOptResult:
    """Perform list-driven Bayesian optimization over model hyperparameters.

    Pure search math: notifies ``observer`` (implementing ``TrialObserver``)
    when provided and performs zero direct filesystem I/O.
    """
    # Validate mode, partition search_space, and enumerate valid combinations.
    cfg = dict(config or {})
    model_type = str(cfg.get("model_type", "resnet")).lower()
    use_sw = bool(cfg.get("use_sliding_window", False))
    validate_model_mode_compatibility(model_type, cfg, use_sw)

    if isinstance(train_dataset, Sized) and len(train_dataset) == 0:
        raise ValueError("optimize_model_hyperparameters requires a non-empty train_dataset.")
    _trainer_mod._validate_fixed_length_compat(model_type, use_sw, train_dataset, val_dataset, "run BO")
    full_len = int(getattr(train_dataset, "min_length", train_dataset[0]["x"].shape[-1]))
    raw_space = cfg.get("search_space")
    if raw_space is None:
        raw_space = {}
    if not isinstance(raw_space, dict):
        raise TypeError(f"bayesian_opt['search_space'] must be a dict, got {type(raw_space).__name__}.")

    fixed_overrides, searched_candidates = partition_search_space(raw_space, model_type, use_sw)
    valid_pool, valid_combos, total_combos = enumerate_valid_combinations(
        cfg, fixed_overrides, searched_candidates, model_type, full_len, use_sw
    )
    if valid_combos == 0:
        raise ValueError(
            "No valid parameter combinations exist in search_space for "
            f"model_type={model_type!r} (sequence length={full_len}, "
            f"use_sliding_window={use_sw})."
        )

    parameters, decode_fn, encode_fn = build_ax_search_space(
        cfg, fixed_overrides, searched_candidates, model_type=model_type
    )

    # Notify optional TrialObserver and handle all-fixed fast path.
    bo_defaults = BayesianOptConfig()
    num_trials = int(cfg.get("num_trials", bo_defaults.num_trials))
    epochs_per_trial = int(cfg.get("epochs_per_trial", bo_defaults.epochs_per_trial))
    effective_trials = 1 if not parameters else min(num_trials, valid_combos)
    explored_pct = 100.0 * effective_trials / valid_combos
    print(f"[BO] Exploring {effective_trials}/{valid_combos} valid combinations ({explored_pct:.2f}%)")

    if observer is not None:
        observer.on_search_start(
            {
                "model_type": model_type,
                "region": str(cfg.get("region", "all")),
                "fixed_parameters": fixed_overrides,
                "search_space": {
                    **{k: [v] for k, v in fixed_overrides.items()},
                    **searched_candidates,
                },
                "num_trials_requested": effective_trials,
                "total_valid_combinations": valid_combos,
                "epochs_per_trial": epochs_per_trial,
            }
        )

    canon_defaults = build_canonical_defaults(cfg, fixed_overrides, searched_candidates, model_type=model_type)
    if not parameters:
        return _finalize_all_fixed_bo_result(observer, fixed_overrides, canon_defaults, model_type, valid_combos)

    # Launch Ax search with hierarchical tree and unseen-valid deduplication.
    if num_trials > valid_combos:
        warnings.warn(
            f"num_trials ({num_trials}) exceeds total valid search_space "
            f"combinations ({valid_combos}); capping trials at {valid_combos}.",
            UserWarning,
            stacklevel=2,
        )
        num_trials = valid_combos

    tracked_keys = sorted(set(fixed_overrides.keys()) | set(searched_candidates.keys()))
    pool_keys = list(
        map(
            lambda p: canonical_param_key(p, tracked_keys, already_canonical=True),
            valid_pool,
        )
    )
    ax_context = AxSearchContext(
        decode_fn=decode_fn,
        encode_fn=encode_fn,
        valid_pool=valid_pool,
        tracked_keys=tracked_keys,
        canon_defaults=canon_defaults,
        observer=observer,
        compatibility_fn=lambda t_cfg: check_trial_compatibility(t_cfg, model_type, full_len, use_sw),
        fixed_overrides=fixed_overrides,
        total_valid_combinations=valid_combos,
        total_grid_combinations=total_combos,
        model_type=model_type,
        pool_keys=pool_keys,
    )
    opt_cfg = {**cfg, "num_trials": num_trials}
    opt_cfg.setdefault("experiment_name", f"{model_type}_spectral_transfer_optimization")
    return run_ax_search(
        train_fn=_make_sw_cached_train_fn(_trainer_mod.train_model_region, use_sw, full_len),
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        parameters=parameters,
        config=opt_cfg,
        ax_context=ax_context,
    )
