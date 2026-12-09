"""Bayesian optimization of neural network hyperparameters using Ax."""

from collections.abc import Callable
import itertools
import json
import logging
import math
import time
from typing import Any
import warnings

from ax.service.ax_client import AxClient, ObjectiveProperties
import numpy as np
import torch
from torch.utils.data import Dataset

from models.bo_recorder import BayesianOptTrialRecorder
from models.factory import (
    NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
    NO_SLIDING_WINDOW_MODEL_TYPES,
)
from utility.config_schema import BayesianOptConfig, BayesianSearchSpaceConfig

_SHARED_SEARCH_KEYS = (
    "learning_rate",
    "l2_weight",
    "batch_size",
    "dropout",
    "use_film",
    "film_shortcut",
    "film_internal_layers",
)
_SLIDING_WINDOW_SEARCH_KEYS = ("window_size", "stride")

_MODEL_ACTIVE_SEARCH_KEYS: dict[str, frozenset[str]] = {
    "resnet": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "resnet_channel",
            "num_layers",
            "shortcut",
        }
    ),
    "unet": frozenset(
        {*_SHARED_SEARCH_KEYS, "kernel_size", "unet_channel", "depth", "shortcut"}
    ),
    "aspp": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "aspp_backbone_channel",
            "aspp_channel",
            "multi_grid",
            "aspp_rates",
            "shortcut",
        }
    ),
    "aspp_with_transformer": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "aspp_backbone_channel",
            "aspp_channel",
            "multi_grid",
            "aspp_rates",
            "fov_transformer_layers",
            "energy_transformer_layers",
            "transformer_heads",
            "transformer_feedforward_multiplier",
            "transformer_dropout",
            "use_channel_attention",
            "channel_attention_reduction",
            "shortcut",
        }
    ),
    "fpn": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "fpn_base_channel",
            "fpn_pyramid_channel",
            "depth",
            "shortcut",
        }
    ),
    "inception_time": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "inception_channel",
            "bottleneck_channels",
            "kernel_sizes",
            "num_blocks",
            "modules_per_block",
            "use_bottleneck",
            "shortcut",
        }
    ),
    "tcn": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "tcn_channel",
            "dilations",
            "shortcut",
        }
    ),
}


def _resolve_active_search_keys(
    model_type: str, use_sw: bool
) -> frozenset[str]:
    """Return valid search_space keys for the active model and SW mode."""
    if model_type not in _MODEL_ACTIVE_SEARCH_KEYS:
        raise ValueError(
            f"Unsupported model_type={model_type!r} for Bayesian optimization. "
            f"Expected one of {sorted(_MODEL_ACTIVE_SEARCH_KEYS.keys())}."
        )
    keys = set(_MODEL_ACTIVE_SEARCH_KEYS[model_type])
    if use_sw and model_type not in NO_SLIDING_WINDOW_MODEL_TYPES:
        keys.update(_SLIDING_WINDOW_SEARCH_KEYS)
    return frozenset(keys)


def _encode_float_choice(
    name: str, values: list[float]
) -> tuple[dict[str, Any], Callable[[Any], float]]:
    """Build an Ax ChoiceParameter for floats, rank-scaling wide ranges."""
    sorted_vals = sorted(float(v) for v in values)
    pos_vals = [v for v in sorted_vals if v > 0.0]
    wide_span = (
        len(pos_vals) >= 2 and (max(pos_vals) / min(pos_vals)) >= 100.0
    )
    if wide_span:
        spec = {
            "name": name,
            "type": "choice",
            "values": list(range(len(sorted_vals))),
            "value_type": "int",
            "is_ordered": True,
            "sort_values": True,
        }
        return spec, lambda raw, sv=sorted_vals: sv[int(raw)]

    spec = {
        "name": name,
        "type": "choice",
        "values": sorted_vals,
        "value_type": "float",
        "is_ordered": True,
        "sort_values": True,
    }
    return spec, lambda raw: float(raw)


def _encode_choice_parameter(
    name: str, values: list[Any]
) -> tuple[dict[str, Any], Callable[[Any], Any]]:
    """Convert a candidate list (>= 2 items) into an Ax ChoiceParameter."""
    # Dispatch encoding by candidate value type (list, bool, int, float).
    first = values[0]
    if isinstance(first, list):
        encoded = [json.dumps(v) for v in values]
        mapping = {enc: list(orig) for enc, orig in zip(encoded, values)}
        spec = {
            "name": name,
            "type": "choice",
            "values": encoded,
            "value_type": "str",
            "is_ordered": False,
            "sort_values": False,
        }
        return spec, lambda raw, m=mapping: list(m[str(raw)])

    if isinstance(first, bool):
        spec = {
            "name": name,
            "type": "choice",
            "values": [bool(v) for v in values],
            "value_type": "bool",
            "is_ordered": True,
            "sort_values": True,
        }
        return spec, lambda raw: bool(raw)

    if isinstance(first, int):
        spec = {
            "name": name,
            "type": "choice",
            "values": sorted(int(v) for v in values),
            "value_type": "int",
            "is_ordered": True,
            "sort_values": True,
        }
        return spec, lambda raw: int(raw)

    return _encode_float_choice(name, values)


def _decode_params(
    raw_params: dict[str, Any],
    decoders: dict[str, Callable[[Any], Any]],
) -> dict[str, Any]:
    """Decode Ax trial parameters back into native Python config values."""
    return {
        k: decoders[k](v) if k in decoders else v
        for k, v in raw_params.items()
    }


def _check_sw_bounds(
    trial_cfg: dict[str, Any], full_len: int
) -> tuple[int, str | None]:
    """Validate sliding window size and stride against full spectrum length."""
    seq_len = int(trial_cfg.get("window_size", 15))
    if seq_len < 3 or seq_len > full_len:
        return seq_len, (
            f"window_size ({seq_len}) must be between 3 and "
            f"full_spectrum_length ({full_len})."
        )
    stride = int(trial_cfg.get("stride", max(1, seq_len // 2)))
    if stride < 1 or stride > seq_len:
        return seq_len, (
            f"stride ({stride}) must be between 1 and window_size ({seq_len})."
        )
    return seq_len, None


def _check_seq_len_constraints(
    trial_cfg: dict[str, Any], full_len: int, use_sw: bool
) -> str | None:
    """Check window, stride, kernel, and depth consistency."""
    # Resolve active sequence length and validate sliding window bounds.
    if use_sw:
        seq_len, sw_err = _check_sw_bounds(trial_cfg, full_len)
        if sw_err is not None:
            return sw_err
    else:
        seq_len = full_len

    # Verify kernel sizes and U-Net/FPN depth fit within sequence length.
    if "kernel_size" in trial_cfg and int(trial_cfg["kernel_size"]) > seq_len:
        return (
            f"kernel_size ({trial_cfg['kernel_size']}) exceeds "
            f"sequence length ({seq_len})."
        )
    if "kernel_sizes" in trial_cfg:
        max_k = max(int(k) for k in trial_cfg["kernel_sizes"])
        if max_k > seq_len:
            return (
                f"max(kernel_sizes) ({max_k}) exceeds "
                f"sequence length ({seq_len})."
            )
    if "depth" in trial_cfg and (2 ** int(trial_cfg["depth"])) > seq_len:
        return (
            f"2**depth ({2 ** int(trial_cfg['depth'])}) exceeds "
            f"sequence length ({seq_len})."
        )
    return None


def _check_transformer_constraints(
    trial_cfg: dict[str, Any], model_type: str
) -> str | None:
    """Check ASPPWithTransformer head divisibility and RoPE constraints."""
    if model_type != "aspp_with_transformer":
        return None
    aspp_ch = int(trial_cfg.get("aspp_channel", 32))
    heads = int(trial_cfg.get("transformer_heads", 4))
    if heads < 1 or aspp_ch % heads != 0:
        return (
            f"aspp_channel ({aspp_ch}) is not divisible by "
            f"transformer_heads ({heads})."
        )
    pos_mode = str(trial_cfg.get("energy_pos_encoding_mode", "rope_and_macro"))
    if pos_mode == "rope_and_macro" and ((aspp_ch // heads) % 2 != 0):
        return (
            f"RoPE requires even (aspp_channel // transformer_heads), got "
            f"{aspp_ch} // {heads} = {aspp_ch // heads}."
        )
    return None


def _check_lr_constraints(
    trial_cfg: dict[str, Any]
) -> str | None:
    """Check learning_rate against min_learning_rate when configured."""
    if "min_learning_rate" not in trial_cfg or "learning_rate" not in trial_cfg:
        return None
    lr = float(trial_cfg["learning_rate"])
    min_lr = float(trial_cfg["min_learning_rate"])
    if lr < min_lr:
        return f"learning_rate ({lr}) < min_learning_rate ({min_lr})."
    if bool(trial_cfg.get("film_shortcut", False)):
        rel_lr = float(trial_cfg.get("relative_learning_rate", 0.1))
        if lr * rel_lr < min_lr:
            return (
                f"shortcut_lr ({lr * rel_lr}) < min_learning_rate ({min_lr})."
            )
    return None


def _check_trial_compatibility(
    trial_cfg: dict[str, Any],
    model_type: str,
    full_len: int,
    use_sw: bool,
) -> str | None:
    """Return incompatibility reason string if trial_cfg is invalid, else None."""
    if bool(trial_cfg.get("film_shortcut", False)):
        if not bool(trial_cfg.get("shortcut", True)):
            return "film_shortcut=True requires shortcut=True."
        if not bool(trial_cfg.get("use_film", False)):
            return "film_shortcut=True requires use_film=True."
    return (
        _check_seq_len_constraints(trial_cfg, full_len, use_sw)
        or _check_transformer_constraints(trial_cfg, model_type)
        or _check_lr_constraints(trial_cfg)
    )


def _count_valid_combinations(
    base_cfg: dict[str, Any],
    fixed_overrides: dict[str, Any],
    searched_candidates: dict[str, list[Any]],
    model_type: str,
    full_len: int,
    use_sw: bool,
) -> tuple[int, int]:
    """Count valid combinations and total grid size for search_space."""
    if not searched_candidates:
        merged = {**base_cfg, **fixed_overrides}
        err = _check_trial_compatibility(merged, model_type, full_len, use_sw)
        if err is not None:
            raise ValueError(f"Fixed BO configuration is invalid: {err}")
        return 1, 1

    keys = list(searched_candidates.keys())
    lists = [searched_candidates[k] for k in keys]
    total_combos = math.prod(len(vals) for vals in lists)
    valid_combos = 0
    for combo in itertools.product(*lists):
        merged = {**base_cfg, **fixed_overrides, **dict(zip(keys, combo))}
        if _check_trial_compatibility(merged, model_type, full_len, use_sw) is None:
            valid_combos += 1
    return valid_combos, total_combos


def _build_recorder(
    cfg: dict[str, Any],
    model_type: str,
    fixed_overrides: dict[str, Any],
    searched_candidates: dict[str, list[Any]],
    budget: tuple[int, int, int],
) -> BayesianOptTrialRecorder | None:
    """Create disk trial recorder when output_directory is configured."""
    out_dir = cfg.get("output_directory")
    if not out_dir:
        return None
    num_trials, epochs_per_trial, valid_combos = budget
    recorder = BayesianOptTrialRecorder(
        output_directory=out_dir,
        model_type=model_type,
        region=str(cfg.get("region", "all")),
        config={
            "fixed_parameters": fixed_overrides,
            "search_space": {
                **{k: [v] for k, v in fixed_overrides.items()},
                **searched_candidates,
            },
            "num_trials_requested": num_trials,
            "total_valid_combinations": valid_combos,
            "epochs_per_trial": epochs_per_trial,
        },
    )
    recorder.write_initial()
    return recorder


def _record_trial_outcome(
    recorder: BayesianOptTrialRecorder | None,
    trial_record: dict[str, Any],
    best_params: dict[str, Any],
    best_val_loss: float,
) -> None:
    """Persist trial outcome to disk if recorder is active."""
    if recorder is not None:
        recorder.record_trial(trial_record, best_params, best_val_loss)


def _resolve_best_ax_result(
    ax_client: AxClient,
    trials_data: list[dict[str, Any]],
    decoders: dict[str, Callable[[Any], Any]],
    fixed_overrides: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    """Extract and decode best parameters and validation loss after search."""
    best_searched: dict[str, Any] = {}
    best_val_loss = float("inf")
    try:
        best_p, metrics = ax_client.get_best_parameters()
        if best_p is not None:
            best_searched = _decode_params(best_p, decoders)
        if (
            metrics
            and isinstance(metrics, (tuple, list))
            and isinstance(metrics[0], dict)
        ):
            best_val_loss = float(metrics[0].get("val_loss", float("inf")))
    except Exception as exc:
        warnings.warn(
            f"ax_client.get_best_parameters() failed ({exc}); "
            "falling back to best recorded trial."
        )

    if (np.isinf(best_val_loss) or np.isnan(best_val_loss)) and trials_data:
        best_trial = min(trials_data, key=lambda t: t["val_loss"])
        best_val_loss = float(best_trial["val_loss"])
        best_searched = dict(best_trial["parameters"])

    return {**fixed_overrides, **best_searched}, best_val_loss


def _extract_trial_train_loss(
    result: dict[str, Any], best_epoch: int
) -> float | None:
    """Extract training loss at best_epoch from train_fn result."""
    if result.get("train_loss") is not None:
        val = float(result["train_loss"])
        return val if math.isfinite(val) else None
    history = result.get("history")
    if isinstance(history, dict):
        train_losses = history.get("train_loss")
        if isinstance(train_losses, (list, tuple)) and train_losses:
            idx = (
                best_epoch - 1
                if 1 <= best_epoch <= len(train_losses)
                else len(train_losses) - 1
            )
            val = float(train_losses[idx])
            return val if math.isfinite(val) else None
    return None


def _execute_trial(
    train_fn: Callable[[Any, Any, dict[str, Any]], dict[str, Any]],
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
        val_loss = float(result.get("best_val_loss", float("inf")))
        best_epoch = int(result.get("best_epoch", 0))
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
    """Initialize AxClient and create the optimization experiment."""
    if not verbose:
        logging.getLogger("ax").setLevel(logging.WARNING)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        ax_client = AxClient(random_seed=seed)
        ax_client.create_experiment(
            name=str(
                cfg.get("experiment_name", "spectral_transfer_optimization")
            ),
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
    active_search_keys = {
        p["name"] for p in search_params if isinstance(p, dict) and "name" in p
    }
    excluded_keys = {
        *active_search_keys,
        *fixed_overrides.keys(),
        "parameters",
        "search_space",
        "fixed_overrides",
        "num_trials",
        "epochs_per_trial",
        "experiment_name",
        "use_bayesian_opt",
        "output_directory",
        "total_valid_combinations",
        "total_grid_combinations",
        "_decoders",
        "_compatibility_fn",
        "_recorder",
    }
    return {k: v for k, v in cfg.items() if k not in excluded_keys}


def _record_and_log_outcome(
    ax_client: AxClient,
    recorder: BayesianOptTrialRecorder | None,
    trials_data: list[dict[str, Any]],
    ctx: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Log trial outcome to Ax, update best tracking, and flush to disk."""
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
        trial_num = (
            None if status == "invalid_combination" else ctx["trial_idx"] + 1
        )
        _record_trial_outcome(
            recorder,
            {
                "trial_number": trial_num,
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

    ax_client.complete_trial(
        trial_index=trial_id, raw_data={"val_loss": val_loss}
    )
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
    _record_trial_outcome(
        recorder, trial_entry, running_best_params, running_best_loss
    )
    if ctx["verbose"]:
        trial_num = ctx["trial_idx"] + 1
        valid_total = int(ctx.get("total_valid_combinations") or 0)
        space_info = (
            f" | {trial_num}/{valid_total} "
            f"({100.0 * trial_num / valid_total:.2f}% valid)"
            if valid_total > 0
            else ""
        )
        train_str = f"{train_loss:.6f}" if train_loss is not None else "N/A"
        print(
            f"[Ax Trial {trial_num}/{ctx['num_trials']}{space_info}] "
            f"Params: {merged_params} => Train Loss: {train_str}, "
            f"Val Loss: {val_loss:.6f}"
        )
    return running_best_loss, running_best_params


def run_ax_search(
    train_fn: Callable[[Any, Any, dict[str, Any]], dict[str, Any]],
    train_dataset: Dataset,
    val_dataset: Dataset,
    parameters: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Bayesian hyperparameter optimization search using Ax.

    Parameters
    ----------
    train_fn : Callable
        Callable with signature (train_ds, val_ds, config=...) returning
        a dict with 'best_val_loss' and optionally 'best_epoch'.
    train_dataset : Dataset
        Training dataset for the target region.
    val_dataset : Dataset
        Validation dataset for the target region.
    parameters : list[dict[str, Any]] | None, optional
        List of parameter specifications formatted for AxClient.
        If None, read from config.
    config : dict[str, Any] | None, optional
        Configuration dictionary including 'num_trials', 'epochs_per_trial',
        'seed', 'experiment_name', 'verbose', 'fixed_overrides', and extra
        training parameters.

    Returns
    -------
    dict[str, Any]
        Dictionary containing 'best_parameters', 'best_val_loss',
        'trials_data', 'ax_client', and optional 'log_paths'.
    """
    cfg = config or {}
    search_params = (
        parameters if parameters is not None else cfg.get("parameters", [])
    )
    if not search_params:
        raise ValueError(
            "run_ax_search requires 'parameters' list to be specified."
        )

    # Resolve trial budget, Ax client, decoders, and base training config.
    bo_defaults = BayesianOptConfig()
    num_trials = int(cfg.get("num_trials", bo_defaults.num_trials))
    epochs_per_trial = int(
        cfg.get("epochs_per_trial", bo_defaults.epochs_per_trial)
    )
    seed = cfg.get("seed", bo_defaults.seed)
    verbose = bool(cfg.get("verbose", bo_defaults.verbose))
    ax_client = _create_ax_client(cfg, search_params, seed, verbose)

    decoders: dict[str, Callable[[Any], Any]] = dict(cfg.get("_decoders") or {})
    fixed_overrides: dict[str, Any] = dict(cfg.get("fixed_overrides") or {})
    compatibility_fn = cfg.get("_compatibility_fn")
    recorder: BayesianOptTrialRecorder | None = cfg.get("_recorder")
    base_train_cfg = _build_base_train_cfg(cfg, search_params, fixed_overrides)
    raw_patience = cfg.get("early_stopping_patience")
    trial_patience = (
        epochs_per_trial if raw_patience is None else int(raw_patience)
    )

    # Execute sequential Ax trials and flush results to disk after each trial.
    trials_data: list[dict[str, Any]] = []
    running_best_loss = float("inf")
    running_best_params: dict[str, Any] = dict(fixed_overrides)

    valid_total = int(cfg.get("total_valid_combinations") or 0)
    grid_total = int(cfg.get("total_grid_combinations") or 0)
    max_attempts = max(grid_total, num_trials * 10)
    executed_trials = 0
    attempts = 0
    while executed_trials < num_trials and attempts < max_attempts:
        if seed is not None:
            torch.manual_seed(seed + attempts)
        t0 = time.perf_counter()
        try:
            raw_params, trial_id = ax_client.get_next_trial()
        except Exception as exc:
            warnings.warn(
                f"Ax stopped proposing trials after {attempts} attempts: {exc}",
                UserWarning,
                stacklevel=2,
            )
            break
        attempts += 1
        merged_params = {
            **fixed_overrides,
            **_decode_params(raw_params, decoders),
        }
        trial_cfg = {
            **base_train_cfg,
            **merged_params,
            "epochs": epochs_per_trial,
            "early_stopping_patience": trial_patience,
            "verbose": False,
        }
        status, train_loss, val_loss, best_epoch, err_msg = _execute_trial(
            train_fn, train_dataset, val_dataset, trial_cfg, compatibility_fn
        )
        trial_idx_for_log = executed_trials
        if status != "invalid_combination":
            executed_trials += 1
        running_best_loss, running_best_params = _record_and_log_outcome(
            ax_client,
            recorder,
            trials_data,
            {
                "trial_idx": trial_idx_for_log,
                "trial_id": trial_id,
                "num_trials": num_trials,
                "total_valid_combinations": valid_total,
                "merged_params": merged_params,
                "status": status,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_epoch": best_epoch,
                "err_msg": err_msg,
                "elapsed": round(time.perf_counter() - t0, 4),
                "running_best_loss": running_best_loss,
                "running_best_params": running_best_params,
                "verbose": verbose,
            },
        )

    # Extract final best parameters and finalize disk summary.
    best_params, best_val_loss = _resolve_best_ax_result(
        ax_client, trials_data, decoders, fixed_overrides
    )
    result: dict[str, Any] = {
        "best_parameters": best_params,
        "best_val_loss": best_val_loss,
        "trials_data": trials_data,
        "ax_client": ax_client,
    }
    if recorder is not None:
        recorder.finalize(best_params, best_val_loss, status="completed")
        result["log_paths"] = {
            "json": str(recorder.json_path),
            "csv": str(recorder.csv_path),
        }
    return result


def _validate_model_mode_compatibility(
    model_type: str, cfg: dict[str, Any], use_sw: bool
) -> None:
    """Reject sliding window or energy channels for unsupported models."""
    if model_type in NO_SLIDING_WINDOW_MODEL_TYPES and use_sw:
        raise ValueError(
            f"Sliding window mode (use_sliding_window=True) is not supported "
            f"for model_type={model_type!r} in Bayesian optimization."
        )
    if model_type in NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES and bool(
        cfg.get("use_energy_input_channels", False)
    ):
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for model_type={model_type!r} in Bayesian optimization."
        )


def _partition_search_space(
    raw_search_space: dict[str, Any],
    model_type: str,
    use_sw: bool,
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Validate search_space and split into 1-value fixed and >1 searched."""
    validated = BayesianSearchSpaceConfig.model_validate(
        raw_search_space
    ).model_dump(exclude_none=True)
    active_keys = _resolve_active_search_keys(model_type, use_sw)

    fixed_overrides: dict[str, Any] = {}
    searched_candidates: dict[str, list[Any]] = {}
    for key, values in validated.items():
        if key not in active_keys:
            continue
        if len(values) == 1:
            fixed_overrides[key] = values[0]
        else:
            searched_candidates[key] = list(values)
    return fixed_overrides, searched_candidates


def optimize_model_hyperparameters(
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Perform list-driven Bayesian optimization over model hyperparameters.

    Reads candidate lists from `config['search_space']` using canonical
    parameter names:
    - 1-element lists are treated as fixed overrides (not searched in Ax).
    - Multi-element lists are searched via Ax discrete ChoiceParameters.
    - Unspecified parameters retain their fixed values from `config`.

    Parameters
    ----------
    train_dataset : Dataset
        Training dataset.
    val_dataset : Dataset
        Validation dataset.
    config : dict[str, Any] | None, optional
        Configuration dictionary containing 'model_type', 'use_sliding_window',
        'search_space', 'num_trials', 'epochs_per_trial', 'output_directory',
        and fixed training hyperparameters.

    Returns
    -------
    dict[str, Any]
        Dictionary with 'best_parameters', 'best_val_loss', 'trials_data',
        'ax_client', and optional 'log_paths'.
    """
    from models.trainer import train_model_region

    # Validate mode, partition search_space, and check grid feasibility.
    cfg = dict(config or {})
    model_type = str(cfg.get("model_type", "resnet")).lower()
    use_sw = bool(cfg.get("use_sliding_window", False))
    _validate_model_mode_compatibility(model_type, cfg, use_sw)

    full_len = (
        int(train_dataset[0]["x"].shape[-1]) if len(train_dataset) > 0 else 100
    )
    raw_space = cfg.get("search_space")
    if raw_space is None:
        raw_space = {}
    if not isinstance(raw_space, dict):
        raise TypeError(
            f"bayesian_opt['search_space'] must be a dict, "
            f"got {type(raw_space).__name__}."
        )

    fixed_overrides, searched_candidates = _partition_search_space(
        raw_space, model_type, use_sw
    )
    valid_combos, total_combos = _count_valid_combinations(
        cfg, fixed_overrides, searched_candidates, model_type, full_len, use_sw
    )
    if valid_combos == 0:
        raise ValueError(
            "No valid parameter combinations exist in search_space for "
            f"model_type={model_type!r} (sequence length={full_len}, "
            f"use_sliding_window={use_sw})."
        )

    # Initialize crash-safe disk recorder and handle all-fixed fast path.
    bo_defaults = BayesianOptConfig()
    num_trials = int(cfg.get("num_trials", bo_defaults.num_trials))
    epochs_per_trial = int(
        cfg.get("epochs_per_trial", bo_defaults.epochs_per_trial)
    )
    effective_trials = (
        1 if not searched_candidates else min(num_trials, valid_combos)
    )
    explored_pct = 100.0 * effective_trials / valid_combos
    print(
        f"[BO] Exploring {effective_trials}/{valid_combos} valid "
        f"combinations ({explored_pct:.2f}%)"
    )

    recorder = _build_recorder(
        cfg,
        model_type,
        fixed_overrides,
        searched_candidates,
        (effective_trials, epochs_per_trial, valid_combos),
    )

    if not searched_candidates:
        warnings.warn(
            "All active parameters in search_space have a single value; "
            "skipping Ax optimization and applying fixed overrides.",
            UserWarning,
            stacklevel=2,
        )
        result: dict[str, Any] = {
            "best_parameters": dict(fixed_overrides),
            "best_val_loss": float("nan"),
            "trials_data": [],
            "ax_client": None,
        }
        if recorder is not None:
            recorder.finalize(
                fixed_overrides, float("nan"), status="skipped_all_fixed"
            )
            result["log_paths"] = {
                "json": str(recorder.json_path),
                "csv": str(recorder.csv_path),
            }
        return result

    # Encode multi-value ChoiceParameters and launch Ax search.
    if num_trials > valid_combos:
        warnings.warn(
            f"num_trials ({num_trials}) exceeds total valid search_space "
            f"combinations ({valid_combos}); capping trials at {valid_combos}.",
            UserWarning,
            stacklevel=2,
        )
        num_trials = valid_combos

    parameters: list[dict[str, Any]] = []
    decoders: dict[str, Callable[[Any], Any]] = {}
    for name, values in searched_candidates.items():
        spec, decoder = _encode_choice_parameter(name, values)
        parameters.append(spec)
        decoders[name] = decoder

    opt_cfg = {
        **cfg,
        "num_trials": num_trials,
        "total_valid_combinations": valid_combos,
        "total_grid_combinations": total_combos,
        "fixed_overrides": fixed_overrides,
        "_decoders": decoders,
        "_recorder": recorder,
        "_compatibility_fn": lambda t_cfg: _check_trial_compatibility(
            t_cfg, model_type, full_len, use_sw
        ),
    }
    opt_cfg.setdefault(
        "experiment_name", f"{model_type}_spectral_transfer_optimization"
    )
    return run_ax_search(
        train_fn=train_model_region,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        parameters=parameters,
        config=opt_cfg,
    )
