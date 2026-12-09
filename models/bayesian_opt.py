"""Bayesian optimization of neural network hyperparameters using Ax."""

from collections.abc import Callable, Iterable, Sequence
import logging
import warnings
from typing import Any

from ax.service.ax_client import AxClient, ObjectiveProperties
import numpy as np
import torch
from torch.utils.data import Dataset

from models.factory import (
    NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
    NO_SLIDING_WINDOW_MODEL_TYPES,
)

_SEARCH_SPACE_KEYS = (
    "batch_sizes",
    "window_size_choices",
    "kernel_sizes",
    "depths",
    "resnet_channels",
    "num_layer_choices",
    "residual_unet_channels",
    "unet_channels",
    "aspp_backbone_channels",
    "aspp_channels",
    "inception_channels",
    "bottleneck_channels",
    "num_blocks",
    "tcn_channels",
    "fpn_base_channels",
    "fpn_pyramid_channels",
    "energy_transformer_layer_choices",
    "learning_rate_bounds",
    "l2_bounds",
)

_BO_ONLY_KEYS = {
    *_SEARCH_SPACE_KEYS,
    "parameters",
    "num_trials",
    "epochs_per_trial",
    "experiment_name",
    "use_bayesian_opt",
}

_CHANNEL_SEARCH_KEYS = (
    "resnet_channels",
    "residual_unet_channels",
    "unet_channels",
    "aspp_backbone_channels",
    "aspp_channels",
    "inception_channels",
    "bottleneck_channels",
    "tcn_channels",
    "fpn_base_channels",
    "fpn_pyramid_channels",
)


def _validate_iterable(name: str, values: Any, desc: str) -> list[Any]:
    """Validate that values is a non-None, non-string/dict iterable."""
    if values is None:
        raise ValueError(f"Parameter '{name}' cannot be None; expected {desc}.")
    if isinstance(values, (str, bytes, dict)) or not isinstance(values, Iterable):
        raise TypeError(
            f"Parameter '{name}' must be {desc}, "
            f"got {type(values).__name__}: {values!r}."
        )
    return list(values)


def _choice(
    name: str,
    values: Sequence[int],
    min_val: int | None = None,
    max_val: int | None = None,
) -> dict[str, Any]:
    val_list = _validate_iterable(name, values, "an iterable of integers")
    if not val_list:
        raise ValueError(f"Choice parameter '{name}' must not be empty.")
    for v in val_list:
        if isinstance(v, bool) or not isinstance(v, int):
            raise TypeError(
                f"All values for choice parameter '{name}' must be integers, "
                f"got {v!r} ({type(v).__name__})."
            )
        if min_val is not None and v < min_val:
            raise ValueError(
                f"All values for '{name}' must be >= {min_val}, got {v}"
            )
        if max_val is not None and v > max_val:
            raise ValueError(
                f"All values for '{name}' must be <= {max_val}, got {v}"
            )
    return {
        "name": name,
        "type": "choice",
        "values": val_list,
        "value_type": "int",
        "is_ordered": True,
    }


def _range(name: str, bounds: Sequence[float]) -> dict[str, Any]:
    bound_list = _validate_iterable(
        name, bounds, "a 2-element iterable of floats"
    )
    if len(bound_list) != 2 or any(
        isinstance(b, bool) or not isinstance(b, (int, float)) for b in bound_list
    ):
        raise ValueError(
            f"Range parameter '{name}' must contain exactly 2 numeric bounds, "
            f"got {bounds!r}."
        )
    low, high = float(bound_list[0]), float(bound_list[1])
    if low <= 0 or high <= low:
        raise ValueError(
            f"Invalid {name} bounds: ({low}, {high}), both must be > 0 with min < max"
        )
    return {
        "name": name,
        "type": "range",
        "bounds": [low, high],
        "value_type": "float",
        "log_scale": True,
    }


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
        Configuration dictionary:
        - 'parameters' (list[dict[str, Any]]): Parameter specs if
          not passed directly.
        - 'num_trials' (int): Total number of trials (default 10).
        - 'epochs_per_trial' (int): Maximum epochs per trial
          (default 20).
        - 'seed' (int | None): Random seed (default 42).
        - 'experiment_name' (str): Experiment name
          (default 'spectral_transfer_optimization').
        - 'verbose' (bool): Whether to display trial progress
          (default False).
        - Extra hyperparameters passed down to train_fn in each trial.

    Returns
    -------
    dict[str, Any]
        Dictionary containing 'best_parameters', 'best_val_loss',
        'trials_data', and 'ax_client'.
    """
    cfg = config or {}
    search_params = (
        parameters if parameters is not None else cfg.get("parameters", [])
    )
    if not search_params:
        raise ValueError("run_ax_search requires 'parameters' list to be specified.")

    from utility.config_schema import BayesianOptConfig

    bo_defaults = BayesianOptConfig()
    num_trials = int(cfg.get("num_trials", bo_defaults.num_trials))
    epochs_per_trial = int(
        cfg.get("epochs_per_trial", bo_defaults.epochs_per_trial)
    )
    seed = cfg.get("seed", 42)
    verbose = bool(cfg.get("verbose", bo_defaults.verbose))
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

    # Keep architecture parameters in base_train_cfg if not searched.
    active_search_keys = {
        p["name"] for p in search_params if isinstance(p, dict) and "name" in p
    }
    excluded_keys = {
        *active_search_keys,
        "parameters",
        "num_trials",
        "epochs_per_trial",
        "experiment_name",
        "use_bayesian_opt",
    }
    base_train_cfg = {
        k: v for k, v in cfg.items() if k not in excluded_keys
    }
    raw_patience = cfg.get("early_stopping_patience")
    trial_patience = (
        epochs_per_trial if raw_patience is None else int(raw_patience)
    )
    trials_data: list[dict[str, Any]] = []
    for trial_idx in range(num_trials):
        if seed is not None:
            torch.manual_seed(seed + trial_idx)
        params, trial_id = ax_client.get_next_trial()
        trial_cfg = {
            **base_train_cfg,
            **params,
            "epochs": epochs_per_trial,
            "early_stopping_patience": trial_patience,
            "verbose": False,
        }
        try:
            train_result = train_fn(train_dataset, val_dataset, config=trial_cfg)
            val_loss = float(train_result.get("best_val_loss", float("inf")))
        except Exception as exc:
            warnings.warn(f"Ax trial {trial_id} failed with error: {exc}")
            ax_client.log_trial_failure(trial_index=trial_id)
            continue

        if np.isnan(val_loss) or np.isinf(val_loss):
            ax_client.log_trial_failure(trial_index=trial_id)
            continue

        ax_client.complete_trial(
            trial_index=trial_id, raw_data={"val_loss": val_loss}
        )
        trials_data.append(
            {
                "trial_id": trial_id,
                "parameters": params,
                "val_loss": val_loss,
                "best_epoch": train_result.get("best_epoch", 0),
            }
        )
        if verbose:
            print(
                f"[Ax Trial {trial_idx + 1}/{num_trials}] "
                f"Params: {params} => Val Loss: {val_loss:.6f}"
            )

    best_params: dict[str, Any] = {}
    best_val_loss = float("inf")
    try:
        best_p, metrics = ax_client.get_best_parameters()
        if best_p is not None:
            best_params = best_p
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
        best_val_loss = best_trial["val_loss"]
        best_params = best_trial["parameters"]

    return {
        "best_parameters": best_params,
        "best_val_loss": best_val_loss,
        "trials_data": trials_data,
        "ax_client": ax_client,
    }


_MODEL_ARCH_SPECS: dict[str, list[tuple[str, str, list[int]]]] = {
    "inception": [
        ("inception_channel", "inception_channels", [8, 16, 32]),
        ("bottleneck_channels", "bottleneck_channels", [8, 16, 32]),
        ("num_blocks", "num_blocks", [2, 3, 4]),
    ],
    "tcn": [
        ("kernel_size", "kernel_sizes", [3, 5, 7]),
        ("tcn_channel", "tcn_channels", [16, 32, 64]),
    ],
    "fpn": [
        ("kernel_size", "kernel_sizes", [3, 5]),
        ("fpn_base_channel", "fpn_base_channels", [8, 16, 32]),
        ("fpn_pyramid_channel", "fpn_pyramid_channels", [16, 32, 64]),
        ("depth", "depths", [2, 3]),
    ],
    "aspp_with_transformer": [
        ("kernel_size", "kernel_sizes", [3, 5]),
        ("aspp_backbone_channel", "aspp_backbone_channels", [16, 32, 64]),
        ("aspp_channel", "aspp_channels", [16, 32, 64]),
        (
            "energy_transformer_layers",
            "energy_transformer_layer_choices",
            [1, 2],
        ),
    ],
    "aspp": [
        ("kernel_size", "kernel_sizes", [3, 5]),
        ("aspp_backbone_channel", "aspp_backbone_channels", [16, 32, 64]),
        ("aspp_channel", "aspp_channels", [16, 32, 64]),
    ],
    "residual_unet": [
        ("residual_unet_channel", "residual_unet_channels", [16, 32]),
        ("depth", "depths", [2, 3]),
        ("kernel_size", "kernel_sizes", [3, 5]),
    ],
    "unet": [
        ("unet_channel", "unet_channels", [16, 32]),
        ("depth", "depths", [2, 3]),
        ("kernel_size", "kernel_sizes", [3, 5]),
    ],
    "resnet": [
        ("kernel_size", "kernel_sizes", [3, 5, 7]),
        ("resnet_channel", "resnet_channels", [16, 32, 64]),
        ("num_layers", "num_layer_choices", [2, 3, 4, 5]),
    ],
}


def _resolve_model_arch_specs(
    model_type: str,
) -> list[tuple[str, str, list[int]]]:
    """Resolve architecture search specifications for a model family."""
    if model_type in _MODEL_ARCH_SPECS:
        return _MODEL_ARCH_SPECS[model_type]
    if "residual" in model_type and "unet" in model_type:
        return _MODEL_ARCH_SPECS["residual_unet"]
    for key, specs in _MODEL_ARCH_SPECS.items():
        if key in model_type:
            return specs
    raise ValueError(
        f"Unsupported model_type={model_type!r} for Bayesian optimization. "
        f"Expected one of {sorted(_MODEL_ARCH_SPECS.keys())}."
    )


def _build_architecture_parameters(
    model_type: str,
    cfg: dict[str, Any],
    full_len: int,
    use_sw: bool,
) -> tuple[list[dict[str, Any]], dict[str, list[int]], dict[str, Any] | None]:
    """Build candidate parameter definitions for the chosen architecture."""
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

    # Build candidate batch size and sliding window parameter specs.
    parameters: list[dict[str, Any]] = []
    if "batch_sizes" in cfg:
        parameters.append(_choice("batch_size", cfg["batch_sizes"], min_val=1))

    window_spec: dict[str, Any] | None = None
    if "window_size_choices" in cfg:
        window_spec = _choice(
            "window_size", cfg["window_size_choices"], min_val=3, max_val=full_len
        )
        if use_sw:
            parameters.append(window_spec)

    for ch_key in (*_CHANNEL_SEARCH_KEYS, "depths", "num_blocks"):
        if ch_key in cfg:
            _choice(ch_key[:-1], cfg[ch_key], min_val=1)
    if "energy_transformer_layer_choices" in cfg:
        _choice(
            "energy_transformer_layers",
            cfg["energy_transformer_layer_choices"],
            min_val=1,
        )
    if "num_layer_choices" in cfg:
        _choice("num_layers", cfg["num_layer_choices"], min_val=2)

    # Configure architecture specifications per model family.
    arch_specs = _resolve_model_arch_specs(model_type)

    # Resolve candidate architecture choices into parameter specs.
    resolved_arch: dict[str, list[int]] = {}
    for singular_name, plural_key, default_vals in arch_specs:
        min_choice = 2 if singular_name == "num_layers" else 1
        spec = _choice(
            singular_name, cfg.get(plural_key, default_vals), min_val=min_choice
        )
        resolved_arch[singular_name] = spec["values"]
        parameters.append(spec)

    return parameters, resolved_arch, window_spec


def _validate_architecture_constraints(
    resolved_arch: dict[str, list[int]],
    window_spec: dict[str, Any] | None,
    full_len: int,
    use_sw: bool,
) -> None:
    """Validate kernel size and depth consistency against sequence length."""
    if use_sw and window_spec is not None:
        min_seq_len = min(window_spec["values"])
    elif use_sw:
        min_seq_len = min(full_len, 15)
    else:
        min_seq_len = full_len

    if "kernel_size" in resolved_arch:
        kernel_vals = resolved_arch["kernel_size"]
        if any(k % 2 == 0 for k in kernel_vals):
            raise ValueError(
                f"All kernel_sizes must be positive odd integers, got {kernel_vals}"
            )
        if max(kernel_vals) > min_seq_len:
            raise ValueError(
                f"kernel_size ({max(kernel_vals)}) cannot be larger than "
                f"window_size / n_points ({min_seq_len})."
            )

    if "depth" in resolved_arch:
        max_depth = max(resolved_arch["depth"])
        if 2**max_depth > min_seq_len:
            raise ValueError(
                f"window_size / n_points ({min_seq_len}) is too small for "
                f"depth {max_depth}. Requires at least {2**max_depth} points (2**depth)."
            )


def _validate_search_space_keys(cfg: dict[str, Any]) -> None:
    """Ensure search space bounds and candidate lists are not None."""
    for search_key in _SEARCH_SPACE_KEYS:
        if search_key in cfg and cfg[search_key] is None:
            raise ValueError(
                f"'{search_key}' cannot be None in Bayesian optimization config."
            )


def _validate_rope_head_dim(
    aspp_candidates: list[int],
    raw_heads: int,
    cfg: dict[str, Any],
) -> None:
    """Validate energy_pos_encoding_mode and even RoPE per-head width."""
    pos_mode = cfg.get("energy_pos_encoding_mode", "rope_and_macro")
    if pos_mode not in ("rope_and_macro", "grid"):
        raise ValueError(
            "energy_pos_encoding_mode must be 'rope_and_macro' or 'grid', "
            f"got {pos_mode!r}."
        )
    if pos_mode == "rope_and_macro":
        odd_heads = [ch for ch in aspp_candidates if (ch // raw_heads) % 2 != 0]
        if odd_heads:
            raise ValueError(
                "energy_pos_encoding_mode='rope_and_macro' requires an even "
                f"per-head dimension (aspp_channel // "
                f"transformer_heads), got incompatible values {odd_heads} "
                f"for transformer_heads={raw_heads}."
            )


def _validate_transformer_head_divisibility(
    model_type: str,
    resolved_arch: dict[str, list[int]],
    cfg: dict[str, Any],
) -> None:
    """Ensure candidate ASPP channels are divisible by transformer_heads."""
    if model_type != "aspp_with_transformer":
        return
    aspp_candidates = resolved_arch.get("aspp_channel", [])
    raw_heads = cfg.get("transformer_heads", 4)
    if isinstance(raw_heads, bool) or not isinstance(raw_heads, int) or raw_heads < 1:
        raise ValueError(
            f"transformer_heads must be a positive integer, got {raw_heads!r}."
        )
    invalid = [ch for ch in aspp_candidates if ch % raw_heads != 0]
    if invalid:
        raise ValueError(
            f"All aspp_channels must be divisible by "
            f"transformer_heads ({raw_heads}), got incompatible values "
            f"{invalid}."
        )
    _validate_rope_head_dim(aspp_candidates, raw_heads, cfg)


def _build_search_parameters(
    model_type: str,
    cfg: dict[str, Any],
    full_len: int,
    use_sw: bool,
) -> list[dict[str, Any]]:
    """Construct full list of search parameters including architecture and
    optimization.
    """
    parameters, resolved_arch, window_spec = _build_architecture_parameters(
        model_type, cfg, full_len, use_sw
    )
    _validate_architecture_constraints(
        resolved_arch, window_spec, full_len, use_sw
    )
    _validate_transformer_head_divisibility(model_type, resolved_arch, cfg)
    parameters.extend([
        _range("learning_rate", cfg.get("learning_rate_bounds", (1e-4, 1e-2))),
        _range("l2_weight", cfg.get("l2_bounds", (1e-6, 1e-2))),
    ])
    return parameters


def optimize_model_hyperparameters(
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Perform Bayesian optimization over model hyperparameters with Ax.

    Supports 'resnet', 'residual_unet', 'unet', and 'aspp'
    architectures, as well as sliding window search (window_size_choices).

    Parameters
    ----------
    train_dataset : Dataset
        Training dataset.
    val_dataset : Dataset
        Validation dataset.
    config : dict[str, Any] | None, optional
        Configuration dictionary (plural keys for search spaces):
        - 'model_type' (str): 'resnet', 'residual_unet', 'unet', or
          'aspp' (default 'resnet').
        - 'use_sliding_window' (bool): Whether sliding window is
          active (default False).
        - 'window_size_choices' (list[int]): Candidate window sizes in
          points when sliding window is active.
        - 'batch_sizes' (list[int]): Candidate batch sizes.
        - 'kernel_sizes' (list[int]): Candidate odd kernel sizes.
        - 'depths' (list[int]): Candidate U-Net depths.
        - 'resnet_channels' (list[int]): Candidate ResNet channels.
        - 'num_layer_choices' (list[int]): Candidate ResNet layer counts (>= 2).
        - 'residual_unet_channels' (list[int]): Candidate Residual U-Net
          channels.
        - 'unet_channels' (list[int]): Candidate Conventional U-Net channels.
        - 'aspp_backbone_channels' (list[int]): Candidate ASPP
          backbone channels.
        - 'aspp_channels' (list[int]): Candidate ASPP
          channels.
        - 'learning_rate_bounds' (tuple[float, float]):
          Learning rate search bounds (default (1e-4, 1e-2)).
        - 'l2_bounds' (tuple[float, float]): L2 regularization bounds
          (default (1e-6, 1e-2)).
        - 'num_trials' (int): Total Ax trials (default 10).
        - 'epochs_per_trial' (int): Max epochs per trial (default 20).

    Returns
    -------
    dict[str, Any]
        Dictionary with 'best_parameters', 'best_val_loss',
        'trials_data', and 'ax_client'.
    """
    from models.trainer import train_model_region

    cfg = dict(config or {})
    _validate_search_space_keys(cfg)
    model_type = str(cfg.get("model_type", "resnet")).lower()
    use_sw = bool(cfg.get("use_sliding_window", False))
    full_len = (
        int(train_dataset[0]["x"].shape[-1]) if len(train_dataset) > 0 else 100
    )

    parameters = _build_search_parameters(model_type, cfg, full_len, use_sw)
    opt_cfg = dict(cfg)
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
