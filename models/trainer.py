"""High-level single-region neural network training entrypoint."""

import copy
import warnings
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.cost import SpectralLoss
from models.dataset import (
    MultiLengthSpectrumPairDataset,
    SpectrumPairDataset,
    SpectrumPatchDataset,
    create_dataloaders,
    default_spectrum_collate,
)
from models.epoch_runner import (
    build_optimizer_and_scheduler,
    run_training_loop,
)
from models.factory import (
    MODEL_REGISTRY,
    instantiate_model,
    validate_registered_model_capabilities,
)
from models.halo import resolve_effective_halo_radius
from models.layers import (
    resolve_model_device,
    validate_non_negative_finite_float,
    validate_odd_kernel_size,
    validate_positive_int,
)
from models.sw_eval import (
    evaluate_sliding_window,
    evaluate_sw_from_cache,
    prepare_sw_val_cache,
)
from schemas.common import GlobalConfig
from schemas.contracts import RegionTrainResult
from schemas.model_specs import FIXED_LENGTH_MODEL_TYPES
from schemas.training import CostConfig, FiLMConfig, TrainConfig
from utility.patching import (
    resolve_sw_context_halo,
    resolve_window_weight_mode,
)
from utility.seeding import make_torch_generator, seed_random_generators


def _validate_scheduler_bounds(
    learning_rate: float,
    min_learning_rate: float,
    reduce_factor: float,
    sched_patience: int,
) -> None:
    """Validate ReduceLROnPlateau bounds and learning-rate floor."""
    if not (0.0 < reduce_factor < 1.0):
        raise ValueError(
            "learning_rate_reduce_factor must be strictly between 0 and 1, "
            f"got {reduce_factor}"
        )
    if sched_patience < 1:
        raise ValueError(
            "learning_rate_scheduler_patience must be an integer >= 1, "
            f"got {sched_patience}"
        )
    if min_learning_rate < 0.0:
        raise ValueError(
            f"min_learning_rate cannot be negative, got {min_learning_rate}"
        )
    if learning_rate < min_learning_rate:
        raise ValueError(
            f"Base learning_rate ({learning_rate:.2e}) is lower than the floor "
            f"min_learning_rate ({min_learning_rate:.2e}). "
            "Please increase 'learning_rate' or decrease 'min_learning_rate'."
        )


def _validate_training_hyperparameters(
    cfg: dict[str, Any], epochs: int
) -> dict[str, Any]:
    """Validate learning rate, scheduler, and early-stopping settings."""
    train_defaults = TrainConfig()
    learning_rate = float(cfg.get("learning_rate", train_defaults.learning_rate))
    l2_weight = float(cfg.get("l2_weight", CostConfig().l2_weight))
    film_l2_weight = validate_non_negative_finite_float(
        cfg.get("film_l2_weight", CostConfig().film_l2_weight),
        "film_l2_weight",
    )
    rel_lr = float(
        cfg.get("relative_learning_rate", FiLMConfig().relative_learning_rate)
    )
    if rel_lr <= 0.0:
        raise ValueError(
            f"relative_learning_rate must be strictly positive, got {rel_lr}"
        )

    use_lr_sched = bool(
        cfg.get(
            "use_learning_rate_scheduler",
            train_defaults.use_learning_rate_scheduler,
        )
    )
    reduce_factor = float(
        cfg.get(
            "learning_rate_reduce_factor",
            train_defaults.learning_rate_reduce_factor,
        )
    )
    sched_patience = int(
        cfg.get(
            "learning_rate_scheduler_patience",
            train_defaults.learning_rate_scheduler_patience,
        )
    )
    min_lr = float(cfg.get("min_learning_rate", learning_rate / 10000.0))
    _validate_scheduler_bounds(
        learning_rate, min_lr, reduce_factor, sched_patience
    )

    default_pat = (sched_patience * 2) if use_lr_sched else 10
    patience = int(cfg.get("early_stopping_patience", default_pat))
    if (
        use_lr_sched
        and "early_stopping_patience" in cfg
        and patience <= sched_patience < epochs
    ):
        warnings.warn(
            f"early_stopping_patience ({patience}) <= "
            f"learning_rate_scheduler_patience ({sched_patience}) "
            "while epochs > patience.",
            UserWarning,
            stacklevel=2,
        )

    return {
        "lr": learning_rate,
        "l2_weight": l2_weight,
        "film_l2_weight": film_l2_weight,
        "use_sched": use_lr_sched,
        "reduce_factor": reduce_factor,
        "sched_patience": sched_patience,
        "min_lr": min_lr,
        "patience": patience,
    }


def _setup_loss_criterion(
    cfg: dict[str, Any], l2_weight: float, film_l2_weight: float
) -> SpectralLoss:
    """Instantiate or configure the SpectralLoss criterion."""
    passed_criterion = cfg.get("criterion")
    if passed_criterion is not None:
        criterion = copy.copy(passed_criterion)
        if "l2_weight" in cfg and hasattr(criterion, "l2_weight"):
            criterion.l2_weight = l2_weight
        if "film_l2_weight" in cfg and hasattr(criterion, "film_l2_weight"):
            criterion.film_l2_weight = film_l2_weight
        if "balance_sliding_window_loss" in cfg and hasattr(
            criterion, "balance_sliding_window_loss"
        ):
            criterion.balance_sliding_window_loss = bool(
                cfg["balance_sliding_window_loss"]
            )
        return criterion
    return SpectralLoss(
        config={**cfg, "l2_weight": l2_weight, "film_l2_weight": film_l2_weight}
    )


def _build_sliding_window_train_loader(
    train_dataset: (
        SpectrumPairDataset
        | MultiLengthSpectrumPairDataset
        | SpectrumPatchDataset
    ),
    full_len: int,
    batch_size: int,
    explicit_ws: int | None,
    cfg: dict[str, Any],
) -> tuple[DataLoader, int, int]:
    """Build shuffled patch DataLoader and resolved (window_size, stride)."""
    ws_cfg_val = explicit_ws if explicit_ws is not None else 15
    if ws_cfg_val < 3:
        raise ValueError(
            "window_size must be >= 3 when sliding window is active, "
            f"got {ws_cfg_val}"
        )
    if isinstance(train_dataset, SpectrumPatchDataset):
        w_size = train_dataset.window_size
        s_step = train_dataset.stride
        train_ds = train_dataset
    else:
        w_size = min(full_len, ws_cfg_val)
        s_step = max(1, min(w_size, int(cfg.get("stride", max(1, w_size // 2)))))
        train_ds = SpectrumPatchDataset(
            train_dataset, window_size=w_size, stride=s_step
        )
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=default_spectrum_collate,
        generator=make_torch_generator(cfg.get("seed")),
    )
    return loader, w_size, s_step


def _setup_training_dataloaders(
    train_dataset: (
        SpectrumPairDataset
        | MultiLengthSpectrumPairDataset
        | SpectrumPatchDataset
    ),
    val_dataset: SpectrumPairDataset | MultiLengthSpectrumPairDataset | None,
    use_sw: bool,
    cfg: dict[str, Any],
) -> tuple[DataLoader, DataLoader | None, int, int, int]:
    """Configure training and validation DataLoaders and spatial lengths."""
    has_val = val_dataset is not None and len(val_dataset) > 0
    batch_size = validate_positive_int(cfg.get("batch_size", 16), "batch_size")
    full_len = int(
        getattr(train_dataset, "min_length", train_dataset[0]["x"].shape[-1])
    )
    explicit_ws = cfg.get("window_size_choice", cfg.get("window_size"))
    if explicit_ws is not None:
        explicit_ws = validate_positive_int(explicit_ws, "window_size")

    val_ds_eff: (
        SpectrumPairDataset
        | MultiLengthSpectrumPairDataset
        | SpectrumPatchDataset
    ) = val_dataset if val_dataset is not None and has_val else train_dataset
    if use_sw:
        train_loader, w_size, s_step = _build_sliding_window_train_loader(
            train_dataset, full_len, batch_size, explicit_ws, cfg
        )
        seq_len, val_loader = w_size, None
    else:
        seq_len = w_size = s_step = full_len
        train_loader, val_loader = create_dataloaders(
            train_dataset,
            val_ds_eff,
            config={
                "batch_size": batch_size,
                "shuffle_train": True,
                "seed": cfg.get("seed"),
            },
        )
        if not has_val:
            val_loader = None

    effective_max_k = (
        min(seq_len, explicit_ws) if explicit_ws is not None else seq_len
    )
    if "kernel_size" in cfg:
        validate_odd_kernel_size(cfg["kernel_size"], max_allowed=effective_max_k)

    return train_loader, val_loader, seq_len, w_size, s_step


def _validate_training_model_mode(
    cfg: dict[str, Any], model_type: str, use_sw: bool
) -> None:
    """Validate sliding-window and energy-channel support for training."""
    use_e_ch = bool(cfg.get("use_energy_input_channels", False))
    prebuilt = cfg.get("model")
    if prebuilt is not None:
        if use_sw and not getattr(prebuilt, "supports_sliding_window", True):
            raise ValueError(
                "Sliding window mode (use_sliding_window=True) is not "
                f"supported by pre-built model {type(prebuilt).__name__}."
            )
        if use_e_ch and not getattr(
            prebuilt, "supports_energy_input_channels", True
        ):
            raise ValueError(
                "Early coordinate input (use_energy_input_channels=True) is "
                f"not supported by pre-built model {type(prebuilt).__name__}."
            )
        if model_type in MODEL_REGISTRY:
            validate_registered_model_capabilities(
                model_type,
                use_sliding_window=use_sw,
                use_energy_input_channels=use_e_ch,
            )
        return
    if model_type:
        validate_registered_model_capabilities(
            model_type,
            use_sliding_window=use_sw,
            use_energy_input_channels=use_e_ch,
        )


def _validate_fixed_length_compat(
    model_type: str,
    use_sw: bool,
    train_dataset: Any,
    val_dataset: Any,
    context: str,
) -> None:
    """Reject fixed-length models when full-region lengths vary across splits."""
    if use_sw or model_type not in FIXED_LENGTH_MODEL_TYPES:
        return
    lengths: set[int] = set()
    for ds in (train_dataset, val_dataset):
        if isinstance(ds, MultiLengthSpectrumPairDataset):
            lengths.update(ds.bucket_lengths)
        elif ds is not None and len(ds) > 0:
            lengths.add(int(ds[0]["x"].shape[-1]))
    if len(lengths) > 1:
        raise ValueError(
            f"Fixed-length model_type={model_type!r} cannot {context} with "
            f"use_sliding_window=False across multiple spectrum lengths "
            f"{tuple(sorted(lengths))}. Enable 'use_sliding_window: true' "
            "or switch to 'basis_mlp' / 'basis_mlp_1homo'."
        )


def _init_training_config(
    train_dataset: SpectrumPairDataset | SpectrumPatchDataset,
    val_dataset: SpectrumPairDataset | None,
    config: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], torch.device, bool, bool]:
    """Validate datasets and extract training configuration parameters."""
    if len(train_dataset) == 0:
        raise ValueError("Cannot train on an empty train_dataset.")
    has_val = val_dataset is not None and len(val_dataset) > 0
    cfg = dict(config or {})
    model_type = str(cfg.get("model_type", "")).lower()
    use_sw = bool(cfg.get("use_sliding_window", False)) or isinstance(
        train_dataset, SpectrumPatchDataset
    )
    _validate_fixed_length_compat(
        model_type, use_sw, train_dataset, val_dataset, "train"
    )
    _validate_training_model_mode(cfg, model_type, use_sw)

    epochs = validate_positive_int(
        cfg.get("epochs", TrainConfig().epochs), "epochs"
    )
    lr_params = _validate_training_hyperparameters(cfg, epochs)
    device = resolve_model_device(
        config=cfg, enforce_cpu=True, context_label="Training"
    )
    return cfg, lr_params, device, has_val, use_sw


def _build_sw_val_eval_fn(
    model: nn.Module,
    val_dataset: SpectrumPairDataset | None,
    criterion: SpectralLoss,
    eval_cfg: dict[str, Any],
    has_val: bool,
) -> Any:
    """Create sliding-window validation callable using cached tensors."""
    if not has_val or val_dataset is None:
        return None
    sw_cache = prepare_sw_val_cache(model, val_dataset, criterion, eval_cfg)
    if sw_cache is not None:
        return lambda m: evaluate_sw_from_cache(
            m, sw_cache, criterion, eval_cfg
        )
    return lambda m: evaluate_sliding_window(
        m, val_dataset, criterion, config=eval_cfg
    )


def _package_training_result(
    model: nn.Module,
    best_loss: float,
    best_epoch: int,
    history: dict[str, list[float]],
    cfg: dict[str, Any],
    lr_params: dict[str, Any],
    exec_meta: dict[str, Any],
) -> RegionTrainResult:
    """Collate training outcomes and updated config into RegionTrainResult."""
    cfg.update(
        {
            "epochs": exec_meta["epochs"],
            "batch_size": exec_meta["batch_size"],
            "learning_rate": lr_params["lr"],
            "l2_weight": lr_params["l2_weight"],
            "film_l2_weight": lr_params["film_l2_weight"],
            "early_stopping_patience": lr_params["patience"],
            "model_type": exec_meta["model_type"],
            "use_sliding_window": exec_meta["use_sw"],
            "use_learning_rate_scheduler": lr_params["use_sched"],
            "learning_rate_reduce_factor": lr_params["reduce_factor"],
            "learning_rate_scheduler_patience": lr_params["sched_patience"],
            "min_learning_rate": lr_params["min_lr"],
            "window_size": exec_meta["w_size"],
            "stride": exec_meta["s_step"],
            "seq_len": exec_meta["seq_len"],
            "use_sliding_window_context_halo": exec_meta["use_context_halo"],
        }
    )
    return RegionTrainResult(
        model=model,
        best_val_loss=best_loss,
        best_epoch=best_epoch,
        history=history,
        config=cfg,
        window_size=exec_meta["w_size"],
        stride=exec_meta["s_step"],
    )


def train_model_region(
    train_dataset: SpectrumPairDataset | SpectrumPatchDataset,
    val_dataset: SpectrumPairDataset | None,
    config: dict[str, Any] | None = None,
) -> RegionTrainResult:
    """Train a neural network model for a single spectral region."""
    # Validate datasets, determine consistent SW flag, and build loaders.
    cfg, lr_params, device, has_val, use_sw = _init_training_config(
        train_dataset, val_dataset, config
    )
    seed_random_generators(cfg.get("seed"))
    train_loader, val_loader, seq_len, w_size, s_step = (
        _setup_training_dataloaders(train_dataset, val_dataset, use_sw, cfg)
    )

    # Build model, criterion, optimizer, and LR scheduler.
    model_type = str(cfg.get("model_type", GlobalConfig().model_type)).lower()
    model = (
        cfg.get("model")
        or instantiate_model(model_type, seq_len=seq_len, config=cfg)
    ).to(device)
    criterion = _setup_loss_criterion(
        cfg, lr_params["l2_weight"], lr_params["film_l2_weight"]
    )
    opt_cfg = {
        **cfg,
        "learning_rate": lr_params["lr"],
        "min_learning_rate": lr_params["min_lr"],
        "use_learning_rate_scheduler": lr_params["use_sched"],
        "learning_rate_reduce_factor": lr_params["reduce_factor"],
        "learning_rate_scheduler_patience": lr_params["sched_patience"],
        "scaled_film_lr_attr": "shortcut_film_gen",
    }
    optimizer, scheduler = build_optimizer_and_scheduler(model, opt_cfg)

    # Configure and execute the shared epoch training loop.
    train_defaults = TrainConfig()
    epochs = int(cfg.get("epochs", train_defaults.epochs))
    batch_size = int(cfg.get("batch_size", train_defaults.batch_size))
    use_context_halo = resolve_sw_context_halo(
        cfg, default=train_defaults.use_sliding_window_context_halo
    )
    if use_sw and isinstance(train_loader.dataset, SpectrumPatchDataset):
        train_loader.dataset.set_context_halo(
            resolve_effective_halo_radius(model, use_context_halo)
        )
    eval_cfg = {
        "device": device,
        "window_size": w_size,
        "stride": s_step,
        "clamp_non_negative": bool(cfg.get("clamp_non_negative", True)),
        "window_weight_mode": resolve_window_weight_mode(cfg),
        "use_sliding_window_context_halo": use_context_halo,
        "batch_size": max(batch_size, 256),
    }
    val_eval_fn = (
        _build_sw_val_eval_fn(model, val_dataset, criterion, eval_cfg, has_val)
        if use_sw
        else None
    )
    loop_cfg = {
        "criterion": criterion,
        "epochs": epochs,
        "has_val": has_val,
        "patience": lr_params["patience"],
        "device": device,
        "verbose": bool(cfg.get("verbose", train_defaults.verbose)),
        "batch_size": batch_size,
        "sw_patch_cache_max_mb": float(
            cfg.get(
                "sw_patch_cache_max_mb", train_defaults.sw_patch_cache_max_mb
            )
        ),
        "use_sliding_window_context_halo": use_context_halo,
        "train_dataset": train_loader.dataset,
        "val_dataset": val_dataset,
        "val_eval_fn": val_eval_fn,
        "include_l2_in_val": False,
        "reset_patience_on_lr_drop": True,
    }
    best_loss, best_epoch, history = run_training_loop(
        model, train_loader, val_loader, optimizer, scheduler, loop_cfg
    )
    exec_meta = {
        "epochs": epochs,
        "batch_size": batch_size,
        "model_type": model_type,
        "use_sw": use_sw,
        "w_size": w_size,
        "s_step": s_step,
        "seq_len": seq_len,
        "use_context_halo": use_context_halo,
    }
    return _package_training_result(
        model, best_loss, best_epoch, history, cfg, lr_params, exec_meta
    )
