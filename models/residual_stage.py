"""Stage 11 residual correction modeling module for GGRD-SP.

Trains a low-capacity 1-3 layer CNN (ResNet1D with shortcut=False) on
1st-model predictions I_pred_1 and configurable FiLMConfig metadata encodings
(all 14 encode_* options supported; wafer thickness and temperature enabled by
default) to predict the residual r = I_target - I_pred_1 using
reconstructed-spectrum loss L(I_pred_1 + r_pred, I_target).
"""

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch

from models.cost import SpectralLoss
from models.dataset import (
    build_pair_datasets_for_split_column,
    create_dataloaders,
)
from models.epoch_runner import (
    build_optimizer_and_scheduler,
    run_training_loop,
)
from models.inference import predict_batched_full_spectrum
from models.layers import BaseSpectralModel1D, resolve_model_device
from models.resnet import ResNet1D
from schemas.bundle import (
    SpectralDataBundle,
    _validate_strict_int_array,
    resolve_row_valid_lengths,
)
from schemas.contracts import (
    DatasetBundle,
    DatasetEncodingSpec,
    SecondStageResult,
    Stage5PreprocessSummary,
    Stage11ResidualSummary,
)
from schemas.stage_contracts import (
    thaw_config_copy,
    validate_stage_transition,
)
from utility.evaluation import calculate_prediction_metrics
from utility.quantification import (
    calculate_atomic_percentage_split_statistics,
    populate_bundle_quantification_columns,
)
from utility.seeding import seed_random_generators
from utility.stage_runners import (
    SPECTRAL_COMPARISON_METRIC_COLS,
    merge_stage_comparison_tables,
    rebind_bundle_split_column,
)


class ResidualCorrectionWrapper(BaseSpectralModel1D):
    """Wrap a shortcut-free ResNet1D to predict additive spectral residuals.

    ``predict_residual`` returns ``r_pred = backbone(x, cond, energy)``,
    while ``forward`` returns ``x + r_pred`` so existing reconstructed-spectrum
    losses compare ``I_pred_1 + r_pred`` directly against ``I_target``.
    """

    supports_sliding_window: bool = False
    supports_energy_input_channels: bool = False

    def __init__(
        self,
        n_points_generalized: int,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        cfg = {**(config or {}), "shortcut": False}
        self.backbone = ResNet1D(n_points_generalized, cfg)
        self.use_film = bool(getattr(self.backbone, "use_film", False))
        self.film_gen = getattr(self.backbone, "film_gen", None)
        self.shortcut_film_gen = None
        self.energy_scale_ev = float(
            getattr(self.backbone, "energy_scale_ev", 1000.0)
        )
        self.accepts_energy = bool(
            getattr(self.backbone, "accepts_energy", True)
        )
        self.requires_energy = bool(
            getattr(self.backbone, "requires_energy", False)
        )

    def predict_residual(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict residual correction r_pred from 1st-model prediction x."""
        return self.backbone(x, cond=cond, energy=energy)

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return reconstructed spectrum x + r_pred."""
        del shortcut_cond
        return x + self.predict_residual(x, cond=cond, energy=energy)

    def get_l2_regularization(self) -> torch.Tensor:
        """Delegate L2 convolutional weight penalty to the ResNet1D backbone."""
        return self.backbone.get_l2_regularization()


def build_second_stage_datasets(
    bundle_target: SpectralDataBundle,
    bundle_pred_1st: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> dict[str, DatasetBundle]:
    """Build Stage 11 datasets from 1st-model predictions and target spectra."""
    cfg = config or {}
    return build_pair_datasets_for_split_column(
        bundle_pred_1st,
        bundle_target,
        "split_2nd_model",
        unified_model=bool(cfg.get("unified_model", True)),
    )


def _prepare_second_stage_loaders(
    ds_bundle: DatasetBundle, batch_size: int, seed: int | None = None
) -> tuple[Any, Any, bool]:
    """Create train/validation DataLoaders and return has_val flag."""
    ds_train = ds_bundle.dataset_train
    ds_val = ds_bundle.dataset_val
    has_val = ds_val is not None and len(ds_val) > 0
    if has_val:
        train_loader, val_loader = create_dataloaders(
            ds_train, ds_val, config={"batch_size": batch_size, "seed": seed}
        )
        return train_loader, val_loader, True
    train_loader, _ = create_dataloaders(
        ds_train, ds_train, config={"batch_size": batch_size, "seed": seed}
    )
    return train_loader, None, False


def _resolve_second_stage_model_cfg(
    train_cfg: dict[str, Any],
    film_cfg: dict[str, Any],
    use_film: bool,
) -> dict[str, Any]:
    """Combine isolated nested film_config with Stage 11 train_config."""
    model_cfg = {**film_cfg, **train_cfg, "use_film": use_film}
    if use_film and "energy_scale_ev" in film_cfg:
        model_cfg["energy_scale_ev"] = film_cfg["energy_scale_ev"]
    return model_cfg


def _train_single_residual_model(
    ds_bundle: DatasetBundle,
    criterion: SpectralLoss,
    train_cfg: dict[str, Any],
    film_cfg: dict[str, Any],
    group_name: str = "all",
) -> tuple[ResidualCorrectionWrapper, dict[str, list[float]], float]:
    """Train one ResidualCorrectionWrapper via shared epoch_runner loop."""
    seq_len = int(ds_bundle.full_spectrum_length)
    batch_size = int(train_cfg.get("batch_size", 32))
    epochs = int(train_cfg.get("epochs", 100))
    patience = int(train_cfg.get("patience", 20))
    verbose = bool(train_cfg.get("verbose", True))
    use_film = bool(
        train_cfg.get("use_film", film_cfg.get("use_film", False))
    )
    model_cfg = _resolve_second_stage_model_cfg(train_cfg, film_cfg, use_film)
    device = resolve_model_device(
        config=train_cfg, enforce_cpu=True, context_label="Stage 11 training"
    )
    seed = train_cfg.get("seed")
    seed_random_generators(seed)
    train_loader, val_loader, has_val = _prepare_second_stage_loaders(
        ds_bundle, batch_size, seed=seed
    )

    if verbose:
        print(
            f"[2nd:{group_name}] Training 2nd-stage residual model "
            f"(epochs={epochs}, patience={patience})..."
        )

    model = ResidualCorrectionWrapper(seq_len, model_cfg).to(device)
    opt_cfg = {
        **train_cfg,
        "learning_rate": float(train_cfg.get("learning_rate", 1e-3)),
        "min_learning_rate": float(train_cfg.get("min_learning_rate", 1e-6)),
        "film_config": film_cfg,
        "scaled_film_lr_attr": "film_gen",
    }
    optimizer, scheduler = build_optimizer_and_scheduler(model, opt_cfg)
    loop_cfg = {
        "criterion": criterion,
        "epochs": epochs,
        "has_val": has_val,
        "patience": patience,
        "device": device,
        "verbose": verbose,
        "batch_size": batch_size,
        "train_dataset": ds_bundle.dataset_train,
        "val_dataset": ds_bundle.dataset_val if has_val else None,
        "include_l2_in_val": False,
        "reset_patience_on_lr_drop": True,
    }
    best_loss, _, history = run_training_loop(
        model, train_loader, val_loader, optimizer, scheduler, loop_cfg
    )
    return model, history, best_loss


def _infer_dataset_num_regions(datasets: Mapping[str, DatasetBundle]) -> int:
    """Infer standalone num_regions covering all mapped or trained indices."""
    mapped_sizes = [
        len(ds.region_index_mapping)
        for ds in datasets.values()
        if ds.region_index_mapping
    ]
    if mapped_sizes:
        return max(mapped_sizes)
    if "all" in datasets and datasets["all"].regions:
        return len(datasets["all"].regions)
    return len(datasets)


def _extract_second_stage_film_cfg(
    cfg: Mapping[str, Any],
    datasets: Mapping[str, DatasetBundle] | None = None,
    encoding_spec: DatasetEncodingSpec | None = None,
) -> dict[str, Any]:
    """Resolve Stage 11 FiLM config, preferring canonical 'film' over 'film_config'."""
    raw_film_config = cfg.get("film_config")
    film_cfg: dict[str, Any] = (
        dict(raw_film_config) if isinstance(raw_film_config, Mapping) else {}
    )
    raw_film = cfg.get("film")
    if isinstance(raw_film, Mapping):
        prev_num_regions = film_cfg.get("num_regions")
        film_cfg.update(dict(raw_film))
        if film_cfg.get("num_regions") is None and prev_num_regions is not None:
            film_cfg["num_regions"] = prev_num_regions
    if encoding_spec is not None:
        return encoding_spec.merge_into(film_cfg)
    if datasets and film_cfg.get("num_regions") is None:
        film_cfg["num_regions"] = _infer_dataset_num_regions(datasets)
    return film_cfg


def _prepare_second_stage_predict_cfg(
    config: dict[str, Any] | None,
    encoding_spec: DatasetEncodingSpec | None,
) -> dict[str, Any]:
    """Enrich Stage 11 prediction config with encoding_spec and resolved FiLM."""
    cfg = (
        encoding_spec.merge_into(config)
        if encoding_spec is not None
        else dict(config or {})
    )
    if cfg.get("film") is not None or cfg.get("film_config") is not None:
        cfg["film_config"] = _extract_second_stage_film_cfg(
            cfg, encoding_spec=encoding_spec
        )
    return cfg


def _ensure_active_region_index(
    df_active: pd.DataFrame,
    df_full: pd.DataFrame,
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Populate region_index on active slice only to preserve stage columns."""
    if "region_index" in df_active.columns or "region" not in df_full.columns:
        return df_active
    raw_map = cfg.get("region_index_mapping")
    if isinstance(raw_map, Mapping) and raw_map:
        reg_map = {str(k): int(v) for k, v in raw_map.items()}
    else:
        unique_regs = sorted(df_full["region"].dropna().astype(str).unique())
        reg_map = {r: i for i, r in enumerate(unique_regs)}
    df_out = df_active.copy()
    df_out["region_index"] = df_out["region"].astype(str).map(reg_map)
    return df_out


def train_second_stage_models(
    datasets: dict[str, DatasetBundle],
    criterion: SpectralLoss,
    config: dict[str, Any] | None = None,
    encoding_spec: DatasetEncodingSpec | None = None,
) -> SecondStageResult:
    """Train Stage 11 residual correction models without Bayesian opt."""
    cfg = config or {}
    base_train_cfg = dict(cfg.get("train_config") or cfg)
    film_cfg = _extract_second_stage_film_cfg(
        cfg, datasets=datasets, encoding_spec=encoding_spec
    )
    train_cfg = (
        encoding_spec.merge_into(base_train_cfg)
        if encoding_spec is not None
        else base_train_cfg
    )
    if "use_film" in cfg:
        train_cfg["use_film"] = bool(cfg["use_film"])

    models_map: dict[str, ResidualCorrectionWrapper] = {}
    histories_map: dict[str, dict[str, list[float]]] = {}
    best_losses: dict[str, float] = {}

    for key, ds_bundle in datasets.items():
        model, history, best_loss = _train_single_residual_model(
            ds_bundle, criterion, train_cfg, film_cfg, group_name=key
        )
        models_map[key] = model
        histories_map[key] = history
        best_losses[key] = best_loss

    trained_regions: tuple[str, ...] = (
        tuple(datasets["all"].regions)
        if "all" in datasets
        else tuple(models_map.keys())
    )
    return SecondStageResult(
        models=models_map,
        histories=histories_map,
        best_val_losses=best_losses,
        trained_regions=trained_regions,
    )


def _apply_unseen_second_stage_region(
    reg_key: str,
    behavior: str,
    df_group: pd.DataFrame,
    row_indices: np.ndarray,
    row_lengths: np.ndarray,
    ary_pred_2nd: np.ndarray,
    ary_residual: np.ndarray,
    df_meta: pd.DataFrame,
    bundle_target: SpectralDataBundle | None,
) -> None:
    """Handle an unseen region inside Stage 11 residual prediction."""
    if behavior == "use_source_for_prediction":
        warnings.warn(
            f"Stage 11 region {reg_key!r} has no trained residual model; "
            "retaining 1st-stage prediction with zero residual "
            "(unseen_region_prediction_behavior='use_source_for_prediction').",
            UserWarning,
            stacklevel=3,
        )
        return
    if behavior != "use_target_for_prediction":
        raise ValueError(
            f"Invalid unseen_region_prediction_behavior={behavior!r} in Stage 11."
        )
    warnings.warn(
        f"Stage 11 region {reg_key!r} has no trained residual model; using "
        "target spectrum (unseen_region_prediction_behavior="
        "'use_target_for_prediction').",
        UserWarning,
        stacklevel=3,
    )
    if (
        bundle_target is None
        or "target_spectrum_index" not in df_group.columns
        or df_group["target_spectrum_index"].isna().any()
    ):
        raise ValueError(
            f"Stage 11 region {reg_key!r} uses 'use_target_for_prediction' "
            "but target bundle or target_spectrum_index is missing."
        )
    tgt_idx = _validate_strict_int_array(
        df_group["target_spectrum_index"], "target_spectrum_index"
    )
    n_tgt_rows, n_tgt_cols = bundle_target.ary_intensity.shape
    if (tgt_idx < 0).any() or (tgt_idx >= n_tgt_rows).any():
        raise ValueError(
            f"Stage 11 region {reg_key!r} has out-of-bounds "
            f"'target_spectrum_index' values outside [0, {n_tgt_rows})."
        )
    tgt_lengths = np.sum(
        np.isfinite(bundle_target.ary_intensity[tgt_idx]), axis=1
    ).astype(np.int64)
    if not np.array_equal(row_lengths, tgt_lengths):
        raise ValueError(
            f"Stage 11 region {reg_key!r} uses 'use_target_for_prediction' "
            "but target valid lengths do not match Stage 10 lengths."
        )
    for n_pts in np.unique(row_lengths):
        n_pts_int = int(n_pts)
        if n_pts_int > n_tgt_cols:
            raise ValueError(
                f"Stage 11 region {reg_key!r} length {n_pts_int} exceeds "
                f"target array width {n_tgt_cols}."
            )
        pos = np.flatnonzero(row_lengths == n_pts_int)
        sub_rows = row_indices[pos]
        tgt_slice = bundle_target.ary_intensity[tgt_idx[pos], :n_pts_int].astype(
            np.float32
        )
        ary_residual[sub_rows, :n_pts_int] = (
            tgt_slice - ary_pred_2nd[sub_rows, :n_pts_int]
        )
        ary_pred_2nd[sub_rows, :n_pts_int] = tgt_slice
    if "prediction_mode" in df_meta.columns:
        df_meta.loc[df_group.index, "prediction_mode"] = (
            "use_target_for_prediction"
        )


def _predict_second_stage_region_group(
    model_obj: ResidualCorrectionWrapper,
    df_group: pd.DataFrame,
    row_indices: np.ndarray,
    row_lengths: np.ndarray,
    bundle_pred_1st: SpectralDataBundle,
    ary_pred_2nd: np.ndarray,
    ary_residual: np.ndarray,
    cfg: dict[str, Any],
    clamp_non_negative: bool,
) -> None:
    """Predict residuals and reconstruct Stage 11 spectra for one group."""
    for n_pts in np.unique(row_lengths):
        n_pts_int = int(n_pts)
        pos = np.flatnonzero(row_lengths == n_pts_int)
        sub_rows = row_indices[pos]
        sub_df = df_group.iloc[pos]
        r_np = predict_batched_full_spectrum(
            model_obj,
            bundle_pred_1st.ary_intensity[sub_rows, :n_pts_int],
            bundle_pred_1st.ary_energy[sub_rows, :n_pts_int],
            sub_df,
            config=cfg,
            residual_only=True,
        ).astype(np.float32)
        ary_residual[sub_rows, :n_pts_int] = r_np
        updated = ary_pred_2nd[sub_rows, :n_pts_int] + r_np
        if clamp_non_negative:
            updated = np.clip(updated, 0.0, None)
        ary_pred_2nd[sub_rows, :n_pts_int] = updated


def _resolve_second_stage_unseen_config(
    models_2nd: dict[str, ResidualCorrectionWrapper],
    df_active: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[str, bool, set[str]]:
    """Validate Stage 11 unseen-region policy and resolve trained regions."""
    behavior = str(
        cfg.get(
            "unseen_region_prediction_behavior", "use_source_for_prediction"
        )
    )
    if behavior not in (
        "use_source_for_prediction",
        "use_target_for_prediction",
        "just_predict",
    ):
        raise ValueError(
            f"Invalid unseen_region_prediction_behavior={behavior!r} in Stage 11."
        )
    is_unified = "all" in models_2nd
    if behavior == "just_predict":
        if not is_unified:
            raise ValueError(
                "second_stage.prediction.unseen_region_prediction_behavior="
                "'just_predict' requires unified Stage 11 model ('all'), got "
                f"{sorted(models_2nd.keys())}."
            )
        unified_model = models_2nd["all"]
        backbone = getattr(unified_model, "backbone", None)
        if bool(
            getattr(unified_model, "requires_fixed_input_length", False)
        ) or bool(getattr(backbone, "requires_fixed_input_length", False)):
            raise ValueError(
                "second_stage.prediction.unseen_region_prediction_behavior="
                "'just_predict' is incompatible with sequence-length-sensitive "
                f"model {type(unified_model).__name__}."
            )
    raw_trained = cfg.get("trained_regions")
    trained_regions: set[str] = (
        {str(r) for r in raw_trained}
        if raw_trained is not None
        else (
            set(df_active["region"].dropna().astype(str).unique())
            if is_unified and "region" in df_active.columns
            else set(models_2nd.keys())
        )
    )
    return behavior, is_unified, trained_regions


def predict_second_stage_spectra(
    models_2nd: dict[str, ResidualCorrectionWrapper],
    bundle_pred_1st: SpectralDataBundle,
    config: dict[str, Any] | None = None,
    encoding_spec: DatasetEncodingSpec | None = None,
) -> tuple[SpectralDataBundle, np.ndarray]:
    """Apply Stage 11 residual predictions to 1st-model predicted spectra.

    Rows with ``split_2nd_model == "none"`` retain their 1st-model prediction
    with zero residual.
    """
    cfg = _prepare_second_stage_predict_cfg(config, encoding_spec)
    clamp_non_negative = bool(cfg.get("clamp_non_negative", True))
    df_meta = bundle_pred_1st.df_meta.copy()
    if "split_2nd_model" not in df_meta.columns:
        raise KeyError(
            "bundle_pred_1st.df_meta is missing 'split_2nd_model' column."
        )

    ary_pred_2nd = bundle_pred_1st.ary_intensity.copy()
    ary_residual = np.where(
        np.isfinite(ary_pred_2nd), np.float32(0.0), np.float32(np.nan)
    )

    active_mask = df_meta["split_2nd_model"].isin(["train", "val", "test"])
    df_active = _ensure_active_region_index(
        df_meta[active_mask], df_meta, cfg
    )
    behavior, is_unified, trained_regions = (
        _resolve_second_stage_unseen_config(models_2nd, df_active, cfg)
    )
    bundle_target: SpectralDataBundle | None = cfg.get("bundle_target")

    # Predict residual per (region, n_points) and handle unseen regions.
    for key, df_group in sorted(
        df_active.groupby("region"), key=lambda item: str(item[0])
    ):
        key_str = str(key)
        if df_group.empty:
            continue
        row_indices = df_group["spectrum_index"].astype(int).to_numpy()
        row_lengths = resolve_row_valid_lengths(
            df_group, bundle_pred_1st.ary_intensity, row_indices
        )
        is_seen = key_str in trained_regions and (
            is_unified or key_str in models_2nd
        )
        if is_seen:
            model_obj = models_2nd["all"] if is_unified else models_2nd[key_str]
            _predict_second_stage_region_group(
                model_obj,
                df_group,
                row_indices,
                row_lengths,
                bundle_pred_1st,
                ary_pred_2nd,
                ary_residual,
                cfg,
                clamp_non_negative,
            )
            if "prediction_mode" in df_meta.columns:
                df_meta.loc[df_group.index, "prediction_mode"] = "trained_model"
        elif behavior == "just_predict":
            warnings.warn(
                f"Stage 11 region {key_str!r} was unseen during training; "
                "predicting residual with unified model.",
                UserWarning,
                stacklevel=3,
            )
            _predict_second_stage_region_group(
                models_2nd["all"],
                df_group,
                row_indices,
                row_lengths,
                bundle_pred_1st,
                ary_pred_2nd,
                ary_residual,
                cfg,
                clamp_non_negative,
            )
            if "prediction_mode" in df_meta.columns:
                df_meta.loc[df_group.index, "prediction_mode"] = "just_predict"
        else:
            _apply_unseen_second_stage_region(
                key_str,
                behavior,
                df_group,
                row_indices,
                row_lengths,
                ary_pred_2nd,
                ary_residual,
                df_meta,
                bundle_target,
            )

    bundle_pred_2nd = SpectralDataBundle(
        ary_pred_2nd,
        bundle_pred_1st.ary_energy.copy(),
        df_meta,
    ).validate()
    return bundle_pred_2nd, ary_residual


def build_second_stage_comparison_tables(
    summary_1st: pd.DataFrame,
    summary_2nd: pd.DataFrame,
    atomic_sum_1st: pd.DataFrame,
    atomic_sum_2nd: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build side-by-side Stage 10 vs. 11 spectral and atomic-% delta tables."""
    metric_cols = [
        c
        for c in SPECTRAL_COMPARISON_METRIC_COLS
        if c in summary_1st.columns and c in summary_2nd.columns
    ]
    spectral_comparison = merge_stage_comparison_tables(
        summary_1st, summary_2nd, ["split", "region"], metric_cols
    )

    atomic_group_cols = [
        c
        for c in ("split", "subject", "recipe", "element")
        if c in atomic_sum_1st.columns and c in atomic_sum_2nd.columns
    ]
    atomic_cols = [
        c
        for c in ("mae", "base_mae")
        if c in atomic_sum_1st.columns and c in atomic_sum_2nd.columns
    ]
    atomic_comparison = merge_stage_comparison_tables(
        atomic_sum_1st, atomic_sum_2nd, atomic_group_cols, atomic_cols
    )
    return spectral_comparison, atomic_comparison


def evaluate_second_stage_comparison(
    bundle_target: SpectralDataBundle,
    bundle_pred_1st: SpectralDataBundle,
    bundle_pred_2nd: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compare 1st-model and 2-layer predictions on split_2nd_model splits.

    Returns spectral metrics, atomic percentage sample and summary tables,
    plus side-by-side delta summaries so Stages 12-13 can reuse them once.
    """
    cfg = config or {}
    report_cfg = {
        **dict(cfg.get("metrics_report") or cfg),
        "group_by": ["split", "region"],
    }
    if "quantification_config" not in report_cfg and "quantification" in cfg:
        report_cfg["quantification_config"] = cfg["quantification"]
    if "normalization_mode" in cfg and "normalization_mode" not in report_cfg:
        report_cfg["normalization_mode"] = cfg["normalization_mode"]

    eval_target = rebind_bundle_split_column(bundle_target, "split_2nd_model")
    eval_1st = rebind_bundle_split_column(bundle_pred_1st, "split_2nd_model")
    eval_2nd = rebind_bundle_split_column(bundle_pred_2nd, "split_2nd_model")

    _, summary_1st = calculate_prediction_metrics(
        eval_target, eval_1st, config=report_cfg
    )
    df_metrics_2nd, summary_2nd = calculate_prediction_metrics(
        eval_target, eval_2nd, config=report_cfg
    )

    _, atomic_sum_1st = calculate_atomic_percentage_split_statistics(
        eval_target, eval_1st, config=report_cfg
    )
    df_ap_samples_2nd, atomic_sum_2nd = (
        calculate_atomic_percentage_split_statistics(
            eval_target, eval_2nd, config=report_cfg
        )
    )

    spectral_comparison, atomic_comparison = (
        build_second_stage_comparison_tables(
            summary_1st, summary_2nd, atomic_sum_1st, atomic_sum_2nd
        )
    )
    return {
        "prediction_metrics_2nd_model": df_metrics_2nd,
        "prediction_metrics_summary_2nd_model": summary_2nd,
        "atomic_percentage_samples_2nd_model": df_ap_samples_2nd,
        "atomic_percentage_summary_2nd_model": atomic_sum_2nd,
        "spectral_comparison_2nd_model": spectral_comparison,
        "atomic_comparison_2nd_model": atomic_comparison,
    }


def run_stage11_residual_correction(
    stage5: Stage5PreprocessSummary,
    stage10_pred: SpectralDataBundle,
    second_stage_config: Mapping[str, Any],
) -> Stage11ResidualSummary:
    """Execute optional Stage 11 residual correction training and inference."""
    sec_cfg = thaw_config_copy(second_stage_config)
    if not bool(sec_cfg.get("enabled", False)):
        return Stage11ResidualSummary(enabled=False)

    print("\n=== Stage 11: 2nd-Stage Residual Correction Modeling ===")
    datasets_2nd = build_second_stage_datasets(
        stage5.bundle_normalized, stage10_pred, config=sec_cfg
    )
    for grp_name, ds_b in datasets_2nd.items():
        n_val = len(ds_b.dataset_val) if ds_b.dataset_val is not None else 0
        n_test = len(ds_b.dataset_test) if ds_b.dataset_test is not None else 0
        print(
            f"  [2nd:{grp_name}] train={len(ds_b.dataset_train)}, "
            f"val={n_val}, test={n_test}"
        )
    criterion_2nd = SpectralLoss(config=sec_cfg["cost"])
    results_2nd = train_second_stage_models(
        datasets_2nd,
        criterion_2nd,
        config=sec_cfg,
        encoding_spec=stage5.encoding_spec,
    )
    resolved_film_cfg = _extract_second_stage_film_cfg(
        sec_cfg, datasets=datasets_2nd, encoding_spec=stage5.encoding_spec
    )
    pred_2nd_cfg = {
        **sec_cfg["prediction"],
        "film_config": resolved_film_cfg,
        "trained_regions": results_2nd.trained_regions,
        "bundle_target": stage5.bundle_normalized,
    }
    bundle_pred_2nd, _ = predict_second_stage_spectra(
        results_2nd.models,
        stage10_pred,
        config=pred_2nd_cfg,
        encoding_spec=stage5.encoding_spec,
    )
    bundle_pred_2nd = populate_bundle_quantification_columns(
        bundle_pred_2nd, sec_cfg["quantification"], tier="active"
    )
    validate_stage_transition(
        "stage_11_residual_prediction",
        stage10_pred.df_meta.columns,
        bundle_pred_2nd.df_meta.columns,
    )
    return Stage11ResidualSummary(
        enabled=True,
        bundle_predicted_2nd=bundle_pred_2nd,
        training_results_2nd=results_2nd,
    )


__all__ = [
    "ResidualCorrectionWrapper",
    "build_second_stage_comparison_tables",
    "build_second_stage_datasets",
    "evaluate_second_stage_comparison",
    "predict_second_stage_spectra",
    "run_stage11_residual_correction",
    "train_second_stage_models",
]
