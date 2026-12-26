"""Stage 11 residual correction modeling module for GGRD-SP.

Trains a low-capacity 1-3 layer CNN (ResNet1D with shortcut=False) on
1st-model predictions I_pred_1 and wafer metadata (thickness, temperature)
to predict the residual r = I_target - I_pred_1 using reconstructed-spectrum
loss L(I_pred_1 + r_pred, I_target).
"""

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
from schemas.bundle import SpectralDataBundle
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
    """Build Stage 9B datasets from 1st-model predictions and target spectra."""
    cfg = config or {}
    return build_pair_datasets_for_split_column(
        bundle_pred_1st,
        bundle_target,
        "split_2nd_model",
        unified_model=bool(cfg.get("unified_model", True)),
    )


def _prepare_second_stage_loaders(
    ds_bundle: DatasetBundle, batch_size: int
) -> tuple[Any, Any, bool]:
    """Create train/validation DataLoaders and return has_val flag."""
    ds_train = ds_bundle.dataset_train
    ds_val = ds_bundle.dataset_val
    has_val = ds_val is not None and len(ds_val) > 0
    if has_val:
        train_loader, val_loader = create_dataloaders(
            ds_train, ds_val, config={"batch_size": batch_size}
        )
        return train_loader, val_loader, True
    train_loader, _ = create_dataloaders(
        ds_train, ds_train, config={"batch_size": batch_size}
    )
    return train_loader, None, False


def _resolve_second_stage_model_cfg(
    train_cfg: dict[str, Any],
    film_cfg: dict[str, Any],
    use_film: bool,
) -> dict[str, Any]:
    """Combine isolated nested film_config with Stage 9B train_config."""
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
        config=train_cfg, enforce_cpu=True, context_label="Stage 9B training"
    )
    train_loader, val_loader, has_val = _prepare_second_stage_loaders(
        ds_bundle, batch_size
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


def train_second_stage_models(
    datasets: dict[str, DatasetBundle],
    criterion: SpectralLoss,
    config: dict[str, Any] | None = None,
    encoding_spec: DatasetEncodingSpec | None = None,
) -> SecondStageResult:
    """Train Stage 9B residual correction models without Bayesian opt."""
    cfg = config or {}
    base_train_cfg = dict(cfg.get("train_config") or cfg)
    raw_film_cfg = cfg.get("film_config")
    film_cfg = (
        encoding_spec.merge_into(raw_film_cfg)
        if encoding_spec is not None
        else dict(raw_film_cfg or {})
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

    return SecondStageResult(
        models=models_map,
        histories=histories_map,
        best_val_losses=best_losses,
    )


def predict_second_stage_spectra(
    models_2nd: dict[str, ResidualCorrectionWrapper],
    bundle_pred_1st: SpectralDataBundle,
    config: dict[str, Any] | None = None,
    encoding_spec: DatasetEncodingSpec | None = None,
) -> tuple[SpectralDataBundle, np.ndarray]:
    """Apply Stage 9B residual predictions to 1st-model predicted spectra.

    Rows with ``split_2nd_model == "none"`` retain their 1st-model prediction
    with zero residual.
    """
    cfg = (
        encoding_spec.merge_into(config)
        if encoding_spec is not None
        else dict(config or {})
    )
    clamp_non_negative = bool(cfg.get("clamp_non_negative", True))
    df_meta = bundle_pred_1st.df_meta.copy()
    if "split_2nd_model" not in df_meta.columns:
        raise KeyError(
            "bundle_pred_1st.df_meta is missing 'split_2nd_model' column."
        )

    ary_pred_2nd = bundle_pred_1st.ary_intensity.copy()
    ary_residual = np.zeros_like(ary_pred_2nd, dtype=np.float32)

    active_mask = df_meta["split_2nd_model"].isin(["train", "val", "test"])
    df_active = df_meta[active_mask]
    is_unified = "all" in models_2nd

    # Predict residual per region/unified and reconstruct I_pred_1 + r_pred.
    groups = (
        [("all", df_active)]
        if is_unified
        else sorted(df_active.groupby("region"), key=lambda item: str(item[0]))
    )
    for key, df_group in groups:
        key_str = str(key)
        if df_group.empty:
            continue
        if key_str not in models_2nd:
            raise KeyError(
                f"Active Stage 9B group {key_str!r} is missing from models_2nd "
                f"(available keys: {sorted(models_2nd.keys())})."
            )
        row_indices = df_group["spectrum_index"].astype(int).to_numpy()
        r_np = predict_batched_full_spectrum(
            models_2nd[key_str],
            bundle_pred_1st.ary_intensity[row_indices],
            bundle_pred_1st.ary_energy[row_indices],
            df_group,
            config=cfg,
            residual_only=True,
        ).astype(np.float32)
        ary_residual[row_indices] = r_np
        updated = ary_pred_2nd[row_indices] + r_np
        if clamp_non_negative:
            updated = np.clip(updated, 0.0, None)
        ary_pred_2nd[row_indices] = updated

    bundle_pred_2nd = SpectralDataBundle(
        ary_pred_2nd,
        bundle_pred_1st.ary_energy.copy(),
        df_meta,
    ).validate()
    return bundle_pred_2nd, ary_residual


def _rebind_split_column_for_eval(
    bundle: SpectralDataBundle, split_col: str
) -> SpectralDataBundle:
    """Create a shallow bundle copy with 'split' replaced by split_col."""
    df_copy = bundle.df_meta.copy()
    df_copy["split"] = df_copy[split_col]
    return SpectralDataBundle(
        bundle.ary_intensity, bundle.ary_energy, df_copy
    )


def _merge_stage_comparison_tables(
    df_first: pd.DataFrame,
    df_second: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    """Join 1st-model and 2-layer-model summary tables with delta columns."""
    if df_first.empty or df_second.empty:
        return pd.DataFrame()
    left = df_first[group_cols + metric_cols].copy()
    right = df_second[group_cols + metric_cols].copy()
    merged = left.merge(
        right, on=group_cols, suffixes=("_1st_model", "_2_layer")
    )
    for col in metric_cols:
        merged[f"{col}_delta"] = (
            merged[f"{col}_2_layer"] - merged[f"{col}_1st_model"]
        )
    return merged


def build_second_stage_comparison_tables(
    summary_1st: pd.DataFrame,
    summary_2nd: pd.DataFrame,
    atomic_sum_1st: pd.DataFrame,
    atomic_sum_2nd: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build side-by-side Stage 9 vs. 9B spectral and atomic-% delta tables."""
    metric_cols = [
        c
        for c in (
            "peak_error_percentage_mean",
            "chebyshev_error_peak_normalized_percentage_mean",
            "MSE_normalized_by_target_mean",
        )
        if c in summary_1st.columns and c in summary_2nd.columns
    ]
    spectral_comparison = _merge_stage_comparison_tables(
        summary_1st, summary_2nd, ["split", "region"], metric_cols
    )

    atomic_group_cols = [
        c
        for c in ("split", "material", "recipe", "element")
        if c in atomic_sum_1st.columns and c in atomic_sum_2nd.columns
    ]
    atomic_cols = [
        c
        for c in ("mae", "base_mae")
        if c in atomic_sum_1st.columns and c in atomic_sum_2nd.columns
    ]
    atomic_comparison = _merge_stage_comparison_tables(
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
    plus side-by-side delta summaries so Stage 11-12 can reuse them once.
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

    eval_target = _rebind_split_column_for_eval(bundle_target, "split_2nd_model")
    eval_1st = _rebind_split_column_for_eval(bundle_pred_1st, "split_2nd_model")
    eval_2nd = _rebind_split_column_for_eval(bundle_pred_2nd, "split_2nd_model")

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
    bundle_pred_2nd, _ = predict_second_stage_spectra(
        results_2nd.models,
        stage10_pred,
        config=sec_cfg["prediction"],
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
