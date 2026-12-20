"""Stage 9B residual correction modeling module for GGRD-SP.

Trains a low-capacity 1-3 layer CNN (ResNet1D with shortcut=False) on
1st-model predictions I_pred_1 and wafer metadata (thickness, temperature)
to predict the residual r = I_target - I_pred_1 using reconstructed-spectrum
loss L(I_pred_1 + r_pred, I_target).
"""

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from models.cost import SpectralLoss
from models.dataset import SpectrumPairDataset, create_dataloaders
from models.resnet import ResNet1D
from models.trainer import (
    _batch_cond,
    _calculate_batch_loss,
    _clone_state_dict,
    _prepare_tensor_epoch_cache,
    _run_cached_epoch,
    _scoped_cpu_threads,
    format_loss_log10,
)
from utility.bundle import SpectralDataBundle
from utility.evaluation import calculate_prediction_metrics
from utility.quantification import calculate_atomic_percentage_split_statistics


class ResidualCorrectionWrapper(nn.Module):
    """Wrap a shortcut-free ResNet1D to predict additive spectral residuals.

    ``predict_residual`` returns ``r_pred = backbone(x, cond, energy)``,
    while ``forward`` returns ``x + r_pred`` so existing reconstructed-spectrum
    losses compare ``I_pred_1 + r_pred`` directly against ``I_target``.
    """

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


def _build_target_row_lookup(df_target: pd.DataFrame) -> dict[int, int]:
    """Map target spectrum_index values to row positions in ary_intensity."""
    if "spectrum_index" not in df_target.columns:
        return {idx: idx for idx in range(len(df_target))}
    return {
        int(spec_idx): row_pos
        for row_pos, spec_idx in enumerate(df_target["spectrum_index"])
    }


def _make_pair_dataset_for_rows(
    df_subset: pd.DataFrame,
    bundle_pred_1st: SpectralDataBundle,
    bundle_target: SpectralDataBundle,
    target_lookup: dict[int, int],
) -> SpectrumPairDataset | None:
    """Construct a full-spectrum SpectrumPairDataset for a df_meta subset."""
    if df_subset.empty:
        return None
    pred_rows = df_subset["spectrum_index"].astype(int).to_numpy()
    tgt_spec_ids = df_subset["target_spectrum_index"].astype(int).to_numpy()
    tgt_rows = np.array([target_lookup[sid] for sid in tgt_spec_ids], dtype=int)

    x_arr = bundle_pred_1st.ary_intensity[pred_rows]
    y_arr = bundle_target.ary_intensity[tgt_rows]
    e_arr = bundle_pred_1st.ary_energy[pred_rows]
    meta_records = df_subset.to_dict(orient="records")
    return SpectrumPairDataset(
        x_arr, y_arr, energy=e_arr, metadata=meta_records
    )


def build_second_stage_datasets(
    bundle_target: SpectralDataBundle,
    bundle_pred_1st: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build Stage 9B datasets from 1st-model predictions and target spectra.

    Parameters
    ----------
    bundle_target : SpectralDataBundle
        Normalized target bundle containing ground-truth target spectra.
    bundle_pred_1st : SpectralDataBundle
        Normalized 1st-model prediction bundle containing ``I_pred_1`` and
        ``split_2nd_model`` metadata.
    config : dict[str, Any] | None, optional
        Second-stage configuration dictionary (uses ``unified_model``).

    Returns
    -------
    dict[str, dict[str, Any]]
        Mapping from ``"all"`` (unified) or region name to dataset bundle
        with ``dataset_train``, ``dataset_val``, ``dataset_test``, and
        ``full_spectrum_length``.
    """
    cfg = config or {}
    df_pred = bundle_pred_1st.df_meta
    if "split_2nd_model" not in df_pred.columns:
        raise KeyError(
            "bundle_pred_1st.df_meta is missing 'split_2nd_model' column. "
            "Ensure Stage 3 2nd-stage splitting ran before Stage 9B."
        )

    # Filter paired rows participating in 2nd-stage train/val/test.
    valid_mask = (
        df_pred["split_2nd_model"].isin(["train", "val", "test"])
        & df_pred["target_spectrum_index"].notna()
    )
    df_active = df_pred[valid_mask].copy()
    if df_active.empty:
        raise ValueError(
            "No paired rows found with split_2nd_model in "
            "['train', 'val', 'test']."
        )

    target_lookup = _build_target_row_lookup(bundle_target.df_meta)
    unified_model = bool(cfg.get("unified_model", True))
    groups = (
        [("all", df_active)]
        if unified_model
        else sorted(df_active.groupby("region"), key=lambda item: str(item[0]))
    )

    # Build train/val/test SpectrumPairDatasets per group.
    datasets: dict[str, dict[str, Any]] = {}
    for key, df_group in groups:
        key_str = str(key)
        ds_train = _make_pair_dataset_for_rows(
            df_group[df_group["split_2nd_model"] == "train"],
            bundle_pred_1st,
            bundle_target,
            target_lookup,
        )
        if ds_train is None or len(ds_train) == 0:
            raise ValueError(
                f"2nd-stage group '{key_str}' has 0 training samples "
                "(split_2nd_model == 'train')."
            )
        ds_val = _make_pair_dataset_for_rows(
            df_group[df_group["split_2nd_model"] == "val"],
            bundle_pred_1st,
            bundle_target,
            target_lookup,
        )
        ds_test = _make_pair_dataset_for_rows(
            df_group[df_group["split_2nd_model"] == "test"],
            bundle_pred_1st,
            bundle_target,
            target_lookup,
        )
        datasets[key_str] = {
            "dataset_train": ds_train,
            "dataset_val": ds_val,
            "dataset_test": ds_test,
            "full_spectrum_length": int(ds_train.x.shape[-1]),
        }
    return datasets


def _build_optimizer_and_scheduler(
    model: ResidualCorrectionWrapper,
    cfg: dict[str, Any],
) -> tuple[torch.optim.Optimizer, Any]:
    """Create Adam optimizer with optional FiLM LR scaling and LR scheduler."""
    lr = float(cfg.get("learning_rate", 1e-3))
    rel_film_lr = float(cfg.get("relative_learning_rate", 0.1))
    film_params = (
        list(model.film_gen.parameters())
        if model.film_gen is not None
        else []
    )
    film_ids = {id(p) for p in film_params}
    base_params = [p for p in model.parameters() if id(p) not in film_ids]
    param_groups = [{"params": base_params, "lr": lr}]
    if film_params:
        param_groups.append({"params": film_params, "lr": lr * rel_film_lr})

    optimizer = torch.optim.Adam(param_groups)
    sched_type = str(cfg.get("scheduler_type", "plateau")).lower()
    if sched_type == "cosine":
        epochs = int(cfg.get("epochs", 100))
        scheduler: Any = CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=lr * 1e-2
        )
    else:
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=lr * 1e-3
        )
    return optimizer, scheduler


def _run_batch_step(
    model: ResidualCorrectionWrapper,
    batch: dict[str, Any],
    criterion: SpectralLoss,
    device: torch.device,
) -> torch.Tensor:
    """Execute one forward + loss evaluation for a Stage 9B batch."""
    x = batch["x"].to(device)
    y = batch["y"].to(device)
    energy = batch["energy"].to(device) if "energy" in batch else None
    cond = _batch_cond(model, batch, device)
    y_pred = model(x, cond=cond, energy=energy)
    return _calculate_batch_loss(
        criterion,
        y_pred,
        y,
        {"model": model, "meta": batch.get("meta")},
    )


def _evaluate_loader_loss(
    model: ResidualCorrectionWrapper,
    loader: Any,
    criterion: SpectralLoss,
    device: torch.device,
) -> float:
    """Compute average reconstructed-spectrum loss over a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch in loader:
            loss = _run_batch_step(model, batch, criterion, device)
            n_items = len(batch["x"])
            total_loss += float(loss.item()) * n_items
            total_samples += n_items
    return total_loss / max(1, total_samples)


def _train_second_stage_epoch(
    model: ResidualCorrectionWrapper,
    train_loader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: SpectralLoss,
    device: torch.device,
) -> float:
    """Run one training epoch and return sample-weighted average loss."""
    model.train()
    running_loss = 0.0
    n_seen = 0
    for batch in train_loader:
        optimizer.zero_grad(set_to_none=True)
        loss = _run_batch_step(model, batch, criterion, device)
        loss.backward()
        optimizer.step()
        n_items = len(batch["x"])
        running_loss += float(loss.item()) * n_items
        n_seen += n_items
    return running_loss / max(1, n_seen)


def _step_second_stage_scheduler(
    scheduler: Any,
    optimizer: torch.optim.Optimizer,
    val_loss: float,
    epoch: int,
    has_val: bool,
    verbose: bool,
) -> None:
    """Step LR scheduler and log ReduceLROnPlateau reductions."""
    prev_lr = optimizer.param_groups[0]["lr"]
    if isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(val_loss)
        cur_lr = optimizer.param_groups[0]["lr"]
        if cur_lr < prev_lr and verbose:
            lbl = "Val Loss" if has_val else "Train Loss"
            print(
                f"Epoch {epoch:3d}: ReduceLROnPlateau reduced LR from "
                f"{prev_lr:.2e} to {cur_lr:.2e} ({lbl})."
            )
    else:
        scheduler.step()


def _log_second_stage_epoch_progress(
    epoch: int,
    epochs: int,
    train_loss: float,
    val_loss: float,
    has_val: bool,
) -> None:
    """Print 1st-stage-style epoch progress for 2nd-stage residual training."""
    if not (epoch % 10 == 0 or epoch in (1, epochs)):
        return
    tr_str = format_loss_log10(train_loss)
    v_str = (
        format_loss_log10(val_loss)
        if has_val
        else f"{tr_str} (No validation set; monitoring Train Loss)"
    )
    print(
        f"Epoch {epoch:3d}/{epochs:3d} - Train Loss: {tr_str}, Val Loss: {v_str}"
    )


def _prepare_second_stage_loaders(
    ds_bundle: dict[str, Any], batch_size: int
) -> tuple[Any, Any, bool]:
    """Create train/validation DataLoaders and return has_val flag."""
    ds_train = ds_bundle["dataset_train"]
    ds_val = ds_bundle.get("dataset_val")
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


def _eval_second_stage_epoch(
    model: ResidualCorrectionWrapper,
    val_cache: dict[str, Any] | None,
    val_loader: Any,
    criterion: SpectralLoss,
    val_ctx: dict[str, Any],
    fallback_loss: float,
) -> float:
    """Evaluate Stage 9B validation loss via tensor cache or DataLoader."""
    if val_cache is not None:
        return _run_cached_epoch(model, val_cache, criterion, val_ctx)
    if val_loader is not None:
        return _evaluate_loader_loss(
            model, val_loader, criterion, val_ctx["device"]
        )
    return fallback_loss


def _train_single_residual_model(
    ds_bundle: dict[str, Any],
    criterion: SpectralLoss,
    train_cfg: dict[str, Any],
    group_name: str = "all",
) -> tuple[ResidualCorrectionWrapper, dict[str, list[float]], float]:
    """Train one ResidualCorrectionWrapper with early stopping."""
    seq_len = int(ds_bundle["full_spectrum_length"])
    batch_size = int(train_cfg.get("batch_size", 32))
    epochs = int(train_cfg.get("epochs", 100))
    patience = int(train_cfg.get("patience", 20))
    verbose = bool(train_cfg.get("verbose", True))
    device = torch.device(str(train_cfg.get("device", "cpu")))
    train_loader, val_loader, has_val = _prepare_second_stage_loaders(
        ds_bundle, batch_size
    )

    if verbose:
        print(
            f"[2nd:{group_name}] Training 2nd-stage residual model "
            f"(epochs={epochs}, patience={patience})..."
        )

    model = ResidualCorrectionWrapper(seq_len, train_cfg).to(device)
    optimizer, scheduler = _build_optimizer_and_scheduler(model, train_cfg)

    train_cache = _prepare_tensor_epoch_cache(
        ds_bundle["dataset_train"], model, criterion, device
    )
    val_cache = (
        _prepare_tensor_epoch_cache(
            ds_bundle.get("dataset_val"), model, criterion, device
        )
        if has_val
        else None
    )
    train_ctx = {
        "device": device,
        "optimizer": optimizer,
        "batch_size": batch_size,
    }
    val_ctx = {
        "device": device,
        "batch_size": batch_size,
        "pass_model_on_eval": True,
    }

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_loss = math.inf
    best_epoch = 0
    best_state = _clone_state_dict(model)
    stale_epochs = 0

    # Iterate epochs with validation tracking and best-checkpoint restoration.
    with _scoped_cpu_threads(4):
        for epoch in range(1, epochs + 1):
            train_loss = (
                _run_cached_epoch(model, train_cache, criterion, train_ctx)
                if train_cache is not None
                else _train_second_stage_epoch(
                    model, train_loader, optimizer, criterion, device
                )
            )
            val_loss = _eval_second_stage_epoch(
                model, val_cache, val_loader, criterion, val_ctx, train_loss
            )
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_state = _clone_state_dict(model)
                stale_epochs = 0
            else:
                stale_epochs += 1

            _step_second_stage_scheduler(
                scheduler, optimizer, val_loss, epoch, has_val, verbose
            )
            if verbose:
                _log_second_stage_epoch_progress(
                    epoch, epochs, train_loss, val_loss, has_val
                )

            if patience > 0 and stale_epochs >= patience:
                if verbose:
                    t_str = "best val_loss" if has_val else "best train_loss"
                    print(
                        f"Early stopping at epoch {epoch} (best epoch: {best_epoch}, "
                        f"{t_str}: {format_loss_log10(best_loss)})"
                    )
                break

    model.load_state_dict(best_state)
    return model, history, best_loss


def train_second_stage_models(
    datasets: dict[str, dict[str, Any]],
    criterion: SpectralLoss,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train Stage 9B residual correction models without Bayesian optimization.

    Parameters
    ----------
    datasets : dict[str, dict[str, Any]]
        Output of ``build_second_stage_datasets``.
    criterion : SpectralLoss
        Reconstructed-spectrum loss criterion.
    config : dict[str, Any] | None, optional
        Second-stage configuration (expects ``train_config``).

    Returns
    -------
    dict[str, Any]
        Dictionary with ``models``, ``histories``, and ``best_val_losses``.
    """
    cfg = config or {}
    train_cfg = dict(cfg.get("train_config") or cfg)
    models_map: dict[str, ResidualCorrectionWrapper] = {}
    histories_map: dict[str, dict[str, list[float]]] = {}
    best_losses: dict[str, float] = {}

    for key, ds_bundle in datasets.items():
        model, history, best_loss = _train_single_residual_model(
            ds_bundle, criterion, train_cfg, group_name=key
        )
        models_map[key] = model
        histories_map[key] = history
        best_losses[key] = best_loss

    return {
        "models": models_map,
        "histories": histories_map,
        "best_val_losses": best_losses,
    }


def predict_second_stage_spectra(
    models_2nd: dict[str, ResidualCorrectionWrapper],
    bundle_pred_1st: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> tuple[SpectralDataBundle, np.ndarray]:
    """Apply Stage 9B residual predictions to 1st-model predicted spectra.

    Rows with ``split_2nd_model == "none"`` retain their 1st-model prediction
    with zero residual.
    """
    cfg = config or {}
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

    # Predict residual per region (or unified) and reconstruct I_pred_1 + r_pred.
    groups = (
        [("all", df_active)]
        if is_unified
        else sorted(df_active.groupby("region"), key=lambda item: str(item[0]))
    )
    for key, df_group in groups:
        key_str = str(key)
        if key_str not in models_2nd or df_group.empty:
            continue
        model = models_2nd[key_str]
        model.eval()
        device = next(model.parameters()).device
        row_indices = df_group["spectrum_index"].astype(int).to_numpy()
        x_np = bundle_pred_1st.ary_intensity[row_indices]
        e_np = bundle_pred_1st.ary_energy[row_indices]
        x_t = torch.as_tensor(x_np, dtype=torch.float32, device=device).unsqueeze(1)
        e_t = torch.as_tensor(e_np, dtype=torch.float32, device=device).unsqueeze(1)
        meta_records = df_group.to_dict(orient="records")
        cond = _batch_cond(
            model,
            {"x": x_t, "energy": e_t, "meta": meta_records},
            device,
            n=len(df_group),
        )
        with torch.no_grad():
            r_pred = model.predict_residual(x_t, cond=cond, energy=e_t)
        r_np = r_pred.squeeze(1).cpu().numpy().astype(np.float32)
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


def evaluate_second_stage_comparison(
    bundle_target: SpectralDataBundle,
    bundle_pred_1st: SpectralDataBundle,
    bundle_pred_2nd: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compare 1st-model and 2-layer predictions on split_2nd_model splits.

    Returns spectral metrics and atomic percentage MAE tables for both
    models plus side-by-side delta summaries.
    """
    cfg = config or {}
    report_cfg = {
        **dict(cfg.get("metrics_report") or cfg),
        "group_by": ["split", "region"],
    }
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
    _, atomic_sum_2nd = calculate_atomic_percentage_split_statistics(
        eval_target, eval_2nd, config=report_cfg
    )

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

    return {
        "prediction_metrics_2nd_model": df_metrics_2nd,
        "prediction_metrics_summary_2nd_model": summary_2nd,
        "atomic_percentage_summary_2nd_model": atomic_sum_2nd,
        "spectral_comparison_2nd_model": spectral_comparison,
        "atomic_comparison_2nd_model": atomic_comparison,
    }


__all__ = [
    "ResidualCorrectionWrapper",
    "build_second_stage_datasets",
    "evaluate_second_stage_comparison",
    "predict_second_stage_spectra",
    "train_second_stage_models",
]
