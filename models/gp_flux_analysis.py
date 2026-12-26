"""Evaluation metrics, timeline grids, and kernel decomposition for GP flux."""

from typing import Any

import gpytorch
import numpy as np
import pandas as pd
import torch
from linear_operator.utils.cholesky import psd_safe_cholesky

from models.gp_flux_kernel import DieFluxExactGPModel
from schemas.contracts import GPFluxResult


def predict_gp_die_flux(
    model: DieFluxExactGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    eval_x: torch.Tensor,
    scaler: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute posterior mean and 2-sigma intervals in physical flux."""
    if eval_x.numel() == 0:
        empty = np.empty((0,), dtype=np.float32)
        return empty, empty, empty

    for mod in model.covar_module.modules():
        if isinstance(mod, gpytorch.kernels.IndexKernel):
            num_tasks = int(mod.covar_factor.shape[0])
            die_indices = eval_x[:, 1].long()
            if (die_indices < 0).any() or (die_indices >= num_tasks).any():
                raise ValueError(
                    f"eval_x die indices must be in [0, {num_tasks - 1}] for "
                    f"IndexKernel, got min={int(die_indices.min())}, "
                    f"max={int(die_indices.max())}."
                )
            break
    model.eval()
    likelihood.eval()
    with (
        torch.no_grad(),
        gpytorch.settings.fast_pred_var(),
        gpytorch.settings.debug(False),
    ):
        pred_dist = likelihood(model(eval_x))
        mean_norm = pred_dist.mean.cpu().numpy()
        lower_t, upper_t = pred_dist.confidence_region()
        lower_norm, upper_norm = lower_t.cpu().numpy(), upper_t.cpu().numpy()

    y_mean = float(scaler["mean"])
    y_std = float(scaler["std"])
    return (
        mean_norm * y_std + y_mean,
        lower_norm * y_std + y_mean,
        upper_norm * y_std + y_mean,
    )


def _build_split_metrics_row(
    df_subset: pd.DataFrame,
    tool_label: str,
    die_label: str,
    *,
    material: str | None = None,
    recipe: str | None = None,
    include_group_cols: bool = False,
) -> dict[str, Any]:
    """Compute MAE and MAPE metrics across train, val, and test splits."""
    row: dict[str, Any] = {"tool": tool_label}
    if include_group_cols:
        row["material"] = material if material is not None else "-"
        row["recipe"] = recipe if recipe is not None else "-"
    row["die"] = die_label
    for split_name in ("train", "val", "test"):
        s_rows = df_subset[df_subset["split"] == split_name]
        if s_rows.empty:
            row[f"mae_{split_name}"] = np.nan
            row[f"mape_{split_name}_percentage"] = "-"
        else:
            row[f"mae_{split_name}"] = round(float(s_rows["abs_err"].mean()), 2)
            row[f"mape_{split_name}_percentage"] = (
                f"{float(s_rows['ape'].mean()):.2f}%"
            )
    return row


def _unpack_gp_key(key: Any) -> tuple[str, str | None, str | None]:
    """Unpack either a tool string key or a (tool, material, recipe) tuple."""
    if isinstance(key, tuple) and len(key) == 3:
        return str(key[0]), key[1], key[2]
    return str(key), None, None


def evaluate_gp_die_flux_models(
    models_dict: dict[
        Any, tuple[DieFluxExactGPModel, gpytorch.likelihoods.GaussianLikelihood]
    ],
    datasets_dict: dict[Any, dict[str, Any]],
) -> pd.DataFrame:
    """Evaluate MAE and MAPE across train, val, and test per die and group."""
    records: list[dict[str, Any]] = []
    include_group_cols = any(isinstance(k, tuple) for k in models_dict)

    for key, (model, likelihood) in models_dict.items():
        tool_name, mat_val, rcp_val = _unpack_gp_key(key)
        ds = datasets_dict[key]
        die_df = ds["die_df"].copy()
        target_col = ds["target_column"]

        all_x = torch.tensor(
            die_df[["time_days", "die_idx"]].to_numpy(dtype=np.float32)
        )
        pred_mean, _, _ = predict_gp_die_flux(
            model, likelihood, all_x, ds["scaler"]
        )
        die_df["predicted_flux"] = pred_mean
        die_df["abs_err"] = (
            die_df["predicted_flux"] - die_df[target_col]
        ).abs()
        safe_true = np.maximum(np.abs(die_df[target_col].to_numpy()), 1e-8)
        die_df["ape"] = (die_df["abs_err"] / safe_true) * 100.0

        for die_id in sorted(die_df["die_idx"].unique()):
            records.append(
                _build_split_metrics_row(
                    die_df[die_df["die_idx"] == die_id],
                    tool_name,
                    str(die_id),
                    material=mat_val,
                    recipe=rcp_val,
                    include_group_cols=include_group_cols,
                )
            )
        records.append(
            _build_split_metrics_row(
                die_df,
                f"{tool_name} (Mean)",
                "All",
                material=mat_val,
                recipe=rcp_val,
                include_group_cols=include_group_cols,
            )
        )

    return pd.DataFrame(records)


def _expand_product_terms(
    kernel: gpytorch.kernels.ProductKernel,
) -> list[tuple[str, Any]]:
    """Expand a product kernel into labeled multiplicative covariance terms."""
    terms: list[tuple[str, Any]] = [("", None)]
    for child in kernel.kernels:
        child_terms = _expand_kernel_terms(child)
        terms = [
            (
                f"{name} × {child_name}" if name else child_name,
                child_kernel if product is None else product * child_kernel,
            )
            for name, product in terms
            for child_name, child_kernel in child_terms
        ]
    return terms


def _expand_kernel_terms(
    kernel: gpytorch.kernels.Kernel,
) -> list[tuple[str, Any]]:
    """Expand additive and product covariance kernels into labeled terms."""
    if isinstance(kernel, gpytorch.kernels.AdditiveKernel):
        return [
            term
            for child in kernel.kernels
            for term in _expand_kernel_terms(child)
        ]
    if isinstance(kernel, gpytorch.kernels.ProductKernel):
        return _expand_product_terms(kernel)
    base = (
        kernel.base_kernel
        if isinstance(kernel, gpytorch.kernels.ScaleKernel)
        else kernel
    )
    return [(type(base).__name__, kernel)]


def _build_die_time_grid(
    die_df: pd.DataFrame, plot_die: int, n_grid: int
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Extract sorted rows for plot_die and build an evaluation time grid."""
    rows = die_df[die_df["die_idx"] == plot_die].sort_values("time_days")
    if rows.empty:
        return rows, None
    start = float(rows["time_days"].min())
    end = float(rows["time_days"].max())
    span = max(end - start, 1.0)
    grid_t = np.linspace(start - 0.05 * span, end + 0.05 * span, n_grid)
    return rows, grid_t


def compute_gp_die_flux_timeline_data(
    gp_result: GPFluxResult,
    plot_die: int = 0,
    n_grid: int = 200,
) -> dict[Any, dict[str, Any] | None]:
    """Compute GP posterior curve and point predictions as pure NumPy arrays."""
    timeline_data: dict[Any, dict[str, Any] | None] = {}
    for key, ds in gp_result.datasets.items():
        rows, grid_t = _build_die_time_grid(ds["die_df"], int(plot_die), n_grid)
        if grid_t is None:
            timeline_data[key] = None
            continue
        model, likelihood = gp_result.models[key]
        grid_x = torch.tensor(
            np.column_stack([grid_t, np.full_like(grid_t, plot_die)]),
            dtype=torch.float32,
        )
        pred_mean, pred_lower, pred_upper = predict_gp_die_flux(
            model, likelihood, grid_x, ds["scaler"]
        )
        pts_x = torch.tensor(
            rows[["time_days", "die_idx"]].to_numpy(dtype=np.float32)
        )
        pts_pred, _, _ = predict_gp_die_flux(
            model, likelihood, pts_x, ds["scaler"]
        )
        timeline_data[key] = {
            "grid_t": grid_t,
            "pred_mean": np.asarray(pred_mean, dtype=float),
            "pred_lower": np.asarray(pred_lower, dtype=float),
            "pred_upper": np.asarray(pred_upper, dtype=float),
            "pts_pred": np.asarray(pts_pred, dtype=float),
        }
    return timeline_data


def _compute_single_kernel_contributions(
    model: DieFluxExactGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    dataset: dict[str, Any],
    plot_die: int,
    n_grid: int,
) -> dict[str, Any] | None:
    """Decompose GP posterior mean into baseline and additive kernel terms."""
    _, times = _build_die_time_grid(dataset["die_df"], plot_die, n_grid)
    if times is None:
        return None
    evaluation = torch.tensor(
        np.column_stack([times, np.full_like(times, plot_die)]),
        dtype=torch.float32,
    )
    train_x = model.train_inputs[0]
    with torch.no_grad():
        # Solve (K + sigma^2 I) alpha = y - m(x) once for all kernel terms.
        covariance = model.covar_module(train_x, train_x).to_dense()
        covariance += (
            torch.eye(len(train_x), dtype=train_x.dtype) * likelihood.noise
        )
        residual = model.train_targets - model.mean_module(train_x)
        factor = psd_safe_cholesky(covariance)
        weights = torch.cholesky_solve(residual.unsqueeze(-1), factor).squeeze(-1)
        scale = float(dataset["scaler"]["std"])
        mean_shift = float(dataset["scaler"]["mean"])
        baseline = (
            model.mean_module(evaluation).cpu().numpy() * scale + mean_shift
        )
        total = baseline.copy()
        terms: list[tuple[str, np.ndarray]] = []
        for index, (name, kernel) in enumerate(
            _expand_kernel_terms(model.covar_module), 1
        ):
            contribution = (
                (kernel(evaluation, train_x).to_dense() @ weights).cpu().numpy()
                * scale
            )
            total = total + contribution
            terms.append((f"{name} {index}", contribution))
    return {
        "times": times,
        "baseline": baseline,
        "total": total,
        "terms": terms,
    }


def compute_gp_kernel_contributions(
    gp_result: GPFluxResult,
    plot_die: int = 0,
    n_grid: int = 200,
) -> dict[Any, dict[str, Any] | None]:
    """Compute additive posterior mean kernel contributions per GP group."""
    contributions: dict[Any, dict[str, Any] | None] = {}
    for key, dataset in gp_result.datasets.items():
        model, likelihood = gp_result.models[key]
        contributions[key] = _compute_single_kernel_contributions(
            model, likelihood, dataset, int(plot_die), n_grid
        )
    return contributions


def precompute_gp_plot_data(
    models_dict: dict[Any, tuple[Any, Any]],
    datasets_dict: dict[Any, dict[str, Any]],
    cfg: dict[str, Any],
    df_metrics: pd.DataFrame,
    *,
    precompute_timeline: bool = True,
    precompute_kernel_contributions: bool = True,
) -> dict[int, dict[str, Any]]:
    """Precompute requested NumPy plot arrays for the configured plot_die."""
    if not precompute_timeline and not precompute_kernel_contributions:
        return {}
    plot_sec_raw = cfg.get("plot")
    plot_sec = plot_sec_raw if isinstance(plot_sec_raw, dict) else {}
    raw_die = plot_sec.get("plot_die")
    if raw_die is None:
        raw_die = cfg.get("plot_die")
    plot_die = 0 if raw_die is None else int(raw_die)
    temp_res = GPFluxResult(
        models=models_dict,
        datasets=datasets_dict,
        config=cfg,
        plot_data={},
        df_metrics=df_metrics,
    )
    entry: dict[str, Any] = {}
    if precompute_timeline:
        entry["timeline"] = compute_gp_die_flux_timeline_data(
            temp_res, plot_die
        )
    if precompute_kernel_contributions:
        entry["kernel_contributions"] = compute_gp_kernel_contributions(
            temp_res, plot_die
        )
    return {plot_die: entry}
