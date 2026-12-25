"""Gaussian Process die-flux dataset prep, training, and Stage 6 pipeline."""

import math
from typing import Any
import warnings

import gpytorch
import pandas as pd
import torch

from models.epoch_runner import scoped_cpu_threads
from models.gp_flux_analysis import (
    evaluate_gp_die_flux_models,
    precompute_gp_plot_data,
)
from models.gp_flux_kernel import DieFluxExactGPModel
from schemas.common import resolve_subconfig
from schemas.gp_flux import GPFluxConfig, GPFluxTraining
from utility.contracts import GPFluxResult


def get_default_gp_flux_config() -> dict[str, Any]:
    """Return default configuration options for GP die flux prediction."""
    return resolve_subconfig(GPFluxConfig)


def _filter_gp_tool_group(
    df_meta: pd.DataFrame,
    tool_name: str,
    material: str | None,
    recipe: str | None,
    target_col: str,
) -> tuple[pd.DataFrame, str]:
    """Filter df_meta for a (tool, material, recipe) group and validate."""
    mask = df_meta["tool"] == tool_name
    if material is not None and "material" in df_meta.columns:
        mask = mask & (df_meta["material"] == material)
    if recipe is not None and "recipe" in df_meta.columns:
        mask = mask & (df_meta["recipe"] == recipe)

    parts = [f"tool '{tool_name}'"]
    if material is not None:
        parts.append(f"material '{material}'")
    if recipe is not None:
        parts.append(f"recipe '{recipe}'")
    group_desc = ", ".join(parts)

    df_tool = df_meta[mask]
    if df_tool.empty:
        raise ValueError(f"No records found in df_meta for {group_desc}.")
    if target_col not in df_tool.columns:
        raise KeyError(f"Target column '{target_col}' not found in df_meta.")
    return df_tool, group_desc


def _extract_split_gp_tensors(
    die_df: pd.DataFrame, split_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (X=[time_days, die_idx], y=target_norm) tensors for a split."""
    subset = die_df[die_df["split"] == split_name]
    if subset.empty:
        return (
            torch.empty((0, 2), dtype=torch.float32),
            torch.empty((0,), dtype=torch.float32),
        )
    return (
        torch.tensor(
            subset[["time_days", "die_idx"]].to_numpy(dtype=float),
            dtype=torch.float32,
        ),
        torch.tensor(
            subset["target_norm"].to_numpy(dtype=float),
            dtype=torch.float32,
        ),
    )


def build_gp_flux_dataset(
    df_meta: pd.DataFrame,
    tool_name: str,
    config: dict[str, Any] | None = None,
    *,
    material: str | None = None,
    recipe: str | None = None,
) -> dict[str, Any]:
    """Extract and prepare train/val/test die-flux GP tensors for a group."""
    cfg = resolve_subconfig(GPFluxConfig, config)
    ref_date = pd.to_datetime(cfg.get("reference_date", "2026-01-01"))
    unpaired_split = str(cfg.get("unpaired_split", "train"))
    target_col = str(cfg.get("target_column", "total_flux_single_die"))
    df_tool, group_desc = _filter_gp_tool_group(
        df_meta, tool_name, material, recipe, target_col
    )

    # Deduplicate to die-level rows and normalize elapsed days.
    die_df = df_tool.drop_duplicates(subset=["measurement_id", "die"]).copy()
    if "split" not in die_df.columns:
        die_df["split"] = unpaired_split
    else:
        mask_unpaired = die_df["split"].isna() | (die_df["split"] == "none")
        die_df.loc[mask_unpaired, "split"] = unpaired_split

    die_df["time"] = pd.to_datetime(die_df["time"])
    die_df["time_days"] = (
        (die_df["time"] - ref_date).dt.total_seconds() / 86400.0
    ).astype(float)
    die_df["die_idx"] = die_df["die"].astype(int)

    # Z-score target strictly on the training split to prevent leakage.
    df_train = die_df[die_df["split"] == "train"]
    if df_train.empty:
        raise ValueError(
            f"No training records found for {group_desc} after splitting."
        )
    y_mean = float(df_train[target_col].mean())
    y_std = float(df_train[target_col].std(ddof=0))
    y_std = 1.0 if y_std < 1e-8 else y_std
    die_df["target_norm"] = (die_df[target_col] - y_mean) / y_std

    train_x, train_y = _extract_split_gp_tensors(die_df, "train")
    val_x, val_y = _extract_split_gp_tensors(die_df, "val")
    test_x, test_y = _extract_split_gp_tensors(die_df, "test")

    return {
        "tool": tool_name,
        "material": material,
        "recipe": recipe,
        "die_df": die_df,
        "train_x": train_x,
        "train_y": train_y,
        "val_x": val_x,
        "val_y": val_y,
        "test_x": test_x,
        "test_y": test_y,
        "scaler": {"mean": y_mean, "std": y_std},
        "target_column": target_col,
    }


def _resolve_gp_train_params(
    cfg: dict[str, Any],
) -> tuple[int, float, float, int]:
    """Extract and validate GP optimization hyperparameters."""
    defaults = GPFluxTraining()
    train_cfg = cfg.get("training", {})
    num_iter = int(train_cfg.get("num_iterations", defaults.num_iterations))
    lr = float(train_cfg.get("learning_rate", defaults.learning_rate))
    conv_tol = float(
        train_cfg.get("convergence_tolerance", defaults.convergence_tolerance)
    )
    conv_patience = int(
        train_cfg.get("convergence_patience", defaults.convergence_patience)
    )
    if conv_tol < 0.0:
        raise ValueError(
            f"convergence_tolerance must be >= 0.0, got {conv_tol}."
        )
    if conv_patience < 1:
        raise ValueError(
            f"convergence_patience must be >= 1, got {conv_patience}."
        )
    return num_iter, lr, conv_tol, conv_patience


def _validate_gp_die_indices(train_x: torch.Tensor, kernel_cfg: Any) -> None:
    """Ensure die indices fall within [0, num_dies - 1] for IndexKernel."""
    die_cfg = kernel_cfg.get("die", {}) if isinstance(kernel_cfg, dict) else {}
    if (
        str(die_cfg.get("type", "index")).lower() != "index"
        or train_x.numel() == 0
    ):
        return
    num_dies = int(die_cfg.get("num_dies", 9))
    die_indices = train_x[:, 1].long()
    if (die_indices < 0).any() or (die_indices >= num_dies).any():
        raise ValueError(
            f"Die indices must be in [0, {num_dies - 1}] for IndexKernel, "
            f"got min={int(die_indices.min())}, max={int(die_indices.max())}."
        )


def _update_gp_stability(
    prev_loss: float | None,
    cur_loss: float,
    stable_steps: int,
    conv_tol: float,
) -> int:
    """Update consecutive stable-step count for GP MLL convergence."""
    if conv_tol <= 0.0 or prev_loss is None:
        return 0
    return stable_steps + 1 if abs(prev_loss - cur_loss) < conv_tol else 0


def train_gp_die_flux_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    config: dict[str, Any] | None = None,
) -> tuple[DieFluxExactGPModel, gpytorch.likelihoods.GaussianLikelihood]:
    """Train exact GP model via Adam and exact marginal log-likelihood."""
    cfg = config or {}
    num_iter, lr, conv_tol, conv_patience = _resolve_gp_train_params(cfg)
    kernel_cfg = cfg.get("kernel", {})
    _validate_gp_die_indices(train_x, kernel_cfg)

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = DieFluxExactGPModel(
        train_x, train_y, likelihood, kernel_config=kernel_cfg
    )
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    max_threads = 1 if len(train_x) <= 256 else 2
    prev_loss: float | None = None
    stable_steps = 0

    with (
        scoped_cpu_threads(max_threads),
        gpytorch.settings.cholesky_jitter(1e-4),
    ):
        for step_idx in range(num_iter):
            optimizer.zero_grad(set_to_none=True)
            loss = -mll(model(train_x), train_y)
            cur_loss = float(loss.item())
            if not math.isfinite(cur_loss):
                raise RuntimeError(
                    f"Non-finite GP flux MLL loss ({cur_loss}) at step "
                    f"{step_idx}."
                )
            loss.backward()
            optimizer.step()
            stable_steps = _update_gp_stability(
                prev_loss, cur_loss, stable_steps, conv_tol
            )
            if conv_tol > 0.0 and stable_steps >= conv_patience:
                break
            prev_loss = cur_loss

    model.eval()
    likelihood.eval()
    return model, likelihood


def _format_gp_group_label(
    tool_name: str, mat_val: str | None, rcp_val: str | None
) -> str:
    """Format concise human-readable label for a GP die-flux group."""
    parts = [str(p) for p in (mat_val, rcp_val) if p is not None]
    return f"{tool_name} | {'-'.join(parts)}" if parts else tool_name


def _discover_material_recipe_groups(
    df_meta: pd.DataFrame,
) -> list[tuple[str | None, str | None]]:
    """Discover ordered (material, recipe) groups present in df_meta."""
    has_recipe = "recipe" in df_meta.columns and df_meta["recipe"].notna().any()
    has_mat = (
        "material" in df_meta.columns and df_meta["material"].notna().any()
    )
    if has_recipe:
        cols = ["material", "recipe"] if has_mat else ["recipe"]
        dedup = df_meta[cols].dropna().drop_duplicates()
        return [
            (str(r.material) if has_mat else None, str(r.recipe))
            for r in dedup.itertuples()
        ]
    if has_mat and df_meta["material"].dropna().nunique() > 1:
        return [(str(m), None) for m in df_meta["material"].dropna().unique()]
    return [(None, None)]


def _resolve_gp_tools(df_meta: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """Determine tool identifiers to train GP die-flux models for."""
    src_cfg, tgt_cfg = cfg.get("source_tool"), cfg.get("target_tool")
    if src_cfg and tgt_cfg:
        return [str(src_cfg), str(tgt_cfg)]
    if (
        "target_tool" in df_meta.columns
        and df_meta["target_tool"].dropna().any()
    ):
        paired_rows = df_meta[df_meta["target_tool"].notna()]
        return [
            str(paired_rows["tool"].iloc[0]),
            str(paired_rows["target_tool"].iloc[0]),
        ]
    raise ValueError(
        "GP flux pipeline requires explicit 'source_tool' and 'target_tool' "
        "in config (or paired 'target_tool' column in df_meta)."
    )


def run_gp_flux_pipeline(
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    precompute_timeline: bool = True,
    precompute_kernel_contributions: bool = True,
) -> GPFluxResult:
    """Train GP models per (tool, material, recipe) group and evaluate metrics."""
    cfg = resolve_subconfig(GPFluxConfig, config)
    tools_to_run = _resolve_gp_tools(df_meta, cfg)
    groups = _discover_material_recipe_groups(df_meta)
    use_tuple_keys = any(m is not None or r is not None for m, r in groups)

    models_dict: dict[Any, Any] = {}
    datasets_dict: dict[Any, dict[str, Any]] = {}

    for mat_val, rcp_val in groups:
        for tool_name in tools_to_run:
            key: Any = (
                (tool_name, mat_val, rcp_val) if use_tuple_keys else tool_name
            )
            try:
                ds = build_gp_flux_dataset(
                    df_meta,
                    tool_name,
                    cfg,
                    material=mat_val,
                    recipe=rcp_val,
                )
            except ValueError as err:
                if use_tuple_keys:
                    warnings.warn(
                        f"Skipping GP die-flux model for {key}: {err}",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
                raise
            datasets_dict[key] = ds
            label = _format_gp_group_label(tool_name, mat_val, rcp_val)
            print(
                f"  [{label}] GP dataset sample counts: "
                f"train={len(ds['train_x'])}, val={len(ds['val_x'])}, "
                f"test={len(ds['test_x'])}"
            )
            models_dict[key] = train_gp_die_flux_model(
                ds["train_x"], ds["train_y"], cfg
            )

    if not models_dict:
        raise ValueError(
            "No GP die-flux models could be trained for any "
            "(tool, material, recipe) group."
        )

    df_metrics = evaluate_gp_die_flux_models(models_dict, datasets_dict)
    plot_data = precompute_gp_plot_data(
        models_dict,
        datasets_dict,
        cfg,
        df_metrics,
        precompute_timeline=precompute_timeline,
        precompute_kernel_contributions=precompute_kernel_contributions,
    )
    return GPFluxResult(
        models=models_dict,
        datasets=datasets_dict,
        config=cfg,
        plot_data=plot_data,
        df_metrics=df_metrics,
    )
