"""Quantification and Shirley background subtraction module for GGRD-SP.

Provides Shirley background subtraction, peak area integration, and atomic
percentage calculation fulfilling Stage 12 of AGENTS.md.
"""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle, resolve_row_valid_lengths
from schemas.common import GlobalConfig, resolve_subconfig
from schemas.contracts import ShirleyBackgroundPlotData, ShirleyPanelData
from schemas.reporting import QuantificationConfig
from utility.config_loader import load_rsf_from_yaml
from utility.flux_and_intensity import integrate_spectral_flux
from utility.reporting import format_split_comparison_table
from utility.shirley import (
    calculate_shirley_background,
    calculate_shirley_backgrounds_batch,
)


def _extract_rsf_from_dict(cfg: dict[str, Any]) -> dict[str, float] | None:
    """Extract float RSF table from top-level or nested quantification dict."""
    quant = cfg.get("quantification")
    if isinstance(quant, dict) and isinstance(quant.get("rsf_table"), dict):
        return {str(k): float(v) for k, v in quant["rsf_table"].items()}
    if isinstance(cfg.get("rsf_table"), dict):
        return {str(k): float(v) for k, v in cfg["rsf_table"].items()}
    return None


def load_rsf_table(
    config_or_path: dict[str, Any] | str | Path,
) -> dict[str, float]:
    """Load Scofield relative sensitivity factor (RSF) table from configuration.

    Parameters
    ----------
    config_or_path : dict[str, Any] | str | Path
        Configuration dictionary containing 'quantification.rsf_table' or
        'rsf_table', or file path to a YAML file.

    Returns
    -------
    dict[str, float]
        Dictionary mapping spectral region name to its RSF value.

    Raises
    ------
    FileNotFoundError
        If configuration file does not exist.
    KeyError
        If 'rsf_table' is missing.
    ValueError
        If 'rsf_table' content is invalid or empty.
    """
    if isinstance(config_or_path, (str, Path)):
        tbl: dict[str, float] | None = load_rsf_from_yaml(Path(config_or_path))
    elif isinstance(config_or_path, dict):
        tbl = _extract_rsf_from_dict(config_or_path)
        if tbl is None:
            raise KeyError("Configuration missing required 'rsf_table' (or 'quantification.rsf_table').")
    else:
        raise ValueError(f"load_rsf_table requires a config dict or YAML path, got {type(config_or_path).__name__}.")
    if not tbl:
        raise ValueError("RSF table ('rsf_table') must be non-empty; no default RSF fallback is allowed.")
    return tbl


def _require_non_empty_rsf_table(cfg: dict[str, Any]) -> dict[str, float]:
    """Require an explicit non-empty rsf_table dictionary in config."""
    rsf_table = cfg.get("rsf_table")
    if not isinstance(rsf_table, dict) or not rsf_table:
        raise ValueError(
            "Quantification requires an explicit non-empty 'rsf_table' in config (no default RSF fallback is allowed)."
        )
    return rsf_table


def _mean_std(
    values: pd.Series | np.ndarray,
    decimals: int | None = None,
) -> tuple[float, float]:
    """Return sample mean and sample standard deviation (0.0 if len <= 1)."""
    arr = (
        values.to_numpy(dtype=np.float64, copy=False)
        if isinstance(values, pd.Series)
        else np.asarray(values, dtype=np.float64)
    )
    if arr.size > 0 and np.isnan(arr).any():
        arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return np.nan, np.nan
    mean_val = float(arr.mean())
    std_val = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if decimals is not None:
        return round(mean_val, decimals), round(std_val, decimals)
    return mean_val, std_val


def get_default_quantification_config() -> dict[str, Any]:
    """Return default configuration for atomic percentage quantification.

    Returns
    -------
    dict[str, Any]
        Dictionary packaging quantification parameters from
        QuantificationConfig schema (with ``rsf_table=None``).
    """
    return resolve_subconfig(QuantificationConfig)


def _filter_quantification_rows(df_meta: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Validate required columns and filter metadata for quantification."""
    required_cols = {"spectrum_index", "measurement_id", "die", "region"}
    missing = required_cols - set(df_meta.columns)
    if missing:
        raise ValueError(f"df_meta is missing required columns: {sorted(missing)}")

    filtered_df = df_meta.copy()
    target_meas: str | None = cfg.get("measurement_id")
    subject: str | None = cfg.get("subject")
    recipe_filter: str | None = cfg.get("recipe")
    if target_meas is not None:
        filtered_df = filtered_df[filtered_df["measurement_id"] == target_meas]
    if subject is not None and str(subject).lower() != "all" and "subject" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["subject"] == subject]
    if recipe_filter is not None and str(recipe_filter).lower() != "all" and "recipe" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["recipe"] == recipe_filter]
    if filtered_df.empty:
        raise ValueError(
            "No spectra found matching criteria: "
            f"measurement_id={target_meas}, subject={subject}, "
            f"recipe={recipe_filter}"
        )
    return filtered_df


def _warn_if_distorted_normalization(cfg: dict[str, Any]) -> None:
    """Warn if regional normalization distorts cross-element atomic ratios."""
    norm_mode = cfg.get("normalization_mode")
    warn_norm = bool(cfg.get("warn_normalization", True))
    if warn_norm and norm_mode in (
        "by_regional_max_intensity_of_source",
        "by_regional_max_intensity",
    ):
        warnings.warn(
            f"Atomic percentage quantification: normalization_mode '{norm_mode}' "
            "normalizes each regional spectrum independently, which distorts "
            "relative atomic percentages across elements.",
            UserWarning,
            stacklevel=3,
        )


def _compute_batch_areas_by_region(
    ary_energy: np.ndarray,
    ary_intensity: np.ndarray,
    df_rows: pd.DataFrame,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Compute 2D vectorized Shirley areas grouped by (region, n_points)."""
    areas = np.zeros(len(df_rows), dtype=np.float64)
    if df_rows.empty:
        return areas
    spec_idx = df_rows["spectrum_index"].to_numpy(dtype=int)
    regions = df_rows["region"].astype(str).to_numpy()
    row_n_pts = resolve_row_valid_lengths(df_rows, ary_intensity, spec_idx)
    for reg in pd.unique(regions):
        reg_mask = regions == reg
        reg_cfg = dict(cfg, region=str(reg))
        for n_pts in np.unique(row_n_pts[reg_mask]):
            n_pts_int = int(n_pts)
            pos = np.flatnonzero(reg_mask & (row_n_pts == n_pts_int))
            idx = spec_idx[pos]
            areas[pos] = calculate_shirley_backgrounds_batch(
                ary_intensity[idx, :n_pts_int],
                ary_energy[idx, :n_pts_int],
                config=reg_cfg,
            )
    return areas


def _lookup_rsf_vector(df_rows: pd.DataFrame, rsf_table: dict[str, float]) -> np.ndarray:
    """Map each row's region to a positive RSF factor or raise KeyError."""
    regions = df_rows["region"].astype(str).to_numpy()
    unique_regs = pd.unique(regions)
    rsf_map: dict[str, float] = {}
    for reg in unique_regs:
        if reg not in rsf_table:
            raise KeyError(
                f"Spectral region/element '{reg}' is absent from "
                f"quantification.rsf_table. Available RSF regions: "
                f"{sorted(rsf_table.keys())}."
            )
        val = float(rsf_table[reg])
        if val <= 0.0:
            raise ValueError(f"RSF for region '{reg}' must be positive, got {val}")
        rsf_map[reg] = val
    return np.array([rsf_map[r] for r in regions], dtype=np.float64)


def recompute_active_atomic_percentage_from_area(df_meta: pd.DataFrame, rsf_table: dict[str, float]) -> pd.Series:
    """Compute per-die atomic_percentage directly from df_meta['area']."""
    if df_meta.empty:
        return pd.Series(dtype=np.float64, index=df_meta.index)
    rsf_vec = _lookup_rsf_vector(df_meta, rsf_table)
    area_vec = df_meta["area"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(area_vec)):
        raise ValueError(
            "df_meta['area'] contains non-finite (NaN/Inf) values; cannot compute per-die atomic percentages safely."
        )
    area_vec = np.maximum(0.0, area_vec)
    scaled = area_vec / rsf_vec
    id_cols = ["measurement_id", "die"] if "measurement_id" in df_meta.columns else ["die"]
    work = df_meta[id_cols].copy()
    work["_scaled"] = scaled
    totals = work.groupby(id_cols, sort=False)["_scaled"].transform("sum")
    if (totals <= 0.0).any():
        warnings.warn(
            "One or more dies have total scaled peak area <= 0.0; atomic percentages for those dies are set to 0.0%.",
            UserWarning,
            stacklevel=2,
        )
    at_pct = np.where(totals > 0.0, (scaled / totals) * 100.0, 0.0)
    return pd.Series(at_pct, index=df_meta.index, dtype=np.float64)


def _compute_tier_quant_arrays(
    data: SpectralDataBundle,
    cfg: dict[str, Any],
    base_bundle: SpectralDataBundle | None,
    modified_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unsubtracted net_area and Shirley-subtracted area arrays."""
    df_meta = data.df_meta
    idx = df_meta["spectrum_index"].to_numpy(dtype=int)
    can_reuse = (
        base_bundle is not None
        and modified_mask is not None
        and len(modified_mask) == len(df_meta)
        and {"net_area_raw", "area_raw"}.issubset(base_bundle.df_meta.columns)
        and np.array_equal(base_bundle.df_meta["spectrum_index"].to_numpy(), idx)
    )
    if not can_reuse:
        net_area = np.asarray(
            integrate_spectral_flux(data.ary_intensity[idx], data.ary_energy[idx], axis=-1),
            dtype=np.float64,
        )
        area = _compute_batch_areas_by_region(data.ary_energy, data.ary_intensity, df_meta, cfg)
        return net_area, area

    assert base_bundle is not None and modified_mask is not None
    mask = np.asarray(modified_mask, dtype=bool)
    net_area = base_bundle.df_meta["net_area_raw"].to_numpy(dtype=np.float64, copy=True)
    area = base_bundle.df_meta["area_raw"].to_numpy(dtype=np.float64, copy=True)
    if np.any(mask):
        mod_idx = idx[mask]
        net_area[mask] = np.asarray(
            integrate_spectral_flux(
                data.ary_intensity[mod_idx],
                data.ary_energy[mod_idx],
                axis=-1,
            ),
            dtype=np.float64,
        )
        area[mask] = _compute_batch_areas_by_region(data.ary_energy, data.ary_intensity, df_meta.loc[mask], cfg)
    return net_area, area


def populate_bundle_quantification_columns(
    data: SpectralDataBundle,
    config: dict[str, Any],
    *,
    tier: str = "active",
    activate: bool = True,
    base_bundle: SpectralDataBundle | None = None,
    modified_mask: np.ndarray | None = None,
) -> SpectralDataBundle:
    """Populate 3-tier net_area, area, and atomic_percentage in df_meta.

    Column definitions:
    - ``net_area``: full unsubtracted integral(I(E) dE).
    - ``area``: Shirley background-subtracted integral(max(0, I - B) dE).
    - ``atomic_percentage``: per-die AT% from ``max(0, area) / RSF``.
    """
    if tier not in ("raw", "denoised", "active"):
        raise ValueError(f"tier must be 'raw', 'denoised', or 'active', got {tier!r}.")
    cfg = resolve_subconfig(QuantificationConfig, {**get_default_quantification_config(), **config})
    rsf_table = _require_non_empty_rsf_table(cfg)
    df_out = data.df_meta.copy()
    if df_out.empty:
        return SpectralDataBundle(data.ary_intensity, data.ary_energy, df_out)

    net_area, area = _compute_tier_quant_arrays(data, cfg, base_bundle, modified_mask)
    tmp_df = df_out.copy()
    tmp_df["area"] = area
    at_pct = recompute_active_atomic_percentage_from_area(tmp_df, rsf_table)

    if tier == "raw":
        df_out["net_area_raw"] = net_area
        df_out["area_raw"] = area
        df_out["atomic_percentage_raw"] = at_pct.to_numpy(dtype=np.float64)
    elif tier == "denoised":
        df_out["net_area_denoised"] = net_area
        df_out["area_denoised"] = area
        df_out["atomic_percentage_denoised"] = at_pct.to_numpy(dtype=np.float64)
    if tier in ("raw", "active") or (tier == "denoised" and activate):
        df_out["net_area"] = net_area
        df_out["area"] = area
        df_out["atomic_percentage"] = at_pct.to_numpy(dtype=np.float64)
    return SpectralDataBundle(data.ary_intensity, data.ary_energy, df_out).validate()


def _compute_scaled_peak_areas(
    ary_energy: np.ndarray,
    ary_intensity: np.ndarray,
    filtered_df: pd.DataFrame,
    cfg: dict[str, Any],
    rsf_table: dict[str, float],
    has_recipe: bool,
    *,
    use_precomputed_area: bool = False,
) -> list[dict[str, Any]]:
    """Compute RSF-scaled Shirley peak areas for each metadata row."""
    if use_precomputed_area and "area" in filtered_df.columns:
        areas = filtered_df["area"].to_numpy(dtype=np.float64)
    else:
        areas = _compute_batch_areas_by_region(ary_energy, ary_intensity, filtered_df, cfg)
    rsf_vec = _lookup_rsf_vector(filtered_df, rsf_table)
    scaled_vec = np.maximum(0.0, areas) / rsf_vec
    subjs = (
        filtered_df["subject"].astype(str).to_numpy()
        if "subject" in filtered_df.columns
        else np.full(len(filtered_df), "", dtype=object)
    )
    recipes = filtered_df["recipe"].astype(str).to_numpy() if has_recipe else None
    rows_data: list[dict[str, Any]] = []
    for i, (m_id, die_raw, reg, sc_val, subj_val) in enumerate(
        zip(
            filtered_df["measurement_id"].astype(str).tolist(),
            filtered_df["die"].tolist(),
            filtered_df["region"].astype(str).tolist(),
            scaled_vec.tolist(),
            subjs.tolist(),
            strict=True,
        )
    ):
        try:
            die_val: int | str = int(die_raw)
        except (ValueError, TypeError):
            die_val = str(die_raw)
        rec: dict[str, Any] = {
            "measurement_id": m_id,
            "subject": "" if subj_val == "None" else subj_val,
            "die": die_val,
            "region": reg,
            "scaled_area": sc_val,
        }
        if recipes is not None:
            rec["recipe"] = recipes[i]
        rows_data.append(rec)
    return rows_data


def _pivot_per_die_atomic_percentages(
    rows_data: list[dict[str, Any]],
    filtered_df: pd.DataFrame,
    id_cols: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Normalize scaled areas to 100% per die and pivot to wide format."""
    df_calc = pd.DataFrame(rows_data).drop_duplicates(subset=id_cols + ["region"], keep="last")
    totals = df_calc.groupby(id_cols)["scaled_area"].transform("sum")
    if (totals <= 0.0).any():
        warnings.warn(
            "One or more dies have total scaled peak area <= 0.0; atomic percentages for those dies are set to 0.0%.",
            UserWarning,
            stacklevel=3,
        )
    df_calc["at_pct"] = np.where(totals > 0.0, (df_calc["scaled_area"] / totals) * 100.0, 0.0).round(4)
    df_calc["col_name"] = df_calc["region"] + "_atomic_percentage"

    # Pivot regions to wide format; unprobed regions stay NaN.
    df_per_die = df_calc.pivot(
        index=id_cols,
        columns="col_name",
        values="at_pct",
    ).reset_index()
    df_per_die.columns.name = None
    region_cols = [
        f"{r}_atomic_percentage"
        for r in filtered_df["region"].unique()
        if f"{r}_atomic_percentage" in df_per_die.columns
    ]
    return df_per_die[id_cols + region_cols], region_cols


def _summarize_per_die_atomic_percentages(
    df_per_die: pd.DataFrame,
    region_cols: list[str],
    has_recipe: bool,
) -> pd.DataFrame:
    """Aggregate per-die atomic percentages into mean/std per measurement."""
    if df_per_die.empty:
        return pd.DataFrame()
    meas_ids = df_per_die["measurement_id"].tolist()
    subjects = df_per_die["subject"].tolist()
    recipes = df_per_die["recipe"].tolist() if has_recipe else None
    col_arrays = {col: df_per_die[col].to_numpy(dtype=np.float64, copy=False) for col in region_cols}

    grouped_idx: dict[Any, list[int]] = {}
    for row_pos, meas_id in enumerate(meas_ids):
        grouped_idx.setdefault(meas_id, []).append(row_pos)

    summary_records: list[dict[str, Any]] = []
    for meas_id, rows in grouped_idx.items():
        first_pos = rows[0]
        subj_val = subjects[first_pos]
        mean_row: dict[str, Any] = {
            "measurement_id": meas_id,
            "subject": subj_val,
            "metric": "mean",
        }
        std_row: dict[str, Any] = {
            "measurement_id": meas_id,
            "subject": subj_val,
            "metric": "std",
        }
        if recipes is not None:
            rcp_val = recipes[first_pos]
            mean_row["recipe"] = rcp_val
            std_row["recipe"] = rcp_val
        row_arr = np.asarray(rows, dtype=np.intp)
        for col, values in col_arrays.items():
            sub_vals = values[row_arr]
            valid = sub_vals[~np.isnan(sub_vals)]
            if valid.size == 0:
                mean_row[col], std_row[col] = np.nan, np.nan
            else:
                mean_row[col], std_row[col] = _mean_std(valid, decimals=4)
        summary_records.extend([mean_row, std_row])
    return pd.DataFrame(summary_records)


def calculate_atomic_percentages(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
    *,
    recompute_shirley: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate atomic percentages in wide format (per-die and summary).

    Fulfills Stage 12 of AGENTS.md: computes Shirley net peak areas per region,
    scales by RSF from ``quantification.rsf_table``, and normalizes to 100%
    per measurement and die.
    """
    ary_intensity, ary_energy, df_meta = (
        data.ary_intensity,
        data.ary_energy,
        data.df_meta,
    )
    cfg = get_default_quantification_config()
    if config is not None:
        cfg = resolve_subconfig(QuantificationConfig, {**cfg, **config})

    rsf_table = _require_non_empty_rsf_table(cfg)

    filtered_df = _filter_quantification_rows(df_meta, cfg)
    _warn_if_distorted_normalization(cfg)

    has_recipe = "recipe" in filtered_df.columns and filtered_df["recipe"].notna().any()
    use_precomp = not recompute_shirley and "area" in filtered_df.columns and filtered_df["area"].notna().all()
    rows_data = _compute_scaled_peak_areas(
        ary_energy,
        ary_intensity,
        filtered_df,
        cfg,
        rsf_table,
        has_recipe,
        use_precomputed_area=use_precomp,
    )
    id_cols = ["measurement_id", "subject", "recipe", "die"] if has_recipe else ["measurement_id", "subject", "die"]
    df_per_die, region_cols = _pivot_per_die_atomic_percentages(rows_data, filtered_df, id_cols)
    return df_per_die, _summarize_per_die_atomic_percentages(df_per_die, region_cols, has_recipe)


def _resolve_split_quantification_config(
    cfg: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Resolve active splits filter and quantification sub-config dict."""
    splits_filter = list(cfg.get("splits", ["train", "test"]))
    quant_cfg = dict(cfg.get("quantification_config", {}))
    quant_cfg.setdefault("subject", cfg.get("subject", "all"))
    if "rsf_table" in cfg:
        quant_cfg["rsf_table"] = cfg["rsf_table"]
    _require_non_empty_rsf_table(quant_cfg)
    if "normalization_mode" in cfg:
        quant_cfg["normalization_mode"] = cfg["normalization_mode"]
    return splits_filter, quant_cfg


def _match_split_quantification_sessions(
    df_meta_orig: pd.DataFrame,
    df_meta_pred: pd.DataFrame,
    splits_filter: list[str] | None,
) -> pd.DataFrame:
    """Build predicted-source-target session mapping filtered by splits."""
    pred_meta_subset = df_meta_pred[["measurement_id", "source_measurement_id", "split"]].dropna().drop_duplicates()
    src_target_map = (
        df_meta_orig[["measurement_id", "target_measurement_id"]]
        .dropna()
        .drop_duplicates()
        .rename(columns={"measurement_id": "source_measurement_id"})
    )
    session_mapping = pred_meta_subset.merge(src_target_map, on="source_measurement_id", how="inner")
    if splits_filter is not None:
        session_mapping = session_mapping[session_mapping["split"].isin(splits_filter)]
    return session_mapping


def _index_per_die_by_measurement(
    df_per_die: pd.DataFrame,
    element_cols: list[str],
    has_recipe: bool,
) -> dict[str, tuple[dict[Any, int], list[str], list[str] | None, dict[str, np.ndarray]]]:
    """Index per-die quantification rows by measurement_id into raw NumPy arrays."""
    if df_per_die.empty:
        return {}
    meas_col = df_per_die["measurement_id"].astype(str).tolist()
    die_col = df_per_die["die"].tolist()
    subj_col = df_per_die["subject"].astype(str).tolist()
    rcp_col = df_per_die["recipe"].astype(str).tolist() if has_recipe else None
    present_cols = [col for col in element_cols if col in df_per_die.columns]
    col_arrays = {col: df_per_die[col].to_numpy(dtype=np.float64, copy=False) for col in present_cols}

    grouped_pos: dict[str, list[int]] = {}
    for pos, mid in enumerate(meas_col):
        grouped_pos.setdefault(mid, []).append(pos)

    indexed: dict[str, tuple[dict[Any, int], list[str], list[str] | None, dict[str, np.ndarray]]] = {}
    for mid, positions in grouped_pos.items():
        pos_arr = np.asarray(positions, dtype=np.intp)
        die_map = {die_col[pos]: local_i for local_i, pos in enumerate(positions)}
        subjs = [subj_col[pos] for pos in positions]
        rcps = [rcp_col[pos] for pos in positions] if rcp_col is not None else None
        vals = {col: arr[pos_arr] for col, arr in col_arrays.items()}
        indexed[mid] = (die_map, subjs, rcps, vals)
    return indexed


def _collect_die_atomic_records(
    ids_and_split: tuple[str, str, str, str],
    sub_s: tuple[dict[Any, int], list[str], list[str] | None, dict[str, np.ndarray]],
    sub_t: tuple[dict[Any, int], list[str], list[str] | None, dict[str, np.ndarray]],
    sub_p: tuple[dict[Any, int], list[str], list[str] | None, dict[str, np.ndarray]],
    element_cols: list[str],
    has_recipe: bool,
) -> list[dict[str, Any]]:
    """Collect atomic percentage comparison rows for one matched session."""
    s_id, t_id, p_id, split_val = ids_and_split
    die_s, subj_s, rcp_s, vals_s = sub_s
    die_t, _, _, vals_t = sub_t
    die_p, _, _, vals_p = sub_p
    common_dies = sorted(die_p.keys() & die_s.keys() & die_t.keys())
    suffix_len = len("_atomic_percentage")
    active_cols = [
        (col, col[:-suffix_len], vals_s[col], vals_t[col], vals_p[col])
        for col in element_cols
        if col in vals_p and col in vals_s and col in vals_t
    ]
    records: list[dict[str, Any]] = []
    for die in common_dies:
        idx_s, idx_t, idx_p = die_s[die], die_t[die], die_p[die]
        die_int = int(die)
        subj_val = subj_s[idx_s]
        rcp_val = rcp_s[idx_s] if (has_recipe and rcp_s is not None) else None
        for _, elem, arr_s, arr_t, arr_p in active_cols:
            val_s = float(arr_s[idx_s])
            val_t = float(arr_t[idx_t])
            val_p = float(arr_p[idx_p])
            if np.isnan(val_s) or np.isnan(val_t) or np.isnan(val_p):
                continue
            diff_val = val_p - val_t
            rec: dict[str, Any] = {
                "split": split_val,
                "subject": subj_val,
                "element": elem,
                "source_measurement_id": s_id,
                "target_measurement_id": t_id,
                "predicted_measurement_id": p_id,
                "die": die_int,
                "source_atomic_percentage": val_s,
                "target_atomic_percentage": val_t,
                "predicted_atomic_percentage": val_p,
                "diff_atomic_percentage": diff_val,
                "abs_diff_atomic_percentage": abs(diff_val),
                "base_abs_diff_atomic_percentage": abs(val_s - val_t),
            }
            if has_recipe:
                rec["recipe"] = rcp_val
            records.append(rec)
    return records


def _collect_split_atomic_samples(
    session_mapping: pd.DataFrame,
    df_per_die_orig: pd.DataFrame,
    df_per_die_pred: pd.DataFrame,
    element_cols: list[str],
    has_recipe: bool,
) -> pd.DataFrame:
    """Collect detailed atomic percentage comparison rows across sessions."""
    orig_by_id = _index_per_die_by_measurement(df_per_die_orig, element_cols, has_recipe)
    pred_by_id = _index_per_die_by_measurement(df_per_die_pred, element_cols, has_recipe)
    records: list[dict[str, Any]] = []
    for map_row in session_mapping.itertuples(index=False):
        p_id = str(map_row.measurement_id)
        s_id = str(map_row.source_measurement_id)
        t_id = str(map_row.target_measurement_id)
        sub_p = pred_by_id.get(p_id)
        sub_s = orig_by_id.get(s_id)
        sub_t = orig_by_id.get(t_id)
        if sub_p is None or sub_s is None or sub_t is None:
            continue
        records.extend(
            _collect_die_atomic_records(
                (s_id, t_id, p_id, str(map_row.split)),
                sub_s,
                sub_t,
                sub_p,
                element_cols,
                has_recipe,
            )
        )
    return pd.DataFrame(records)


def _resolve_subject_recipe_groups(df_samples: pd.DataFrame, has_recipe: bool) -> list[tuple[str | None, str | None]]:
    """Determine unique (subject, recipe) grouping tuples for aggregation."""
    if has_recipe:
        return list(df_samples[["subject", "recipe"]].drop_duplicates().itertuples(index=False, name=None))
    if df_samples["subject"].nunique() > 1:
        return [(s, None) for s in df_samples["subject"].unique()]
    return [(None, None)]


def _summarize_split_atomic_samples(
    df_samples: pd.DataFrame,
    splits_filter: list[str],
    element_cols: list[str],
    has_recipe: bool,
) -> pd.DataFrame:
    """Aggregate sample-level atomic-% errors by split, group, and element."""
    splits_list = df_samples["split"].tolist()
    elems_list = df_samples["element"].tolist()
    sr_pairs = _resolve_subject_recipe_groups(df_samples, has_recipe)
    use_subj = has_recipe or (sr_pairs and sr_pairs[0][0] is not None)
    subjs_list = df_samples["subject"].tolist() if use_subj else None
    rcps_list = df_samples["recipe"].tolist() if has_recipe else None

    metric_cols = (
        "source_atomic_percentage",
        "target_atomic_percentage",
        "predicted_atomic_percentage",
        "diff_atomic_percentage",
        "abs_diff_atomic_percentage",
        "base_abs_diff_atomic_percentage",
    )
    arrays = {col: df_samples[col].to_numpy(dtype=np.float64, copy=False) for col in metric_cols}

    buckets: dict[tuple[str, str | None, str | None, str], list[int]] = {}
    for pos, (sp, el) in enumerate(zip(splits_list, elems_list, strict=True)):
        sv = subjs_list[pos] if subjs_list is not None else None
        rv = rcps_list[pos] if rcps_list is not None else None
        buckets.setdefault((sp, sv, rv, el), []).append(pos)

    present_splits = set(splits_list)
    ordered_splits = [s for s in splits_filter if s in present_splits]
    present_elems = set(elems_list)
    suffix_len = len("_atomic_percentage")
    ordered_elements = [c[:-suffix_len] for c in element_cols if c[:-suffix_len] in present_elems]

    summary_records: list[dict[str, Any]] = []
    for split in ordered_splits:
        for subj_val, rcp_val in sr_pairs:
            for elem in ordered_elements:
                rows = buckets.get((split, subj_val, rcp_val, elem))
                if not rows:
                    continue
                idx = np.asarray(rows, dtype=np.intp)
                src_mean, src_std = _mean_std(arrays["source_atomic_percentage"][idx], decimals=3)
                tgt_mean, tgt_std = _mean_std(arrays["target_atomic_percentage"][idx], decimals=3)
                pred_mean, pred_std = _mean_std(arrays["predicted_atomic_percentage"][idx], decimals=3)
                diff_mean, diff_std = _mean_std(arrays["diff_atomic_percentage"][idx], decimals=3)
                mae, mae_std = _mean_std(arrays["abs_diff_atomic_percentage"][idx], decimals=3)
                base_vals = arrays["base_abs_diff_atomic_percentage"][idx]
                base_valid = base_vals[~np.isnan(base_vals)] if np.isnan(base_vals).any() else base_vals
                base_mae = round(float(base_valid.mean()), 3) if base_valid.size > 0 else np.nan
                s_rec: dict[str, Any] = {"split": split}
                if subj_val is not None:
                    s_rec["subject"] = subj_val
                if rcp_val is not None:
                    s_rec["recipe"] = rcp_val
                s_rec.update(
                    {
                        "element": elem,
                        "n_samples": len(rows),
                        "source_mean": src_mean,
                        "source_std": src_std,
                        "target_mean": tgt_mean,
                        "target_std": tgt_std,
                        "predicted_mean": pred_mean,
                        "predicted_std": pred_std,
                        "diff_mean": diff_mean,
                        "diff_std": diff_std,
                        "mae": mae,
                        "mae_std": mae_std,
                        "base_mae": base_mae,
                    }
                )
                summary_records.append(s_rec)
    return pd.DataFrame(summary_records)


def calculate_atomic_percentage_split_statistics(
    data_original: SpectralDataBundle,
    data_predicted: SpectralDataBundle,
    config: dict[str, Any] | None = None,
    *,
    recompute_shirley: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate atomic percentage statistics across data splits.

    Fulfills chemical quantification comparison across splits:
    1. Computes Shirley net peak areas and atomic percentages for Source, True
       Target, and Predicted Target spectra across each die of paired sessions.
    2. Groups results by data split ('train', 'test', etc.) and element.
    3. Provides detailed element-wise statistics: Source mean/std, Target
       mean/std, Predicted mean/std, error (Pred - Target), MAE, and base MAE.

    Parameters
    ----------
    data_original : SpectralDataBundle
        Original measured bundle (ary_intensity, ary_energy, df_meta).
    data_predicted : SpectralDataBundle
        Predicted bundle (ary_intensity_pred, ary_energy_pred, df_meta_pred).
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'splits' (list[str]): Splits to evaluate (default ['train', 'test']).
        - 'subject' (str | None): Target subject (default 'NMG_QC').
        - 'rsf_dict' (dict[str, float]): RSF mapping.
        - 'quantification_config' (dict | None): Extra quantification options.
    recompute_shirley : bool, default False
        When True, ignore precomputed ``area`` values and recompute Shirley areas.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - df_samples: Detailed DataFrame per (split, measurement, die, element).
        - df_summary: Summary DataFrame aggregated by (split, element).
    """
    if not isinstance(data_original, SpectralDataBundle):
        raise TypeError(
            "calculate_atomic_percentage_split_statistics requires "
            "data_original to be a SpectralDataBundle, got "
            f"{type(data_original).__name__}."
        )
    if not isinstance(data_predicted, SpectralDataBundle):
        raise TypeError(
            "calculate_atomic_percentage_split_statistics requires "
            "data_predicted to be a SpectralDataBundle, got "
            f"{type(data_predicted).__name__}."
        )
    ary_intensity_orig = data_original.ary_intensity
    ary_energy_orig = data_original.ary_energy
    df_meta_orig = data_original.df_meta
    ary_intensity_pred = data_predicted.ary_intensity
    ary_energy_pred = data_predicted.ary_energy
    df_meta_pred = data_predicted.df_meta
    splits_filter, quant_cfg = _resolve_split_quantification_config(config or {})
    session_mapping = _match_split_quantification_sessions(df_meta_orig, df_meta_pred, splits_filter)
    if session_mapping.empty:
        warnings.warn(
            "No paired sessions found matching requested splits for atomic percentage statistics.",
            stacklevel=2,
        )
        return pd.DataFrame(), pd.DataFrame()

    # Pre-filter bundles to matched split sessions before fallback Shirley.
    orig_ids = set(session_mapping["source_measurement_id"].astype(str)) | set(
        session_mapping["target_measurement_id"].astype(str)
    )
    pred_ids = set(session_mapping["measurement_id"].astype(str))
    orig_filt = SpectralDataBundle(
        ary_intensity_orig,
        ary_energy_orig,
        df_meta_orig[df_meta_orig["measurement_id"].astype(str).isin(orig_ids)],
    )
    pred_filt = SpectralDataBundle(
        ary_intensity_pred,
        ary_energy_pred,
        df_meta_pred[df_meta_pred["measurement_id"].astype(str).isin(pred_ids)],
    )
    df_per_die_orig, _ = calculate_atomic_percentages(
        orig_filt,
        config=quant_cfg,
        recompute_shirley=recompute_shirley,
    )
    df_per_die_pred, _ = calculate_atomic_percentages(
        pred_filt,
        config=dict(quant_cfg, warn_normalization=False),
        recompute_shirley=recompute_shirley,
    )

    has_recipe = "recipe" in df_per_die_orig.columns
    element_cols = [c for c in df_per_die_orig.columns if c.endswith("_atomic_percentage")]
    df_samples = _collect_split_atomic_samples(
        session_mapping, df_per_die_orig, df_per_die_pred, element_cols, has_recipe
    )
    if df_samples.empty:
        return pd.DataFrame(), pd.DataFrame()
    return df_samples, _summarize_split_atomic_samples(df_samples, splits_filter, element_cols, has_recipe)


def format_side_by_side_atomic_percentages(
    df_split_summary: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Format split atomic percentage summary into a side-by-side table.

    Produces a clean comparison table with elements as rows and metrics grouped
    side-by-side across splits (e.g. Train vs. Test).

    Parameters
    ----------
    df_split_summary : pd.DataFrame
        Summary DataFrame from calculate_atomic_percentage_split_statistics.
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'splits' (list[str]): Splits to display (default ['train', 'test']).
        - 'format_str' (bool): Format as 'mean ± std%' string (default True).
        - 'include_overall' (bool): Include 'Overall (MAE)' row (default True).

    Returns
    -------
    pd.DataFrame
        Side-by-side comparison table.
    """
    if df_split_summary.empty or "split" not in df_split_summary.columns:
        return pd.DataFrame()

    cfg = dict(config or {})
    cfg.setdefault("include_overall", True)
    cfg.setdefault("overall_metrics", ["mae"])
    cfg.setdefault("overall_label", "Overall (MAE)")

    metric_specs = [
        {
            "col": "target_mean",
            "std_col": "target_std",
            "label": "target",
            "formatter": lambda m, s: f"{m:.2f}% ± {s:.2f}%",
            "num_mean_col": "target_mean_{split}",
            "num_std_col": "target_std_{split}",
        },
        {
            "col": "predicted_mean",
            "std_col": "predicted_std",
            "label": "predicted",
            "formatter": lambda m, s: f"{m:.2f}% ± {s:.2f}%",
            "num_mean_col": "predicted_mean_{split}",
            "num_std_col": "predicted_std_{split}",
        },
        {
            "col": "diff_mean",
            "std_col": "diff_std",
            "label": "diff",
            "formatter": lambda m, s: f"{m:+.2f}% ± {s:.2f}%",
            "num_mean_col": "diff_mean_{split}",
            "num_std_col": "diff_std_{split}",
        },
        {
            "col": "mae",
            "std_col": "mae_std",
            "label": "mae",
            "formatter": lambda m, s: f"{m:.2f}% ± {s:.2f}%",
            "num_mean_col": "mae_{split}",
            "num_std_col": "mae_std_{split}",
        },
    ]

    work_df = df_split_summary.copy()
    has_recipe = "recipe" in work_df.columns
    has_multi_subj = "subject" in work_df.columns and work_df["subject"].nunique() > 1
    if has_recipe:
        work_df["element"] = (
            work_df["subject"].astype(str)
            + "-"
            + work_df["recipe"].astype(str)
            + " | "
            + work_df["element"].astype(str)
        )
    elif has_multi_subj:
        work_df["element"] = work_df["subject"].astype(str) + " | " + work_df["element"].astype(str)

    return format_split_comparison_table(
        work_df,
        group_col="element",
        metric_specs=metric_specs,
        config=cfg,
    )


def _resolve_allowed_comparison_tools(cfg: dict[str, Any]) -> set[str]:
    """Resolve allowed tool names from apply_to and source/target keys."""
    if cfg.get("allowed_tools") is not None:
        return {str(t) for t in cfg["allowed_tools"]}
    apply_to = str(cfg.get("apply_to", "both")).lower()
    if apply_to not in ("both", "source", "target"):
        raise ValueError(f"Invalid apply_to={apply_to!r}; choose one of ('both', 'source', 'target').")
    global_defaults = GlobalConfig()
    source_tool = str(cfg.get("source_tool", global_defaults.source_tool))
    target_tool = str(cfg.get("target_tool", global_defaults.target_tool))
    if apply_to == "source":
        return {source_tool}
    if apply_to == "target":
        return {target_tool}
    return {source_tool, target_tool}


def _extract_row_denoise_records(
    row: pd.Series,
    session_info: pd.DataFrame,
    element_cols: list[str],
    has_recipe: bool,
    has_split: bool,
) -> list[dict[str, Any]]:
    """Extract raw vs denoised element records for one merged die row."""
    meas_id = str(row["measurement_id"])
    tool_val = str(session_info.loc[meas_id, "tool"])
    raw_split = session_info.loc[meas_id, "split"] if has_split else None
    split_val = str(raw_split) if pd.notna(raw_split) else "unpaired"
    suffix_len = len("_atomic_percentage")
    # Iterate over element columns and append valid raw/denoised comparisons.
    records: list[dict[str, Any]] = []
    for col in element_cols:
        raw_v = row[f"{col}_non_denoised"]
        den_v = row[f"{col}_denoised"]
        if pd.isna(raw_v) or pd.isna(den_v):
            continue
        region_name = col[:-suffix_len]
        val_raw, val_den = float(raw_v), float(den_v)
        diff_val = val_den - val_raw
        rec: dict[str, Any] = {
            "measurement_id": meas_id,
            "subject": str(row["subject"]),
            "tool": tool_val,
            "split": split_val,
            "die": int(row["die"]),
            "region": region_name,
            "element": region_name,
            "non_denoised_atomic_percentage": val_raw,
            "denoised_atomic_percentage": val_den,
            "diff_atomic_percentage": diff_val,
            "abs_diff_atomic_percentage": abs(diff_val),
        }
        if has_recipe:
            rec["recipe"] = str(row["recipe"])
        records.append(rec)
    return records


def _collect_denoise_atomic_samples(
    df_raw_die: pd.DataFrame,
    df_den_die: pd.DataFrame,
    df_filtered: pd.DataFrame,
) -> pd.DataFrame:
    """Build per-(measurement_id, die, region) raw vs denoised comparison."""
    info_cols = ["measurement_id", "tool"]
    if "split" in df_filtered.columns:
        info_cols.append("split")
    session_info = df_filtered[info_cols].drop_duplicates(subset=["measurement_id"]).set_index("measurement_id")
    has_recipe = "recipe" in df_raw_die.columns
    merge_keys = ["measurement_id", "subject", "recipe", "die"] if has_recipe else ["measurement_id", "subject", "die"]
    element_cols = [col for col in df_raw_die.columns if col.endswith("_atomic_percentage")]
    merged = df_raw_die.merge(df_den_die, on=merge_keys, suffixes=("_non_denoised", "_denoised"))
    has_split = "split" in session_info.columns

    sample_records: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        sample_records.extend(_extract_row_denoise_records(row, session_info, element_cols, has_recipe, has_split))
    return pd.DataFrame(sample_records)


def _summarize_denoise_atomic_samples(df_samples: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sample-level denoise atomic-% differences per region."""
    summary_records: list[dict[str, Any]] = []
    for region_name, grp in df_samples.groupby("region", sort=False):
        raw_mean, raw_std = _mean_std(grp["non_denoised_atomic_percentage"], decimals=4)
        den_mean, den_std = _mean_std(grp["denoised_atomic_percentage"], decimals=4)
        diff_mean, diff_std = _mean_std(grp["diff_atomic_percentage"], decimals=4)
        mae, mae_std = _mean_std(grp["abs_diff_atomic_percentage"], decimals=4)
        summary_records.append(
            {
                "region": str(region_name),
                "n_samples": len(grp),
                "non_denoised_mean": raw_mean,
                "non_denoised_std": raw_std,
                "denoised_mean": den_mean,
                "denoised_std": den_std,
                "diff_mean": diff_mean,
                "diff_std": diff_std,
                "mae": mae,
                "mae_std": mae_std,
            }
        )
    return pd.DataFrame(summary_records)


def _collect_denoise_samples_from_columns(
    df_filtered: pd.DataFrame,
) -> pd.DataFrame:
    """Build raw-vs-denoised comparison table from 3-tier df_meta columns."""
    raw_vals = df_filtered["atomic_percentage_raw"].to_numpy(dtype=np.float64)
    den_vals = df_filtered["atomic_percentage_denoised"].to_numpy(dtype=np.float64)
    diff_vals = den_vals - raw_vals
    out = pd.DataFrame(
        {
            "measurement_id": df_filtered["measurement_id"].astype(str).to_numpy(),
            "subject": df_filtered["subject"].astype(str).to_numpy(),
            "tool": df_filtered["tool"].astype(str).to_numpy(),
            "split": (
                df_filtered["split"].astype(str).to_numpy()
                if "split" in df_filtered.columns
                else np.full(len(df_filtered), "", dtype=object)
            ),
            "die": df_filtered["die"].astype(int).to_numpy(),
            "region": df_filtered["region"].astype(str).to_numpy(),
            "element": df_filtered["region"].astype(str).to_numpy(),
            "non_denoised_atomic_percentage": raw_vals,
            "denoised_atomic_percentage": den_vals,
            "diff_atomic_percentage": diff_vals,
            "abs_diff_atomic_percentage": np.abs(diff_vals),
        }
    )
    if "recipe" in df_filtered.columns:
        out["recipe"] = df_filtered["recipe"].astype(str).to_numpy()
    return out


def _check_unique_key_series(series: pd.Series, label: str) -> None:
    """Raise ValueError if a metadata alignment key contains duplicate values."""
    dups = series[series.duplicated()]
    if not dups.empty:
        raise ValueError(f"{label} contains duplicate key value {dups.iloc[0]!r}; cannot align metadata.")


def _verify_meta_row_keys_match(df_raw: pd.DataFrame, df_den: pd.DataFrame) -> None:
    """Verify aligned raw and denoised frames share identical (measurement_id, die, region) keys."""
    for col in ("measurement_id", "die", "region"):
        if col not in df_raw.columns or col not in df_den.columns:
            continue
        raw_vals = df_raw[col].astype(str).tolist()
        den_vals = df_den[col].astype(str).tolist()
        if raw_vals != den_vals:
            mismatch_pos = next(i for i, (r, d) in enumerate(zip(raw_vals, den_vals, strict=True)) if r != d)
            raise ValueError(
                f"Metadata alignment mismatch on column {col!r} at row {mismatch_pos}: "
                f"raw={raw_vals[mismatch_pos]!r}, denoised={den_vals[mismatch_pos]!r}."
            )


def _align_denoised_meta(
    df_raw: pd.DataFrame,
    df_den: pd.DataFrame,
    allowed_tools: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter raw and denoised metadata to allowed_tools and align row order."""
    if "tool" not in df_den.columns:
        raise ValueError("data_denoised.df_meta missing required column 'tool'.")
    df_raw_filt = df_raw[df_raw["tool"].astype(str).isin(allowed_tools)].copy()
    df_den_filt = df_den[df_den["tool"].astype(str).isin(allowed_tools)].copy()
    if len(df_raw_filt) != len(df_den_filt):
        raise ValueError(
            f"Filtered row count mismatch between raw ({len(df_raw_filt)}) and "
            f"denoised ({len(df_den_filt)}) for tools {sorted(allowed_tools)}."
        )
    if "spectrum_index" in df_raw_filt.columns and "spectrum_index" in df_den_filt.columns:
        _check_unique_key_series(df_raw_filt["spectrum_index"], "data_non_denoised.df_meta['spectrum_index']")
        _check_unique_key_series(df_den_filt["spectrum_index"], "data_denoised.df_meta['spectrum_index']")
        raw_keys = set(df_raw_filt["spectrum_index"].tolist())
        den_keys = set(df_den_filt["spectrum_index"].tolist())
        if raw_keys != den_keys:
            raise ValueError(
                "spectrum_index mismatch between data_non_denoised and data_denoised "
                f"(only_in_raw={sorted(raw_keys - den_keys)[:5]}, only_in_denoised={sorted(den_keys - raw_keys)[:5]})."
            )
        order = df_raw_filt["spectrum_index"].tolist()
        df_den_filt = df_den_filt.set_index("spectrum_index", drop=False).loc[order].reset_index(drop=True)
        df_raw_filt = df_raw_filt.reset_index(drop=True)
    _verify_meta_row_keys_match(df_raw_filt, df_den_filt)
    return df_raw_filt, df_den_filt


def compare_denoised_atomic_percentages(
    data_non_denoised: SpectralDataBundle,
    data_denoised: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare atomic percentages between non-denoised and denoised spectra.

    Reuses precomputed ``atomic_percentage_raw`` and
    ``atomic_percentage_denoised`` columns when present; otherwise computes
    Shirley background-subtracted atomic percentages in 2D batch mode.
    """
    cfg = dict(config or {})
    global_defaults = GlobalConfig()
    allowed_tools = _resolve_allowed_comparison_tools(cfg)
    df_meta = data_non_denoised.df_meta
    tool_mask = df_meta["tool"].astype(str).isin(allowed_tools)
    if not tool_mask.any():
        raise ValueError(f"No spectra found in df_meta for tools {sorted(allowed_tools)}.")

    df_raw_filt, df_den_filt = _align_denoised_meta(df_meta, data_denoised.df_meta, allowed_tools)

    # Zero-Shirley fast path when 3-tier columns are already populated.
    if (
        "atomic_percentage_raw" in df_raw_filt.columns
        and "atomic_percentage_denoised" in df_den_filt.columns
        and df_raw_filt["atomic_percentage_raw"].notna().all()
        and df_den_filt["atomic_percentage_denoised"].notna().all()
    ):
        df_den_fast = df_den_filt.copy()
        df_den_fast["atomic_percentage_raw"] = df_raw_filt["atomic_percentage_raw"].to_numpy(dtype=np.float64)
        df_samples = _collect_denoise_samples_from_columns(df_den_fast)
        return df_samples, _summarize_denoise_atomic_samples(df_samples)

    quant_cfg: dict[str, Any] = {
        "subject": cfg.get("subject", global_defaults.subject),
    }
    if isinstance(cfg.get("quantification"), dict):
        quant_cfg.update(cfg["quantification"])
    if cfg.get("rsf_table") is not None:
        quant_cfg["rsf_table"] = cfg["rsf_table"]
    _require_non_empty_rsf_table(quant_cfg)

    df_den_fallback = df_den_filt.copy()
    if "area_denoised" in df_den_fallback.columns and df_den_fallback["area_denoised"].notna().all():
        df_den_fallback["area"] = df_den_fallback["area_denoised"].to_numpy(dtype=np.float64)
        den_recompute = False
    else:
        df_den_fallback = df_den_fallback.drop(columns=["area"], errors="ignore")
        den_recompute = True

    bundle_raw_filt = SpectralDataBundle(data_non_denoised.ary_intensity, data_non_denoised.ary_energy, df_raw_filt)
    bundle_den_filt = SpectralDataBundle(data_denoised.ary_intensity, data_denoised.ary_energy, df_den_fallback)

    # Quantify raw and denoised bundles and summarize regional differences.
    df_raw_die, _ = calculate_atomic_percentages(bundle_raw_filt, config=quant_cfg)
    df_den_die, _ = calculate_atomic_percentages(
        bundle_den_filt,
        config=dict(quant_cfg, warn_normalization=False),
        recompute_shirley=den_recompute,
    )
    df_samples = _collect_denoise_atomic_samples(df_raw_die, df_den_die, df_raw_filt)
    if df_samples.empty:
        return pd.DataFrame(), pd.DataFrame()
    return df_samples, _summarize_denoise_atomic_samples(df_samples)


def _select_shirley_measurement_id(subset: pd.DataFrame, cfg: dict[str, Any]) -> str | None:
    """Resolve explicit measurement_id or pick a valid split session."""
    if cfg.get("measurement_id") is not None:
        return str(cfg["measurement_id"])
    if subset.empty:
        return None
    if "split" in subset.columns:
        valid = subset[subset["split"].isin(("train", "val", "test"))]
        candidates = valid["measurement_id"].dropna().astype(str).unique()
        if len(candidates) == 0:
            raise ValueError(
                "No valid split session found for Shirley background plot (expected split in ('train', 'val', 'test'))."
            )
        return str(np.random.default_rng(cfg.get("seed")).choice(candidates))
    candidates = subset["measurement_id"].dropna().astype(str).unique()
    if len(candidates) == 0:
        raise ValueError("No non-null measurement_id found for Shirley background plot.")
    return str(candidates[0])


def compute_shirley_background_plot_data(
    data: SpectralDataBundle,
    config: dict[str, Any],
) -> ShirleyBackgroundPlotData:
    """Precompute Shirley background curves and net areas for plotting."""
    if not isinstance(data, SpectralDataBundle):
        raise TypeError(
            f"compute_shirley_background_plot_data requires a SpectralDataBundle, got {type(data).__name__}."
        )
    if "die" not in config or config["die"] is None:
        raise KeyError("Missing required key 'die' in Shirley background plot config.")
    # Filter metadata down to one die, session, and optional region.
    die = config["die"]
    target_region = config.get("region")
    subset = data.df_meta[data.df_meta["die"] == die]
    meas_id = _select_shirley_measurement_id(subset, config)
    if meas_id is not None:
        subset = subset[subset["measurement_id"] == meas_id]
    if target_region is not None:
        subset = subset[subset["region"] == target_region]
    if subset.empty:
        raise ValueError(f"No matching spectra for meas_id={meas_id!r}, die={die}, region={target_region!r}.")
    # Compute Shirley baseline and net peak area per selected region.
    regions = (
        [str(subset["region"].iloc[0])]
        if target_region is not None or len(subset) == 1
        else list(subset["region"].unique())
    )
    panels: list[ShirleyPanelData] = []
    for reg in regions:
        spec_idx = int(subset[subset["region"] == reg].iloc[0]["spectrum_index"])
        intensity, energy = data.valid_row(spec_idx)
        background, net_area = calculate_shirley_background(intensity, energy, {**config, "region": reg})
        panels.append(
            ShirleyPanelData(
                region=reg,
                energy=energy,
                intensity=intensity,
                background=background,
                net_area=float(net_area),
            )
        )
    return ShirleyBackgroundPlotData(
        measurement_id=meas_id,
        die=die,
        panels=tuple(panels),
    )
