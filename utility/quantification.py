"""Quantification and Shirley background subtraction module for GGRD-SP.

Provides Shirley background subtraction, peak area integration, and atomic
percentage calculation fulfilling Stage 12 of AGENTS.md.
"""

from pathlib import Path
from typing import Any
import yaml
import warnings

import numpy as np
import pandas as pd

from utility.bundle import SpectralDataBundle
from utility.config_schema import QuantificationConfig, resolve_subconfig
from utility.reporting import format_split_comparison_table
from utility.shirley import (
    calculate_shirley_background,
    determine_shirley_endpoints,
)


def _load_rsf_from_yaml(path: Path) -> dict[str, float]:
    """Load and validate an RSF mapping from a YAML configuration file."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: '{path}'")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"YAML content in '{path}' must be a dictionary.")
    tbl = _extract_rsf_from_dict(raw)
    if tbl is not None:
        return tbl
    raise KeyError(
        f"Configuration file '{path}' does not contain "
        "'quantification.rsf_table'."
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
    config_or_path: dict[str, Any] | str | Path | None = None,
) -> dict[str, float]:
    """Load Scofield relative sensitivity factor (RSF) table from configuration.

    Parameters
    ----------
    config_or_path : dict[str, Any] | str | Path | None, optional
        Configuration dictionary containing 'quantification.rsf_table' or
        'rsf_table', file path to YAML, or None (defaults to
        'config/config.yaml').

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
        If 'rsf_table' content is invalid.
    """
    if config_or_path is None:
        config_or_path = Path("config/base/config.yaml")
    if isinstance(config_or_path, (str, Path)):
        return _load_rsf_from_yaml(Path(config_or_path))
    if isinstance(config_or_path, dict):
        tbl = _extract_rsf_from_dict(config_or_path)
        if tbl is not None:
            return tbl
    raise KeyError(
        "Configuration missing required 'rsf_table' "
        "(or 'quantification.rsf_table')."
    )


class _LazyScofieldRSF(dict):
    """Lazy dictionary wrapper deferring load_rsf_table() until first access."""

    def __init__(self, config_or_path: Any = None) -> None:
        super().__init__()
        self._config_or_path = config_or_path
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self._loaded = True
            super().update(load_rsf_table(self._config_or_path))

    def __getitem__(self, key: Any) -> Any:
        self._ensure_loaded()
        return super().__getitem__(key)

    def __iter__(self) -> Any:
        self._ensure_loaded()
        return super().__iter__()

    def __len__(self) -> int:
        self._ensure_loaded()
        return super().__len__()

    def keys(self) -> Any:
        self._ensure_loaded()
        return super().keys()

    def values(self) -> Any:
        self._ensure_loaded()
        return super().values()

    def items(self) -> Any:
        self._ensure_loaded()
        return super().items()

    def __contains__(self, key: Any) -> bool:
        self._ensure_loaded()
        return super().__contains__(key)

    def __repr__(self) -> str:
        self._ensure_loaded()
        return super().__repr__()

    def __str__(self) -> str:
        self._ensure_loaded()
        return super().__str__()

    def __bool__(self) -> bool:
        self._ensure_loaded()
        return len(self) > 0

    def __eq__(self, other: Any) -> bool:
        self._ensure_loaded()
        return super().__eq__(other)

    def copy(self) -> dict:
        self._ensure_loaded()
        return super().copy()

    def get(self, key: Any, default: Any = None) -> Any:
        self._ensure_loaded()
        return super().get(key, default)


# Standard Scofield relative sensitivity factors (RSF) for Al-Ka excitation (lazily loaded)
DEFAULT_SCOFIELD_RSF: dict[str, float] = _LazyScofieldRSF()


def _mean_std(
    series: pd.Series,
    decimals: int | None = None,
) -> tuple[float, float]:
    """Return sample mean and sample standard deviation (0.0 if len <= 1)."""
    mean_val = float(series.mean())
    std_val = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    if decimals is not None:
        return round(mean_val, decimals), round(std_val, decimals)
    return mean_val, std_val


def get_default_quantification_config() -> dict[str, Any]:
    """Return default configuration for atomic percentage quantification.

    Returns
    -------
    dict[str, Any]
        Dictionary packaging quantification parameters from QuantificationConfig schema.
    """
    cfg = resolve_subconfig(QuantificationConfig)
    if not cfg.get("rsf_table"):
        cfg["rsf_table"] = dict(DEFAULT_SCOFIELD_RSF)
    return cfg


def _filter_quantification_rows(
    df_meta: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Validate required columns and filter metadata for quantification."""
    required_cols = {"spectrum_index", "measurement_id", "die", "region"}
    missing = required_cols - set(df_meta.columns)
    if missing:
        raise ValueError(f"df_meta is missing required columns: {sorted(missing)}")

    filtered_df = df_meta.copy()
    target_meas: str | None = cfg.get("measurement_id")
    material: str | None = cfg.get("material")
    recipe_filter: str | None = cfg.get("recipe")
    if target_meas is not None:
        filtered_df = filtered_df[filtered_df["measurement_id"] == target_meas]
    if (
        material is not None
        and str(material).lower() != "all"
        and "material" in filtered_df.columns
    ):
        filtered_df = filtered_df[filtered_df["material"] == material]
    if (
        recipe_filter is not None
        and str(recipe_filter).lower() != "all"
        and "recipe" in filtered_df.columns
    ):
        filtered_df = filtered_df[filtered_df["recipe"] == recipe_filter]
    if filtered_df.empty:
        raise ValueError(
            "No spectra found matching criteria: "
            f"measurement_id={target_meas}, material={material}, "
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


def _compute_scaled_peak_areas(
    ary_energy: np.ndarray,
    ary_intensity: np.ndarray,
    filtered_df: pd.DataFrame,
    cfg: dict[str, Any],
    rsf_table: dict[str, float],
    has_recipe: bool,
) -> list[dict[str, Any]]:
    """Compute RSF-scaled Shirley net peak areas for each metadata row."""
    rows_data: list[dict[str, Any]] = []
    # Integrate net area per spectrum and normalize by its RSF factor.
    for row in filtered_df.itertuples():
        region = str(row.region)
        spec_idx = int(row.spectrum_index)
        _, net_area = calculate_shirley_background(
            ary_intensity[spec_idx],
            ary_energy[spec_idx],
            dict(cfg, region=region),
        )
        if region not in rsf_table:
            raise KeyError(
                f"Spectral region/element '{region}' is absent from "
                f"quantification.rsf_table. Available RSF regions: "
                f"{sorted(rsf_table.keys())}."
            )
        rsf = float(rsf_table[region])
        if rsf <= 0.0:
            raise ValueError(
                f"RSF for region '{region}' must be positive, got {rsf}"
            )
        mat_val = getattr(row, "material", None)
        try:
            die_val: int | str = int(row.die)
        except (ValueError, TypeError):
            die_val = str(row.die)
        rec: dict[str, Any] = {
            "measurement_id": str(row.measurement_id),
            "material": "" if mat_val is None else str(mat_val),
            "die": die_val,
            "region": region,
            "scaled_area": max(0.0, net_area) / rsf,
        }
        if has_recipe:
            rec["recipe"] = str(getattr(row, "recipe", ""))
        rows_data.append(rec)
    return rows_data


def _pivot_per_die_atomic_percentages(
    rows_data: list[dict[str, Any]],
    filtered_df: pd.DataFrame,
    id_cols: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Normalize scaled areas to 100% per die and pivot to wide format."""
    df_calc = pd.DataFrame(rows_data).drop_duplicates(
        subset=id_cols + ["region"], keep="last"
    )
    totals = df_calc.groupby(id_cols)["scaled_area"].transform("sum")
    if (totals <= 0.0).any():
        warnings.warn(
            "One or more dies have total scaled peak area <= 0.0; "
            "atomic percentages for those dies are set to 0.0%.",
            UserWarning,
            stacklevel=3,
        )
    df_calc["at_pct"] = np.where(
        totals > 0.0, (df_calc["scaled_area"] / totals) * 100.0, 0.0
    ).round(4)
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
    summary_records: list[dict[str, Any]] = []
    for meas_id, m_df in df_per_die.groupby("measurement_id", sort=False):
        mat_val = m_df["material"].iloc[0]
        mean_row: dict[str, Any] = {
            "measurement_id": meas_id,
            "material": mat_val,
            "metric": "mean",
        }
        std_row: dict[str, Any] = {
            "measurement_id": meas_id,
            "material": mat_val,
            "metric": "std",
        }
        if has_recipe:
            rcp_val = m_df["recipe"].iloc[0]
            mean_row["recipe"] = rcp_val
            std_row["recipe"] = rcp_val
        for col in region_cols:
            valid = m_df[col].dropna()
            if valid.empty:
                mean_row[col], std_row[col] = np.nan, np.nan
            else:
                mean_row[col], std_row[col] = _mean_std(valid, decimals=4)
        summary_records.extend([mean_row, std_row])
    return pd.DataFrame(summary_records)


def calculate_atomic_percentages(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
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

    rsf_table = cfg.get("rsf_table")
    if not isinstance(rsf_table, dict):
        raise KeyError("Configuration missing required 'rsf_table' dictionary.")

    filtered_df = _filter_quantification_rows(df_meta, cfg)
    _warn_if_distorted_normalization(cfg)

    has_recipe = (
        "recipe" in filtered_df.columns and filtered_df["recipe"].notna().any()
    )
    rows_data = _compute_scaled_peak_areas(
        ary_energy, ary_intensity, filtered_df, cfg, rsf_table, has_recipe
    )
    id_cols = (
        ["measurement_id", "material", "recipe", "die"]
        if has_recipe
        else ["measurement_id", "material", "die"]
    )
    df_per_die, region_cols = _pivot_per_die_atomic_percentages(
        rows_data, filtered_df, id_cols
    )
    return df_per_die, _summarize_per_die_atomic_percentages(
        df_per_die, region_cols, has_recipe
    )


def _resolve_split_quantification_config(
    cfg: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Resolve active splits filter and quantification sub-config dict."""
    splits_filter = list(cfg.get("splits", ["train", "test"]))
    quant_cfg = dict(cfg.get("quantification_config", {}))
    quant_cfg.setdefault("material", cfg.get("material", "all"))
    if "rsf_table" in cfg:
        quant_cfg["rsf_table"] = cfg["rsf_table"]
    elif "rsf_table" not in quant_cfg:
        quant_cfg["rsf_table"] = dict(DEFAULT_SCOFIELD_RSF)
    if "normalization_mode" in cfg:
        quant_cfg["normalization_mode"] = cfg["normalization_mode"]
    return splits_filter, quant_cfg


def _match_split_quantification_sessions(
    df_meta_orig: pd.DataFrame,
    df_meta_pred: pd.DataFrame,
    splits_filter: list[str] | None,
) -> pd.DataFrame:
    """Build predicted-source-target session mapping filtered by splits."""
    pred_meta_subset = (
        df_meta_pred[["measurement_id", "source_measurement_id", "split"]]
        .dropna()
        .drop_duplicates()
    )
    src_target_map = (
        df_meta_orig[["measurement_id", "target_measurement_id"]]
        .dropna()
        .drop_duplicates()
        .rename(columns={"measurement_id": "source_measurement_id"})
    )
    session_mapping = pred_meta_subset.merge(
        src_target_map, on="source_measurement_id", how="inner"
    )
    if splits_filter is not None:
        session_mapping = session_mapping[
            session_mapping["split"].isin(splits_filter)
        ]
    return session_mapping


def _extract_session_atomic_records(
    map_row: Any,
    df_per_die_orig: pd.DataFrame,
    df_per_die_pred: pd.DataFrame,
    element_cols: list[str],
    has_recipe: bool,
) -> list[dict[str, Any]]:
    """Collect source/target/predicted atomic-% records for one session."""
    p_id = str(map_row.measurement_id)
    s_id = str(map_row.source_measurement_id)
    t_id = str(map_row.target_measurement_id)
    split_val = str(map_row.split)
    sub_p = df_per_die_pred[df_per_die_pred["measurement_id"] == p_id].set_index("die")
    sub_s = df_per_die_orig[df_per_die_orig["measurement_id"] == s_id].set_index("die")
    sub_t = df_per_die_orig[df_per_die_orig["measurement_id"] == t_id].set_index("die")
    common_dies = sorted(set(sub_p.index) & set(sub_s.index) & set(sub_t.index))

    records: list[dict[str, Any]] = []
    # Pair common dies across source, target, and prediction tables.
    for die in common_dies:
        mat_val = str(sub_s.loc[die, "material"])
        rcp_val = str(sub_s.loc[die, "recipe"]) if has_recipe else None
        for col in element_cols:
            if col not in sub_p.columns:
                continue
            raw_s, raw_t, raw_p = (
                sub_s.loc[die, col],
                sub_t.loc[die, col],
                sub_p.loc[die, col],
            )
            # Skip unprobed regions for this (material, recipe) session.
            if pd.isna(raw_s) or pd.isna(raw_t) or pd.isna(raw_p):
                continue
            val_s, val_t, val_p = float(raw_s), float(raw_t), float(raw_p)
            diff_val = val_p - val_t
            rec: dict[str, Any] = {
                "split": split_val,
                "material": mat_val,
                "element": col[: -len("_atomic_percentage")],
                "source_measurement_id": s_id,
                "target_measurement_id": t_id,
                "predicted_measurement_id": p_id,
                "die": int(die),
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
    records: list[dict[str, Any]] = []
    for map_row in session_mapping.itertuples():
        records.extend(
            _extract_session_atomic_records(
                map_row, df_per_die_orig, df_per_die_pred, element_cols, has_recipe
            )
        )
    return pd.DataFrame(records)


def _resolve_material_recipe_groups(
    df_samples: pd.DataFrame, has_recipe: bool
) -> list[tuple[str | None, str | None]]:
    """Determine unique (material, recipe) grouping tuples for aggregation."""
    if has_recipe:
        return list(
            df_samples[["material", "recipe"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
    if df_samples["material"].nunique() > 1:
        return [(m, None) for m in df_samples["material"].unique()]
    return [(None, None)]


def _build_split_element_summary_row(
    split: str,
    mat_val: str | None,
    rcp_val: str | None,
    elem: str,
    el_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build one aggregated atomic percentage summary row for an element."""
    # Compute mean/std metrics across matched samples for this element.
    src_mean, src_std = _mean_std(el_df["source_atomic_percentage"], decimals=3)
    tgt_mean, tgt_std = _mean_std(el_df["target_atomic_percentage"], decimals=3)
    pred_mean, pred_std = _mean_std(
        el_df["predicted_atomic_percentage"], decimals=3
    )
    diff_mean, diff_std = _mean_std(el_df["diff_atomic_percentage"], decimals=3)
    mae, mae_std = _mean_std(el_df["abs_diff_atomic_percentage"], decimals=3)
    base_mae = round(float(el_df["base_abs_diff_atomic_percentage"].mean()), 3)

    # Package group keys and aggregated element metrics into output dict.
    s_rec: dict[str, Any] = {"split": split}
    if mat_val is not None:
        s_rec["material"] = mat_val
    if rcp_val is not None:
        s_rec["recipe"] = rcp_val
    s_rec.update(
        {
            "element": elem,
            "n_samples": len(el_df),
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
    return s_rec


def _filter_by_material_and_recipe(
    sp_df: pd.DataFrame, mat_val: str | None, rcp_val: str | None
) -> pd.DataFrame:
    """Filter a split DataFrame by optional material and recipe labels."""
    grp_df = sp_df
    if mat_val is not None:
        grp_df = grp_df[grp_df["material"] == mat_val]
    if rcp_val is not None:
        grp_df = grp_df[grp_df["recipe"] == rcp_val]
    return grp_df


def _summarize_split_atomic_samples(
    df_samples: pd.DataFrame,
    splits_filter: list[str],
    element_cols: list[str],
    has_recipe: bool,
) -> pd.DataFrame:
    """Aggregate sample-level atomic-% errors by split, group, and element."""
    present_splits = set(df_samples["split"].unique())
    ordered_splits = [s for s in splits_filter if s in present_splits]
    present_elems = set(df_samples["element"].unique())
    suffix_len = len("_atomic_percentage")
    ordered_elements = [
        c[:-suffix_len] for c in element_cols if c[:-suffix_len] in present_elems
    ]
    mr_pairs = _resolve_material_recipe_groups(df_samples, has_recipe)

    summary_records: list[dict[str, Any]] = []
    for split in ordered_splits:
        sp_df = df_samples[df_samples["split"] == split]
        for mat_val, rcp_val in mr_pairs:
            grp_df = _filter_by_material_and_recipe(sp_df, mat_val, rcp_val)
            for elem in ordered_elements:
                el_df = grp_df[grp_df["element"] == elem]
                if not el_df.empty:
                    summary_records.append(
                        _build_split_element_summary_row(
                            split, mat_val, rcp_val, elem, el_df
                        )
                    )
    return pd.DataFrame(summary_records)


def calculate_atomic_percentage_split_statistics(
    data_original: tuple[np.ndarray, np.ndarray, pd.DataFrame],
    data_predicted: tuple[np.ndarray, np.ndarray, pd.DataFrame],
    config: dict[str, Any] | None = None,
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
    data_original : tuple[np.ndarray, np.ndarray, pd.DataFrame]
        Original measured data (ary_intensity, ary_energy, df_meta).
    data_predicted : tuple[np.ndarray, np.ndarray, pd.DataFrame]
        Predicted data (ary_intensity_pred, ary_energy_pred, df_meta_pred).
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'splits' (list[str]): Splits to evaluate (default ['train', 'test']).
        - 'material' (str | None): Target material (default 'NMG').
        - 'rsf_dict' (dict[str, float]): RSF mapping.
        - 'quantification_config' (dict | None): Extra quantification options.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - df_samples: Detailed DataFrame per (split, measurement, die, element).
        - df_summary: Summary DataFrame aggregated by (split, element).
    """
    ary_intensity_orig, ary_energy_orig, df_meta_orig = data_original
    ary_intensity_pred, ary_energy_pred, df_meta_pred = data_predicted
    splits_filter, quant_cfg = _resolve_split_quantification_config(config or {})

    # Compute per-die atomic percentages on original and predicted spectra.
    df_per_die_orig, _ = calculate_atomic_percentages(
        data_original, config=quant_cfg
    )
    df_per_die_pred, _ = calculate_atomic_percentages(
        data_predicted,
        config=dict(quant_cfg, warn_normalization=False),
    )

    session_mapping = _match_split_quantification_sessions(
        df_meta_orig, df_meta_pred, splits_filter
    )
    if session_mapping.empty:
        warnings.warn(
            "No paired sessions found matching requested splits for atomic "
            "percentage statistics."
        )
        return pd.DataFrame(), pd.DataFrame()

    has_recipe = "recipe" in df_per_die_orig.columns
    element_cols = [
        c for c in df_per_die_orig.columns if c.endswith("_atomic_percentage")
    ]
    df_samples = _collect_split_atomic_samples(
        session_mapping, df_per_die_orig, df_per_die_pred, element_cols, has_recipe
    )
    if df_samples.empty:
        return pd.DataFrame(), pd.DataFrame()
    return df_samples, _summarize_split_atomic_samples(
        df_samples, splits_filter, element_cols, has_recipe
    )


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
    has_multi_mat = (
        "material" in work_df.columns and work_df["material"].nunique() > 1
    )
    if has_recipe:
        work_df["element"] = (
            work_df["material"].astype(str)
            + "-"
            + work_df["recipe"].astype(str)
            + " | "
            + work_df["element"].astype(str)
        )
    elif has_multi_mat:
        work_df["element"] = (
            work_df["material"].astype(str)
            + " | "
            + work_df["element"].astype(str)
        )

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
        raise ValueError(
            f"Invalid apply_to={apply_to!r}; choose one of "
            "('both', 'source', 'target')."
        )
    from utility.config_schema import GlobalConfig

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
            "material": str(row["material"]),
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
    session_info = (
        df_filtered[info_cols]
        .drop_duplicates(subset=["measurement_id"])
        .set_index("measurement_id")
    )
    has_recipe = "recipe" in df_raw_die.columns
    merge_keys = (
        ["measurement_id", "material", "recipe", "die"]
        if has_recipe
        else ["measurement_id", "material", "die"]
    )
    element_cols = [
        col for col in df_raw_die.columns if col.endswith("_atomic_percentage")
    ]
    merged = df_raw_die.merge(
        df_den_die, on=merge_keys, suffixes=("_non_denoised", "_denoised")
    )
    has_split = "split" in session_info.columns

    sample_records: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        sample_records.extend(
            _extract_row_denoise_records(
                row, session_info, element_cols, has_recipe, has_split
            )
        )
    return pd.DataFrame(sample_records)


def _summarize_denoise_atomic_samples(df_samples: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sample-level denoise atomic-% differences per region."""
    summary_records: list[dict[str, Any]] = []
    for region_name, grp in df_samples.groupby("region", sort=False):
        raw_mean, raw_std = _mean_std(
            grp["non_denoised_atomic_percentage"], decimals=4
        )
        den_mean, den_std = _mean_std(
            grp["denoised_atomic_percentage"], decimals=4
        )
        diff_mean, diff_std = _mean_std(
            grp["diff_atomic_percentage"], decimals=4
        )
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


def compare_denoised_atomic_percentages(
    data_non_denoised: SpectralDataBundle,
    data_denoised: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare atomic percentages between non-denoised and denoised spectra.

    Calculates Shirley background-subtracted atomic percentages on both raw
    non-denoised and denoised bundles and evaluates sample-level absolute
    errors and regional Mean Absolute Error (MAE).
    """
    cfg = dict(config or {})
    from utility.config_schema import GlobalConfig

    global_defaults = GlobalConfig()
    allowed_tools = _resolve_allowed_comparison_tools(cfg)
    df_meta = data_non_denoised.df_meta
    df_filtered = df_meta[
        df_meta["tool"].astype(str).isin(allowed_tools)
    ].copy()
    if df_filtered.empty:
        raise ValueError(
            f"No spectra found in df_meta for tools {sorted(allowed_tools)}."
        )

    quant_cfg: dict[str, Any] = {
        "material": cfg.get("material", global_defaults.material),
        "rsf_table": cfg.get("rsf_table") or dict(DEFAULT_SCOFIELD_RSF),
    }
    if isinstance(cfg.get("quantification"), dict):
        quant_cfg.update(cfg["quantification"])

    bundle_raw_filt = SpectralDataBundle(
        data_non_denoised.ary_intensity, data_non_denoised.ary_energy, df_filtered
    )
    bundle_den_filt = SpectralDataBundle(
        data_denoised.ary_intensity, data_denoised.ary_energy, df_filtered
    )

    # Quantify raw and denoised bundles and summarize regional differences.
    df_raw_die, _ = calculate_atomic_percentages(
        bundle_raw_filt, config=quant_cfg
    )
    df_den_die, _ = calculate_atomic_percentages(
        bundle_den_filt, config=dict(quant_cfg, warn_normalization=False)
    )
    df_samples = _collect_denoise_atomic_samples(
        df_raw_die, df_den_die, df_filtered
    )
    if df_samples.empty:
        return pd.DataFrame(), pd.DataFrame()
    return df_samples, _summarize_denoise_atomic_samples(df_samples)
