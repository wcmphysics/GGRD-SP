"""Spectral flux and intensity calculation module for GGRD-SP.

Provides unified numerical integration across energy grids and calculates
hierarchical flux and mean intensity metrics across regions, dies, and
measurement sessions.
"""

import warnings
from typing import Any

import numpy as np
import pandas as pd


def trapezoid_integral(
    y: np.ndarray,
    x: np.ndarray,
    axis: int = -1,
) -> float | np.ndarray:
    """Compute trapezoidal numerical integration robustly across NumPy versions.

    Parameters
    ----------
    y : np.ndarray
        Array of values to integrate (e.g. intensity).
    x : np.ndarray
        Array of sample points corresponding to the y values (e.g. energy).
    axis : int, optional
        Axis along which to integrate (default -1).

    Returns
    -------
    float | np.ndarray
        The definite integral computed via the trapezoidal rule.
    """
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if trapz_fn is None:
        raise RuntimeError("NumPy installation provides neither trapezoid nor trapz.")
    y_arr = np.asarray(y)
    x_arr = np.asarray(x)
    if np.all(np.isfinite(y_arr)) and np.all(np.isfinite(x_arr)):
        return trapz_fn(y_arr, x_arr, axis=axis)
    if y_arr.ndim == 1 and x_arr.ndim == 1:
        valid = np.isfinite(y_arr) & np.isfinite(x_arr)
        if int(np.sum(valid)) < 2:
            return 0.0
        return float(trapz_fn(y_arr[valid], x_arr[valid]))
    y_w = np.moveaxis(y_arr, axis, -1)
    x_w = np.moveaxis(x_arr, axis, -1)
    if y_w.shape[-1] < 2:
        return np.zeros(y_w.shape[:-1], dtype=np.float64)
    valid_step = (
        np.isfinite(y_w[..., :-1])
        & np.isfinite(y_w[..., 1:])
        & np.isfinite(x_w[..., :-1])
        & np.isfinite(x_w[..., 1:])
    )
    dx = np.where(valid_step, np.diff(x_w, axis=-1), 0.0)
    y_mid = np.where(valid_step, 0.5 * (y_w[..., :-1] + y_w[..., 1:]), 0.0)
    return np.sum(y_mid * dx, axis=-1)


def integrate_spectral_flux(
    intensity: np.ndarray,
    energy: np.ndarray,
    axis: int = -1,
) -> float | np.ndarray:
    """Calculate absolute integrated spectral flux |∫ I(E) dE| over energy.

    Taking the absolute value guarantees positive flux regardless of whether
    binding energy values are stored in ascending or descending order.

    Parameters
    ----------
    intensity : np.ndarray
        1D or batched array of spectral intensities.
    energy : np.ndarray
        1D or batched array of binding energies.
    axis : int, optional
        Axis along which to integrate (default -1).

    Returns
    -------
    float | np.ndarray
        Absolute integrated spectral flux (scalar float if 1D input).
    """
    val = np.abs(trapezoid_integral(intensity, energy, axis=axis))
    return float(val) if np.ndim(val) == 0 else val


def _validate_flux_inputs(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
) -> None:
    """Validate array row counts and required df_meta columns for flux."""
    if len(ary_intensity) != len(ary_energy):
        raise ValueError(
            "ary_intensity and ary_energy must have same row count, "
            f"got {len(ary_intensity)} vs {len(ary_energy)}."
        )
    required_cols = ["spectrum_index", "measurement_id", "die", "region"]
    missing_cols = [c for c in required_cols if c not in df_meta.columns]
    if missing_cols:
        raise ValueError(
            "df_meta missing required columns for flux calculation: "
            f"{missing_cols}"
        )


def _populate_hierarchical_flux_and_intensity(
    df_res: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
) -> None:
    """Compute regional, die, and measurement intensity/flux columns."""
    indices = df_res["spectrum_index"].astype(int).to_numpy()
    n_total = len(ary_intensity)
    if indices.min() < 0 or indices.max() >= n_total:
        raise ValueError(
            "spectrum_index in df_meta contains out-of-bounds values: "
            f"[{indices.min()}, {indices.max()}] for array length {n_total}."
        )
    is_identity = len(indices) == n_total and np.array_equal(
        indices, np.arange(n_total)
    )
    sub_intensity = ary_intensity if is_identity else ary_intensity[indices]
    sub_energy = ary_energy if is_identity else ary_energy[indices]

    # 1. Mean and relative intensity metrics.
    df_res["mean_intensity_single_region"] = np.nanmean(
        sub_intensity, axis=-1
    ).astype(np.float32)
    # 2. Integrated flux metrics across region, die, and measurement.
    if "net_area" in df_res.columns and df_res["net_area"].notna().all():
        df_res["total_flux_single_region"] = df_res["net_area"].astype(
            np.float32
        )
    else:
        df_res["total_flux_single_region"] = np.asarray(
            integrate_spectral_flux(sub_intensity, sub_energy, axis=-1),
            dtype=np.float32,
        )

    die_grp = df_res.groupby(["measurement_id", "die"], sort=False)
    df_res["mean_intensity_single_die"] = die_grp[
        "mean_intensity_single_region"
    ].transform("mean").astype(np.float32)
    denom_intensity = np.maximum(
        df_res["mean_intensity_single_die"].to_numpy(dtype=np.float32), 1e-12
    )
    df_res["relative_intensity_single_region"] = (
        df_res["mean_intensity_single_region"] / denom_intensity
    ).astype(np.float32)
    df_res["mean_flux_across_regions_single_die"] = die_grp[
        "total_flux_single_region"
    ].transform("mean").astype(np.float32)
    df_res["total_flux_single_die"] = die_grp[
        "total_flux_single_region"
    ].transform("sum").astype(np.float32)
    die_summary = df_res.drop_duplicates(subset=["measurement_id", "die"])
    meas_grp = die_summary.groupby("measurement_id")["total_flux_single_die"]
    df_res["mean_flux_across_dies_single_measurement"] = (
        df_res["measurement_id"].map(meas_grp.mean()).astype(np.float32)
    )
    df_res["total_flux_single_measurement"] = (
        df_res["measurement_id"].map(meas_grp.sum()).astype(np.float32)
    )


def _apply_optional_die_flux_standardization(
    df_res: pd.DataFrame, cfg: dict[str, Any]
) -> None:
    """Optionally standardize total_flux_single_die using fit_split or train."""
    if not bool(cfg.get("standardize_die_flux", True)):
        return
    fit_split = cfg.get("fit_split")
    if fit_split is not None:
        if "split" not in df_res.columns:
            raise KeyError(
                "df_meta must contain 'split' column to compute "
                "'total_flux_single_die_standardized'. Please run "
                "split_measurement_sessions before standardizing die flux."
            )
        if not (df_res["split"] == fit_split).any():
            avail = list(df_res["split"].dropna().unique())
            raise ValueError(
                f"Specified fit_split '{fit_split}' was not found in "
                f"df_meta['split']. Available splits: {avail}."
            )
        _standardize_die_flux_in_place(df_res, str(fit_split))
        return
    if "split" in df_res.columns and (df_res["split"] == "train").any():
        _standardize_die_flux_in_place(df_res, "train")
    else:
        df_res["total_flux_single_die_standardized"] = pd.Series(
            np.nan, index=df_res.index, dtype=np.float32
        )


def _calculate_flux_and_intensity_in_place(
    df_res: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Populate flux and intensity columns directly on caller-owned df_res."""
    _validate_flux_inputs(ary_intensity, ary_energy, df_res)
    appended_cols = [
        "mean_intensity_single_region",
        "mean_intensity_single_die",
        "relative_intensity_single_region",
        "total_flux_single_region",
        "mean_flux_across_regions_single_die",
        "total_flux_single_die",
        "mean_flux_across_dies_single_measurement",
        "total_flux_single_measurement",
        "total_flux_single_die_standardized",
    ]
    if df_res.empty:
        for col in appended_cols:
            df_res[col] = pd.Series(dtype=np.float32)
        return df_res

    _populate_hierarchical_flux_and_intensity(df_res, ary_intensity, ary_energy)
    _apply_optional_die_flux_standardization(df_res, config or {})
    return df_res


def calculate_flux_and_intensity(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    copy: bool = True,
) -> pd.DataFrame:
    """Compute hierarchical spectral fluxes and mean intensities.

    Computes integrated flux and mean intensity metrics on raw spectra and
    appends nine columns to df_meta:
    1. 'mean_intensity_single_region': arithmetic mean intensity of that region.
    2. 'mean_intensity_single_die': mean intensity across regions for that die.
    3. 'relative_intensity_single_region': ratio of regional to
       die mean intensity.
    4. 'total_flux_single_region': flux of a region of a die from a measurement.
    5. 'mean_flux_across_regions_single_die': average regional flux
       among regions.
    6. 'total_flux_single_die': total sum of regional flux across that die.
    7. 'mean_flux_across_dies_single_measurement': average die flux in session.
    8. 'total_flux_single_measurement': total sum of die flux in that session.
    9. 'total_flux_single_die_standardized': z-score standardized die flux.

    Parameters
    ----------
    ary_intensity : np.ndarray
        2D array of measured spectral intensities of shape (N_total, N_points).
    ary_energy : np.ndarray
        2D array of binding energies of shape (N_total, N_points).
    df_meta : pd.DataFrame
        Metadata DataFrame containing 'spectrum_index', 'measurement_id',
        'die', and 'region'.
    config : dict[str, Any] | None, optional
        Optional configuration dictionary:
        - 'fit_split' (str | None): Split name (e.g. 'train') to compute mean
          and std of total_flux_single_die for z-score standardization.
          Default is None.

    Returns
    -------
    pd.DataFrame
        New copy of df_meta with the 9 appended flux and intensity columns.

    Raises
    ------
    KeyError
        If fit_split is specified but 'split' column is missing from df_meta.
    ValueError
        If inputs have mismatched lengths, out-of-bounds indices, missing
        required columns, or specified fit_split is not found.
    """
    return _calculate_flux_and_intensity_in_place(
        df_meta.copy() if copy else df_meta,
        ary_intensity,
        ary_energy,
        config=config,
    )


def _standardize_feature_per_tool(
    df_res: pd.DataFrame,
    source_column: str,
    target_column: str,
    dedup_subset: list[str],
    fit_split: str,
    unit_label: str,
    is_datetime: bool = False,
    parsed_times: pd.Series | None = None,
) -> None:
    """Standardize a numeric or datetime feature per tool using fit_split."""
    has_tool = "tool" in df_res.columns
    tools = (
        sorted(df_res["tool"].dropna().unique())
        if has_tool
        else [None]
    )
    df_res[target_column] = np.float32(0.0)
    all_ts = (
        parsed_times
        if parsed_times is not None
        else (pd.to_datetime(df_res[source_column]) if is_datetime else None)
    )

    for tool_val in tools:
        tool_mask = (
            df_res["tool"] == tool_val
            if tool_val is not None
            else pd.Series(True, index=df_res.index)
        )
        sub_df = df_res[tool_mask]
        fit_items = sub_df.drop_duplicates(subset=dedup_subset)
        fit_items = fit_items[fit_items["split"] == fit_split]
        if fit_items.empty:
            continue

        if is_datetime:
            assert all_ts is not None
            fit_ts = all_ts.loc[fit_items.index]
            mean_val = fit_ts.mean()
            fit_diff = (fit_ts - mean_val).dt.total_seconds().to_numpy(dtype=np.float64)
            all_diff = (
                (all_ts.loc[sub_df.index] - mean_val)
                .dt.total_seconds()
                .to_numpy(dtype=np.float64)
            )
            std_val = float(np.std(fit_diff))
            values_to_scale = all_diff
            feature_name = "measurement time differences"
        else:
            fit_vals = fit_items[source_column].to_numpy(dtype=np.float64)
            mean_val = float(np.mean(fit_vals))
            std_val = float(np.std(fit_vals))
            values_to_scale = (sub_df[source_column] - mean_val).to_numpy(dtype=np.float64)
            feature_name = source_column

        tool_str = f" for tool '{tool_val}'" if tool_val is not None else ""
        if std_val == 0.0:
            warnings.warn(
                f"Standard deviation of {feature_name} across '{fit_split}' "
                f"{unit_label}{tool_str} is 0.0; setting {target_column} to 0.0.",
                stacklevel=2,
            )
            df_res.loc[tool_mask, target_column] = np.float32(0.0)
        else:
            df_res.loc[tool_mask, target_column] = pd.Series(
                (values_to_scale / std_val).astype(np.float32),
                index=sub_df.index,
            )


def _standardize_die_flux_in_place(
    df_res: pd.DataFrame,
    fit_split: str,
) -> None:
    """Standardize total_flux_single_die per tool using fit_split dies."""
    _standardize_feature_per_tool(
        df_res,
        source_column="total_flux_single_die",
        target_column="total_flux_single_die_standardized",
        dedup_subset=["measurement_id", "die"],
        fit_split=fit_split,
        unit_label="dies",
        is_datetime=False,
    )


def _validate_time_standardization_inputs(
    df_res: pd.DataFrame, fit_split: str
) -> pd.Series:
    """Validate split column, fit_split presence, and parseable timestamps."""
    if "split" not in df_res.columns:
        raise KeyError(
            "df_meta must contain 'split' column to compute "
            "'time_standardized'. Please run split_measurement_sessions before "
            "standardizing measurement time."
        )
    if not (df_res["split"] == fit_split).any():
        avail = list(df_res["split"].dropna().unique())
        raise ValueError(
            f"Specified fit_split '{fit_split}' was not found in "
            f"df_meta['split']. Available splits: {avail}."
        )
    if df_res["measurement_id"].isna().any() or df_res["time"].isna().any():
        raise ValueError(
            "Columns 'measurement_id' and 'time' in df_meta must not contain "
            "null values when computing time_standardized."
        )
    try:
        return pd.to_datetime(df_res["time"])
    except (ValueError, TypeError) as err:
        raise ValueError(
            f"Failed to parse timestamps in df_meta['time']: {err}"
        ) from err


def _calculate_standardized_time_in_place(
    df_res: pd.DataFrame, config: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Standardize measurement time directly on caller-owned df_res."""
    missing_cols = [
        c for c in ("measurement_id", "time") if c not in df_res.columns
    ]
    if missing_cols:
        raise ValueError(
            "df_meta missing required columns for time standardization: "
            f"{missing_cols}"
        )
    if df_res.empty:
        df_res["time_standardized"] = pd.Series(dtype=np.float32)
        return df_res
    fit_split = (config or {}).get("fit_split", "train")
    parsed_times = _validate_time_standardization_inputs(df_res, fit_split)
    _standardize_feature_per_tool(
        df_res,
        source_column="time",
        target_column="time_standardized",
        dedup_subset=["measurement_id"],
        fit_split=fit_split,
        unit_label="sessions",
        is_datetime=True,
        parsed_times=parsed_times,
    )
    return df_res


def calculate_standardized_time(
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Standardize measurement time across unique measurement sessions.

    Parameters
    ----------
    df_meta : pd.DataFrame
        Metadata DataFrame containing 'measurement_id' and 'time'.
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'fit_split' (str): Split name (e.g. 'train') to compute mean
          and std on. Default is 'train'.

    Returns
    -------
    pd.DataFrame
        New copy of df_meta with appended 'time_standardized' column.

    Raises
    ------
    KeyError
        If 'split' column is missing from df_meta.
    ValueError
        If required columns are missing, fit_split is not found, or timestamps
        are null/invalid.
    """
    return _calculate_standardized_time_in_place(df_meta.copy(), config=config)


def _standardize_metadata_features_in_place(
    df_res: pd.DataFrame, config: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Standardize time and die-flux features directly on df_res."""
    if df_res.empty:
        return df_res
    if "split" not in df_res.columns:
        raise KeyError(
            "df_meta must contain 'split' column to standardize metadata features. "
            "Please run split_measurement_sessions before standardizing metadata features."
        )
    fit_split = (config or {}).get("fit_split", "train")
    if not (df_res["split"] == fit_split).any():
        raise ValueError(
            f"Specified fit_split '{fit_split}' was not found in df_meta['split']. "
            f"Available splits: {list(df_res['split'].dropna().unique())}."
        )
    if "time" in df_res.columns:
        _calculate_standardized_time_in_place(
            df_res, config={"fit_split": fit_split}
        )
    if {"total_flux_single_die", "die", "measurement_id"}.issubset(
        df_res.columns
    ):
        _standardize_die_flux_in_place(df_res, str(fit_split))
    return df_res


def standardize_metadata_features(
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    copy: bool = True,
) -> pd.DataFrame:
    """Standardize metadata features ('time_standardized' and
    'total_flux_single_die_standardized') on train split without data leakage.

    Parameters
    ----------
    df_meta : pd.DataFrame
        Metadata DataFrame containing 'measurement_id', 'die', and optionally
        'time', 'total_flux_single_die', and 'split'.
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'fit_split' (str): Split name (e.g. 'train') to compute mean
          and std on. Default is 'train'.

    Returns
    -------
    pd.DataFrame
        New copy of df_meta with standardized 'time_standardized' and
        'total_flux_single_die_standardized' columns.

    Raises
    ------
    KeyError
        If 'split' column is missing from df_meta.
    ValueError
        If fit_split is not found in df_meta['split'].
    """
    return _standardize_metadata_features_in_place(
        df_meta.copy() if copy else df_meta, config=config
    )


def _read_existing_die_total_flux(
    df_meta: pd.DataFrame,
) -> dict[tuple[str, int], float]:
    """Read and validate precomputed total_flux_single_die values."""
    sub = df_meta.drop_duplicates(subset=["measurement_id", "die"])
    flux_map: dict[tuple[str, int], float] = {}
    invalid_rows: list[tuple[str, int]] = []
    for r in sub.itertuples():
        key = (str(r.measurement_id), int(r.die))
        val = r.total_flux_single_die
        if pd.isna(val) or not np.isfinite(float(val)):
            invalid_rows.append(key)
        else:
            flux_map[key] = float(val)
    if invalid_rows:
        raise ValueError(
            "df_meta contains invalid or NaN 'total_flux_single_die' "
            f"values for {len(invalid_rows)} (measurement_id, die) "
            f"pairs: {invalid_rows[:5]}. All rows must have valid "
            "numerical total_flux_single_die if the column is present."
        )
    return flux_map


def compute_die_total_flux(
    df_meta: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray | None = None,
) -> dict[tuple[str, int], float]:
    """Calculate total integrated spectral flux for (measurement_id, die).

    If 'total_flux_single_die' is already present in df_meta, it is
    retrieved directly. Otherwise, fluxes are computed by numerical
    integration across regional spectra.

    Parameters
    ----------
    df_meta : pd.DataFrame
        Metadata DataFrame containing 'measurement_id', 'die', and
        'spectrum_index'.
    ary_intensity : np.ndarray
        2D intensity array of shape (N_total, N_points).
    ary_energy : np.ndarray | None, optional
        2D binding energy array of shape (N_total, N_points). If provided,
        integrates over eV.

    Returns
    -------
    dict[tuple[str, int], float]
        Dictionary mapping (measurement_id, die) to total integrated flux.
    """
    if (
        "total_flux_single_die" in df_meta.columns
        and not df_meta["total_flux_single_die"].isna().all()
    ):
        return _read_existing_die_total_flux(df_meta)

    valid_mask = (df_meta["spectrum_index"] >= 0) & (
        df_meta["spectrum_index"] < len(ary_intensity)
    )
    sub_df = df_meta[valid_mask]
    if sub_df.empty:
        return {
            (str(m), int(d)): 1e-4
            for m, d in df_meta[["measurement_id", "die"]]
            .drop_duplicates()
            .itertuples(index=False)
        }

    idx = sub_df["spectrum_index"].to_numpy(dtype=int)
    if ary_energy is not None and len(ary_energy) > int(idx.max()):
        areas = np.asarray(
            integrate_spectral_flux(ary_intensity[idx], ary_energy[idx], axis=-1),
            dtype=np.float64,
        )
    else:
        areas = np.nansum(ary_intensity[idx], axis=1, dtype=np.float64)

    grouped = (
        sub_df.assign(_area=areas)
        .groupby(["measurement_id", "die"], sort=False)["_area"]
        .sum()
    )
    return {(str(m), int(d)): float(val) for (m, d), val in grouped.items()}
