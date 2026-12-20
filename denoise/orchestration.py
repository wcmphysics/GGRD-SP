"""Orchestration for spectral noise analysis, denoising, and quantification."""

import copy
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from denoise.common import (
    _SNR_DEFINITIONS,
    _VALID_APPLY_TO,
    _VALID_METHODS,
    _select_denoise_rows,
    _select_spectra,
    resolve_allowed_denoise_tools,
)
from denoise.fourier import (
    _resolve_fourier_config,
    denoise_batch_fourier,
    get_default_fourier_config,
)
from denoise.gp import (
    _resolve_gp_config,
    denoise_batch_gp,
    get_default_gp_denoise_config,
)
from denoise.savgol import (
    _resolve_savgol_config,
    denoise_batch_savgol,
    get_default_savgol_config,
)
from denoise.wavelet import (
    _resolve_wavelet_config,
    denoise_batch_wavelet,
    get_default_wavelet_config,
)
from utility.quantification import (
    DEFAULT_SCOFIELD_RSF,
    _mean_std,
    calculate_atomic_percentages,
)

_BATCH_DENOISE_REGISTRY = {
    "savgol": denoise_batch_savgol,
    "wavelet": denoise_batch_wavelet,
    "fourier": denoise_batch_fourier,
    "gp": denoise_batch_gp,
}

_METHOD_RESOLVERS = {
    "savgol": _resolve_savgol_config,
    "wavelet": _resolve_wavelet_config,
    "fourier": _resolve_fourier_config,
    "gp": _resolve_gp_config,
}

_NEW_META_COLUMNS: tuple[str, ...] = (
    "noise_analysis_index",
    "gp_noise_sigma",
    "gp_snr",
    "gp_lengthscale",
)


def get_default_noise_analysis_config() -> dict[str, Any]:
    """Return default configuration for ``perform_spectral_noise_analysis``.

    Returns
    -------
    dict[str, Any]
        Default noise analysis configuration dictionary supporting GP and
        deterministic filtering methods ('gp', 'savgol', 'wavelet', 'fourier').
    """
    gp_defaults = get_default_gp_denoise_config()
    return {
        "method": "gp",
        "splits": None,
        "dies": None,
        "regions": None,
        "unpaired_split": None,
        **gp_defaults,
        "savgol": get_default_savgol_config(),
        "wavelet": get_default_wavelet_config(),
        "fourier": get_default_fourier_config(),
    }


def _validate_known_config_keys(
    user_cfg: dict[str, Any], valid_keys: dict[str, Any], label: str
) -> None:
    """Raise ValueError if user_cfg contains keys outside valid_keys."""
    for key in user_cfg:
        if key not in valid_keys:
            raise ValueError(
                f"Unknown {label} config key '{key}'. "
                f"Valid keys: {sorted(valid_keys)}"
            )


def _validate_non_empty_filters(user_cfg: dict[str, Any]) -> None:
    """Ensure splits/dies/regions filters are None or non-empty lists."""
    for key in ("splits", "dies", "regions"):
        val = user_cfg.get(key)
        if val is not None and (isinstance(val, str) or len(val) == 0):
            raise ValueError(
                f"'{key}' must be None or a non-empty list, got {val!r}."
            )


def _resolve_noise_analysis_config(
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate and merge user noise analysis config over defaults."""
    if config is not None and config.get("_resolved"):
        return config
    cfg = get_default_noise_analysis_config()
    user_cfg = copy.deepcopy(config or {})
    _validate_known_config_keys(user_cfg, cfg, "noise analysis")
    _validate_non_empty_filters(user_cfg)

    method = str(user_cfg.get("method", cfg["method"])).lower()
    if method not in _VALID_METHODS:
        raise ValueError(
            f"Invalid noise analysis method={method!r}; "
            f"choose one of {_VALID_METHODS}."
        )
    for sub_method in ("savgol", "wavelet", "fourier"):
        if sub_method in user_cfg:
            sub_dict = user_cfg.pop(sub_method)
            if not isinstance(sub_dict, dict):
                raise ValueError(
                    f"'{sub_method}' config must be a dict, got {sub_dict!r}."
                )
            cfg[sub_method] = _METHOD_RESOLVERS[sub_method](sub_dict)

    cfg.update(_resolve_gp_config(user_cfg))
    cfg["method"] = method
    cfg["_resolved"] = True
    return cfg


def _init_worker() -> None:
    """Limit torch to one thread in worker processes."""
    torch.set_num_threads(1)


def _analyse_chunk_by_method(
    energies: np.ndarray,
    intensities: np.ndarray,
    metas: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch a chunk of spectra to the configured noise analysis method."""
    method = cfg["method"]
    runner = _BATCH_DENOISE_REGISTRY[method]
    if method == "gp":
        return runner(energies, intensities, metas, cfg)
    sub_cfg = dict(cfg.get(method, {}))
    sub_cfg.pop("_resolved", None)
    sub_cfg.setdefault("snr_definition", cfg["snr_definition"])
    sub_cfg.setdefault("confidence_z", cfg["confidence_z"])
    return runner(energies, intensities, metas, sub_cfg)


def _build_noise_chunks(
    n_rows: int, batch_size: int, workers: int
) -> list[tuple[int, int]]:
    """Compute (start, stop) chunk ranges for noise analysis dispatch."""
    if batch_size > 1:
        chunk_size = batch_size
    elif workers > 1:
        chunk_size = math.ceil(n_rows / (workers * 4))
    else:
        chunk_size = 1
    return [
        (start, min(start + chunk_size, n_rows))
        for start in range(0, n_rows, chunk_size)
    ]


def _execute_noise_analysis_chunks(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    selected: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run noise analysis chunks sequentially or with a process pool."""
    spectrum_indices = selected["spectrum_index"].to_numpy()
    n_rows, n_points = len(selected), ary_intensity.shape[1]
    ary_signal = np.empty((n_rows, n_points), dtype=np.float64)
    ary_noise = np.empty((n_rows, n_points), dtype=np.float64)
    summary = np.empty((n_rows, 3), dtype=np.float64)
    metas = selected.to_dict("records")
    workers = cfg["num_workers"]
    chunks = _build_noise_chunks(n_rows, cfg["batch_size"], workers)

    def chunk_args(start: int, stop: int) -> tuple[Any, ...]:
        rows = spectrum_indices[start:stop]
        return ary_energy[rows], ary_intensity[rows], metas[start:stop], cfg

    # Execute chunks across worker processes when num_workers > 1.
    desc = f"{cfg['method'].upper()} noise analysis"
    with tqdm(total=n_rows, desc=desc, disable=not cfg["show_progress"]) as bar:
        if workers <= 1:
            for start, stop in chunks:
                res = _analyse_chunk_by_method(*chunk_args(start, stop))
                ary_signal[start:stop], ary_noise[start:stop], summary[start:stop] = res
                bar.update(stop - start)
            return ary_signal, ary_noise, summary
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker
        ) as pool:
            futures = {
                pool.submit(_analyse_chunk_by_method, *chunk_args(*c)): c
                for c in chunks
            }
            try:
                for future in as_completed(futures):
                    start, stop = futures[future]
                    res = future.result()
                    ary_signal[start:stop], ary_noise[start:stop], summary[start:stop] = res
                    bar.update(stop - start)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    return ary_signal, ary_noise, summary


def perform_spectral_noise_analysis(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Estimate noise and SNR of regional spectra using configured technique.

    Parameters
    ----------
    ary_intensity, ary_energy : np.ndarray
        Canonical 2D arrays, one regional spectrum per row.
    df_meta : pd.DataFrame
        Canonical meta data (needs ``spectrum_index``, ``die``, ``region`` and
        normally ``split``). It is not modified.
    config : dict[str, Any] | None
        See ``get_default_noise_analysis_config``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, pd.DataFrame]
        ``ary_spec_analysis_signal``, ``ary_spec_analysis_noise``, both of
        shape (n_analysed, N_points), and a copy of ``df_meta`` with columns
        ``noise_analysis_index``, ``gp_noise_sigma``, ``gp_snr`` and
        ``gp_lengthscale``.
    """
    cfg = _resolve_noise_analysis_config(config)
    if ary_intensity.shape != ary_energy.shape or ary_intensity.ndim != 2:
        raise ValueError(
            f"ary_intensity {ary_intensity.shape} and ary_energy "
            f"{ary_energy.shape} must be 2D arrays of the same shape."
        )
    selected = _select_spectra(df_meta, cfg)
    spectrum_indices = selected["spectrum_index"].to_numpy()
    if (
        spectrum_indices.min() < 0
        or spectrum_indices.max() >= ary_intensity.shape[0]
    ):
        raise ValueError(
            f"spectrum_index range [{spectrum_indices.min()}, "
            f"{spectrum_indices.max()}] is outside the arrays "
            f"({ary_intensity.shape[0]} rows)."
        )

    ary_signal, ary_noise, summary = _execute_noise_analysis_chunks(
        ary_intensity, ary_energy, selected, cfg
    )
    df_out = df_meta.copy()
    df_out["noise_analysis_index"] = pd.array(
        [pd.NA] * len(df_out), dtype="Int64"
    )
    for column in _NEW_META_COLUMNS[1:]:
        df_out[column] = np.nan
    df_out.loc[selected.index, "noise_analysis_index"] = np.arange(len(selected))
    for column, values in zip(_NEW_META_COLUMNS[1:], summary.T):
        df_out.loc[selected.index, column] = values
    return ary_signal, ary_noise, df_out


def get_default_denoise_config() -> dict[str, Any]:
    """Return default configuration for ``denoise_regional_spectra``.

    Returns
    -------
    dict[str, Any]
        Default denoising configuration dictionary:
        - 'apply_denoise': Whether downstream pipeline uses denoised data
          (default False).
        - 'method': Default denoising technique ('savgol', 'wavelet',
          'fourier', or 'gp'; default 'savgol').
        - 'regions': Regions to denoise (default ['Cl2p', 'Ti2p']).
        - 'apply_to': Tool scope ('both', 'source', or 'target';
          default 'both').
        - 'source_tool': Source tool name (default 'J4').
        - 'target_tool': Target tool name (default 'J5').
        - 'material': Material name for quantification (default 'NMG').
        - 'rsf_table': Relative sensitivity factors dictionary.
        - 'snr_definition': 'range' or 'std' (default 'range').
        - 'confidence_z': Confidence band multiplier (default 1.96).
        - 'savgol': Default Savitzky-Golay parameters.
        - 'wavelet': Default Wavelet shrinkage parameters.
        - 'fourier': Default Fourier/Butterworth low-pass parameters.
        - 'gp': Default Gaussian Process parameters.
        - 'region_configs': Optional per-region override dictionary.
    """
    from utility.config_schema import DenoiseConfig, GlobalConfig

    global_defaults = GlobalConfig()
    denoise_defaults = DenoiseConfig()
    return {
        "apply_denoise": global_defaults.apply_denoise,
        "method": denoise_defaults.method,
        "regions": list(denoise_defaults.regions),
        "apply_to": denoise_defaults.apply_to,
        "source_tool": global_defaults.source_tool,
        "target_tool": global_defaults.target_tool,
        "material": global_defaults.material,
        "rsf_table": dict(DEFAULT_SCOFIELD_RSF),
        "snr_definition": denoise_defaults.savgol.snr_definition,
        "confidence_z": denoise_defaults.savgol.confidence_z,
        "savgol": get_default_savgol_config(),
        "wavelet": get_default_wavelet_config(),
        "fourier": get_default_fourier_config(),
        "denoise_comparison": {},
        "gp": get_default_gp_denoise_config(),
        "region_configs": {},
        "quantification": None,
    }


def _validate_denoise_top_level_flags(
    user_cfg: dict[str, Any], cfg: dict[str, Any]
) -> tuple[str, str]:
    """Validate apply_denoise, method, apply_to, and snr_definition keys."""
    if not isinstance(user_cfg.get("apply_denoise", False), bool):
        raise ValueError(
            "apply_denoise must be a boolean, "
            f"got {user_cfg.get('apply_denoise')!r}."
        )
    method = str(user_cfg.get("method", cfg["method"])).lower()
    if method not in _VALID_METHODS:
        raise ValueError(
            f"Invalid denoise method={method!r}; choose one of {_VALID_METHODS}."
        )
    apply_to = str(user_cfg.get("apply_to", cfg["apply_to"])).lower()
    if apply_to not in _VALID_APPLY_TO:
        raise ValueError(
            f"Invalid apply_to={apply_to!r}; choose one of {_VALID_APPLY_TO}."
        )
    snr_def = str(user_cfg.get("snr_definition", cfg["snr_definition"]))
    if snr_def not in _SNR_DEFINITIONS:
        raise ValueError(
            f"Invalid snr_definition={snr_def!r}; "
            f"choose one of {_SNR_DEFINITIONS}."
        )
    return method, apply_to


def _resolve_denoise_subconfigs(
    user_cfg: dict[str, Any], cfg: dict[str, Any]
) -> None:
    """Resolve method-specific sub-configs inheriting shared SNR settings."""
    for sub_name, resolver in _METHOD_RESOLVERS.items():
        sub_val = user_cfg.pop(sub_name, None)
        if sub_val is not None and not isinstance(sub_val, dict):
            raise ValueError(
                f"'{sub_name}' config must be a dict, got {sub_val!r}."
            )
        merged_sub = dict(sub_val) if sub_val is not None else {}
        for shared_key in ("snr_definition", "confidence_z"):
            if shared_key in user_cfg and shared_key not in merged_sub:
                merged_sub[shared_key] = user_cfg[shared_key]
        if merged_sub:
            cfg[sub_name] = resolver(merged_sub)


def _resolve_denoise_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and merge user denoising configuration over defaults."""
    if config is not None and config.get("_resolved"):
        return config
    cfg = get_default_denoise_config()
    user_cfg = copy.deepcopy(config or {})
    _validate_known_config_keys(user_cfg, cfg, "denoise")
    method, apply_to = _validate_denoise_top_level_flags(user_cfg, cfg)
    _resolve_denoise_subconfigs(user_cfg, cfg)

    region_configs = user_cfg.pop("region_configs", None)
    if region_configs is not None:
        if not isinstance(region_configs, dict):
            raise ValueError(
                f"'region_configs' must be a dict, got {region_configs!r}."
            )
        cfg["region_configs"] = region_configs

    cfg.update(user_cfg)
    cfg["method"] = method
    cfg["apply_to"] = apply_to
    cfg["_resolved"] = True
    return cfg


def _merge_region_method_override(
    base_method_cfg: dict[str, Any],
    override: dict[str, Any],
    method: str,
    region: str,
) -> None:
    """Merge per-region override dict into base_method_cfg (GP-aware)."""
    if not isinstance(override, dict):
        raise ValueError(
            f"region_configs[{region!r}][{method!r}] must be a dict."
        )
    if method != "gp":
        base_method_cfg.update(override)
        return
    for nested in ("kernel", "training"):
        if nested in override:
            base_method_cfg[nested] = {
                **base_method_cfg.get(nested, {}),
                **override[nested],
            }
    for k, v in override.items():
        if k not in ("kernel", "training"):
            base_method_cfg[k] = v


def _resolve_region_denoise_spec(
    region: str,
    cfg: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Resolve the active method and method config for a specific region."""
    reg_override = (cfg.get("region_configs") or {}).get(region) or {}
    if not isinstance(reg_override, dict):
        raise ValueError(
            f"region_configs[{region!r}] must be a dict, got {reg_override!r}."
        )
    allowed_reg_keys = {"method", "savgol", "wavelet", "fourier", "gp"}
    extra_reg_keys = set(reg_override) - allowed_reg_keys
    if extra_reg_keys:
        raise ValueError(
            f"Unknown keys {sorted(extra_reg_keys)} in "
            f"region_configs[{region!r}]. Allowed: {sorted(allowed_reg_keys)}."
        )
    method = str(reg_override.get("method", cfg["method"])).lower()
    if method not in _VALID_METHODS:
        raise ValueError(
            f"Invalid method={method!r} for region {region!r}; "
            f"choose one of {_VALID_METHODS}."
        )
    base_method_cfg = copy.deepcopy(cfg[method])
    base_method_cfg.pop("_resolved", None)
    if method in reg_override:
        _merge_region_method_override(
            base_method_cfg, reg_override[method], method, region
        )
    base_method_cfg.setdefault("snr_definition", cfg["snr_definition"])
    base_method_cfg.setdefault("confidence_z", cfg["confidence_z"])
    return method, _METHOD_RESOLVERS[method](base_method_cfg)


def _denoise_single_region_group(
    region_name: str,
    df_region: pd.DataFrame,
    ary_energy: np.ndarray,
    ary_intensity_raw: np.ndarray,
    ary_intensity_out: np.ndarray,
    cfg: dict[str, Any],
) -> None:
    """Denoise one region group into ary_intensity_out (chunking large GP)."""
    method, method_cfg = _resolve_region_denoise_spec(region_name, cfg)
    reg_indices = df_region["spectrum_index"].to_numpy(dtype=int)
    reg_metas = df_region.to_dict("records")
    runner = _BATCH_DENOISE_REGISTRY[method]
    batch_sz = int(method_cfg.get("batch_size", 0)) if method == "gp" else 0
    step = batch_sz if (batch_sz > 0 and len(reg_indices) > batch_sz) else len(reg_indices)
    for start in range(0, len(reg_indices), step):
        sl = slice(start, start + step)
        chunk_idx = reg_indices[sl]
        denoised_chunk, _, _ = runner(
            ary_energy[chunk_idx],
            ary_intensity_raw[chunk_idx],
            reg_metas[sl],
            method_cfg,
        )
        ary_intensity_out[chunk_idx] = denoised_chunk.astype(
            ary_intensity_out.dtype
        )


def denoise_regional_spectra(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Denoise configured regional spectra and return active and raw copies.

    Deep-copies ``ary_intensity`` before updating so the original non-denoised
    spectra remain intact for downstream comparison and visualization.

    Parameters
    ----------
    ary_intensity : np.ndarray
        2D array of measured regional intensities of shape (N_total, N_points).
    ary_energy : np.ndarray
        2D array of binding energies in eV of shape (N_total, N_points).
    df_meta : pd.DataFrame
        Metadata DataFrame containing 'spectrum_index', 'tool', 'die', and
        'region'.
    config : dict[str, Any] | None, optional
        Denoising configuration dictionary (see get_default_denoise_config).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Tuple of:
        - ary_intensity_active: Updated denoised array if apply_denoise is True,
          otherwise a copy of the non-denoised array.
        - ary_intensity_non_denoised: Deep copy of original non-denoised array.
        - ary_intensity_denoised: Array with configured regions denoised and
          all other spectra unchanged.
    """
    # Resolve and validate denoising configuration and input array shapes.
    cfg = _resolve_denoise_config(config)
    if ary_intensity.shape != ary_energy.shape or ary_intensity.ndim != 2:
        raise ValueError(
            f"ary_intensity {ary_intensity.shape} and ary_energy "
            f"{ary_energy.shape} must be 2D arrays of the same shape."
        )

    ary_intensity_non_denoised = copy.deepcopy(ary_intensity)
    ary_intensity_denoised = copy.deepcopy(ary_intensity)
    selected = _select_denoise_rows(df_meta, cfg)
    if selected.empty:
        return (
            copy.deepcopy(ary_intensity_non_denoised),
            ary_intensity_non_denoised,
            ary_intensity_denoised,
        )

    spectrum_indices = selected["spectrum_index"].to_numpy()
    if (
        spectrum_indices.min() < 0
        or spectrum_indices.max() >= ary_intensity.shape[0]
    ):
        raise ValueError(
            f"spectrum_index range [{spectrum_indices.min()}, "
            f"{spectrum_indices.max()}] is outside the arrays "
            f"({ary_intensity.shape[0]} rows)."
        )

    # Denoise each selected region group and return active/raw/denoised copies.
    for region_name, df_region in selected.groupby("region", sort=False):
        _denoise_single_region_group(
            str(region_name),
            df_region,
            ary_energy,
            ary_intensity_non_denoised,
            ary_intensity_denoised,
            cfg,
        )

    ary_intensity_active = copy.deepcopy(
        ary_intensity_denoised if cfg["apply_denoise"] else ary_intensity_non_denoised
    )
    return (
        ary_intensity_active,
        ary_intensity_non_denoised,
        ary_intensity_denoised,
    )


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


def compare_denoised_atomic_percentages(
    ary_energy: np.ndarray,
    intensity_pair: tuple[np.ndarray, np.ndarray],
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare atomic percentages between non-denoised and denoised spectra.

    Calculates Shirley background-subtracted atomic percentages on both raw
    non-denoised and denoised intensity arrays and evaluates sample-level
    absolute errors and regional Mean Absolute Error (MAE).

    Parameters
    ----------
    ary_energy : np.ndarray
        2D array of binding energies in eV of shape (N_total, N_points).
    intensity_pair : tuple[np.ndarray, np.ndarray]
        Tuple of (ary_intensity_non_denoised, ary_intensity_denoised).
    df_meta : pd.DataFrame
        Metadata DataFrame describing all spectra.
    config : dict[str, Any] | None, optional
        Denoising / quantification configuration dictionary.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - df_samples: Per-(measurement_id, die, region) comparison records with
          'non_denoised_atomic_percentage', 'denoised_atomic_percentage',
          'diff_atomic_percentage', and 'abs_diff_atomic_percentage'.
        - df_summary: Per-region summary table with mean and std of MAE.
    """
    # Validate input pair and filter metadata rows for configured tool scope.
    if not (isinstance(intensity_pair, tuple) and len(intensity_pair) == 2):
        raise ValueError(
            "intensity_pair must be a 2-tuple of "
            "(ary_intensity_non_denoised, ary_intensity_denoised)."
        )
    ary_non_denoised, ary_denoised = intensity_pair
    cfg = dict(config or {})
    from utility.config_schema import GlobalConfig

    global_defaults = GlobalConfig()
    allowed_tools = resolve_allowed_denoise_tools(cfg)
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

    # Quantify raw and denoised arrays and summarize regional differences.
    df_raw_die, _ = calculate_atomic_percentages(
        ary_energy, ary_non_denoised, df_filtered, config=quant_cfg
    )
    df_den_die, _ = calculate_atomic_percentages(
        ary_energy,
        ary_denoised,
        df_filtered,
        config=dict(quant_cfg, warn_normalization=False),
    )
    df_samples = _collect_denoise_atomic_samples(
        df_raw_die, df_den_die, df_filtered
    )
    if df_samples.empty:
        return pd.DataFrame(), pd.DataFrame()
    return df_samples, _summarize_denoise_atomic_samples(df_samples)
