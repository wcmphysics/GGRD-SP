"""Orchestration for spectral noise analysis, denoising, and quantification."""

import copy
import math
import warnings
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from denoise.common import (
    select_denoise_rows,
    select_spectra,
)
from denoise.comparison import (
    compute_denoise_comparison_data,
    compute_gp_hyperparameter_convergence_data,
)
from denoise.fourier import (
    denoise_batch_fourier,
    get_default_fourier_config,
    resolve_fourier_config,
)
from denoise.gp import (
    denoise_batch_gp,
    get_default_gp_denoise_config,
    resolve_gp_config,
)
from denoise.savgol import (
    denoise_batch_savgol,
    get_default_savgol_config,
    resolve_savgol_config,
)
from denoise.wavelet import (
    denoise_batch_wavelet,
    get_default_wavelet_config,
    resolve_wavelet_config,
)
from schemas.bundle import SpectralDataBundle, resolve_row_valid_lengths
from schemas.common import GlobalConfig, resolve_subconfig
from schemas.contracts import (
    DenoiseResult,
    NoiseAnalysisResult,
    Stage4NoiseDenoiseSummary,
    VisualizationInputs,
)
from schemas.denoise import DenoiseConfig, NoiseAnalysisConfig
from schemas.protocols import FilterBatchResult
from schemas.reporting import PlotMode, is_plot_active
from schemas.stage_contracts import (
    thaw_config_copy,
    validate_stage_transition,
)
from utility.quantification import (
    compare_denoised_atomic_percentages,
    populate_bundle_quantification_columns,
)
from utility.seeding import seed_random_generators

_BATCH_DENOISE_REGISTRY = {
    "savgol": denoise_batch_savgol,
    "wavelet": denoise_batch_wavelet,
    "fourier": denoise_batch_fourier,
    "gp": denoise_batch_gp,
}

_METHOD_RESOLVERS = {
    "savgol": resolve_savgol_config,
    "wavelet": resolve_wavelet_config,
    "fourier": resolve_fourier_config,
    "gp": resolve_gp_config,
}

_NEW_META_COLUMNS: tuple[str, ...] = (
    "noise_analysis_index",
    "gp_noise_sigma",
    "gp_snr",
    "gp_lengthscale",
)


class _RegisteredSpectralFilter:
    """Adapter wrapping a Stage 4 batch filter function as a SpectralFilter."""

    def __init__(self, name: str, resolver: Any, runner: Any) -> None:
        """Store filter identifier, config resolver, and batch runner."""
        self.name = name
        self._resolver = resolver
        self._runner = runner

    def resolve_config(self, raw_cfg: Mapping[str, Any]) -> Any:
        """Validate and resolve filter-specific configuration."""
        return self._resolver(dict(raw_cfg))

    def filter_batch(
        self,
        intensities_2d: np.ndarray,
        energies_2d: np.ndarray,
        df_meta: pd.DataFrame,
        cfg: Any,
    ) -> FilterBatchResult:
        """Execute batch filter and wrap output in FilterBatchResult."""
        metas = df_meta.to_dict("records")
        denoised, _conf, summary = self._runner(intensities_2d, energies_2d, metas, cfg)
        return FilterBatchResult(
            intensities_denoised=denoised,
            noise_sigma=summary[:, 0],
            snr=summary[:, 1],
            lengthscale=summary[:, 2],
        )


SPECTRAL_FILTER_REGISTRY: dict[str, _RegisteredSpectralFilter] = {}


def register_spectral_filter(name: str, resolver: Any, runner: Any) -> None:
    """Register one Stage 4 filter implementation by method name."""
    SPECTRAL_FILTER_REGISTRY[name] = _RegisteredSpectralFilter(name=name, resolver=resolver, runner=runner)


for _fname in _BATCH_DENOISE_REGISTRY:
    register_spectral_filter(_fname, _METHOD_RESOLVERS[_fname], _BATCH_DENOISE_REGISTRY[_fname])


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


def _normalize_lowercase_keys(cfg: dict[str, Any], keys: tuple[str, ...]) -> None:
    """Lowercase string values for case-insensitive enum config keys."""
    for key in keys:
        if key in cfg and isinstance(cfg[key], str):
            cfg[key] = cfg[key].lower()


def _resolve_noise_analysis_config(
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate and merge user noise analysis config over defaults."""
    cfg = get_default_noise_analysis_config()
    user_cfg = thaw_config_copy(config or {})
    _normalize_lowercase_keys(user_cfg, ("method",))

    for sub_method in ("savgol", "wavelet", "fourier"):
        if sub_method in user_cfg:
            sub_dict = user_cfg.pop(sub_method)
            if not isinstance(sub_dict, dict):
                raise ValueError(f"'{sub_method}' config must be a dict, got {sub_dict!r}.")
            cfg[sub_method] = _METHOD_RESOLVERS[sub_method](sub_dict)

    merged = {**cfg, **user_cfg}
    validated = resolve_subconfig(NoiseAnalysisConfig, merged)
    return resolve_gp_config(validated)


def _init_worker() -> None:
    """Limit torch to one thread in worker processes."""
    torch.set_num_threads(1)


def _analyse_chunk_by_method(
    intensities: np.ndarray,
    energies: np.ndarray,
    metas: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch a chunk of spectra to the configured noise analysis method."""
    method = cfg["method"]
    runner = _BATCH_DENOISE_REGISTRY[method]
    if method == "gp":
        return runner(intensities, energies, metas, cfg)
    sub_cfg = dict(cfg.get(method, {}))
    sub_cfg.setdefault("snr_definition", cfg["snr_definition"])
    sub_cfg.setdefault("confidence_z", cfg["confidence_z"])
    return runner(intensities, energies, metas, sub_cfg)


def _build_noise_chunks(n_rows: int, batch_size: int, workers: int) -> list[tuple[int, int]]:
    """Compute (start, stop) chunk ranges for noise analysis dispatch."""
    if batch_size > 1:
        chunk_size = batch_size
    elif workers > 1:
        chunk_size = math.ceil(n_rows / (workers * 4))
    else:
        chunk_size = 1
    return [(start, min(start + chunk_size, n_rows)) for start in range(0, n_rows, chunk_size)]


def _build_length_grouped_chunks(
    row_lengths: np.ndarray, batch_size: int, workers: int
) -> list[tuple[np.ndarray, int]]:
    """Build (selected_row_positions, n_pts) chunks grouped by valid length."""
    grouped_chunks: list[tuple[np.ndarray, int]] = []
    for length in np.unique(row_lengths):
        length_int = int(length)
        positions = np.flatnonzero(row_lengths == length_int)
        for start, stop in _build_noise_chunks(len(positions), batch_size, workers):
            grouped_chunks.append((positions[start:stop], length_int))
    return grouped_chunks


def _execute_noise_analysis_chunks(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    selected: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run noise analysis chunks grouped by valid length (sequential or pool)."""
    spectrum_indices = selected["spectrum_index"].to_numpy()
    n_rows, n_points = len(selected), ary_intensity.shape[1]
    ary_signal = np.full((n_rows, n_points), np.nan, dtype=np.float64)
    ary_noise = np.full((n_rows, n_points), np.nan, dtype=np.float64)
    summary = np.empty((n_rows, 3), dtype=np.float64)
    metas = selected.to_dict("records")
    workers = cfg["num_workers"]
    row_lengths = resolve_row_valid_lengths(selected, ary_intensity, spectrum_indices)
    chunks = _build_length_grouped_chunks(row_lengths, cfg["batch_size"], workers)

    def chunk_args(positions: np.ndarray, length_int: int) -> tuple[Any, ...]:
        rows = spectrum_indices[positions]
        pos_metas = [metas[int(p)] for p in positions]
        return (
            ary_intensity[rows, :length_int],
            ary_energy[rows, :length_int],
            pos_metas,
            cfg,
        )

    # Execute chunks across worker processes when num_workers > 1.
    desc = f"{cfg['method'].upper()} noise analysis"
    with tqdm(total=n_rows, desc=desc, disable=not cfg["show_progress"]) as bar:
        if workers <= 1:
            for positions, length_int in chunks:
                sig, noise, sum_m = _analyse_chunk_by_method(*chunk_args(positions, length_int))
                ary_signal[positions, :length_int] = sig
                ary_noise[positions, :length_int] = noise
                summary[positions] = sum_m
                bar.update(len(positions))
            return ary_signal, ary_noise, summary
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            futures = {pool.submit(_analyse_chunk_by_method, *chunk_args(*c)): c for c in chunks}
            try:
                for future in as_completed(futures):
                    positions, length_int = futures[future]
                    sig, noise, sum_m = future.result()
                    ary_signal[positions, :length_int] = sig
                    ary_noise[positions, :length_int] = noise
                    summary[positions] = sum_m
                    bar.update(len(positions))
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    return ary_signal, ary_noise, summary


def perform_spectral_noise_analysis(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> NoiseAnalysisResult:
    """Estimate noise and SNR of regional spectra using configured technique.

    Parameters
    ----------
    data : SpectralDataBundle
        Canonical spectral data bundle (ary_intensity, ary_energy, df_meta).
    config : dict[str, Any] | None
        See ``get_default_noise_analysis_config``.

    Returns
    -------
    NoiseAnalysisResult
        Typed result with enriched ``bundle``, ``ary_signal``, ``ary_noise``.
    """
    ary_intensity, ary_energy, df_meta = (
        data.ary_intensity,
        data.ary_energy,
        data.df_meta,
    )
    cfg = _resolve_noise_analysis_config(config)
    if ary_intensity.shape != ary_energy.shape or ary_intensity.ndim != 2:
        raise ValueError(
            f"ary_intensity {ary_intensity.shape} and ary_energy "
            f"{ary_energy.shape} must be 2D arrays of the same shape."
        )
    selected = select_spectra(df_meta, cfg)
    spectrum_indices = selected["spectrum_index"].to_numpy()
    if spectrum_indices.min() < 0 or spectrum_indices.max() >= ary_intensity.shape[0]:
        raise ValueError(
            f"spectrum_index range [{spectrum_indices.min()}, "
            f"{spectrum_indices.max()}] is outside the arrays "
            f"({ary_intensity.shape[0]} rows)."
        )

    ary_signal, ary_noise, summary = _execute_noise_analysis_chunks(ary_intensity, ary_energy, selected, cfg)
    df_out = df_meta.copy()
    df_out["noise_analysis_index"] = pd.array([pd.NA] * len(df_out), dtype="Int64")
    for column in _NEW_META_COLUMNS[1:]:
        df_out[column] = np.nan
    df_out.loc[selected.index, "noise_analysis_index"] = np.arange(len(selected))
    for column, values in zip(_NEW_META_COLUMNS[1:], summary.T, strict=True):
        df_out.loc[selected.index, column] = values
    bundle_out = SpectralDataBundle(ary_intensity, ary_energy, df_out).validate()
    return NoiseAnalysisResult(bundle=bundle_out, ary_signal=ary_signal, ary_noise=ary_noise)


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
        - 'source_tool': Source tool name (default 'K4').
        - 'target_tool': Target tool name (default 'J5').
        - 'subject': Subject name for quantification (default 'all').
        - 'rsf_table': Relative sensitivity factors dictionary.
        - 'snr_definition': 'range' or 'std' (default 'range').
        - 'confidence_z': Confidence band multiplier (default 1.96).
        - 'savgol': Default Savitzky-Golay parameters.
        - 'wavelet': Default Wavelet shrinkage parameters.
        - 'fourier': Default Fourier/Butterworth low-pass parameters.
        - 'gp': Default Gaussian Process parameters.
        - 'region_configs': Optional per-region override dictionary.
    """
    global_defaults = GlobalConfig()
    denoise_defaults = DenoiseConfig()
    return {
        "apply_denoise": global_defaults.apply_denoise,
        "method": denoise_defaults.method,
        "regions": list(denoise_defaults.regions),
        "apply_to": denoise_defaults.apply_to,
        "source_tool": global_defaults.source_tool,
        "target_tool": global_defaults.target_tool,
        "subject": global_defaults.subject,
        "rsf_table": None,
        "snr_definition": denoise_defaults.savgol.snr_definition,
        "confidence_z": denoise_defaults.savgol.confidence_z,
        "savgol": get_default_savgol_config(),
        "wavelet": get_default_wavelet_config(),
        "fourier": get_default_fourier_config(),
        "denoise_comparison": None,
        "gp": get_default_gp_denoise_config(),
        "region_configs": {},
        "quantification": None,
    }


def _resolve_denoise_subconfigs(user_cfg: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Resolve method-specific sub-configs inheriting shared SNR settings."""
    for sub_name, resolver in _METHOD_RESOLVERS.items():
        sub_val = user_cfg.pop(sub_name, None)
        if sub_val is not None and not isinstance(sub_val, dict):
            raise ValueError(f"'{sub_name}' config must be a dict, got {sub_val!r}.")
        merged_sub = dict(sub_val) if sub_val is not None else {}
        for shared_key in ("snr_definition", "confidence_z"):
            if shared_key in user_cfg and shared_key not in merged_sub:
                merged_sub[shared_key] = user_cfg[shared_key]
        if merged_sub:
            cfg[sub_name] = resolver(merged_sub)


def _resolve_denoise_config(
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate and merge user denoising configuration over defaults."""
    cfg = get_default_denoise_config()
    user_cfg = thaw_config_copy(config or {})
    _normalize_lowercase_keys(user_cfg, ("method", "apply_to"))
    _resolve_denoise_subconfigs(user_cfg, cfg)
    merged = {**cfg, **user_cfg}
    return resolve_subconfig(DenoiseConfig, merged)


def _merge_region_method_override(
    base_method_cfg: dict[str, Any],
    override: dict[str, Any],
    method: str,
    region: str,
) -> None:
    """Merge per-region override dict into base_method_cfg (GP-aware)."""
    if not isinstance(override, dict):
        raise ValueError(f"region_configs[{region!r}][{method!r}] must be a dict.")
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
    method = str(reg_override.get("method", cfg["method"])).lower()
    base_method_cfg = copy.deepcopy(cfg[method])
    if method in reg_override:
        _merge_region_method_override(base_method_cfg, reg_override[method], method, region)
    base_method_cfg.setdefault("snr_definition", cfg["snr_definition"])
    base_method_cfg.setdefault("confidence_z", cfg["confidence_z"])
    return method, _METHOD_RESOLVERS[method](base_method_cfg)


def _denoise_single_region_group(
    region_name: str,
    df_region: pd.DataFrame,
    ary_intensity_raw: np.ndarray,
    ary_energy: np.ndarray,
    ary_intensity_out: np.ndarray,
    cfg: dict[str, Any],
) -> None:
    """Denoise one region group partitioned by valid n_points."""
    method, method_cfg = _resolve_region_denoise_spec(region_name, cfg)
    reg_indices = df_region["spectrum_index"].to_numpy(dtype=int)
    reg_metas = df_region.to_dict("records")
    row_lengths = resolve_row_valid_lengths(df_region, ary_intensity_raw, reg_indices)
    runner = _BATCH_DENOISE_REGISTRY[method]
    batch_sz = int(method_cfg.get("batch_size", 0)) if method == "gp" else 0
    for length in np.unique(row_lengths):
        length_int = int(length)
        positions = np.flatnonzero(row_lengths == length_int)
        step = batch_sz if (batch_sz > 0 and len(positions) > batch_sz) else len(positions)
        for start in range(0, len(positions), step):
            sub_pos = positions[start : start + step]
            chunk_idx = reg_indices[sub_pos]
            sub_metas = [reg_metas[int(p)] for p in sub_pos]
            denoised_chunk, _, _ = runner(
                ary_intensity_raw[chunk_idx, :length_int],
                ary_energy[chunk_idx, :length_int],
                sub_metas,
                method_cfg,
            )
            ary_intensity_out[chunk_idx, :length_int] = denoised_chunk.astype(ary_intensity_out.dtype)


def denoise_regional_spectra(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> DenoiseResult:
    """Denoise configured regional spectra and return active and raw bundles.

    Copies ``data.ary_intensity`` before updating so original non-denoised
    spectra remain intact for downstream comparison and visualization.
    """
    ary_intensity, ary_energy, df_meta = (
        data.ary_intensity,
        data.ary_energy,
        data.df_meta,
    )
    cfg = _resolve_denoise_config(config)
    if ary_intensity.shape != ary_energy.shape or ary_intensity.ndim != 2:
        raise ValueError(
            f"ary_intensity {ary_intensity.shape} and ary_energy "
            f"{ary_energy.shape} must be 2D arrays of the same shape."
        )

    ary_non_denoised = ary_intensity.copy()
    ary_denoised = ary_intensity.copy()
    selected = select_denoise_rows(df_meta, cfg)
    if selected.empty:
        b_raw = SpectralDataBundle(ary_non_denoised, ary_energy, df_meta).validate()
        b_den = SpectralDataBundle(ary_denoised, ary_energy, df_meta).validate()
        b_act = SpectralDataBundle(ary_non_denoised.copy(), ary_energy, df_meta).validate()
        return DenoiseResult(
            bundle_active=b_act,
            bundle_non_denoised=b_raw,
            bundle_denoised=b_den,
        )

    spectrum_indices = selected["spectrum_index"].to_numpy()
    if spectrum_indices.min() < 0 or spectrum_indices.max() >= ary_intensity.shape[0]:
        raise ValueError(
            f"spectrum_index range [{spectrum_indices.min()}, "
            f"{spectrum_indices.max()}] is outside the arrays "
            f"({ary_intensity.shape[0]} rows)."
        )

    # Denoise each selected region group and build active/raw/denoised bundles.
    for region_name, df_region in selected.groupby("region", sort=False):
        _denoise_single_region_group(
            str(region_name),
            df_region,
            ary_non_denoised,
            ary_energy,
            ary_denoised,
            cfg,
        )

    ary_active = (ary_denoised if cfg["apply_denoise"] else ary_non_denoised).copy()
    return DenoiseResult(
        bundle_active=SpectralDataBundle(ary_active, ary_energy, df_meta).validate(),
        bundle_non_denoised=SpectralDataBundle(ary_non_denoised, ary_energy, df_meta).validate(),
        bundle_denoised=SpectralDataBundle(ary_denoised, ary_energy, df_meta).validate(),
    )


def run_stage4_noise_and_denoise(
    bundle_in: SpectralDataBundle,
    *,
    noise_config: Mapping[str, Any],
    denoise_config: Mapping[str, Any],
    quantification_config: Mapping[str, Any],
) -> Stage4NoiseDenoiseSummary:
    """Execute gated Stage 4a noise analysis and gated Stage 4b denoise."""
    print("\n=== Stage 4: Noise Analysis & Regional De-noising ===")
    noise_cfg = thaw_config_copy(noise_config)
    den_cfg = thaw_config_copy(denoise_config)
    quant_cfg = thaw_config_copy(quantification_config)

    apply_noise = bool(noise_cfg.get("apply_noise_analysis", True))
    noise_res: NoiseAnalysisResult | None = None
    active_in = bundle_in
    if apply_noise:
        seed_random_generators(noise_cfg.get("seed"))
        noise_res = perform_spectral_noise_analysis(bundle_in, noise_cfg)
        validate_stage_transition(
            "stage_4a_noise_analysis",
            bundle_in.df_meta.columns,
            noise_res.bundle.df_meta.columns,
        )
        print(
            f"Analysed {noise_res.ary_signal.shape[0]} regional spectra; "
            f"mean noise sigma={noise_res.bundle.df_meta['gp_noise_sigma'].mean():.4g}, "
            f"mean SNR={noise_res.bundle.df_meta['gp_snr'].mean():.4g}"
        )
        active_in = noise_res.bundle
    else:
        print("Skipping spectral noise analysis (apply_noise_analysis=False).")

    apply_denoise = bool(den_cfg["apply_denoise"])
    if not apply_denoise:
        print("Skipping regional de-noising (apply_denoise=False).")
        return Stage4NoiseDenoiseSummary(
            bundle_active=active_in,
            noise_res=noise_res,
            denoise_res=None,
            df_denoise_atomic_samples=pd.DataFrame(),
            df_denoise_atomic_summary=pd.DataFrame(),
        )

    denoise_res = denoise_regional_spectra(active_in, den_cfg)
    selected_den = select_denoise_rows(denoise_res.bundle_denoised.df_meta, den_cfg)
    modified_mask = np.asarray(
        denoise_res.bundle_denoised.df_meta.index.isin(selected_den.index),
        dtype=bool,
    )
    bundle_denoised_q = populate_bundle_quantification_columns(
        denoise_res.bundle_denoised,
        quant_cfg,
        tier="denoised",
        activate=True,
        base_bundle=denoise_res.bundle_non_denoised,
        modified_mask=modified_mask,
    )
    validate_stage_transition(
        "stage_4b_denoise",
        active_in.df_meta.columns,
        bundle_denoised_q.df_meta.columns,
    )
    bundle_active = SpectralDataBundle(
        denoise_res.bundle_active.ary_intensity,
        bundle_denoised_q.ary_energy,
        bundle_denoised_q.df_meta,
    ).validate()
    denoise_res = DenoiseResult(
        bundle_active=bundle_active,
        bundle_non_denoised=denoise_res.bundle_non_denoised,
        bundle_denoised=bundle_denoised_q,
    )
    df_den_samples, df_den_summary = compare_denoised_atomic_percentages(
        denoise_res.bundle_non_denoised,
        denoise_res.bundle_denoised,
        den_cfg,
    )
    print(f"Denoised regions={den_cfg['regions']} (method={den_cfg['method']}, apply_denoise={apply_denoise})")
    if not df_den_summary.empty:
        print(
            "\nDenoised vs. Non-Denoised Atomic % Comparison:\n",
            df_den_summary.to_string(index=False),
        )
    return Stage4NoiseDenoiseSummary(
        bundle_active=bundle_active,
        noise_res=noise_res,
        denoise_res=denoise_res,
        df_denoise_atomic_samples=df_den_samples,
        df_denoise_atomic_summary=df_den_summary,
    )


def prepare_stage14_denoise_payloads(
    viz_inputs: VisualizationInputs,
    *,
    plots_cfg: Mapping[str, PlotMode],
    noise_analysis_config: Mapping[str, Any] | None,
    denoise_comparison_config: Mapping[str, Any] | None,
    apply_denoise: bool,
    die: int,
    plots_active: bool,
    seed: int | None = None,
) -> None:
    """Populate Stage 14 denoise plot payloads and warn if denoise disabled."""
    if not plots_active:
        return
    wants_raw_vs_den = is_plot_active(plots_cfg["denoise_spectrum_comparison"]) or is_plot_active(
        plots_cfg["denoise_atomic_percentage_mae"]
    )
    if not apply_denoise and wants_raw_vs_den:
        warnings.warn(
            "apply_denoise is False while raw-vs-denoised plot toggle(s) are "
            "active; skipping raw-vs-denoised comparison plots.",
            UserWarning,
            stacklevel=2,
        )
    if is_plot_active(plots_cfg["gp_hyperparameter_convergence"]):
        base_noise_cfg = thaw_config_copy(noise_analysis_config or {})
        if not bool(base_noise_cfg.get("apply_noise_analysis", True)):
            warnings.warn(
                "apply_noise_analysis is False while "
                "gp_hyperparameter_convergence plot toggle is active; "
                "skipping GP convergence trace.",
                UserWarning,
                stacklevel=2,
            )
        else:
            gp_conv_cfg = {**base_noise_cfg, "die": die, "regions": None}
            if gp_conv_cfg.get("seed") is None and seed is not None:
                gp_conv_cfg["seed"] = seed
            viz_inputs.gp_hyperparameter_convergence = compute_gp_hyperparameter_convergence_data(
                viz_inputs.data_original,
                config=gp_conv_cfg,
            )
    comp_cfg = thaw_config_copy(denoise_comparison_config) if denoise_comparison_config else None
    if is_plot_active(plots_cfg["denoise_comparison"]) and isinstance(comp_cfg, dict) and comp_cfg:
        if comp_cfg.get("seed") is None and seed is not None:
            comp_cfg["seed"] = seed
        viz_inputs.denoise_comparison = compute_denoise_comparison_data(viz_inputs.data_original, comp_cfg)
