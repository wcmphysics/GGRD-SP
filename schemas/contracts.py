"""Typed stage contract containers for explicit GGRD-SP data flow."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle, _validate_strict_int_array
from schemas.reporting import PlotMode

__all__ = [
    "BatchPredictionRequest",
    "BayesianOptResult",
    "DatasetBundle",
    "DatasetEncodingSpec",
    "DenoiseComparisonResult",
    "DenoiseResult",
    "DiagnosticsRequest",
    "DiagnosticsResult",
    "DispatchContext",
    "FourierComparisonData",
    "FourierFilterComparisonEntry",
    "GPFluxGroupDataset",
    "GPFluxResult",
    "GPHyperparameterConvergenceResult",
    "NoiseAnalysisResult",
    "NormalizationResult",
    "OptimizerSpec",
    "PrecomputedSWPatches",
    "PreprocessResult",
    "RaggedSpectralData",
    "RegionTrainRequest",
    "RegionTrainResult",
    "RunContext",
    "SavgolComparisonData",
    "SavgolFilterComparisonEntry",
    "SecondStageComparisonSummary",
    "SecondStageResult",
    "ShirleyBackgroundPlotData",
    "ShirleyPanelData",
    "SlidingWindowPlotData",
    "SplitResult",
    "SplitTableMetricSpec",
    "Stage1RecipeRegionMetadata",
    "Stage11ResidualSummary",
    "Stage12EvaluationSummary",
    "Stage13QuantificationSummary",
    "Stage14Plan",
    "Stage3SplitSummary",
    "Stage4NoiseDenoiseSummary",
    "Stage5PreprocessSummary",
    "StandardScalerStats",
    "StandardizationResult",
    "SWValidationCache",
    "TrainedModelEntry",
    "TrainingLoopSpec",
    "TrainingResult",
    "VisualizationInputs",
    "WaveletComparisonData",
    "WaveletFilterComparisonEntry",
]


def _validate_stage1_index_alignment(
    df_meta: pd.DataFrame, expected_rows: int, label: str
) -> tuple[np.ndarray, np.ndarray]:
    """Validate spectrum_index permutation [0..N-1] and positive n_points."""
    if len(df_meta) != expected_rows:
        raise ValueError(
            f"{label}.df_meta row count ({len(df_meta)}) does not match sequence length ({expected_rows})."
        )
    if expected_rows == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    idx_vals = _validate_strict_int_array(df_meta["spectrum_index"], "spectrum_index")
    if (idx_vals < 0).any() or (idx_vals >= expected_rows).any() or len(np.unique(idx_vals)) != expected_rows:
        raise ValueError(f"{label} requires unique 'spectrum_index' values covering [0, {expected_rows}).")
    n_pts = _validate_strict_int_array(df_meta["n_points"], "n_points")
    bad_pts = np.flatnonzero(n_pts < 2)
    if bad_pts.size > 0:
        pos = int(bad_pts[0])
        raise ValueError(f"{label} df_meta['n_points'] must be >= 2, got {int(n_pts[pos])} at row {pos}.")
    return idx_vals, n_pts


def _validate_1d_spectrum_pair(
    intensity: np.ndarray,
    energy: np.ndarray,
    expected_len: int,
    spectrum_index: int,
) -> None:
    """Validate 1D shape, finiteness, and ascending energy for one row."""
    if intensity.ndim != 1 or energy.ndim != 1:
        raise ValueError(
            f"RaggedSpectralData expects 1D arrays at spectrum_index="
            f"{spectrum_index}, got shapes {intensity.shape} and {energy.shape}."
        )
    if len(intensity) != expected_len or len(energy) != expected_len:
        raise ValueError(
            f"RaggedSpectralData length mismatch at spectrum_index="
            f"{spectrum_index}: intensity={len(intensity)}, "
            f"energy={len(energy)}, expected n_points={expected_len}."
        )
    if not np.isfinite(intensity).all():
        raise ValueError(f"RaggedSpectralData intensity has non-finite values at spectrum_index={spectrum_index}.")
    if not np.isfinite(energy).all():
        raise ValueError(f"RaggedSpectralData energy has non-finite values at spectrum_index={spectrum_index}.")
    if expected_len >= 2 and not np.all(energy[1:] > energy[:-1]):
        raise ValueError(f"RaggedSpectralData energy must be strictly ascending at spectrum_index={spectrum_index}.")
    if intensity.flags.writeable:
        intensity.flags.writeable = False
    if energy.flags.writeable:
        energy.flags.writeable = False


def _validate_stage1_meta_values(df_meta: pd.DataFrame) -> None:
    """Validate non-null string identifiers and finite scale_total values."""
    for str_col in ("measurement_id", "subject", "recipe", "tool", "region"):
        if df_meta[str_col].isna().any():
            raise ValueError(f"Stage1RecipeRegionMetadata.df_meta['{str_col}'] contains NaN values.")
    scale_vals = df_meta["scale_total"].to_numpy(dtype=np.float64)
    if len(scale_vals) > 0 and not np.all(np.isfinite(scale_vals)):
        raise ValueError("Stage1RecipeRegionMetadata.df_meta['scale_total'] contains non-finite values.")


def _validate_stage1_noise_and_counts(
    df_meta: pd.DataFrame,
    recipe_region_n_points: Mapping[tuple[str, str], int],
    unit_noise_draws: tuple[np.ndarray, ...],
    idx_vals: np.ndarray,
    n_pts: np.ndarray,
) -> None:
    """Validate per-row n_points matches recipe counts and noise draws."""
    recipes = df_meta["recipe"].tolist()
    regions = df_meta["region"].tolist()
    for pos, (arr_idx, n_pt) in enumerate(zip(idx_vals.tolist(), n_pts.tolist(), strict=True)):
        key = (str(recipes[pos]), str(regions[pos]))
        expected_pt = recipe_region_n_points.get(key)
        if expected_pt != n_pt:
            raise ValueError(
                f"df_meta['n_points']={n_pt} does not match "
                f"recipe_region_n_points[{key!r}]={expected_pt!r} at row {pos}."
            )
        noise = unit_noise_draws[arr_idx]
        if noise.ndim != 1 or len(noise) != n_pt or not np.all(np.isfinite(noise)):
            raise ValueError(f"Invalid unit_noise_draws[{arr_idx}] (shape={noise.shape}, expected ({n_pt},) finite).")
        noise.flags.writeable = False


def _validate_single_tool_coefficients(
    tool_name: str,
    coeffs: tuple[float, ...],
) -> None:
    """Validate one tool's non-empty tuple of finite calibration coefficients."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError(f"tool_shift_coefficients tool key must be a non-empty string, got {tool_name!r}.")
    if not isinstance(coeffs, tuple) or len(coeffs) == 0:
        raise ValueError(
            f"tool_shift_coefficients[{tool_name!r}] must be a non-empty tuple of finite floats, got {coeffs!r}."
        )
    for order, value in enumerate(coeffs):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(float(value))
        ):
            raise ValueError(f"tool_shift_coefficients[{tool_name!r}][{order}] must be a finite number, got {value!r}.")


def _validate_stage1_tool_shift_coefficients(
    tool_shift_coefficients: Mapping[str, tuple[float, ...]],
    df_meta: pd.DataFrame,
) -> None:
    """Validate sampled per-tool energy calibration coefficient tuples."""
    if not isinstance(tool_shift_coefficients, Mapping):
        raise ValueError(
            "Stage1RecipeRegionMetadata.tool_shift_coefficients must be a "
            f"mapping, got {type(tool_shift_coefficients).__name__}."
        )
    for tool_name, coeffs in tool_shift_coefficients.items():
        _validate_single_tool_coefficients(tool_name, coeffs)
    if len(df_meta) > 0:
        missing_tools = sorted(set(df_meta["tool"].astype(str).unique()) - set(tool_shift_coefficients.keys()))
        if missing_tools:
            raise ValueError(
                "Stage1RecipeRegionMetadata.tool_shift_coefficients missing "
                f"entries for tools present in df_meta: {missing_tools}."
            )


@dataclass(frozen=True)
class Stage1RecipeRegionMetadata:
    """Output contract of Stage 1 recipe-region point counts and metadata."""

    df_meta: pd.DataFrame
    recipe_region_n_points: Mapping[tuple[str, str], int]
    unit_noise_draws: tuple[np.ndarray, ...]
    tool_shift_coefficients: Mapping[str, tuple[float, ...]] = field(default_factory=lambda: MappingProxyType({}))

    def validate(self) -> Self:
        """Validate metadata columns, recipe-region counts, and noise draws."""
        req = {
            "measurement_id",
            "subject",
            "recipe",
            "tool",
            "die",
            "die_z",
            "region",
            "spectrum_index",
            "n_points",
            "thickness",
            "temperature",
            "scale_total",
        }
        missing = req - set(self.df_meta.columns)
        if missing:
            raise ValueError(f"Stage1RecipeRegionMetadata.df_meta missing required columns: {sorted(missing)}")
        _validate_stage1_meta_values(self.df_meta)
        idx_vals, n_pts = _validate_stage1_index_alignment(
            self.df_meta,
            len(self.unit_noise_draws),
            "Stage1RecipeRegionMetadata",
        )
        _validate_stage1_noise_and_counts(
            self.df_meta,
            self.recipe_region_n_points,
            self.unit_noise_draws,
            idx_vals,
            n_pts,
        )
        _validate_stage1_tool_shift_coefficients(self.tool_shift_coefficients, self.df_meta)
        return self


@dataclass(frozen=True)
class RaggedSpectralData:
    """Unpadded 1D per-row spectral intensities, energy grids, and metadata."""

    intensities: tuple[np.ndarray, ...]
    energies: tuple[np.ndarray, ...]
    df_meta: pd.DataFrame

    def validate(self) -> Self:
        """Validate 1D array lengths, finiteness, ascending energy; freeze."""
        if len(self.intensities) != len(self.energies):
            raise ValueError(
                f"RaggedSpectralData length mismatch: intensities="
                f"{len(self.intensities)} vs energies={len(self.energies)}."
            )
        req = {"measurement_id", "die", "region", "spectrum_index", "n_points"}
        missing = req - set(self.df_meta.columns)
        if missing:
            raise ValueError(f"RaggedSpectralData.df_meta missing required columns: {sorted(missing)}")
        check_cols = ["measurement_id", "region"]
        if "recipe" in self.df_meta.columns:
            check_cols.append("recipe")
        for col in check_cols:
            if self.df_meta[col].isna().any():
                raise ValueError(f"RaggedSpectralData.df_meta['{col}'] contains NaN values.")
        idx_vals, n_pts = _validate_stage1_index_alignment(self.df_meta, len(self.intensities), "RaggedSpectralData")
        intensities = self.intensities
        energies = self.energies
        for arr_idx, n_pt in zip(idx_vals.tolist(), n_pts.tolist(), strict=True):
            _validate_1d_spectrum_pair(intensities[arr_idx], energies[arr_idx], n_pt, arr_idx)
        return self


@dataclass(frozen=True)
class DatasetEncodingSpec:
    """Immutable categorical dimensions and index mappings from Stage 5."""

    num_dies: int
    num_tools: int
    num_regions: int
    num_elements: int
    die_index_mapping: dict[int, int]
    tool_index_mapping: dict[str, int]
    region_index_mapping: dict[str, int]
    element_index_mapping: dict[str, int]
    region_peak_reference_ev: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary of encoding counts and index mappings."""
        out: dict[str, Any] = {
            "num_dies": self.num_dies,
            "num_tools": self.num_tools,
            "num_regions": self.num_regions,
            "num_elements": self.num_elements,
            "die_index_mapping": dict(self.die_index_mapping),
            "tool_index_mapping": dict(self.tool_index_mapping),
            "region_index_mapping": dict(self.region_index_mapping),
            "element_index_mapping": dict(self.element_index_mapping),
        }
        if self.region_peak_reference_ev:
            out["region_peak_reference_ev"] = tuple(self.region_peak_reference_ev)
        return out

    def merge_into(self, cfg: dict[str, Any] | None) -> dict[str, Any]:
        """Return a shallow copy of cfg enriched with encoding fields."""
        merged = dict(cfg) if cfg is not None else {}
        merged.update(self.to_dict())
        return merged


@dataclass(frozen=True)
class SplitResult:
    """Output contract of Stage 3 session-level splitting."""

    bundle: SpectralDataBundle
    measurement_mapping: dict[str, str]
    session_splits: dict[str, set[str]]


@dataclass(frozen=True)
class NoiseAnalysisResult:
    """Output contract of Stage 4a spectral noise analysis."""

    bundle: SpectralDataBundle
    ary_signal: np.ndarray
    ary_noise: np.ndarray


@dataclass(frozen=True)
class DenoiseResult:
    """Output contract of Stage 4b regional spectral denoising."""

    bundle_active: SpectralDataBundle
    bundle_non_denoised: SpectralDataBundle
    bundle_denoised: SpectralDataBundle


@dataclass(frozen=True)
class PreprocessResult:
    """Output contract of Stage 5a preprocessing."""

    bundle: SpectralDataBundle
    encoding_spec: DatasetEncodingSpec


@dataclass(frozen=True)
class NormalizationResult:
    """Output contract of Stage 5b spectral normalization."""

    bundle: SpectralDataBundle
    normalization_mode: str


@dataclass(frozen=True)
class StandardizationResult:
    """Output contract of Stage 5c RMS intensity standardization."""

    bundle: SpectralDataBundle
    enabled: bool
    rms: float


@dataclass(frozen=True)
class StandardScalerStats:
    """Immutable Z-score scaler statistics (mean, std) for GP flux inputs."""

    mean: float
    std: float

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Standardize values using fitted mean and positive std."""
        return (values - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        """Restore standardized values back to physical scale."""
        return values * self.std + self.mean


@dataclass(frozen=True)
class GPFluxGroupDataset:
    """Typed Stage 6 GP die-flux dataset for one (tool, subject, recipe)."""

    tool: str
    subject: str | None
    recipe: str | None
    die_df: pd.DataFrame
    train_x: Any
    train_y: Any
    val_x: Any
    val_y: Any
    test_x: Any
    test_y: Any
    scaler: StandardScalerStats
    target_column: str


@dataclass(frozen=True)
class GPFluxResult:
    """Output contract of Stage 6 GP die-flux modeling."""

    models: dict[Any, tuple[Any, Any]]
    datasets: dict[Any, GPFluxGroupDataset]
    config: dict[str, Any]
    plot_data: dict[int, dict[str, Any]]
    df_metrics: pd.DataFrame


@dataclass(frozen=True)
class DatasetBundle:
    """Output contract for one Stage 7 (or Stage 11) dataset bundle."""

    dataset_train: Any
    dataset_val: Any
    dataset_test: Any | None
    dataset_train_full: Any
    window_size_points: int
    sliding_stride_points: int
    full_spectrum_length: int
    regions: tuple[str, ...] = ()
    region_index_mapping: dict[str, int] | None = None
    spectrum_lengths: tuple[int, ...] = ()


@dataclass(frozen=True)
class TrainedModelEntry:
    """Trained spectral model with optional sliding-window geometry."""

    model: Any
    window_size: int | None = None
    stride: int | None = None
    use_sliding_window_context_halo: bool = True

    def __post_init__(self) -> None:
        if (self.window_size is None) != (self.stride is None):
            raise ValueError(
                "TrainedModelEntry requires window_size and stride to be both "
                f"None or both positive ints, got window_size={self.window_size!r}, "
                f"stride={self.stride!r}."
            )
        if self.window_size is not None and self.window_size < 1:
            raise ValueError(f"TrainedModelEntry.window_size must be >= 1, got {self.window_size!r}.")
        if self.stride is not None and self.stride < 1:
            raise ValueError(f"TrainedModelEntry.stride must be >= 1, got {self.stride!r}.")

    @property
    def is_sliding_window(self) -> bool:
        """Return True when this model uses sliding-window inference."""
        return self.window_size is not None


@dataclass(frozen=True)
class RegionTrainResult:
    """Output contract of single-region model training."""

    model: Any
    best_val_loss: float
    best_epoch: int
    history: dict[str, list[float]]
    config: dict[str, Any]
    window_size: int | None = None
    stride: int | None = None


@dataclass(frozen=True)
class TrainingResult:
    """Output contract of Stage 9 orchestrated model training."""

    models: dict[str, TrainedModelEntry]
    val_evaluation: dict[str, float]
    histories: dict[str, dict[str, list[float]]]
    bayesian_opt_results: dict[str, dict[str, Any]]
    unified: bool
    model_type: str
    trained_regions: tuple[str, ...] = ()


@dataclass(frozen=True)
class SecondStageResult:
    """Output contract of Stage 11 residual correction training."""

    models: dict[str, Any]
    histories: dict[str, dict[str, list[float]]]
    best_val_losses: dict[str, float]
    trained_regions: tuple[str, ...] = ()


@dataclass(frozen=True)
class FourierFilterComparisonEntry:
    """Precomputed frequency response and filtered spectrum for one filter."""

    label: str
    marker: float
    response: np.ndarray
    filtered: np.ndarray


@dataclass(frozen=True)
class FourierComparisonData:
    """Precomputed payload for Fourier/Butterworth denoising comparison."""

    selector: dict[str, Any]
    energy: np.ndarray
    raw: np.ndarray
    physical_frequencies: np.ndarray
    dct_magnitude: np.ndarray
    entries: tuple[FourierFilterComparisonEntry, ...]


@dataclass(frozen=True)
class SavgolFilterComparisonEntry:
    """Precomputed local polynomial fit and filtered curve for one window."""

    label: str
    section_energy: np.ndarray
    local_fit: np.ndarray
    center_filtered: float
    filtered: np.ndarray


@dataclass(frozen=True)
class SavgolComparisonData:
    """Precomputed payload for Savitzky-Golay denoising comparison."""

    energy: np.ndarray
    raw: np.ndarray
    center_index: int
    window_energy: np.ndarray
    window_raw: np.ndarray
    entries: tuple[SavgolFilterComparisonEntry, ...]


@dataclass(frozen=True)
class WaveletFilterComparisonEntry:
    """Precomputed finest wavelet detail thresholding result for one setting."""

    label: str
    detail: np.ndarray
    reduced: np.ndarray
    threshold: float
    filtered: np.ndarray


@dataclass(frozen=True)
class WaveletComparisonData:
    """Precomputed payload for stationary wavelet denoising comparison."""

    energy: np.ndarray
    raw: np.ndarray
    entries: tuple[WaveletFilterComparisonEntry, ...]


@dataclass(frozen=True)
class DenoiseComparisonResult:
    """Output contract of multi-method denoising comparison computations."""

    selector: dict[str, Any]
    fourier: FourierComparisonData
    savgol: SavgolComparisonData
    wavelet: WaveletComparisonData


@dataclass(frozen=True)
class GPHyperparameterConvergenceResult:
    """Output contract of GP noise hyperparameter convergence tracing."""

    measurement_id: str
    die: int
    regions: tuple[str, ...]
    traces: dict[str, dict[str, list[float]]]
    num_iterations: int


@dataclass(frozen=True)
class ShirleyPanelData:
    """Precomputed Shirley background curve and area for one region."""

    region: str
    energy: np.ndarray
    intensity: np.ndarray
    background: np.ndarray
    net_area: float


@dataclass(frozen=True)
class ShirleyBackgroundPlotData:
    """Output contract of Shirley background plot precomputation."""

    measurement_id: str | None
    die: int
    panels: tuple[ShirleyPanelData, ...]


@dataclass(frozen=True)
class SlidingWindowPlotData:
    """Output contract of sliding-window slice plot precomputation."""

    spectrum: np.ndarray
    energy: np.ndarray | None
    x_values: np.ndarray
    x_label: str
    window_size: int
    stride: int
    windows: np.ndarray
    starts: tuple[int, ...]
    has_anchored_right: bool
    region: str | None = None


@dataclass(frozen=True)
class DiagnosticsRequest:
    """Typed Stage 14 diagnostic computation request."""

    active_plots: frozenset[str]
    source_tool: str
    target_tool: str
    example_region: str
    config: Mapping[str, Any]


@dataclass(frozen=True)
class DiagnosticsResult:
    """Output contract of data-diagnostic computations for Stage 14."""

    df_intensity_ratios: pd.DataFrame | None = None
    df_overlap_ratios: pd.DataFrame | None = None
    df_variance_decomposition: pd.DataFrame | None = None
    spot_spread_summaries: dict[str, pd.DataFrame] | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunContext:
    """Immutable runtime metadata resolved once during run bootstrap."""

    experiment_name: str
    experiment_path: Path
    run_dir: Path
    run_timestamp: str
    log_path: Path
    resolved_config_path: Path
    show_plots: PlotMode
    git_info: Mapping[str, Any]


@dataclass(frozen=True)
class Stage3SplitSummary:
    """Output contract of Stage 3 splitting and raw quantification."""

    bundle: SpectralDataBundle
    split_primary: SplitResult
    split_second_stage: SplitResult | None


@dataclass(frozen=True)
class Stage4NoiseDenoiseSummary:
    """Output contract of Stage 4 noise analysis and gated denoising."""

    bundle_active: SpectralDataBundle
    noise_res: NoiseAnalysisResult | None
    denoise_res: DenoiseResult | None
    df_denoise_atomic_samples: pd.DataFrame
    df_denoise_atomic_summary: pd.DataFrame


@dataclass(frozen=True)
class Stage5PreprocessSummary:
    """Output contract of Stage 5 preprocessing, normalization, and RMS."""

    bundle_preprocessed: SpectralDataBundle
    bundle_normalized: SpectralDataBundle
    bundle_standardized: SpectralDataBundle
    encoding_spec: DatasetEncodingSpec
    normalization_mode: str
    standardization: StandardizationResult


@dataclass(frozen=True)
class Stage11ResidualSummary:
    """Output contract of optional Stage 11 residual correction modeling."""

    enabled: bool
    bundle_predicted_2nd: SpectralDataBundle | None = None
    training_results_2nd: SecondStageResult | None = None
    ary_residual: np.ndarray | None = None


@dataclass(frozen=True)
class Stage12EvaluationSummary:
    """Output contract of Stage 12 spectral model evaluation."""

    df_metrics_1st: pd.DataFrame
    df_summary_1st: pd.DataFrame
    df_metrics_1st_on_2nd: pd.DataFrame | None = None
    df_metrics_2nd: pd.DataFrame | None = None
    df_summary_2nd: pd.DataFrame | None = None
    df_spectral_comparison_2nd: pd.DataFrame | None = None
    bundle_target_2nd_eval: SpectralDataBundle | None = None
    bundle_pred_2nd_eval: SpectralDataBundle | None = None


@dataclass(frozen=True)
class Stage13QuantificationSummary:
    """Output contract of Stage 13 quantification, shifts, and CSV export."""

    df_atomic_samples_1st: pd.DataFrame
    df_atomic_summary_1st: pd.DataFrame
    df_peak_energy_shifts: pd.DataFrame
    saved_csv_paths: tuple[Path, ...]
    df_atomic_samples_1st_on_2nd: pd.DataFrame | None = None
    df_atomic_samples_2nd: pd.DataFrame | None = None
    df_atomic_summary_2nd: pd.DataFrame | None = None
    df_atomic_comparison_2nd: pd.DataFrame | None = None


@dataclass(frozen=True)
class OptimizerSpec:
    """Hyperparameters defining the 3-group Adam optimizer and LR schedule."""

    learning_rate: float
    l2_weight: float
    film_relative_learning_rate: float
    min_learning_rate: float
    use_scheduler: bool = True
    scheduler_factor: float = 0.9
    scheduler_patience: int = 10


@dataclass(frozen=True)
class TrainingLoopSpec:
    """Typed execution parameters for one neural-network training loop."""

    epochs: int
    batch_size: int
    early_stopping_patience: int
    optimizer: OptimizerSpec
    verbose: bool = True
    seed: int | None = None
    use_sliding_window_context_halo: bool = True
    window_weight_mode: str = "uniform"


@dataclass(frozen=True)
class RegionTrainRequest:
    """Typed request payload for training one regional or unified model."""

    region_name: str
    model_type: str
    dataset_bundle: DatasetBundle
    train_config: Mapping[str, Any]
    cost_config: Mapping[str, Any]
    film_config: Mapping[str, Any]
    use_sliding_window: bool
    seed: int | None = None


@dataclass(frozen=True)
class BayesianOptResult:
    """Typed summary returned by Bayesian optimization search."""

    best_params: dict[str, Any]
    best_val_loss: float
    best_train_result: RegionTrainResult | None = None
    trials: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchPredictionRequest:
    """Typed inference request shared by Stage 10 and Stage 11 predictors."""

    models: Mapping[str, Any]
    source_tool: str
    target_tool: str
    clamp_non_negative: bool = True
    unseen_region_prediction_behavior: str = "use_source_for_prediction"
    session_splits: Mapping[str, Any] | None = None
    window_weight_mode: str | None = None
    use_sliding_window_context_halo: bool | None = None
    quantification_config: Mapping[str, Any] | None = None
    rsf_table: Mapping[str, float] | None = None
    subject_elements: Mapping[str, list[str]] | None = None
    standardization_rms: float = 1.0
    normalization_mode: str = "no_normalization"
    extra_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SecondStageComparisonSummary:
    """Structured Stage 11 vs Stage 10 comparison metrics summary."""

    df_metrics_1st: pd.DataFrame
    df_metrics_2nd: pd.DataFrame
    df_delta: pd.DataFrame


@dataclass(frozen=True)
class PrecomputedSWPatches:
    """Pre-sliced sliding-window training patch tensors and halo bounds."""

    src_patches: Any
    tgt_patches: Any
    tgt_max: Any
    halo_bounds: Any | None = None
    cond_patches: Any | None = None
    energy_patches: Any | None = None
    sample_weights: Any | None = None
    region_weights: Any | None = None


@dataclass(frozen=True)
class SWValidationCache:
    """Cached sliding-window validation geometry shared across epochs."""

    x_val: Any
    y_val: Any
    y_max: Any
    starts: tuple[int, ...]
    window_size: int
    halo_radius: int
    window_weights: Any | None = None
    cond_val: Any | None = None
    energy_val: Any | None = None


@dataclass(frozen=True)
class DispatchContext:
    """Resolved shared display defaults for a visualization dispatch pass."""

    source_tool: str
    target_tool: str
    example_region: str
    die: int
    output_dir: str
    raw_config: dict[str, Any]
    seed: int | None = None


@dataclass(frozen=True)
class SplitTableMetricSpec:
    """Descriptor for one split-level metric summary row/table builder."""

    metric_column: str
    label: str
    splits: tuple[str, ...] = ("train", "val", "test")
    include_delta: bool = False


@dataclass(frozen=True)
class Stage14Plan:
    """Typed Stage 14 visualization inputs, config, and active plot flags."""

    visualization_inputs: "VisualizationInputs"
    dispatch_config: dict[str, Any]
    active_plots: frozenset[str] = frozenset()


@dataclass
class VisualizationInputs:
    """Canonical Stage 14 artifact payload with zero duplicate aliases."""

    data_original: SpectralDataBundle
    data_predicted: SpectralDataBundle | None = None
    data_original_2nd: SpectralDataBundle | None = None
    data_predicted_2nd: SpectralDataBundle | None = None
    data_standardized: SpectralDataBundle | None = None
    data_standardized_2nd: SpectralDataBundle | None = None
    training_results: TrainingResult | None = None
    training_results_2nd: SecondStageResult | None = None
    df_atomic_percentage_samples: pd.DataFrame | None = None
    df_atomic_percentage_samples_1st_on_2nd: pd.DataFrame | None = None
    df_atomic_percentage_samples_2nd: pd.DataFrame | None = None
    df_atomic_comparison_2nd: pd.DataFrame | None = None
    df_metrics_1st: pd.DataFrame | None = None
    df_metrics_1st_on_2nd: pd.DataFrame | None = None
    df_metrics_2nd: pd.DataFrame | None = None
    df_spectral_comparison_2nd: pd.DataFrame | None = None
    gp_result: GPFluxResult | None = None
    noise_analysis: tuple[np.ndarray, np.ndarray] | None = None
    denoise_intensity_pair: tuple[np.ndarray, np.ndarray] | None = None
    df_denoise_atomic_samples: pd.DataFrame | None = None
    df_peak_energy_shifts: pd.DataFrame | None = None
    diagnostics_result: DiagnosticsResult | None = None
    denoise_comparison: DenoiseComparisonResult | None = None
    gp_hyperparameter_convergence: GPHyperparameterConvergenceResult | None = None
    shirley_background_plot: ShirleyBackgroundPlotData | None = None
    sliding_window_plot: SlidingWindowPlotData | None = None
    matched_prediction_indices: dict[str, list[tuple[int, int, int]]] | None = None
    matched_prediction_indices_2nd: dict[str, list[tuple[int, int, int]]] | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)
