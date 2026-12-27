"""Typed stage contract containers for explicit GGRD-SP data flow."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.reporting import PlotMode

__all__ = [
    "DatasetBundle",
    "DatasetEncodingSpec",
    "DenoiseComparisonResult",
    "DenoiseResult",
    "DiagnosticsResult",
    "FourierComparisonData",
    "FourierFilterComparisonEntry",
    "GPFluxResult",
    "GPHyperparameterConvergenceResult",
    "NoiseAnalysisResult",
    "NormalizationResult",
    "PreprocessResult",
    "RegionTrainResult",
    "RunContext",
    "SavgolComparisonData",
    "SavgolFilterComparisonEntry",
    "SecondStageResult",
    "ShirleyBackgroundPlotData",
    "ShirleyPanelData",
    "SlidingWindowPlotData",
    "SplitResult",
    "Stage11ResidualSummary",
    "Stage12EvaluationSummary",
    "Stage13QuantificationSummary",
    "Stage3SplitSummary",
    "Stage4NoiseDenoiseSummary",
    "Stage5PreprocessSummary",
    "StandardizationResult",
    "TrainedModelEntry",
    "TrainingResult",
    "VisualizationInputs",
    "WaveletComparisonData",
    "WaveletFilterComparisonEntry",
]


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

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary of encoding counts and index mappings."""
        return {
            "num_dies": self.num_dies,
            "num_tools": self.num_tools,
            "num_regions": self.num_regions,
            "num_elements": self.num_elements,
            "die_index_mapping": dict(self.die_index_mapping),
            "tool_index_mapping": dict(self.tool_index_mapping),
            "region_index_mapping": dict(self.region_index_mapping),
            "element_index_mapping": dict(self.element_index_mapping),
        }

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
class GPFluxResult:
    """Output contract of Stage 6 GP die-flux modeling."""

    models: dict[Any, tuple[Any, Any]]
    datasets: dict[Any, dict[str, Any]]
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
            raise ValueError(
                f"TrainedModelEntry.window_size must be >= 1, got {self.window_size!r}."
            )
        if self.stride is not None and self.stride < 1:
            raise ValueError(
                f"TrainedModelEntry.stride must be >= 1, got {self.stride!r}."
            )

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


@dataclass(frozen=True)
class SecondStageResult:
    """Output contract of Stage 11 residual correction training."""

    models: dict[str, Any]
    histories: dict[str, dict[str, list[float]]]
    best_val_losses: dict[str, float]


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
class DiagnosticsResult:
    """Output contract of data-diagnostic computations for Stage 14."""

    df_intensity_ratios: pd.DataFrame | None = None
    df_overlap_ratios: pd.DataFrame | None = None
    df_variance_decomposition: pd.DataFrame | None = None
    spot_spread_summaries: dict[str, pd.DataFrame] | None = None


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
    noise_res: NoiseAnalysisResult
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


@dataclass(frozen=True)
class Stage12EvaluationSummary:
    """Output contract of Stage 12 spectral model evaluation."""

    df_metrics_1st: pd.DataFrame
    df_summary_1st: pd.DataFrame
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
    df_atomic_samples_2nd: pd.DataFrame | None = None
    df_atomic_summary_2nd: pd.DataFrame | None = None
    df_atomic_comparison_2nd: pd.DataFrame | None = None


@dataclass
class VisualizationInputs:
    """Canonical Stage 14 artifact payload with zero duplicate aliases."""

    data_original: SpectralDataBundle
    data_predicted: SpectralDataBundle | None = None
    data_original_2nd: SpectralDataBundle | None = None
    data_predicted_2nd: SpectralDataBundle | None = None
    training_results: TrainingResult | None = None
    training_results_2nd: SecondStageResult | None = None
    df_atomic_percentage_samples: pd.DataFrame | None = None
    df_atomic_percentage_samples_2nd: pd.DataFrame | None = None
    gp_result: GPFluxResult | None = None
    noise_analysis: tuple[np.ndarray, np.ndarray] | None = None
    denoise_intensity_pair: tuple[np.ndarray, np.ndarray] | None = None
    df_denoise_atomic_samples: pd.DataFrame | None = None
    df_peak_energy_shifts: pd.DataFrame | None = None
    diagnostics_result: DiagnosticsResult | None = None
    denoise_comparison: DenoiseComparisonResult | None = None
    gp_hyperparameter_convergence: GPHyperparameterConvergenceResult | None = (
        None
    )
    shirley_background_plot: ShirleyBackgroundPlotData | None = None
    sliding_window_plot: SlidingWindowPlotData | None = None
    matched_prediction_indices: (
        dict[str, list[tuple[int, int, int]]] | None
    ) = None
    matched_prediction_indices_2nd: (
        dict[str, list[tuple[int, int, int]]] | None
    ) = None
