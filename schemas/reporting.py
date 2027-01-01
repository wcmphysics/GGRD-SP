"""Evaluation, quantification, and visualization schemas (Stages 12-14)."""

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

PlotMode = StrictBool | Literal["save_only"]


@dataclass(frozen=True)
class PlotCatalogEntry:
    """Single source-of-truth metadata entry for a toggleable plot."""

    name: str
    order: int
    default_mode: PlotMode = False


PLOT_CATALOG: tuple[PlotCatalogEntry, ...] = (
    PlotCatalogEntry("pairing_timeline", 10, False),
    PlotCatalogEntry("flux_and_averaged_intensity", 20, False),
    PlotCatalogEntry("max_intensity", 30, False),
    PlotCatalogEntry("normalized_max_intensity", 40, False),
    PlotCatalogEntry("gp_die_flux_timeline", 50, False),
    PlotCatalogEntry("gp_die_flux_kernel_contributions", 60, False),
    PlotCatalogEntry("energy_shift_diagnostics", 70, True),
    PlotCatalogEntry("intensity_ratio_diagnostics", 80, True),
    PlotCatalogEntry("spot_overlap_diagnostics", 90, True),
    PlotCatalogEntry("exploded_spectrum_view", 95, True),
    PlotCatalogEntry("tool_comparison", 100, False),
    PlotCatalogEntry("shirley_background", 110, False),
    PlotCatalogEntry("spectral_noise_analysis", 120, False),
    PlotCatalogEntry("gp_hyperparameter_convergence", 130, False),
    PlotCatalogEntry("sliding_window_slices", 140, True),
    PlotCatalogEntry("denoise_spectrum_comparison", 150, False),
    PlotCatalogEntry("denoise_atomic_percentage_mae", 160, False),
    PlotCatalogEntry("denoise_comparison", 170, False),
    PlotCatalogEntry("training_history", 200, True),
    PlotCatalogEntry("prediction_comparison", 210, True),
    PlotCatalogEntry("regional_spectrum_distribution", 220, False),
    PlotCatalogEntry("split_spectrum_distribution", 230, False),
    PlotCatalogEntry("atomic_percentage_distributions", 240, False),
    PlotCatalogEntry("atomic_percentage_mae", 250, True),
    PlotCatalogEntry("second_stage_comparison", 260, False),
    PlotCatalogEntry("ranked_spectrum_comparison", 265, False),
)
PLOT_ORDER_MAP: dict[str, int] = {e.name: e.order for e in PLOT_CATALOG}


def is_plot_active(mode: Any) -> bool:
    """Return True when a plot mode renders output (True or 'save_only')."""
    if isinstance(mode, bool):
        return mode
    if mode == "save_only":
        return True
    raise ValueError(f"Invalid plot mode {mode!r}. Expected True, False, or 'save_only'.")


def is_save_only_mode(global_mode: Any, plot_mode: Any) -> bool:
    """Return True when a plot must be saved and closed without showing."""
    is_plot_active(global_mode)
    is_plot_active(plot_mode)
    return global_mode == "save_only" or plot_mode == "save_only"


class PlotTogglesConfig(BaseModel):
    """Canonical per-plot mode switches (True, False, or 'save_only')."""

    atomic_percentage_distributions: PlotMode = False
    atomic_percentage_mae: PlotMode = True
    denoise_atomic_percentage_mae: PlotMode = False
    denoise_comparison: PlotMode = False
    denoise_spectrum_comparison: PlotMode = False
    energy_shift_diagnostics: PlotMode = True
    exploded_spectrum_view: PlotMode = True
    flux_and_averaged_intensity: PlotMode = False
    gp_die_flux_kernel_contributions: PlotMode = False
    gp_die_flux_timeline: PlotMode = False
    gp_hyperparameter_convergence: PlotMode = False
    intensity_ratio_diagnostics: PlotMode = True
    max_intensity: PlotMode = False
    normalized_max_intensity: PlotMode = False
    pairing_timeline: PlotMode = False
    prediction_comparison: PlotMode = True
    ranked_spectrum_comparison: PlotMode = False
    regional_spectrum_distribution: PlotMode = False
    second_stage_comparison: PlotMode = False
    shirley_background: PlotMode = False
    sliding_window_slices: PlotMode = True
    spectral_noise_analysis: PlotMode = False
    split_spectrum_distribution: PlotMode = False
    spot_overlap_diagnostics: PlotMode = True
    tool_comparison: PlotMode = False
    training_history: PlotMode = True
    model_config = ConfigDict(extra="forbid")


class MetricsReportConfig(BaseModel):
    """Quantitative performance reporting configuration."""

    splits: list[str] = Field(default_factory=lambda: ["train", "test"])
    metrics: list[str] = Field(
        default_factory=lambda: [
            "peak_error_percentage",
            "chebyshev_error_peak_normalized_percentage",
        ]
    )
    model_config = ConfigDict(extra="allow")


class QuantificationConfig(BaseModel):
    """Shirley background subtraction and atomic percentage calculation."""

    subject: str | None = None
    measurement_id: str | None = None
    rsf_table: dict[str, float] | None = None
    default_endpoint_strategy: str = "minima"
    default_endpoint_average_ev: float = Field(1.0, gt=0.0)
    region_endpoint_config: dict[str, Any] | None = None
    smooth_search: bool = False
    max_iter: int = Field(50, gt=0)
    tol: float = Field(1e-5, gt=0.0)
    model_config = ConfigDict(extra="allow")


def _default_measurement_ids() -> dict[str, str | None]:
    """Return default per-split None measurement ID map."""
    return {"train": None, "val": None, "test": None}


class PredictionComparisonPlotConfig(BaseModel):
    """Session and die selection for prediction_comparison plots."""

    die: int = Field(0, ge=0)
    error_ylim_min: float = Field(10.0, gt=0.0)
    measurement_id: str | None = None
    measurement_ids: dict[str, str | None] = Field(default_factory=_default_measurement_ids)
    use_original_intensity: bool = False
    model_config = ConfigDict(extra="allow")


class RankedMeasurementIdsConfig(BaseModel):
    """Optional explicit source or target measurement IDs per rank slot."""

    bottom: str | None = None
    middle: str | None = None
    top: str | None = None
    model_config = ConfigDict(extra="forbid")


class RankedSpectrumComparisonPlotConfig(BaseModel):
    """Configuration for Bottom/Middle/Top ranked test spectrum triptych."""

    die: int = Field(0, ge=0)
    major_element: str | None = None
    measurement_ids: RankedMeasurementIdsConfig = Field(default_factory=RankedMeasurementIdsConfig)
    use_original_intensity: bool = False
    model_config = ConfigDict(extra="allow")


class AtomicPercentagePlotConfig(BaseModel):
    """Split selection for atomic percentage diagnostic plots."""

    splits: list[str] | None = Field(default_factory=lambda: ["train", "test"])
    model_config = ConfigDict(extra="allow")


ExplodedViewMode = Literal["spectrum", "difference", "both"]


class ExplodedSpectrumViewPlotConfig(BaseModel):
    """Configuration for chronological exploded standardized spectra views."""

    die: int = Field(0, ge=0)
    mode: ExplodedViewMode = "difference"
    difference_scale: float = Field(1.0, gt=0.0, allow_inf_nan=False)
    offset_ratio: float = Field(0.45, gt=0.0, allow_inf_nan=False)
    invert_x: StrictBool = True
    model_config = ConfigDict(extra="allow")


class VisualizationConfig(BaseModel):
    """Diagnostic plotting switches and global display options."""

    show_plots: PlotMode = True
    plots: PlotTogglesConfig = Field(default_factory=PlotTogglesConfig)
    atomic_percentage: AtomicPercentagePlotConfig = Field(default_factory=AtomicPercentagePlotConfig)
    exploded_spectrum_view: ExplodedSpectrumViewPlotConfig = Field(default_factory=ExplodedSpectrumViewPlotConfig)
    prediction_comparison: PredictionComparisonPlotConfig = Field(default_factory=PredictionComparisonPlotConfig)
    ranked_spectrum_comparison: RankedSpectrumComparisonPlotConfig = Field(
        default_factory=RankedSpectrumComparisonPlotConfig
    )
    model_config = ConfigDict(extra="allow")
