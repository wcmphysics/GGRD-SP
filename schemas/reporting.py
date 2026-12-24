"""Evaluation, quantification, and visualization schemas (Stages 11-13)."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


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

    material: str | None = None
    measurement_id: str | None = None
    rsf_table: dict[str, float] | None = None
    default_endpoint_strategy: str = "minima"
    default_endpoint_average_ev: float = Field(1.0, gt=0.0)
    region_endpoint_config: dict[str, Any] | None = None
    smooth_search: bool = False
    max_iter: int = Field(50, gt=0)
    tol: float = Field(1e-5, gt=0.0)
    model_config = ConfigDict(extra="allow")


class PredictionComparisonPlotConfig(BaseModel):
    """Session and die selection for prediction_comparison plots."""

    die: int = Field(0, ge=0)
    error_ylim_min: float = Field(10.0, gt=0.0)
    measurement_id: str | None = None
    measurement_ids: dict[str, str | None] = Field(
        default_factory=lambda: {"train": None, "val": None, "test": None}
    )
    use_original_intensity: bool = False
    model_config = ConfigDict(extra="allow")


class AtomicPercentagePlotConfig(BaseModel):
    """Split selection for atomic percentage diagnostic plots."""

    splits: list[str] | None = Field(default_factory=lambda: ["train", "test"])
    model_config = ConfigDict(extra="allow")


class VisualizationConfig(BaseModel):
    """Diagnostic plotting switches and global display options."""

    show_plots: bool = True
    plots: dict[str, bool] = Field(default_factory=dict)
    atomic_percentage: AtomicPercentagePlotConfig = Field(
        default_factory=AtomicPercentagePlotConfig
    )
    prediction_comparison: PredictionComparisonPlotConfig = Field(
        default_factory=PredictionComparisonPlotConfig
    )
    model_config = ConfigDict(extra="allow")
