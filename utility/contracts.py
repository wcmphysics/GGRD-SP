"""Typed stage contract containers for explicit GGRD-SP data flow."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from utility.bundle import SpectralDataBundle

__all__ = [
    "DatasetEncodingSpec",
    "DenoiseResult",
    "NoiseAnalysisResult",
    "NormalizationResult",
    "PreprocessResult",
    "SplitResult",
    "StandardizationResult",
    "VisualizationInputs",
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


@dataclass
class VisualizationInputs:
    """Canonical Stage 13 artifact payload with zero duplicate aliases."""

    data_original: SpectralDataBundle
    data_predicted: SpectralDataBundle | None = None
    data_original_2nd: SpectralDataBundle | None = None
    data_predicted_2nd: SpectralDataBundle | None = None
    training_results: dict[str, Any] | None = None
    training_results_2nd: dict[str, Any] | None = None
    df_atomic_percentage_samples: pd.DataFrame | None = None
    df_atomic_percentage_samples_2nd: pd.DataFrame | None = None
    gp_bundle: dict[str, Any] | None = None
    noise_analysis: tuple[np.ndarray, np.ndarray] | None = None
    denoise_intensity_pair: tuple[np.ndarray, np.ndarray] | None = None
    df_denoise_atomic_samples: pd.DataFrame | None = None
    df_peak_energy_shifts: pd.DataFrame | None = None
    df_intensity_ratios: pd.DataFrame | None = None
