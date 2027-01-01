"""Role-tailored @runtime_checkable package protocols for GGRD-SP.

Kept strictly inside Tier 3 (``schemas/``) with zero imports from other
project packages so Tier-1 and Tier-2 implementations can satisfy contracts
without circular dependencies or upward imports.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, Self, runtime_checkable

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle

__all__ = [
    "BatchSpectrumPredictor",
    "BundleTransformer",
    "DiagnosticAnalyzer",
    "FilterBatchResult",
    "InvertibleBundleTransformer",
    "NamedFigure",
    "PlotSpec",
    "RequiredInput",
    "SessionSplitter",
    "SpectralFilter",
    "SpectralMetricSpec",
    "SpectralModel1D",
    "SplitAssignment",
    "SplitSpec",
    "TrialObserver",
    "TrialRecord",
]


@dataclass(frozen=True)
class SplitSpec:
    """Typed session-level splitting request for a ``SessionSplitter``."""

    method: str
    source_tool: str
    target_tool: str
    train_ratio: float = 0.5
    val_ratio: float = 0.2
    test_ratio: float = 0.3
    seed: int | None = None
    allow_unassigned: bool = False
    direct_assignment: Mapping[str, list[str]] | None = None
    subject_splits: Mapping[str, Mapping[str, float]] | None = None


@dataclass(frozen=True)
class SplitAssignment:
    """Typed session-to-split partition produced by a ``SessionSplitter``."""

    measurement_mapping: dict[str, str]
    session_splits: dict[str, set[str]]


@dataclass(frozen=True)
class FilterBatchResult:
    """Output batch returned by one ``SpectralFilter.filter_batch`` call."""

    intensities_denoised: np.ndarray
    signal_estimate: np.ndarray | None = None
    noise_sigma: np.ndarray | None = None
    snr: np.ndarray | None = None
    lengthscale: np.ndarray | None = None


@dataclass(frozen=True)
class TrialRecord:
    """One completed Bayesian optimization trial notification payload."""

    trial_index: int
    parameters: Mapping[str, Any]
    val_loss: float
    best_epoch: int
    status: str = "completed"
    error_message: str | None = None


@dataclass(frozen=True)
class RequiredInput:
    """Declaration of a Stage 14 input required before rendering a plot."""

    attr: str
    feature_label: str
    config_hint: str


@dataclass(frozen=True)
class NamedFigure:
    """One pure Matplotlib Figure and its canonical output stem/filename."""

    stem: str
    figure: Any
    save_dpi: int | None = None
    bbox_inches: str | None = None
    rendered_name: str | None = None


@runtime_checkable
class SessionSplitter(Protocol):
    """Contract for partitioning paired measurement sessions into splits."""

    def partition(self, df_meta: pd.DataFrame, spec: SplitSpec) -> SplitAssignment:
        """Assign each paired session to train/val/test."""
        ...


@runtime_checkable
class BundleTransformer(Protocol):
    """Stateful Stage 5 spectral bundle transformer contract."""

    def fit(self, bundle: SpectralDataBundle) -> Self:
        """Fit statistics strictly on active training rows."""
        ...

    def transform(self, bundle: SpectralDataBundle) -> SpectralDataBundle:
        """Return a new transformed SpectralDataBundle without mutating input."""
        ...


@runtime_checkable
class InvertibleBundleTransformer(BundleTransformer, Protocol):
    """Stateful Stage 5 transformer supporting exact inverse scaling."""

    def inverse_transform(self, bundle: SpectralDataBundle) -> SpectralDataBundle:
        """Invert transformation back to the pre-transform intensity scale."""
        ...


@runtime_checkable
class SpectralMetricSpec(Protocol):
    """Contract for one vectorized spectral transfer evaluation metric."""

    @property
    def name(self) -> str: ...

    @property
    def column(self) -> str: ...

    def compute(
        self,
        target_2d: np.ndarray,
        predicted_2d: np.ndarray,
        target_max_1d: np.ndarray,
    ) -> np.ndarray:
        """Compute per-spectrum metric array of shape ``(N,)``."""
        ...


@runtime_checkable
class SpectralFilter(Protocol):
    """Contract for a registered Stage 4 denoising/noise-analysis filter."""

    name: str

    def resolve_config(self, raw_cfg: Mapping[str, Any]) -> Any:
        """Validate and resolve filter-specific configuration parameters."""
        ...

    def filter_batch(
        self,
        intensities_2d: np.ndarray,
        energies_2d: np.ndarray,
        df_meta: pd.DataFrame,
        cfg: Any,
    ) -> FilterBatchResult:
        """Filter a batch of equal-length spectra."""
        ...


@runtime_checkable
class SpectralModel1D(Protocol):
    """Contract shared by PyTorch 1D spectral transfer models."""

    def forward(
        self,
        x: Any,
        *,
        cond: Any = None,
        energy: Any = None,
        shortcut_cond: Any = None,
        halo_bounds: Any = None,
    ) -> Any:
        """Run forward spectral transfer mapping."""
        ...

    def get_context_halo_radius(self) -> int:
        """Return required halo context radius in grid points."""
        ...

    def get_l2_regularization(self) -> Any:
        """Return scalar L2 regularization tensor over model weights."""
        ...

    def fuse_for_eval(self) -> Self:
        """Return an eval-mode fused copy (e.g., Conv1d + BatchNorm folded)."""
        ...


@runtime_checkable
class BatchSpectrumPredictor(Protocol):
    """Contract for Stage 10/11 batched spectral inference predictors."""

    def predict_bundle(
        self,
        source_bundle: SpectralDataBundle,
        request: Any,
    ) -> SpectralDataBundle:
        """Predict target-tool spectra for eligible rows in ``source_bundle``."""
        ...


@runtime_checkable
class TrialObserver(Protocol):
    """Observer callback interface for Bayesian optimization search runs."""

    def on_search_start(self, meta: Mapping[str, Any]) -> None:
        """Called once before evaluating the first BO trial."""
        ...

    def on_trial_complete(self, record: TrialRecord) -> None:
        """Called after each trial finishes or fails."""
        ...


@runtime_checkable
class DiagnosticAnalyzer(Protocol):
    """Contract for a Stage 14 compute-only diagnostic analyzer."""

    name: str
    trigger_plots: frozenset[str]

    def analyze(
        self,
        bundle: SpectralDataBundle,
        request: Any,
    ) -> Mapping[str, Any]:
        """Compute diagnostic tables/artifacts without plotting side effects."""
        ...


@runtime_checkable
class PlotSpec(Protocol):
    """Pure-figure builder specification consumed by visualization dispatch."""

    name: str
    order: int
    required_inputs: tuple[RequiredInput, ...]

    def build_figures(
        self,
        viz_inputs: Any,
        ctx: Any,
    ) -> list[NamedFigure]:
        """Build pure Matplotlib Figure objects with zero disk/GUI I/O."""
        ...
