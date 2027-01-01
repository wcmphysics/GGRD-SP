"""Noise analysis and spectral denoising schemas (Stage 4)."""

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.common import validate_strict_optional_seed

_VALID_DENOISE_METHODS: tuple[str, ...] = ("savgol", "wavelet", "fourier", "gp")


class NoiseKernelConfig(BaseModel):
    """Kernel covariance options for spectral noise decomposition."""

    type: Literal["rbf", "matern12", "matern32", "matern52"] = "matern52"
    initial_lengthscale_ev: float = Field(1.0, gt=0.0)
    min_lengthscale_ev: float | None = None
    min_lengthscale_points: float | None = 3.0
    max_lengthscale_ev: float | None = None
    model_config = ConfigDict(extra="allow")


class NoiseTrainingConfig(BaseModel):
    """Training iterations for Gaussian Process noise estimation."""

    num_iterations: int = Field(100, gt=0)
    learning_rate: float = Field(0.1, gt=0.0)
    model_config = ConfigDict(extra="allow")


class NoiseAnalysisConfig(BaseModel):
    """Spectral noise estimation and SNR quantification configuration."""

    apply_noise_analysis: bool | None = None
    method: Literal["gp", "savgol", "wavelet", "fourier"] = "gp"
    splits: list[str] | None = None
    dies: list[int] | None = None
    regions: list[str] | None = None
    batch_size: int = Field(64, gt=0)
    unpaired_split: str | None = "train"
    kernel: NoiseKernelConfig = Field(default_factory=NoiseKernelConfig)
    noise_model: Literal["homoscedastic", "poisson_scaled"] = "homoscedastic"
    confidence_type: Literal["observation", "latent"] = "observation"
    training: NoiseTrainingConfig = Field(default_factory=NoiseTrainingConfig)
    seed: int | None = Field(None, ge=0)
    model_config = ConfigDict(extra="allow")

    @field_validator("apply_noise_analysis", mode="before")
    @classmethod
    def validate_strict_apply_noise_analysis(cls, val: Any) -> bool | None:
        """Require None or explicit boolean for apply_noise_analysis."""
        if val is None:
            return None
        if not isinstance(val, bool):
            raise ValueError(f"apply_noise_analysis must be None or a boolean, got {val!r}.")
        return val

    @field_validator("seed", mode="before")
    @classmethod
    def validate_strict_seed(cls, val: Any) -> int | None:
        """Reject booleans and non-integers when seed is set."""
        return validate_strict_optional_seed(val, "noise_analysis.seed")

    @field_validator("splits", "dies", "regions")
    @classmethod
    def validate_non_empty_filters(cls, val: list[Any] | None, info: Any) -> list[Any] | None:
        """Reject empty filter lists."""
        if val is not None and len(val) == 0:
            raise ValueError(f"'{info.field_name}' must be None or a non-empty list, got {val!r}.")
        return val


class DenoiseSavgolConfig(BaseModel):
    """Savitzky-Golay polynomial filtering hyperparameters."""

    window_length: int = Field(11, gt=2)
    polynomial_order: int = Field(3, ge=1)
    boundary_mode: Literal["interp", "mirror", "nearest", "constant", "wrap"] = "interp"
    window_length_ev: float | None = Field(None, gt=0.0)
    snr_definition: Literal["range", "std"] = "range"
    confidence_z: float = Field(1.96, gt=0.0)
    model_config = ConfigDict(extra="allow")

    @field_validator("window_length")
    @classmethod
    def validate_window_length_odd(cls, val: int) -> int:
        """Ensure window_length is a positive odd integer."""
        if val % 2 == 0:
            raise ValueError(f"window_length must be an odd integer, got {val}")
        return val

    @model_validator(mode="after")
    def validate_window_exceeds_order(self) -> Self:
        """Require window_length > polynomial_order when fixed in points."""
        if self.window_length_ev is None and self.window_length <= self.polynomial_order:
            raise ValueError(
                f"window_length ({self.window_length}) must be strictly "
                f"greater than polynomial_order ({self.polynomial_order})."
            )
        return self


class DenoiseWaveletConfig(BaseModel):
    """Wavelet shrinkage decomposition hyperparameters."""

    transform_type: Literal["stationary", "discrete"] = "stationary"
    wavelet_name: str = "sym4"
    decomposition_level: int = Field(2, ge=1)
    threshold_mode: Literal["soft", "hard"] = "soft"
    threshold_rule: Literal["universal", "bayes"] = "universal"
    threshold_scale: float = Field(1.0, gt=0.0)
    boundary_mode: str = "symmetric"
    snr_definition: Literal["range", "std"] = "range"
    confidence_z: float = Field(1.96, gt=0.0)
    model_config = ConfigDict(extra="allow")


class DenoiseFourierConfig(BaseModel):
    """Frequency-domain filtering hyperparameters."""

    filter_type: Literal["dct", "butterworth"] = "dct"
    cutoff_ratio: float = Field(0.25, gt=0.0, lt=1.0)
    cutoff_ev: float | None = Field(None, gt=0.0)
    filter_order: int = Field(4, ge=1)
    rolloff_type: Literal["butterworth", "gaussian", "brickwall"] = "butterworth"
    padding_mode: Literal["even", "odd", "constant"] = "even"
    snr_definition: Literal["range", "std"] = "range"
    confidence_z: float = Field(1.96, gt=0.0)
    model_config = ConfigDict(extra="allow")


class FourierComparisonFilterConfig(BaseModel):
    """One filter shown in the Fourier comparison."""

    filter_type: Literal["dct", "butterworth"]
    cutoff_ratio: float = Field(gt=0.0, lt=1.0)
    filter_order: int = Field(ge=1)


class ComparisonSpectrumConfig(BaseModel):
    """Identify a spectrum for the denoising comparison."""

    measurement_id: str | None = None
    die: int
    region: str


class ComparisonSavgolConfig(BaseModel):
    """Savgol settings for one comparison curve."""

    window_length: int = Field(ge=3)
    polynomial_order: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        """Require an odd window longer than the polynomial order."""
        if self.window_length % 2 != 1 or self.window_length <= self.polynomial_order:
            raise ValueError("window_length must be odd and greater than polynomial_order")
        return self


class ComparisonWaveletConfig(BaseModel):
    """Stationary wavelet settings for one comparison curve."""

    wavelet_name: str
    decomposition_level: int = Field(ge=1)
    threshold_mode: Literal["soft", "hard"]
    threshold_rule: Literal["universal", "bayes"]
    threshold_scale: float = Field(gt=0)


class DenoiseComparisonConfig(BaseModel):
    """Settings for the standalone denoising comparison."""

    spectrum: ComparisonSpectrumConfig
    output_directory: str
    fourier: list[FourierComparisonFilterConfig] = Field(min_length=1)
    savgol: list[ComparisonSavgolConfig] = Field(min_length=1)
    wavelet: list[ComparisonWaveletConfig] = Field(min_length=1)


class DenoiseGPConfig(BaseModel):
    """Gaussian process filtering hyperparameters."""

    kernel: NoiseKernelConfig = Field(default_factory=NoiseKernelConfig)
    noise_model: Literal["homoscedastic", "poisson_scaled"] = "homoscedastic"
    poisson_weight_floor: float = Field(1e-2, gt=0.0)
    training: NoiseTrainingConfig = Field(default_factory=NoiseTrainingConfig)
    confidence_type: Literal["observation", "latent"] = "observation"
    confidence_z: float = Field(1.96, gt=0.0)
    snr_definition: Literal["range", "std"] = "range"
    device: str = "cpu"
    show_progress: bool = True
    batch_size: int = Field(64, gt=0)
    num_workers: int = Field(0, ge=0)
    batch_verify_rtol: float | None = Field(None, gt=0.0)
    model_config = ConfigDict(extra="allow")


def _validate_region_denoise_entry(region: str, override: Any) -> None:
    """Validate structure and method name for one region override dict."""
    if not isinstance(override, dict):
        raise ValueError(f"region_configs[{region!r}] must be a dict, got {override!r}.")
    allowed_keys = {"method", *_VALID_DENOISE_METHODS}
    extra_keys = set(override) - allowed_keys
    if extra_keys:
        raise ValueError(
            f"Unknown keys {sorted(extra_keys)} in region_configs[{region!r}]. Allowed: {sorted(allowed_keys)}."
        )
    if "method" in override:
        method = str(override["method"]).lower()
        if method not in _VALID_DENOISE_METHODS:
            raise ValueError(
                f"Invalid method={override['method']!r} for region {region!r}; choose one of {_VALID_DENOISE_METHODS}."
            )
    for sub_method in _VALID_DENOISE_METHODS:
        if sub_method in override and not isinstance(override[sub_method], dict):
            raise ValueError(
                f"region_configs[{region!r}][{sub_method!r}] must be a dict, got {override[sub_method]!r}."
            )


class DenoiseConfig(BaseModel):
    """Regional de-noising execution configuration."""

    apply_denoise: bool | None = None
    method: Literal["savgol", "wavelet", "fourier", "gp"] = "savgol"
    regions: list[str] = Field(default_factory=lambda: ["Cl2p", "Ti2p"])
    apply_to: Literal["both", "source", "target"] = "both"
    source_tool: str | None = None
    target_tool: str | None = None
    subject: str | None = None
    snr_definition: Literal["range", "std"] = "range"
    confidence_z: float = Field(1.96, gt=0.0)
    savgol: DenoiseSavgolConfig = Field(default_factory=DenoiseSavgolConfig)
    wavelet: DenoiseWaveletConfig = Field(default_factory=DenoiseWaveletConfig)
    fourier: DenoiseFourierConfig = Field(default_factory=DenoiseFourierConfig)
    denoise_comparison: DenoiseComparisonConfig | None = None
    gp: DenoiseGPConfig = Field(default_factory=DenoiseGPConfig)
    region_configs: dict[str, Any] = Field(default_factory=dict)
    quantification: dict[str, Any] | None = None
    rsf_table: dict[str, float] | None = None
    model_config = ConfigDict(extra="allow")

    @field_validator("apply_denoise", mode="before")
    @classmethod
    def validate_strict_apply_denoise(cls, val: Any) -> bool | None:
        """Require None or explicit boolean for apply_denoise."""
        if val is None:
            return None
        if not isinstance(val, bool):
            raise ValueError(f"apply_denoise must be None or a boolean, got {val!r}.")
        return val

    @field_validator("region_configs")
    @classmethod
    def validate_region_overrides(cls, val: dict[str, Any]) -> dict[str, Any]:
        """Validate per-region override mappings."""
        for region, override in val.items():
            _validate_region_denoise_entry(region, override)
        return val


class NoisePlotConfig(BaseModel):
    """Diagnostic noise visualization configuration."""

    plots: list[str] = Field(default_factory=list)
    model_config = ConfigDict(extra="allow")
