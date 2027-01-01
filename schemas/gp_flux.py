"""Gaussian Process die flux modeling schemas (Stage 6)."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from schemas.common import validate_strict_optional_seed


class GPFluxTimeContinuous(BaseModel):
    """Continuous temporal covariance component."""

    type: str = "rbf"
    initial_lengthscale: float = Field(5.0, gt=0.0)
    model_config = ConfigDict(extra="allow")


class GPFluxTimeJump(BaseModel):
    """Learnable sigmoid maintenance baseline shift kernel."""

    initial_step_time_days: float = 10.0
    initial_steepness: float = Field(2.0, gt=0.0)
    learn_step_time: bool = True
    model_config = ConfigDict(extra="allow")


class GPFluxDie(BaseModel):
    """Die spatial index covariance component."""

    type: str = "index"
    num_dies: int = Field(9, gt=0)
    rank: int = Field(2, gt=0)
    model_config = ConfigDict(extra="allow")


class GPFluxKernel(BaseModel):
    """Composite covariance kernel specification for die flux."""

    time_continuous: list[GPFluxTimeContinuous] = Field(default_factory=lambda: [GPFluxTimeContinuous()], min_length=1)
    time_jump: list[GPFluxTimeJump] = Field(default_factory=lambda: [GPFluxTimeJump()])
    die: GPFluxDie = Field(default_factory=GPFluxDie)
    composition: str = "product_with_jump"
    model_config = ConfigDict(extra="allow")


class GPFluxTraining(BaseModel):
    """Optimization hyperparameters for exact GP flux regression."""

    num_iterations: int = Field(150, gt=0)
    learning_rate: float = Field(0.05, gt=0.0)
    convergence_tolerance: float = Field(1e-4, ge=0.0)
    convergence_patience: int = Field(10, ge=1)
    model_config = ConfigDict(extra="allow")


class GPFluxPlot(BaseModel):
    """Diagnostic visualization options for die flux drift."""

    plot_die: int = Field(0, ge=0)
    model_config = ConfigDict(extra="allow")


class GPFluxConfig(BaseModel):
    """Gaussian Process die flux drift and aging modeling parameters."""

    apply_gp_flux: bool | None = None
    reference_date: str = "2026-01-01"
    unpaired_split: str = "train"
    target_column: str = "total_flux_single_die"
    kernel: GPFluxKernel = Field(default_factory=GPFluxKernel)
    training: GPFluxTraining = Field(default_factory=GPFluxTraining)
    plot: GPFluxPlot = Field(default_factory=GPFluxPlot)
    seed: int | None = Field(None, ge=0)
    model_config = ConfigDict(extra="allow")

    @field_validator("apply_gp_flux", mode="before")
    @classmethod
    def validate_strict_apply_gp_flux(cls, val: Any) -> bool | None:
        """Require None or explicit boolean for apply_gp_flux."""
        if val is None:
            return None
        if not isinstance(val, bool):
            raise ValueError(f"apply_gp_flux must be None or a boolean, got {val!r}.")
        return val

    @field_validator("seed", mode="before")
    @classmethod
    def validate_strict_seed(cls, val: Any) -> int | None:
        """Reject booleans and non-integers when seed is set."""
        return validate_strict_optional_seed(val, "gp_flux.seed")
