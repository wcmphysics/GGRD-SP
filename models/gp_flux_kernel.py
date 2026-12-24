"""Composite Gaussian Process kernels and ExactGP model for die flux."""

import math
from typing import Any

import gpytorch
import torch

_MATERN_NU_MAP: dict[str, float] = {
    "matern52": 2.5,
    "matern32": 1.5,
    "matern12": 0.5,
}
_VALID_TIME_KERNEL_TYPES: tuple[str, ...] = ("rbf", *_MATERN_NU_MAP.keys())
_VALID_DIE_KERNEL_TYPES: tuple[str, ...] = ("index", "rbf")


class SigmoidStepKernel(gpytorch.kernels.Kernel):
    """Sigmoid-based step jump covariance kernel for abrupt baseline shifts.

    k(t1, t2) = s(t1) * s(t2), s(t) = sigmoid(steepness * (t - step_time)).
    """

    is_stationary = False
    has_lengthscale = False

    def __init__(
        self,
        step_time: float = 10.0,
        steepness: float = 2.0,
        learn_step_time: bool = True,
        active_dims: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(active_dims=active_dims, **kwargs)
        step_tensor = torch.tensor([float(step_time)])
        if learn_step_time:
            self.register_parameter(
                name="raw_step_time",
                parameter=torch.nn.Parameter(step_tensor),
            )
        else:
            self.register_buffer("raw_step_time", step_tensor)
        s_val = float(steepness)
        if not math.isfinite(s_val) or s_val <= 0.0:
            raise ValueError(
                "SigmoidStepKernel steepness must be finite and > 0.0, "
                f"got {steepness!r}."
            )
        raw_steep_init = math.log(math.expm1(s_val)) if s_val < 20.0 else s_val
        self.register_parameter(
            name="raw_steepness",
            parameter=torch.nn.Parameter(torch.tensor([raw_steep_init])),
        )

    @property
    def step_time(self) -> torch.Tensor:
        """Return the transition center time in days."""
        return self.raw_step_time

    @property
    def steepness(self) -> torch.Tensor:
        """Return constrained positive transition steepness."""
        return torch.nn.functional.softplus(self.raw_steepness)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        diag: bool = False,
        **params: Any,
    ) -> torch.Tensor:
        """Compute sigmoid step covariance matrix between x1 and x2."""
        del params
        s1 = torch.sigmoid(self.steepness * (x1 - self.step_time))
        s2 = torch.sigmoid(self.steepness * (x2 - self.step_time))
        if diag:
            return (s1 * s2).squeeze(-1)
        return torch.matmul(s1, s2.transpose(-1, -2))


def _build_time_base_kernel(k_type: str) -> gpytorch.kernels.Kernel:
    """Build a continuous temporal base kernel, failing on unknown type."""
    if k_type == "rbf":
        return gpytorch.kernels.RBFKernel(active_dims=[0])
    if k_type in _MATERN_NU_MAP:
        return gpytorch.kernels.MaternKernel(
            nu=_MATERN_NU_MAP[k_type], active_dims=[0]
        )
    raise ValueError(
        f"Unknown GP flux time_continuous kernel type {k_type!r}. "
        f"Expected one of {_VALID_TIME_KERNEL_TYPES}."
    )


def _build_die_kernel(die_cfg: dict[str, Any]) -> gpytorch.kernels.Kernel:
    """Build the die covariance kernel, failing on unknown type."""
    die_type = str(die_cfg.get("type", "index")).lower()
    if die_type == "index":
        return gpytorch.kernels.IndexKernel(
            num_tasks=int(die_cfg.get("num_dies", 9)),
            rank=int(die_cfg.get("rank", 2)),
            active_dims=[1],
        )
    if die_type == "rbf":
        base_d = gpytorch.kernels.RBFKernel(active_dims=[1])
        base_d.lengthscale = float(die_cfg.get("initial_lengthscale", 1.0))
        return gpytorch.kernels.ScaleKernel(base_d)
    raise ValueError(
        f"Unknown GP flux die kernel type {die_type!r}. "
        f"Expected one of {_VALID_DIE_KERNEL_TYPES}."
    )


def build_composite_kernel(
    kernel_config: dict[str, Any] | None = None,
) -> gpytorch.kernels.Kernel:
    """Build a configurable composite GPyTorch covariance kernel."""
    cfg = kernel_config or {}
    t_configs = cfg.get(
        "time_continuous", [{"type": "rbf", "initial_lengthscale": 5.0}]
    )
    jump_configs = cfg.get("time_jump", [{}])
    die_cfg = cfg.get("die", {})
    comp = cfg.get("composition", "product_with_jump")

    continuous = []
    for t_cfg in t_configs:
        k_type = str(t_cfg.get("type", "rbf")).lower()
        base_t = _build_time_base_kernel(k_type)
        base_t.lengthscale = float(t_cfg.get("initial_lengthscale", 5.0))
        continuous.append(gpytorch.kernels.ScaleKernel(base_t))
    k_time_cont = gpytorch.kernels.AdditiveKernel(*continuous)

    jumps = []
    for t_jump_cfg in jump_configs:
        step_kern = SigmoidStepKernel(
            step_time=float(t_jump_cfg.get("initial_step_time_days", 10.0)),
            steepness=float(t_jump_cfg.get("initial_steepness", 2.0)),
            learn_step_time=bool(t_jump_cfg.get("learn_step_time", True)),
            active_dims=[0],
        )
        jumps.append(gpytorch.kernels.ScaleKernel(step_kern))
    k_time = gpytorch.kernels.AdditiveKernel(*continuous, *jumps)
    k_die = _build_die_kernel(die_cfg)

    if comp == "additive":
        return k_time + k_die
    if comp == "product":
        return k_time_cont * k_die
    if comp in ("product_with_jump", "composite", "time_times_die"):
        return k_time * k_die
    raise ValueError(
        f"Unknown GP flux kernel composition {comp!r}. "
        "Expected 'additive', 'product', or 'product_with_jump'."
    )


class DieFluxExactGPModel(gpytorch.models.ExactGP):
    """Exact Gaussian Process Regression model for die total flux prediction."""

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.GaussianLikelihood,
        kernel_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = build_composite_kernel(kernel_config)

    def forward(
        self, x: torch.Tensor
    ) -> gpytorch.distributions.MultivariateNormal:
        """Compute the prior MultivariateNormal distribution at inputs x."""
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )
