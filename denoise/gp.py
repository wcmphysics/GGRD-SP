"""Exact Gaussian Process noise decomposition and denoising for regional XPS."""

from typing import Any
import warnings

import gpytorch
import numpy as np
import pandas as pd
import torch
from linear_operator.operators import DiagLinearOperator

from denoise.common import (
    _SNR_DEFINITIONS,
    _validate_spectrum,
    run_batch_denoise,
)
from utility.config_schema import DenoiseGPConfig, resolve_subconfig

_KERNEL_TYPES: tuple[str, ...] = ("rbf", "matern12", "matern32", "matern52")
_MATERN_NU: dict[str, float] = {
    "matern52": 2.5,
    "matern32": 1.5,
    "matern12": 0.5,
}
_NOISE_MODELS: tuple[str, ...] = ("homoscedastic", "poisson_scaled")
_CONFIDENCE_TYPES: tuple[str, ...] = ("observation", "latent")


if hasattr(torch.sparse, "check_sparse_tensor_invariants"):
    torch.sparse.check_sparse_tensor_invariants.enable()


class _ScaledHomoskedasticNoise(
    gpytorch.likelihoods.noise_models.HomoskedasticNoise
):
    """Noise with variance ``sigma^2 * weights`` (one learned scalar sigma^2).

    Used for the ``poisson_scaled`` noise model where the noise variance grows
    proportionally to the signal intensity.
    """

    def __init__(self, weights: torch.Tensor, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.register_buffer("weights", weights)

    def forward(
        self,
        *params: Any,
        shape: Any = None,
        noise: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> DiagLinearOperator:
        """Return the diagonal noise covariance ``sigma^2 * weights``."""
        if noise is not None:
            return DiagLinearOperator(noise)
        return DiagLinearOperator(self.noise * self.weights)


class SpectrumExactGPModel(gpytorch.models.ExactGP):
    """Exact GP (constant mean + scaled kernel) for one regional spectrum.

    After fitting, ``energy_center``, ``intensity_scale``, ``train_energy``
    and ``noise_weights`` hold the information needed to map predictions back
    to the original energy/intensity units.
    """

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.GaussianLikelihood,
        covar_module: gpytorch.kernels.Kernel,
        batch_shape: torch.Size = torch.Size(),
    ) -> None:
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=batch_shape)
        self.covar_module = covar_module
        self.energy_center: float = 0.0
        self.intensity_scale: float = 1.0
        self.train_energy: np.ndarray = np.empty(0)
        self.noise_weights: np.ndarray = np.empty(0)

    def forward(
        self, x: torch.Tensor
    ) -> gpytorch.distributions.MultivariateNormal:
        """Return the GP prior/posterior over the latent function."""
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


def get_default_gp_denoise_config() -> dict[str, Any]:
    """Return default configuration for Gaussian Process noise analysis/denoise.

    Returns
    -------
    dict[str, Any]
        Default GP configuration dictionary from DenoiseGPConfig schema.
    """
    return resolve_subconfig(DenoiseGPConfig)


def _resolve_gp_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge user GP configuration over defaults and validate all keys."""
    if config is not None and config.get("_resolved"):
        return config
    cfg = resolve_subconfig(DenoiseGPConfig, config)
    choices = {
        ("kernel", "type"): _KERNEL_TYPES,
        "noise_model": _NOISE_MODELS,
        "confidence_type": _CONFIDENCE_TYPES,
        "snr_definition": _SNR_DEFINITIONS,
    }
    for key, valid in choices.items():
        val = cfg[key[0]][key[1]] if isinstance(key, tuple) else cfg[key]
        if val not in valid:
            raise ValueError(
                f"Invalid {key}={val!r}; choose one of {valid}."
            )
    rtol = cfg.get("batch_verify_rtol")
    if rtol is not None and (not isinstance(rtol, (int, float)) or rtol <= 0):
        raise ValueError(
            f"batch_verify_rtol must be None or > 0, got {rtol!r}."
        )
    cfg["_resolved"] = True
    return cfg


def _create_gp_likelihood(
    cfg: dict[str, Any],
    scaled_intensity: np.ndarray,
    device: torch.device,
    batch_shape: torch.Size = torch.Size(),
) -> tuple[gpytorch.likelihoods.GaussianLikelihood, np.ndarray]:
    """Create Gaussian likelihood and compute Poisson or uniform weights."""
    weights = np.ones_like(scaled_intensity)
    noise_constraint = gpytorch.constraints.GreaterThan(1e-8)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=noise_constraint, batch_shape=batch_shape
    )
    if cfg["noise_model"] == "poisson_scaled":
        weights = np.clip(scaled_intensity, cfg["poisson_weight_floor"], None)
        likelihood.noise_covar = _ScaledHomoskedasticNoise(
            torch.tensor(weights, device=device),
            noise_constraint=noise_constraint,
            batch_shape=batch_shape,
        )
    likelihood.noise = 1e-3
    return likelihood, weights


def _build_kernel(
    kernel_cfg: dict[str, Any],
    spacing: float | np.ndarray,
    energy_range: float | np.ndarray,
    batch_size: int | None = None,
) -> gpytorch.kernels.Kernel:
    """Build the scaled stationary kernel with bounded lengthscale (in eV)."""
    spacing_arr = np.asarray(spacing, float)
    range_arr = np.asarray(energy_range, float)
    ls_min = kernel_cfg["min_lengthscale_ev"]
    if ls_min is None:
        ls_min = float(kernel_cfg["min_lengthscale_points"]) * spacing_arr
    ls_min = np.broadcast_to(np.asarray(ls_min, float), spacing_arr.shape)
    ls_max = kernel_cfg["max_lengthscale_ev"]
    ls_max = (
        range_arr
        if ls_max is None
        else np.full(spacing_arr.shape, float(ls_max))
    )
    if not np.all((0 < ls_min) & (ls_min < ls_max)):
        raise ValueError(
            f"Invalid lengthscale bounds: min={ls_min.min():.4g} eV, "
            f"max={ls_max.min():.4g} eV (need 0 < min < max)."
        )
    initial = np.clip(kernel_cfg["initial_lengthscale_ev"], ls_min, ls_max)
    if batch_size is None:
        batch_shape = torch.Size()
        lower, upper, init_val = float(ls_min), float(ls_max), float(initial)
    else:
        batch_shape = torch.Size([batch_size])
        lower, upper, init_val = (
            torch.tensor(np.asarray(v, float)).view(-1, 1, 1)
            for v in (ls_min, ls_max, initial)
        )
    constraint = gpytorch.constraints.Interval(lower, upper)
    kernel_type = kernel_cfg["type"]
    if kernel_type in _MATERN_NU:
        base = gpytorch.kernels.MaternKernel(
            nu=_MATERN_NU[kernel_type],
            lengthscale_constraint=constraint,
            batch_shape=batch_shape,
        )
    else:
        base = gpytorch.kernels.RBFKernel(
            lengthscale_constraint=constraint,
            batch_shape=batch_shape,
        )
    base.lengthscale = init_val
    return gpytorch.kernels.ScaleKernel(base, batch_shape=batch_shape)


def _run_single_spectrum_gp_fit(
    intensity: np.ndarray,
    energy: np.ndarray,
    config: dict[str, Any] | None = None,
    meta: dict[str, Any] | pd.Series | None = None,
    record_history: bool = False,
) -> tuple[SpectrumExactGPModel, dict[str, list[float]]]:
    """Fit an exact GP to one spectrum and optionally record history."""
    cfg = _resolve_gp_config(config)
    label = f"spectrum meta={dict(meta)}" if meta is not None else "spectrum"
    energy_arr, intensity_arr, spacing, energy_range, intensity_scale = (
        _validate_spectrum(intensity, energy, label)
    )

    energy_center = float(energy_arr.mean())
    device = torch.device(cfg["device"])
    train_x = torch.tensor(
        energy_arr - energy_center, device=device
    ).unsqueeze(-1)
    scaled_intensity = intensity_arr / intensity_scale
    train_y = torch.tensor(scaled_intensity, device=device)
    likelihood, weights = _create_gp_likelihood(cfg, scaled_intensity, device)
    covar = _build_kernel(cfg["kernel"], spacing, energy_range)
    model = SpectrumExactGPModel(train_x, train_y, likelihood, covar)
    model.to(device).double()
    model.mean_module.constant.data.fill_(float(scaled_intensity.mean()))

    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["training"]["learning_rate"]
    )
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
    history: dict[str, list[float]] = {
        "loss": [],
        "noise_sigma": [],
        "lengthscale": [],
        "outputscale": [],
    }
    mean_weight = float(np.mean(weights))
    scale_sq = float(intensity_scale**2)

    for iteration in range(cfg["training"]["num_iterations"]):
        optimizer.zero_grad()
        try:
            loss = -mll(model(train_x), train_y)
        except Exception as exc:
            raise RuntimeError(
                f"{label}: GP marginal likelihood failed at iteration "
                f"{iteration}: {exc}"
            ) from exc
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"{label}: non-finite GP loss ({loss.item()}) at iteration "
                f"{iteration}."
            )
        loss.backward()
        optimizer.step()
        if record_history:
            noise_var = float(likelihood.noise.item())
            history["loss"].append(float(loss.item()))
            history["noise_sigma"].append(
                float(np.sqrt(noise_var * mean_weight) * intensity_scale)
            )
            history["lengthscale"].append(
                float(model.covar_module.base_kernel.lengthscale.item())
            )
            history["outputscale"].append(
                float(model.covar_module.outputscale.item() * scale_sq)
            )

    model.eval()
    model.energy_center = energy_center
    model.intensity_scale = intensity_scale
    model.train_energy = energy_arr
    model.noise_weights = weights
    return model, history


def fit_regional_spectrum_by_gp(
    intensity: np.ndarray,
    energy: np.ndarray,
    config: dict[str, Any] | None = None,
    meta: dict[str, Any] | pd.Series | None = None,
) -> SpectrumExactGPModel:
    """Fit an exact GP ``y = f(E) + eps`` to one regional spectrum.

    Parameters
    ----------
    intensity, energy : np.ndarray
        1D intensity and binding energy (eV) arrays of the spectrum.
    config : dict[str, Any] | None
        GP noise analysis config (see ``get_default_gp_denoise_config``).
    meta : dict | pd.Series | None
        Optional meta data of the spectrum, only used in error messages.

    Returns
    -------
    SpectrumExactGPModel
        The fitted GP model (in eval mode).
    """
    return _run_single_spectrum_gp_fit(intensity, energy, config, meta)[0]


def trace_gp_hyperparameter_convergence(
    intensity: np.ndarray,
    energy: np.ndarray,
    config: dict[str, Any] | None = None,
    meta: dict[str, Any] | pd.Series | None = None,
) -> dict[str, list[float]]:
    """Trace GP hyperparameter values across Adam optimization iterations.

    Parameters
    ----------
    intensity, energy : np.ndarray
        1D intensity and binding energy (eV) arrays of the spectrum.
    config : dict[str, Any] | None, optional
        Noise analysis configuration dictionary.
    meta : dict | pd.Series | None, optional
        Optional metadata of the spectrum for error messages.

    Returns
    -------
    dict[str, list[float]]
        Dictionary containing convergence trajectories:
        'loss', 'noise_sigma', 'lengthscale', and 'outputscale'.
    """
    return _run_single_spectrum_gp_fit(
        intensity, energy, config, meta, record_history=True
    )[1]


def create_mean_and_confidence_curves(
    gp_model: SpectrumExactGPModel,
    energy: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create the GP mean curve and the confidence interval half-width curve.

    Parameters
    ----------
    gp_model : SpectrumExactGPModel
        Model returned by ``fit_regional_spectrum_by_gp``.
    energy : np.ndarray
        1D energy grid (eV) where the curves are evaluated.
    config : dict[str, Any] | None
        Uses ``confidence_type`` and ``confidence_z``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(mean_curve, confidence_interval_curve)`` in intensity units.
    """
    cfg = _resolve_gp_config(config)
    energy_arr = np.asarray(energy, dtype=np.float64)
    if energy_arr.ndim != 1 or not np.isfinite(energy_arr).all():
        raise ValueError("energy must be a finite 1D array.")
    device = gp_model.train_inputs[0].device
    eval_x = torch.tensor(
        energy_arr - gp_model.energy_center, device=device
    ).unsqueeze(-1)
    gp_model.eval()
    with torch.no_grad(), gpytorch.settings.debug(False):
        latent = gp_model(eval_x)
        mean = latent.mean.cpu().numpy()
        variance = latent.variance.clamp_min(0.0).cpu().numpy()
    if cfg["confidence_type"] == "observation":
        sorted_order = np.argsort(gp_model.train_energy)
        weights = np.interp(
            energy_arr,
            gp_model.train_energy[sorted_order],
            gp_model.noise_weights[sorted_order],
        )
        variance = (
            variance + float(gp_model.likelihood.noise.item()) * weights
        )
    scale = gp_model.intensity_scale
    mean_curve = mean * scale
    confidence_curve = cfg["confidence_z"] * np.sqrt(variance) * scale
    if not (
        np.isfinite(mean_curve).all() and np.isfinite(confidence_curve).all()
    ):
        raise RuntimeError(
            "GP prediction produced non-finite mean or confidence values."
        )
    return mean_curve, confidence_curve


def _summarize_gp_fit(
    gp_model: SpectrumExactGPModel,
    mean_curve: np.ndarray,
    snr_definition: str,
) -> tuple[float, float, float]:
    """Return ``(noise_sigma, snr, lengthscale_ev)`` of a fitted GP."""
    noise_variance = float(gp_model.likelihood.noise.item())
    noise_sigma = float(
        np.sqrt(noise_variance * np.mean(gp_model.noise_weights))
        * gp_model.intensity_scale
    )
    if not np.isfinite(noise_sigma) or noise_variance <= 1.5e-8:
        raise RuntimeError(
            f"GP fit gave an invalid noise level (variance="
            f"{noise_variance:.3g}, sigma={noise_sigma:.3g}); the noise hit "
            "its lower bound, so the spectrum may be noise-free or the kernel "
            "too flexible. Consider raising kernel 'min_lengthscale_points'."
        )
    if snr_definition == "range":
        signal_strength = float(np.max(mean_curve) - np.min(mean_curve))
    else:
        signal_strength = float(np.std(mean_curve))
    lengthscale = float(gp_model.covar_module.base_kernel.lengthscale.item())
    return noise_sigma, signal_strength / noise_sigma, lengthscale


def denoise_spectrum_gp(
    intensity: np.ndarray,
    energy: np.ndarray,
    config: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Denoise one 1D regional spectrum using exact Gaussian Process regression.

    Parameters
    ----------
    intensity : np.ndarray
        1D array of measured spectral intensities.
    energy : np.ndarray
        1D array of binding energies in eV.
    config : dict[str, Any] | None, optional
        GP configuration (see get_default_gp_denoise_config).
    meta : dict[str, Any] | None, optional
        Optional metadata dictionary for error reporting.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, tuple[float, float, float]]
        Tuple of (mean_curve, confidence_curve,
        (noise_sigma, snr, lengthscale_ev)).
    """
    cfg = _resolve_gp_config(config)
    gp_model = fit_regional_spectrum_by_gp(intensity, energy, cfg, meta=meta)
    mean_curve, confidence_curve = create_mean_and_confidence_curves(
        gp_model, energy, cfg
    )
    summary_tuple = _summarize_gp_fit(
        gp_model, mean_curve, cfg["snr_definition"]
    )
    return mean_curve, confidence_curve, summary_tuple


def _build_batched_gp_model(
    intensities: np.ndarray,
    energies: np.ndarray,
    labels: list[str],
    cfg: dict[str, Any],
) -> tuple[
    SpectrumExactGPModel,
    gpytorch.likelihoods.GaussianLikelihood,
    torch.Tensor,
    torch.Tensor,
    np.ndarray,
    np.ndarray,
]:
    """Validate batch spectra and construct a batched exact GP model."""
    batch_size = len(labels)
    prepared = [
        _validate_spectrum(i, e, lbl)
        for i, e, lbl in zip(intensities, energies, labels)
    ]
    energies_arr = np.stack([p[0] for p in prepared])
    intensities_arr = np.stack([p[1] for p in prepared])
    spacing = np.array([p[2] for p in prepared])
    energy_range = np.array([p[3] for p in prepared])
    scales = np.array([p[4] for p in prepared])

    # Center energies and normalize intensities before initializing GP model.
    device = torch.device(cfg["device"])
    train_x = torch.tensor(
        energies_arr - energies_arr.mean(axis=1, keepdims=True), device=device
    ).unsqueeze(-1)
    scaled = intensities_arr / scales[:, None]
    train_y = torch.tensor(scaled, device=device)
    batch_shape = torch.Size([batch_size])
    likelihood, weights = _create_gp_likelihood(
        cfg, scaled, device, batch_shape=batch_shape
    )
    covar = _build_kernel(
        cfg["kernel"], spacing, energy_range, batch_size=batch_size
    )
    model = SpectrumExactGPModel(
        train_x, train_y, likelihood, covar, batch_shape
    )
    model.to(device).double()
    constant = model.mean_module.constant
    initial_mean = torch.tensor(
        scaled.mean(axis=1), device=device
    ).reshape(constant.shape)
    constant.data.copy_(initial_mean)
    return model, likelihood, train_x, train_y, weights, scales


def _train_batched_gp_model(
    model: SpectrumExactGPModel,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    labels: list[str],
    cfg: dict[str, Any],
) -> None:
    """Optimize batched GP exact marginal log-likelihood via Adam."""
    batch_size = len(labels)
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["training"]["learning_rate"]
    )
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
    for iteration in range(cfg["training"]["num_iterations"]):
        optimizer.zero_grad()
        try:
            loss = -mll(model(train_x), train_y)
        except Exception as exc:
            raise RuntimeError(
                f"Batched GP marginal likelihood failed for {batch_size} "
                f"spectra at iteration {iteration}: {exc}"
            ) from exc
        bad = ~torch.isfinite(loss)
        if bad.any():
            first = int(bad.nonzero()[0])
            raise RuntimeError(
                f"{labels[first]}: non-finite GP loss at iteration "
                f"{iteration}."
            )
        loss.sum().backward()
        optimizer.step()


def _predict_and_summarize_batched_gp(
    model: SpectrumExactGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    train_x: torch.Tensor,
    weights: np.ndarray,
    scales: np.ndarray,
    labels: list[str],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate posterior curves, validate finiteness/noise, and compute SNR."""
    batch_size = len(labels)
    model.eval()
    with torch.no_grad(), gpytorch.settings.debug(False):
        latent = model(train_x)
        mean = latent.mean.cpu().numpy()
        variance = latent.variance.clamp_min(0.0).cpu().numpy()
        noise_variance = (
            likelihood.noise.detach().cpu().numpy().reshape(batch_size)
        )
        lengthscale = (
            model.covar_module.base_kernel.lengthscale.detach().cpu().numpy()
        )
    if cfg["confidence_type"] == "observation":
        variance = variance + noise_variance[:, None] * weights
    mean_curves = mean * scales[:, None]
    confidence_curves = (
        cfg["confidence_z"] * np.sqrt(variance) * scales[:, None]
    )
    noise_sigma = np.sqrt(noise_variance * weights.mean(axis=1)) * scales

    # Verify posterior curves and learned noise floors for every spectrum.
    for idx in range(batch_size):
        finite_ok = (
            np.isfinite(mean_curves[idx]).all()
            and np.isfinite(confidence_curves[idx]).all()
        )
        if not finite_ok:
            raise RuntimeError(
                f"{labels[idx]}: GP prediction produced non-finite values."
            )
        if not np.isfinite(noise_sigma[idx]) or noise_variance[idx] <= 1.5e-8:
            raise RuntimeError(
                f"{labels[idx]}: GP fit gave an invalid noise level "
                f"(variance={noise_variance[idx]:.3g}, "
                f"sigma={noise_sigma[idx]:.3g}); the noise hit its lower "
                "bound, so the spectrum may be noise-free or the kernel too "
                "flexible. Consider raising kernel 'min_lengthscale_points'."
            )
    strength = (
        mean_curves.max(axis=1) - mean_curves.min(axis=1)
        if cfg["snr_definition"] == "range"
        else mean_curves.std(axis=1)
    )
    summary = np.stack(
        [noise_sigma, strength / noise_sigma, lengthscale.reshape(batch_size)],
        axis=1,
    )
    return mean_curves, confidence_curves, summary


def _fit_and_summarize_batch_gp(
    intensities: np.ndarray,
    energies: np.ndarray,
    metas: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit B spectra simultaneously with one batched exact GP."""
    labels = [f"spectrum meta={meta}" for meta in metas]
    model, likelihood, train_x, train_y, weights, scales = (
        _build_batched_gp_model(intensities, energies, labels, cfg)
    )
    _train_batched_gp_model(model, train_x, train_y, labels, cfg)
    return _predict_and_summarize_batched_gp(
        model, likelihood, train_x, weights, scales, labels, cfg
    )


def _analyse_sequential_gp(
    intensities: np.ndarray,
    energies: np.ndarray,
    metas: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analyse spectra one by one with single-spectrum GP building blocks."""
    return run_batch_denoise(
        denoise_spectrum_gp, intensities, energies, metas, cfg
    )


def denoise_batch_gp(
    intensities: np.ndarray,
    energies: np.ndarray,
    metas: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Denoise a chunk/batch of spectra with exact Gaussian Process regression.

    Parameters
    ----------
    intensities : np.ndarray
        2D array of measured intensities of shape (B, N_points).
    energies : np.ndarray
        2D array of binding energies of shape (B, N_points).
    metas : list[dict[str, Any]]
        List of metadata dictionaries for each spectrum in the batch.
    config : dict[str, Any] | None, optional
        GP configuration dictionary.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Tuple of (signal_curves (B, N), confidence_curves (B, N),
        summary_metrics (B, 3)).
    """
    cfg = _resolve_gp_config(config)
    if cfg["batch_size"] == 1:
        return _analyse_sequential_gp(intensities, energies, metas, cfg)
    try:
        result = _fit_and_summarize_batch_gp(intensities, energies, metas, cfg)
    except RuntimeError as exc:
        warnings.warn(
            f"Batched GP fit failed for chunk of {len(metas)} spectra ({exc}); "
            "falling back to sequential GP fits.",
            UserWarning,
            stacklevel=2,
        )
        return _analyse_sequential_gp(intensities, energies, metas, cfg)
    rtol = cfg["batch_verify_rtol"]
    if rtol is not None:
        reference = _analyse_sequential_gp(
            intensities[:1], energies[:1], metas[:1], cfg
        )[2]
        batched_sigma, reference_sigma = result[2][0, 0], reference[0, 0]
        if abs(batched_sigma - reference_sigma) > rtol * abs(reference_sigma):
            raise RuntimeError(
                f"Batched noise sigma {batched_sigma:.6g} differs from the "
                f"sequential {reference_sigma:.6g} by more than rtol={rtol} "
                f"for spectrum meta={metas[0]}."
            )
    return result
