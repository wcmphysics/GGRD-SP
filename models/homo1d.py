"""Strictly 1-homogeneous physical spectral transfer model ('1homo').

Implements an end-to-end differentiable, strictly scale-equivariant
cross-tool XPS spectral transformation operator:
    y = Homo1D(x, energy, cond)
satisfying f(c * x, energy, cond) == c * f(x, energy, cond) for all c > 0.

The architecture chains:
1. EnergyCalibrationWarp1D: smooth binding-energy shift dE(E, cond).
2. PhysicalResolutionKernel1D: unit-sum physical-eV stencil kernel K.
3. TransmissionAndInelasticBlock1D: cumulative tail + smooth gain G(E).
4. BiasFreeMicroRefinement1D / BiasFreeMicroUNet1D (optional): bias-free,
   BatchNorm-free residual branch ('cnn' or 'unet') for subtle distortion.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.film import FiLMGenerator
from models.layers import (
    BaseSpectralModel1D,
    SafeReflectionPad1d,
    compute_conv1d_l2_reg,
    resolve_optional_bool,
    validate_3d_spectrum_tensor,
    validate_and_format_energy,
    validate_odd_kernel_size,
    validate_positive_finite_float,
    validate_positive_int,
)
from models.unet import UNetConvBlock1D


def _reflect_coordinates(
    coords: torch.Tensor, low: torch.Tensor, high: torch.Tensor
) -> torch.Tensor:
    """Reflect query coordinates into [low, high] via triangle-wave folding."""
    span = (high - low).clamp(min=1e-6)
    period = 2.0 * span
    rel = torch.remainder(coords - low, period)
    folded = torch.where(rel > span, period - rel, rel)
    return low + folded


def _prepare_monotonic_ascending(
    intensity_2d: torch.Tensor, energy_2d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure energy_2d is strictly increasing, flipping if descending."""
    diffs = energy_2d[:, 1:] - energy_2d[:, :-1]
    is_asc = bool((diffs > 0.0).all())
    is_desc = bool((diffs < 0.0).all())
    if not (is_asc or is_desc):
        raise ValueError(
            "Binding energy grid must be strictly monotonic along the sequence "
            "dimension for 1D energy interpolation."
        )
    if is_desc:
        return intensity_2d.flip(-1), energy_2d.flip(-1)
    return intensity_2d, energy_2d


def _validate_homo_padding_mode(padding_mode: str) -> str:
    """Validate padding_mode for Homo1D interpolation and conv layers."""
    if padding_mode not in ("reflect", "clamp", "zeros"):
        raise ValueError(
            f"padding_mode must be 'reflect', 'clamp', or 'zeros', "
            f"got {padding_mode!r}."
        )
    return padding_mode


def _interpolate_uniform_grid(
    i_asc: torch.Tensor,
    e_asc: torch.Tensor,
    q_bounded: torch.Tensor,
    step: torch.Tensor,
) -> torch.Tensor:
    """Closed-form linear interpolation on uniformly spaced ascending grids."""
    seq_len = e_asc.shape[-1]
    e_low = e_asc[:, :1].unsqueeze(1)
    step_3d = step.unsqueeze(1)
    pos = ((q_bounded - e_low) / step_3d).clamp(0.0, float(seq_len - 1))
    idx_left = pos.floor().to(torch.long).clamp(0, seq_len - 2)
    idx_right = idx_left + 1
    alpha = (pos - idx_left.to(q_bounded.dtype)).clamp(0.0, 1.0)
    i_exp = i_asc.unsqueeze(1).expand(q_bounded.shape[0], q_bounded.shape[1], seq_len)
    i_left = torch.gather(i_exp, -1, idx_left)
    i_right = torch.gather(i_exp, -1, idx_right)
    return i_left + alpha * (i_right - i_left)


def _interpolate_1d_on_energy(
    intensity_2d: torch.Tensor,
    energy_2d: torch.Tensor,
    query_energy_3d: torch.Tensor,
    padding_mode: str = "reflect",
    *,
    assume_ascending: bool = False,
) -> torch.Tensor:
    """Differentiable 1D linear interpolation on per-sample energy grids.

    Strictly linear in intensity_2d:
        Interp(c * I, E, Q) == c * Interp(I, E, Q).
    """
    mode = _validate_homo_padding_mode(padding_mode)
    if intensity_2d.shape[-1] == 1:
        return intensity_2d.unsqueeze(1).expand_as(query_energy_3d)

    if assume_ascending:
        i_asc, e_asc = intensity_2d, energy_2d
    else:
        i_asc, e_asc = _prepare_monotonic_ascending(intensity_2d, energy_2d)
    e_low = e_asc[:, :1].unsqueeze(1)
    e_high = e_asc[:, -1:].unsqueeze(1)

    if mode == "reflect":
        q_bounded = _reflect_coordinates(query_energy_3d, e_low, e_high)
    else:
        q_bounded = torch.clamp(query_energy_3d, min=e_low, max=e_high)

    # Fast closed-form path for uniformly spaced grids; searchsorted otherwise.
    diffs = e_asc[:, 1:] - e_asc[:, :-1]
    step = diffs[:, :1]
    tol = 1e-6 * step.abs().clamp(min=1e-8)
    if bool(((diffs - step).abs() <= tol).all()):
        out = _interpolate_uniform_grid(i_asc, e_asc, q_bounded, step)
    else:
        b_size, n_queries, _ = q_bounded.shape
        seq_len = e_asc.shape[-1]
        e_exp = e_asc.unsqueeze(1).expand(b_size, n_queries, seq_len)
        i_exp = i_asc.unsqueeze(1).expand(b_size, n_queries, seq_len)
        idx_right = torch.searchsorted(
            e_exp.contiguous(), q_bounded.contiguous()
        ).clamp(min=1, max=seq_len - 1)
        idx_left = idx_right - 1
        e_left = torch.gather(e_exp, -1, idx_left)
        e_right = torch.gather(e_exp, -1, idx_right)
        i_left = torch.gather(i_exp, -1, idx_left)
        i_right = torch.gather(i_exp, -1, idx_right)
        denom = (e_right - e_left).clamp(min=1e-8)
        alpha = ((q_bounded - e_left) / denom).clamp(0.0, 1.0)
        out = i_left + alpha * (i_right - i_left)

    if mode == "zeros":
        in_bounds = (query_energy_3d >= e_low) & (query_energy_3d <= e_high)
        out = torch.where(in_bounds, out, torch.zeros_like(out))
    return out


def _chebyshev_basis(norm_e: torch.Tensor, degree: int) -> torch.Tensor:
    """Compute Chebyshev basis [T_0(x), ..., T_D(x)] of shape (B, L, D+1)."""
    t0 = torch.ones_like(norm_e)
    if degree == 0:
        return t0.unsqueeze(-1)
    t1 = norm_e
    basis = [t0, t1]
    for _ in range(2, degree + 1):
        t_next = 2.0 * norm_e * basis[-1] - basis[-2]
        basis.append(t_next)
    return torch.stack(basis, dim=-1)


class EnergyCurveEvaluator1D(nn.Module):
    """Smooth 1D function evaluator over physical binding energy.

    Supports orthogonal Chebyshev polynomials ('chebyshev') or a compact
    coordinate MLP ('mlp'), zero-initialized so the initial curve is 0.0.
    """

    def __init__(
        self,
        *,
        mode: str,
        degree: int,
        mlp_hidden_dim: int,
        energy_scale_ev: float,
    ) -> None:
        super().__init__()
        if mode not in ("chebyshev", "mlp"):
            raise ValueError(
                f"energy_curve_mode must be 'chebyshev' or 'mlp', got {mode!r}."
            )
        self.mode = mode
        self.degree = int(degree)
        self.energy_scale_ev = validate_positive_finite_float(
            energy_scale_ev, "energy_scale_ev"
        )
        if self.mode == "chebyshev":
            self.proj: nn.Linear | None = nn.Linear(
                self.degree + 1, 1, bias=False
            )
            nn.init.zeros_(self.proj.weight)
            self.net: nn.Sequential | None = None
        else:
            hidden = validate_positive_int(mlp_hidden_dim, "energy_mlp_hidden_dim")
            layer_in = nn.Linear(1, hidden)
            layer_mid = nn.Linear(hidden, hidden)
            final_lin = nn.Linear(hidden, 1)
            nn.init.zeros_(final_lin.weight)
            nn.init.zeros_(final_lin.bias)
            self.net = nn.Sequential(
                layer_in,
                nn.SiLU(),
                layer_mid,
                nn.SiLU(),
                final_lin,
            )
            self.proj = None

    def forward(
        self,
        energy_2d: torch.Tensor,
        *,
        precomputed_basis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate smooth (B, L) curve at binding energies energy_2d."""
        if self.mode == "chebyshev":
            if precomputed_basis is not None:
                basis = precomputed_basis[..., : self.degree + 1]
            else:
                norm_e = 2.0 * (energy_2d / self.energy_scale_ev) - 1.0
                basis = _chebyshev_basis(norm_e, self.degree)
            return self.proj(basis).squeeze(-1)  # type: ignore[misc]
        norm_e = 2.0 * (energy_2d / self.energy_scale_ev) - 1.0
        return self.net(norm_e.unsqueeze(-1)).squeeze(-1)  # type: ignore[misc]

    def get_l2_regularization(self) -> torch.Tensor:
        """Return sum of squared weights for smooth curve regularization."""
        if self.mode == "chebyshev" and self.proj is not None:
            return torch.sum(self.proj.weight**2)
        if self.net is not None:
            return sum(
                (torch.sum(m.weight**2) for m in self.net if isinstance(m, nn.Linear)),
                torch.tensor(0.0, device=energy_device(self)),
            )
        return torch.tensor(0.0)


def energy_device(module: nn.Module) -> torch.device:
    """Return device of first parameter in module or CPU."""
    return next((p.device for p in module.parameters()), torch.device("cpu"))


class EnergyCalibrationWarp1D(nn.Module):
    """Block 1: Smooth calibration warp I_1(E) = Interp(I_A, E + dE)."""

    def __init__(
        self,
        *,
        curve_mode: str,
        shift_degree: int,
        mlp_hidden_dim: int,
        energy_scale_ev: float,
        max_shift_ev: float,
        padding_mode: str,
    ) -> None:
        super().__init__()
        self.max_shift_ev = validate_positive_finite_float(
            max_shift_ev, "max_shift_ev"
        )
        self.padding_mode = padding_mode
        self.shift_curve = EnergyCurveEvaluator1D(
            mode=curve_mode,
            degree=shift_degree,
            mlp_hidden_dim=mlp_hidden_dim,
            energy_scale_ev=energy_scale_ev,
        )

    def forward(
        self,
        x_2d: torch.Tensor,
        energy_2d: torch.Tensor,
        cond_shift: torch.Tensor | None = None,
        *,
        assume_ascending: bool = False,
        precomputed_basis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Warp source intensity along binding-energy axis by bounded dE(E)."""
        raw_shift = self.shift_curve(
            energy_2d, precomputed_basis=precomputed_basis
        )
        if cond_shift is not None:
            raw_shift = raw_shift + cond_shift
        delta_e = self.max_shift_ev * torch.tanh(raw_shift / self.max_shift_ev)
        query = (energy_2d + delta_e).unsqueeze(1)
        return _interpolate_1d_on_energy(
            x_2d,
            energy_2d,
            query,
            padding_mode=self.padding_mode,
            assume_ascending=assume_ascending,
        ).squeeze(1)


class PhysicalResolutionKernel1D(nn.Module):
    """Block 2: Unit-sum physical-eV stencil kernel for differential FWHM."""

    def __init__(
        self,
        *,
        kernel_points: int,
        span_ev: float,
        padding_mode: str,
    ) -> None:
        super().__init__()
        k_pts = validate_odd_kernel_size(kernel_points)
        if k_pts < 3:
            raise ValueError(
                f"resolution_kernel_points must be an odd integer >= 3, got {k_pts}."
            )
        span = validate_positive_finite_float(span_ev, "resolution_span_ev")
        self.offsets_ev: torch.Tensor
        self.delta_center: torch.Tensor
        self.kernel_points = k_pts
        self.padding_mode = padding_mode
        offsets = torch.linspace(-0.5 * span, 0.5 * span, k_pts)
        self.register_buffer("offsets_ev", offsets)
        delta_center = torch.zeros(k_pts)
        delta_center[k_pts // 2] = 1.0
        self.register_buffer("delta_center", delta_center)
        self.raw_weights = nn.Parameter(torch.zeros(k_pts))

    def kernel_weights(self) -> torch.Tensor:
        """Return unit-sum stencil weights centered on identity at epoch 0."""
        centered = self.raw_weights - torch.mean(self.raw_weights)
        return self.delta_center + centered

    def forward(
        self,
        x_2d: torch.Tensor,
        energy_2d: torch.Tensor,
        *,
        assume_ascending: bool = False,
    ) -> torch.Tensor:
        """Convolve x_2d with physical-eV stencil via 1D interpolation."""
        offsets = self.offsets_ev.to(device=energy_2d.device, dtype=energy_2d.dtype)
        query_grid = energy_2d.unsqueeze(1) + offsets.view(1, self.kernel_points, 1)
        sampled = _interpolate_1d_on_energy(
            x_2d,
            energy_2d,
            query_grid,
            padding_mode=self.padding_mode,
            assume_ascending=assume_ascending,
        )
        weights = self.kernel_weights().to(device=x_2d.device, dtype=x_2d.dtype)
        return torch.einsum("k,bkl->bl", weights, sampled)


class TransmissionAndInelasticBlock1D(nn.Module):
    """Block 3: Cumulative inelastic tail and smooth transmission gain G(E)."""

    _MAX_LOG_GAIN: float = 2.5

    def __init__(
        self,
        *,
        curve_mode: str,
        gain_degree: int,
        mlp_hidden_dim: int,
        energy_scale_ev: float,
        use_inelastic_tail: bool,
        inelastic_scale_ev: float,
    ) -> None:
        super().__init__()
        self.use_inelastic_tail = bool(use_inelastic_tail)
        self.inelastic_scale_ev = validate_positive_finite_float(
            inelastic_scale_ev, "inelastic_scale_ev"
        )
        self.gain_curve = EnergyCurveEvaluator1D(
            mode=curve_mode,
            degree=gain_degree,
            mlp_hidden_dim=mlp_hidden_dim,
            energy_scale_ev=energy_scale_ev,
        )
        self.inelastic_coef = (
            nn.Parameter(torch.zeros(1)) if self.use_inelastic_tail else None
        )

    def _compute_inelastic_tail(
        self,
        x_2d: torch.Tensor,
        energy_2d: torch.Tensor,
        *,
        assume_ascending: bool = False,
    ) -> torch.Tensor:
        """Compute low-to-high BE cumulative trapezoidal integral."""
        if not self.use_inelastic_tail or x_2d.shape[-1] < 2:
            return torch.zeros_like(x_2d)
        is_desc = (
            False
            if assume_ascending
            else bool((energy_2d[:, 1:] < energy_2d[:, :-1]).all())
        )
        x_w = x_2d.flip(-1) if is_desc else x_2d
        e_w = energy_2d.flip(-1) if is_desc else energy_2d
        de = e_w[:, 1:] - e_w[:, :-1]
        trap_steps = 0.5 * (x_w[:, :-1] + x_w[:, 1:]) * de
        zeros = torch.zeros_like(x_w[:, :1])
        cum = torch.cat([zeros, torch.cumsum(trap_steps, dim=-1)], dim=-1)
        tail = cum / self.inelastic_scale_ev
        return tail.flip(-1) if is_desc else tail

    def forward(
        self,
        x_2d: torch.Tensor,
        energy_2d: torch.Tensor,
        cond_params: dict[str, Any] | None = None,
        *,
        assume_ascending: bool = False,
        precomputed_basis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply cumulative inelastic tail and smooth multiplicative gain."""
        params = cond_params or {}
        cond_tail_scale = params.get("cond_tail_scale")
        cond_gain_scale = params.get("cond_gain_scale")
        cond_gain_shift = params.get("cond_gain_shift")
        signal = x_2d
        if self.use_inelastic_tail and self.inelastic_coef is not None:
            tail = self._compute_inelastic_tail(
                x_2d, energy_2d, assume_ascending=assume_ascending
            )
            coef = self.inelastic_coef.view(1, 1)
            if cond_tail_scale is not None:
                coef = coef * cond_tail_scale
            signal = signal + coef * tail

        log_gain = self.gain_curve(
            energy_2d, precomputed_basis=precomputed_basis
        )
        if cond_gain_scale is not None:
            log_gain = log_gain * cond_gain_scale
        if cond_gain_shift is not None:
            log_gain = log_gain + cond_gain_shift

        bounded_log_gain = self._MAX_LOG_GAIN * torch.tanh(
            log_gain / self._MAX_LOG_GAIN
        )
        return torch.exp(bounded_log_gain) * signal


def _make_homo_activation(activation: str) -> nn.Module:
    """Return a positively 1-homogeneous activation module."""
    act_name = activation.lower()
    if act_name == "relu":
        return nn.ReLU(inplace=True)
    if act_name == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=True)
    raise ValueError(
        f"Micro-refinement activation must be 'relu' or 'leaky_relu' to "
        f"preserve 1-homogeneity, got {activation!r}."
    )


class BiasFreeMicroRefinement1D(nn.Module):
    """Block 4 ('cnn'): Bias-free, BatchNorm-free Conv1d + activation branch.

    Zero-initialized output projection preserves identity at epoch 0 while
    maintaining exact 1-homogeneity f(c * x) == c * f(x) for all c > 0.
    """

    def __init__(
        self,
        *,
        channels: int,
        num_layers: int,
        kernel_size: int,
        padding_mode: str,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        ch = validate_positive_int(channels, "micro_refinement_channels")
        n_layers = validate_positive_int(
            num_layers, "micro_refinement_layers", min_val=2
        )
        k_size = validate_odd_kernel_size(kernel_size)
        pad = (k_size - 1) // 2
        mode = _validate_homo_padding_mode(padding_mode)

        # Build bias-free hidden Conv1d stack with safe reflection or zero pad.
        self.hidden_convs = nn.ModuleList()
        for idx in range(n_layers - 1):
            in_ch = 1 if idx == 0 else ch
            if pad > 0 and mode == "reflect":
                self.hidden_convs.append(
                    nn.Sequential(
                        SafeReflectionPad1d(pad),
                        nn.Conv1d(in_ch, ch, k_size, bias=False),
                    )
                )
            else:
                self.hidden_convs.append(
                    nn.Conv1d(in_ch, ch, k_size, padding=pad, bias=False)
                )

        # Zero-initialize output Conv1d so Block 4 starts as exact zero delta.
        if pad > 0 and mode == "reflect":
            out_conv = nn.Conv1d(ch, 1, k_size, bias=False)
            nn.init.zeros_(out_conv.weight)
            self.out_conv: nn.Module = nn.Sequential(
                SafeReflectionPad1d(pad), out_conv
            )
        else:
            out_conv = nn.Conv1d(ch, 1, k_size, padding=pad, bias=False)
            nn.init.zeros_(out_conv.weight)
            self.out_conv = out_conv
        self.activation = _make_homo_activation(activation)
        self.film_channels: list[int] = [ch] * (n_layers - 1)

    def forward(
        self,
        x_3d: torch.Tensor,
        gammas: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute strictly 1-homogeneous residual correction Delta(x)."""
        h = x_3d
        for idx, conv in enumerate(self.hidden_convs):
            h = conv(h)
            if gammas is not None and idx < len(gammas):
                h = gammas[idx].unsqueeze(-1) * h
            h = self.activation(h)
        return self.out_conv(h)


class BiasFreeMicroUNet1D(nn.Module):
    """Block 4 ('unet'): Bias-free, BatchNorm-free 1D U-Net residual branch.

    Zero-initialized 1x1 output projection preserves identity at epoch 0 while
    maintaining exact 1-homogeneity f(c * x) == c * f(x) for all c > 0.
    """

    def __init__(
        self,
        *,
        channels: int,
        depth: int,
        kernel_size: int,
        padding_mode: str = "reflect",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        base_ch = validate_positive_int(channels, "micro_refinement_channels")
        unet_depth = validate_positive_int(depth, "micro_refinement_depth")
        k_size = validate_odd_kernel_size(kernel_size)
        if k_size < 3:
            raise ValueError(
                f"micro_refinement_kernel_size must be an odd integer >= 3, "
                f"got {k_size}."
            )
        mode = _validate_homo_padding_mode(padding_mode)
        _make_homo_activation(activation)

        block_cfg = {
            "kernel_size": k_size,
            "dropout": 0.0,
            "use_batch_norm": False,
            "activation": activation.lower(),
            "padding_mode": mode,
            "conv_bias": False,
        }

        # Build contracting encoder path with channel doubling and MaxPool1d.
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        current_ch = 1
        ch_list: list[int] = []
        for level in range(unet_depth):
            out_ch = base_ch * (2**level)
            self.encoders.append(
                UNetConvBlock1D(current_ch, out_ch, config=block_cfg)
            )
            self.pools.append(nn.MaxPool1d(kernel_size=2, stride=2))
            ch_list.append(out_ch)
            current_ch = out_ch

        # Build bottleneck and expanding decoder path with zero-init 1x1 head.
        bottleneck_ch = base_ch * (2**unet_depth)
        self.bottleneck = UNetConvBlock1D(
            current_ch, bottleneck_ch, config=block_cfg
        )
        self.film_channels: list[int] = [bottleneck_ch]

        self.up_convs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_ch = bottleneck_ch
        for skip_ch in reversed(ch_list):
            self.up_convs.append(
                nn.Conv1d(dec_ch, skip_ch, kernel_size=1, bias=False)
            )
            self.decoders.append(
                UNetConvBlock1D(skip_ch * 2, skip_ch, config=block_cfg)
            )
            dec_ch = skip_ch

        self.final_conv = nn.Conv1d(dec_ch, 1, kernel_size=1, bias=False)
        nn.init.zeros_(self.final_conv.weight)

    def forward(
        self,
        x_3d: torch.Tensor,
        gammas: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute strictly 1-homogeneous U-Net residual correction Delta(x)."""
        skips: list[torch.Tensor] = []
        feat = x_3d
        for encoder, pool in zip(self.encoders, self.pools, strict=True):
            feat = encoder(feat)
            skips.append(feat)
            feat = pool(feat)

        feat = self.bottleneck(feat)
        if gammas:
            feat = gammas[0].unsqueeze(-1) * feat

        for skip, up_conv, decoder in zip(
            reversed(skips), self.up_convs, self.decoders
        , strict=True):
            feat = F.interpolate(
                feat, size=skip.shape[-1], mode="linear", align_corners=False
            )
            feat = up_conv(feat)
            feat = decoder(torch.cat([feat, skip], dim=1))
        return self.final_conv(feat)


def _build_micro_refinement(
    cfg: dict[str, Any],
    n_points: int,
    padding_mode: str,
) -> tuple[str, BiasFreeMicroRefinement1D | BiasFreeMicroUNet1D | None]:
    """Validate and instantiate Block 4 micro-refinement branch."""
    micro_type = str(cfg.get("micro_refinement_type", "none")).lower()
    if micro_type not in ("none", "cnn", "unet"):
        raise ValueError(
            f"micro_refinement_type must be 'none', 'cnn', or 'unet', "
            f"got {micro_type!r}."
        )
    if micro_type == "none":
        return micro_type, None

    # Validate shared micro-refinement parameters and dispatch by type.
    micro_channels = int(cfg.get("micro_refinement_channels", 16))
    micro_kernel = int(cfg.get("micro_refinement_kernel_size", 5))
    activation = str(cfg.get("activation", "relu"))
    if micro_kernel > n_points:
        raise ValueError(
            f"micro_refinement_kernel_size ({micro_kernel}) cannot exceed "
            f"n_points ({n_points})."
        )
    if micro_type == "cnn":
        return micro_type, BiasFreeMicroRefinement1D(
            channels=micro_channels,
            num_layers=int(cfg.get("micro_refinement_layers", 2)),
            kernel_size=micro_kernel,
            padding_mode=padding_mode,
            activation=activation,
        )

    micro_depth = validate_positive_int(
        cfg.get("micro_refinement_depth", 2), "micro_refinement_depth"
    )
    min_points = 2**micro_depth
    if n_points < min_points:
        raise ValueError(
            f"n_points ({n_points}) is too small for micro_refinement_depth "
            f"{micro_depth}; requires at least {min_points} points."
        )
    return micro_type, BiasFreeMicroUNet1D(
        channels=micro_channels,
        depth=micro_depth,
        kernel_size=micro_kernel,
        padding_mode=padding_mode,
        activation=activation,
    )


def _validate_homo_film_config(cfg: dict[str, Any]) -> None:
    """Reject stoichiometry-coupled FiLM features that break 1-homogeneity."""
    forbidden = [
        key
        for key in (
            "encode_relative_intensity",
            "encode_flux",
            "encode_chemical_composition",
        )
        if bool(cfg.get(key, False))
    ]
    if forbidden:
        raise ValueError(
            f"Homo1D ('1homo') forbids stoichiometry-coupled FiLM features "
            f"{forbidden} when use_film=True because they break 1-homogeneity "
            "across composition shifts. Set encode_relative_intensity=False, "
            "encode_flux=False, and encode_chemical_composition=False."
        )


def _extract_homo_film_params(
    film_mods: list[tuple[torch.Tensor, torch.Tensor]] | None,
) -> dict[str, Any]:
    """Split multiplicative-only FiLM outputs across physical & micro blocks."""
    if not film_mods:
        return {
            "cond_shift": None,
            "cond_gain_scale": None,
            "cond_gain_shift": None,
            "cond_tail_scale": None,
            "micro_gammas": None,
        }
    # Indices 0..2 modulate physical blocks; remaining modulate micro CNN.
    g_shift, b_shift = film_mods[0]
    g_gain, b_gain = film_mods[1]
    g_tail, _ = film_mods[2]
    micro_gammas = [g for g, _ in film_mods[3:]] if len(film_mods) > 3 else None
    return {
        "cond_shift": (g_shift - 1.0) + b_shift,
        "cond_gain_scale": g_gain,
        "cond_gain_shift": b_gain,
        "cond_tail_scale": g_tail,
        "micro_gammas": micro_gammas,
    }


class Homo1D(BaseSpectralModel1D):
    """Strictly 1-homogeneous physical cross-tool XPS transfer architecture.

    Parameters
    ----------
    n_points : int
        Full regional spectrum length in data points.
    config : dict[str, Any] | None, optional
        Model hyperparameters (curve mode, polynomial degrees, resolution kernel
        points/span, inelastic tail, optional micro-CNN, and hardware FiLM).
    """

    supports_sliding_window = False
    supports_energy_input_channels = False

    def __init__(
        self, n_points: int, config: dict[str, Any] | None = None
    ) -> None:
        super().__init__()
        cfg = config or {}
        if bool(cfg.get("use_sliding_window", False)):
            raise ValueError(
                "Sliding window mode (use_sliding_window=True) is not "
                "supported for Homo1D ('1homo'). Please set "
                "'use_sliding_window: false'."
            )
        if resolve_optional_bool(cfg, "use_energy_input_channels", False):
            raise ValueError(
                "Early coordinate input (use_energy_input_channels=True) is "
                "not supported for Homo1D ('1homo'); binding energy is "
                "consumed natively."
            )

        self.n_points = validate_positive_int(n_points, "n_points")
        self.energy_scale_ev = validate_positive_finite_float(
            cfg.get("energy_scale_ev", 1000.0), "energy_scale_ev"
        )
        self.padding_mode = _validate_homo_padding_mode(
            str(cfg.get("padding_mode", "reflect"))
        )
        self.use_energy_input_channels = False
        self.accepts_energy = True
        self.requires_energy = True
        self.shortcut = True
        self.use_film = bool(cfg.get("use_film", False))
        self.film_shortcut = False
        self.shortcut_film_gen = None

        curve_mode = str(cfg.get("energy_curve_mode", "chebyshev")).lower()
        mlp_hidden = int(cfg.get("energy_mlp_hidden_dim", 16))

        # Block 1-3: Coordinate warp, resolution stencil, and IERF gain.
        self.energy_warp = EnergyCalibrationWarp1D(
            curve_mode=curve_mode,
            shift_degree=int(cfg.get("shift_polynomial_degree", 1)),
            mlp_hidden_dim=mlp_hidden,
            energy_scale_ev=self.energy_scale_ev,
            max_shift_ev=float(cfg.get("max_shift_ev", 2.5)),
            padding_mode=self.padding_mode,
        )
        self.resolution_kernel = PhysicalResolutionKernel1D(
            kernel_points=int(cfg.get("resolution_kernel_points", 7)),
            span_ev=float(cfg.get("resolution_span_ev", 1.2)),
            padding_mode=self.padding_mode,
        )
        self.transmission_block = TransmissionAndInelasticBlock1D(
            curve_mode=curve_mode,
            gain_degree=int(cfg.get("gain_polynomial_degree", 3)),
            mlp_hidden_dim=mlp_hidden,
            energy_scale_ev=self.energy_scale_ev,
            use_inelastic_tail=bool(cfg.get("use_inelastic_tail", True)),
            inelastic_scale_ev=float(cfg.get("inelastic_scale_ev", 10.0)),
        )

        # Block 4 (optional): Bias-free residual micro-refinement.
        self.micro_refinement_type, self.micro_refinement = (
            _build_micro_refinement(cfg, self.n_points, self.padding_mode)
        )

        # Optional hardware-only FiLM generator (multiplicative on intensity).
        if self.use_film:
            _validate_homo_film_config(cfg)
            micro_film_channels = (
                self.micro_refinement.film_channels
                if self.micro_refinement is not None
                else []
            )
            film_channels = [1, 1, 1] + micro_film_channels
            self.film_gen: FiLMGenerator | None = FiLMGenerator(
                film_channels, config=cfg
            )
        else:
            self.film_gen = None

    def _canonicalize_energy(
        self, x_raw: torch.Tensor, energy_2d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Ensure energy is strictly ascending once per forward pass."""
        if energy_2d.shape[-1] <= 1:
            return x_raw, energy_2d, False
        diffs = energy_2d[:, 1:] - energy_2d[:, :-1]
        is_asc = bool((diffs > 0.0).all())
        is_desc = bool((diffs < 0.0).all())
        if not (is_asc or is_desc):
            raise ValueError(
                "Binding energy grid must be strictly monotonic along the "
                "sequence dimension for 1D energy interpolation."
            )
        if is_desc:
            return x_raw.flip(-1), energy_2d.flip(-1), True
        return x_raw, energy_2d, False

    def _shared_chebyshev_basis(
        self, e_asc: torch.Tensor
    ) -> torch.Tensor | None:
        """Build shared Chebyshev basis up to max(shift_deg, gain_deg)."""
        shift_curve = self.energy_warp.shift_curve
        gain_curve = self.transmission_block.gain_curve
        if shift_curve.mode != "chebyshev" or gain_curve.mode != "chebyshev":
            return None
        norm_e = 2.0 * (e_asc / self.energy_scale_ev) - 1.0
        return _chebyshev_basis(
            norm_e, max(shift_curve.degree, gain_curve.degree)
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Transform source spectrum x while preserving strict 1-homogeneity."""
        del shortcut_cond
        validate_3d_spectrum_tensor(x)
        energy_2d = validate_and_format_energy(
            energy, x, type(self).__name__, "requires_energy=True"
        )
        if self.use_film and self.film_gen is not None:
            if not isinstance(cond, (dict, torch.Tensor)):
                got_type = type(cond).__name__ if cond is not None else "None"
                raise ValueError(
                    f"{type(self).__name__} with use_film=True requires a "
                    f"metadata conditioning dict or tensor 'cond', got {got_type}."
                )
            film_mods = self.film_gen(cond)
        else:
            film_mods = None
        f_params = _extract_homo_film_params(film_mods)

        # Canonicalize ascending energy and share Chebyshev basis across blocks.
        x_2d, e_asc, is_desc = self._canonicalize_energy(x.squeeze(1), energy_2d)
        shared_basis = self._shared_chebyshev_basis(e_asc)

        # Execute physical 3-block pipeline in ascending eV coordinates.
        x_warped = self.energy_warp(
            x_2d,
            e_asc,
            cond_shift=f_params["cond_shift"],
            assume_ascending=True,
            precomputed_basis=shared_basis,
        )
        x_res = self.resolution_kernel(x_warped, e_asc, assume_ascending=True)
        y_asc = self.transmission_block(
            x_res,
            e_asc,
            cond_params=f_params,
            assume_ascending=True,
            precomputed_basis=shared_basis,
        )
        y_phys = (y_asc.flip(-1) if is_desc else y_asc).unsqueeze(1)

        if self.micro_refinement is not None:
            return y_phys + self.micro_refinement(
                y_phys, gammas=f_params["micro_gammas"]
            )
        return y_phys

    def get_l2_regularization(self) -> torch.Tensor:
        """Compute L2 penalty over physical and optional micro-CNN weights."""
        reg = (
            self.energy_warp.shift_curve.get_l2_regularization()
            + self.transmission_block.gain_curve.get_l2_regularization()
            + torch.sum(self.resolution_kernel.raw_weights**2)
        )
        if self.transmission_block.inelastic_coef is not None:
            reg = reg + torch.sum(self.transmission_block.inelastic_coef**2)
        if self.micro_refinement is not None:
            reg = reg + compute_conv1d_l2_reg(self.micro_refinement)
        return reg


__all__ = [
    "BiasFreeMicroRefinement1D",
    "BiasFreeMicroUNet1D",
    "EnergyCalibrationWarp1D",
    "EnergyCurveEvaluator1D",
    "Homo1D",
    "PhysicalResolutionKernel1D",
    "TransmissionAndInelasticBlock1D",
]
