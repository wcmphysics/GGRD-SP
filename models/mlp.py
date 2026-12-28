"""Fixed-length Patch Residual MLP and variable-length DCT Basis MLP models.

Provides four sequence-to-sequence architectures:
1. ``ResidualMLP1D`` ('mlp'): Fixed-length dense residual MLP for uniform
   fixed-eV sliding windows or single-region spectra.
2. ``ResidualMLP1Homo1D`` ('mlp_1homo'): Bias-free, BatchNorm-free,
   scale-only FiLM variant satisfying ``f(c * x) == c * f(x)`` for ``c > 0``.
3. ``BasisMLP1D`` ('basis_mlp'): Arbitrary-length residual MLP projecting
   spectra onto a cached orthonormal Type-II DCT basis of ``basis_modes`` modes.
4. ``BasisMLP1Homo1D`` ('basis_mlp_1homo'): Strictly 1-homogeneous variant of
   ``BasisMLP1D``.
"""

import math
from typing import Any

import torch
import torch.nn as nn

from models.film import FiLMGenerator
from models.layers import (
    BaseSpectralModel1D,
    SafeBatchNorm1d,
    prepare_energy_stem_input,
    resolve_optional_bool,
    validate_3d_spectrum_tensor,
    validate_positive_finite_float,
    validate_positive_int,
)

_DCT_BASIS_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def _make_activation(activation: str, *, require_1homo: bool) -> nn.Module:
    """Instantiate activation module, enforcing 1-homogeneity when required."""
    name = activation.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=True)
    if require_1homo:
        raise ValueError(
            f"Activation {activation!r} breaks strict 1-homogeneity; "
            "expected 'relu' or 'leaky_relu'."
        )
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    raise ValueError(
        f"Unknown activation {activation!r}; expected 'relu', 'leaky_relu', "
        "'silu', or 'gelu'."
    )


def _validate_mlp_1homo_config(cfg: dict[str, Any], model_label: str) -> None:
    """Enforce strict 1-homogeneity constraints on MLP configuration."""
    if resolve_optional_bool(cfg, "use_energy_input_channels", False):
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for {model_label}; expected False."
        )
    if bool(cfg.get("use_batch_norm", False)):
        raise ValueError(
            f"Batch normalization (use_batch_norm=True) is forbidden for "
            f"{model_label} because it breaks 1-homogeneity; expected False."
        )
    if bool(cfg.get("use_film", False)):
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
                f"{model_label} forbids intensity-coupled FiLM features "
                f"{forbidden} when use_film=True because they break "
                "1-homogeneity. Set encode_relative_intensity=False, "
                "encode_flux=False, and encode_chemical_composition=False."
            )


def _validate_dropout(raw_dropout: Any) -> float:
    """Validate dropout probability lies in [0.0, 1.0]."""
    if isinstance(raw_dropout, bool) or not isinstance(
        raw_dropout, (int, float)
    ):
        raise ValueError(
            f"dropout must be a finite float in [0.0, 1.0], got {raw_dropout!r}."
        )
    prob = float(raw_dropout)
    if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
        raise ValueError(
            f"dropout must be a finite float in [0.0, 1.0], got {raw_dropout!r}."
        )
    return prob


def _get_dct_basis(
    seq_len: int,
    m_eff: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return cached (m_eff, seq_len) orthonormal Type-II DCT basis matrix."""
    key = (seq_len, m_eff, str(device), dtype)
    cached = _DCT_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    n_idx = torch.arange(seq_len, device=device, dtype=torch.float64)
    m_idx = torch.arange(m_eff, device=device, dtype=torch.float64).unsqueeze(1)
    angles = math.pi * m_idx * (2.0 * n_idx.unsqueeze(0) + 1.0) / (2.0 * seq_len)
    basis = torch.cos(angles)
    scales = torch.full(
        (m_eff, 1), math.sqrt(2.0 / float(seq_len)), device=device, dtype=torch.float64
    )
    scales[0, 0] = math.sqrt(1.0 / float(seq_len))
    basis = (scales * basis).to(dtype=dtype)
    _DCT_BASIS_CACHE[key] = basis
    return basis


class _ResidualMLPTrunk(nn.Module):
    """Shared residual dense trunk with small normal-initialized head."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        num_layers: int,
        *,
        bias: bool,
        use_batch_norm: bool,
        dropout: float,
        activation: str,
        is_1homo: bool,
        film_scale_only: bool,
    ) -> None:
        super().__init__()
        self.film_scale_only = film_scale_only
        self.in_proj = nn.Linear(in_dim, hidden_dim, bias=bias)
        self.hidden_layers = nn.ModuleList(
            [
                nn.Linear(hidden_dim, hidden_dim, bias=bias)
                for _ in range(num_layers - 2)
            ]
        )
        self.hidden_norms = nn.ModuleList(
            [
                SafeBatchNorm1d(hidden_dim) if use_batch_norm else nn.Identity()
                for _ in range(num_layers - 1)
            ]
        )
        self.out_proj = nn.Linear(hidden_dim, out_dim, bias=bias)
        # Small non-zero head avoids zero-gradient FiLM saddle at step 0.
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=1e-3)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)
        self.activation = _make_activation(activation, require_1homo=is_1homo)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def _modulate(
        self,
        h: torch.Tensor,
        film_mods: list[tuple[torch.Tensor, torch.Tensor]] | None,
        layer_idx: int,
    ) -> torch.Tensor:
        """Apply optional full affine or scale-only FiLM modulation."""
        if film_mods is None or layer_idx >= len(film_mods):
            return h
        gamma, beta = film_mods[layer_idx]
        if self.film_scale_only:
            return gamma * h
        return gamma * h + beta

    def _apply_norm(self, h: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Apply optional SafeBatchNorm1d safely to 2D (B, H) tensors."""
        norm = self.hidden_norms[layer_idx]
        if isinstance(norm, SafeBatchNorm1d):
            return norm(h.unsqueeze(-1)).squeeze(-1)
        return norm(h)

    def forward(
        self,
        features: torch.Tensor,
        film_mods: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """Run input projection, residual hidden blocks, and output head."""
        h = self._apply_norm(self.in_proj(features), 0)
        h = self.dropout(self.activation(self._modulate(h, film_mods, 0)))
        for idx, layer in enumerate(self.hidden_layers):
            step = self._apply_norm(layer(h), idx + 1)
            step = self._modulate(step, film_mods, idx + 1)
            h = h + self.dropout(self.activation(step))
        return self.out_proj(h)

    def l2_regularization(self) -> torch.Tensor:
        """Return sum of squared weight matrices across trunk linear layers."""
        device = self.in_proj.weight.device
        terms = [
            torch.sum(m.weight**2)
            for m in self.modules()
            if isinstance(m, nn.Linear) and m.weight.requires_grad
        ]
        if not terms:
            return torch.tensor(0.0, device=device)
        return torch.stack(terms).sum()


def _parse_shared_mlp_settings(
    cfg: dict[str, Any], *, is_1homo: bool
) -> dict[str, Any]:
    """Parse and validate shared MLP hyperparameters from config."""
    hidden_dim = validate_positive_int(
        cfg.get("mlp_hidden_dim", 128), "mlp_hidden_dim"
    )
    num_layers = validate_positive_int(
        cfg.get("mlp_num_layers", 3), "mlp_num_layers", min_val=2
    )
    dropout = _validate_dropout(cfg.get("dropout", 0.0))
    use_bn = False if is_1homo else bool(cfg.get("use_batch_norm", True))
    activation = str(cfg.get("activation", "relu"))
    return {
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "use_batch_norm": use_bn,
        "activation": activation,
    }


def _check_film_shortcut_dict(
    model: nn.Module, cond: dict[str, torch.Tensor] | torch.Tensor | None
) -> None:
    """Validate cond is a dict whenever film_shortcut=True is enabled."""
    if getattr(model, "film_shortcut", False) and not isinstance(cond, dict):
        got_type = type(cond).__name__ if cond is not None else "None"
        raise ValueError(
            f"{type(model).__name__} with film_shortcut=True requires a "
            f"metadata conditioning dictionary 'cond', got {got_type}."
        )


class ResidualMLP1D(BaseSpectralModel1D):
    """Fixed-length residual MLP for sliding windows or single-region scans."""

    supports_sliding_window: bool = True
    supports_energy_input_channels: bool = True
    requires_fixed_input_length: bool = True
    _linear_bias: bool = True
    _film_scale_only: bool = False
    _is_1homo: bool = False

    def __init__(
        self, n_points: int, config: dict[str, Any] | None = None
    ) -> None:
        super().__init__()
        cfg = dict(config or {})
        if self._is_1homo:
            _validate_mlp_1homo_config(cfg, type(self).__name__)
        self.seq_len = validate_positive_int(n_points, "n_points")
        self.energy_scale_ev = validate_positive_finite_float(
            cfg.get("energy_scale_ev", 1000.0), "energy_scale_ev"
        )
        self.shortcut = bool(cfg.get("shortcut", True))
        self.use_film = bool(cfg.get("use_film", False))
        self.use_energy_input_channels = resolve_optional_bool(
            cfg, "use_energy_input_channels", False
        )
        self.accepts_energy = True
        self.requires_energy = self.use_energy_input_channels

        mlp_cfg = _parse_shared_mlp_settings(cfg, is_1homo=self._is_1homo)
        in_channels = 3 if self.use_energy_input_channels else 1
        self.trunk = _ResidualMLPTrunk(
            in_dim=in_channels * self.seq_len,
            out_dim=self.seq_len,
            hidden_dim=mlp_cfg["hidden_dim"],
            num_layers=mlp_cfg["num_layers"],
            bias=self._linear_bias,
            use_batch_norm=mlp_cfg["use_batch_norm"],
            dropout=mlp_cfg["dropout"],
            activation=mlp_cfg["activation"],
            is_1homo=self._is_1homo,
            film_scale_only=self._film_scale_only,
        )
        self.film_gen = (
            FiLMGenerator(
                [mlp_cfg["hidden_dim"]] * (mlp_cfg["num_layers"] - 1),
                config=cfg,
            )
            if self.use_film
            else None
        )
        self._init_film_shortcut(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Transform fixed-length (B, 1, seq_len) spectral tensor."""
        validate_3d_spectrum_tensor(x)
        if int(x.shape[-1]) != self.seq_len:
            raise ValueError(
                f"{type(self).__name__} expects fixed sequence length "
                f"{self.seq_len}, got {int(x.shape[-1])}. Enable "
                "'use_sliding_window: true' or switch to 'basis_mlp' / "
                "'basis_mlp_1homo' for variable-length regions."
            )
        stem_in = prepare_energy_stem_input(
            x,
            energy,
            use_energy_input_channels=self.use_energy_input_channels,
            energy_scale_ev=self.energy_scale_ev,
            model_name=type(self).__name__,
        )
        _check_film_shortcut_dict(self, cond)
        film_mods = (
            self.film_gen(cond)
            if self.use_film and cond is not None and self.film_gen is not None
            else None
        )
        delta = self.trunk(stem_in.flatten(1), film_mods).unsqueeze(1)
        return self._apply_shortcut(
            x, delta, cond=cond, shortcut_cond=shortcut_cond
        )

    def get_l2_regularization(self) -> torch.Tensor:
        """Return sum of squared weight matrices across trunk linear layers."""
        return self.trunk.l2_regularization()


class ResidualMLP1Homo1D(ResidualMLP1D):
    """Strictly 1-homogeneous fixed-length residual MLP."""

    supports_energy_input_channels: bool = False
    _linear_bias: bool = False
    _film_scale_only: bool = True
    _is_1homo: bool = True


class BasisMLP1D(BaseSpectralModel1D):
    """Arbitrary-length residual MLP in an orthonormal Type-II DCT basis."""

    supports_sliding_window: bool = True
    supports_energy_input_channels: bool = False
    _linear_bias: bool = True
    _film_scale_only: bool = False
    _is_1homo: bool = False

    def __init__(
        self, n_points: int, config: dict[str, Any] | None = None
    ) -> None:
        super().__init__()
        cfg = dict(config or {})
        if self._is_1homo:
            _validate_mlp_1homo_config(cfg, type(self).__name__)
        if resolve_optional_bool(cfg, "use_energy_input_channels", False):
            raise ValueError(
                f"Early coordinate input (use_energy_input_channels=True) is "
                f"not supported for {type(self).__name__}; expected False."
            )
        self.min_points = validate_positive_int(n_points, "n_points")
        self.basis_modes = validate_positive_int(
            cfg.get("basis_modes", 64), "basis_modes"
        )
        self.energy_scale_ev = validate_positive_finite_float(
            cfg.get("energy_scale_ev", 1000.0), "energy_scale_ev"
        )
        self.shortcut = bool(cfg.get("shortcut", True))
        self.use_film = bool(cfg.get("use_film", False))
        self.use_energy_input_channels = False
        self.accepts_energy = True
        self.requires_energy = False

        mlp_cfg = _parse_shared_mlp_settings(cfg, is_1homo=self._is_1homo)
        self.trunk = _ResidualMLPTrunk(
            in_dim=self.basis_modes,
            out_dim=self.basis_modes,
            hidden_dim=mlp_cfg["hidden_dim"],
            num_layers=mlp_cfg["num_layers"],
            bias=self._linear_bias,
            use_batch_norm=mlp_cfg["use_batch_norm"],
            dropout=mlp_cfg["dropout"],
            activation=mlp_cfg["activation"],
            is_1homo=self._is_1homo,
            film_scale_only=self._film_scale_only,
        )
        self.film_gen = (
            FiLMGenerator(
                [mlp_cfg["hidden_dim"]] * (mlp_cfg["num_layers"] - 1),
                config=cfg,
            )
            if self.use_film
            else None
        )
        self._init_film_shortcut(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Transform arbitrary-length (B, 1, L) spectrum via DCT basis MLP."""
        del energy
        validate_3d_spectrum_tensor(x)
        _check_film_shortcut_dict(self, cond)
        seq_len = int(x.shape[-1])
        m_eff = min(self.basis_modes, seq_len)
        basis = _get_dct_basis(seq_len, m_eff, x.device, x.dtype)
        scale = math.sqrt(float(seq_len))
        # Length-normalized orthonormal DCT analysis (condition number = 1.0).
        coeffs = torch.matmul(x.squeeze(1), basis.T) / scale
        if m_eff < self.basis_modes:
            pad_cols = self.basis_modes - m_eff
            zeros = torch.zeros(
                (coeffs.shape[0], pad_cols),
                device=coeffs.device,
                dtype=coeffs.dtype,
            )
            coeffs = torch.cat([coeffs, zeros], dim=-1)
        film_mods = (
            self.film_gen(cond)
            if self.use_film and cond is not None and self.film_gen is not None
            else None
        )
        delta_coeffs = self.trunk(coeffs, film_mods)
        delta_x = (torch.matmul(delta_coeffs[:, :m_eff], basis) * scale).unsqueeze(1)
        return self._apply_shortcut(
            x, delta_x, cond=cond, shortcut_cond=shortcut_cond
        )

    def get_l2_regularization(self) -> torch.Tensor:
        """Return sum of squared weight matrices across trunk linear layers."""
        return self.trunk.l2_regularization()


class BasisMLP1Homo1D(BasisMLP1D):
    """Strictly 1-homogeneous arbitrary-length DCT basis residual MLP."""

    _linear_bias: bool = False
    _film_scale_only: bool = True
    _is_1homo: bool = True


__all__ = [
    "BasisMLP1D",
    "BasisMLP1Homo1D",
    "ResidualMLP1D",
    "ResidualMLP1Homo1D",
]
