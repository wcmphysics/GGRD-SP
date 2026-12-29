"""Cost functions for spectral sequence-to-sequence transformation."""

import math
import warnings
from typing import Any

import torch
import torch.nn as nn

from models.film import compute_film_l2_reg
from models.layers import (
    validate_3d_spectrum_tensor,
    validate_non_negative_finite_float,
)


def format_loss_log10(loss_val: float) -> str:
    """Format a loss value with both raw and log10 scale representations.

    Parameters
    ----------
    loss_val : float
        Numerical loss value.

    Returns
    -------
    str
        Formatted string, e.g. '0.000456 (log10: -3.3410)'.
    """
    if loss_val <= 0.0 or math.isnan(loss_val) or math.isinf(loss_val):
        return f"{loss_val:.6f} (log10: N/A)"
    return f"{loss_val:.6f} (log10: {math.log10(loss_val):+.4f})"


class SpectralLoss(nn.Module):
    """Spectral loss combining MSE, shape, gradient, and L2 regularization.

    Operates strictly on 3D tensors of standard shape (batch, 1, seq_len).
    Optionally normalizes true and predicted spectra by the maximum intensity
    of the true spectrum, then computes a weighted combination:
        loss = w_mse * L_mse + w_shape * L_shape + w_grad * L_grad + l2 * L2

    Parameters
    ----------
    config : dict[str, Any] | None, optional
        Optional configuration dictionary packaging loss weights:
        - 'w_mse' (float): Weight for MSE component (default 1.0).
        - 'w_shape' (float): Weight for cosine shape distance (default 0.0).
        - 'w_gradient' (float): Weight for intensity gradient MSE (default 0.0).
        - 'l2_weight' (float): Weight for parameter L2 penalty (default 0.0).
        - 'film_l2_weight' (float): Weight for FiLM linear-weight L2 penalty
          (default 1e-5).
        - 'eps' (float): Small positive floor (default 1e-4).
        - 'region_weights' (dict[str, float] | None): Regional weight factors.
        - 'normalized_by_target_max' (bool): Divide by max(|y_true|) (True).
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        from schemas.training import CostConfig

        defaults = CostConfig()
        cfg = config or {}
        self.w_mse = float(cfg.get("w_mse", defaults.w_mse))
        self.w_shape = float(cfg.get("w_shape", defaults.w_shape))
        self.w_gradient = float(cfg.get("w_gradient", defaults.w_gradient))
        self.l2_weight = float(cfg.get("l2_weight", defaults.l2_weight))
        self.film_l2_weight = validate_non_negative_finite_float(
            cfg.get("film_l2_weight", defaults.film_l2_weight),
            "film_l2_weight",
        )
        self.eps = float(cfg.get("eps", 1e-4))
        self.region_weights = dict(cfg.get("region_weights") or {})
        self.normalized_by_target_max = bool(
            cfg.get(
                "normalized_by_target_max", defaults.normalized_by_target_max
            )
        )
        self.balance_sliding_window_loss = bool(
            cfg.get(
                "balance_sliding_window_loss",
                defaults.balance_sliding_window_loss,
            )
        )

    def _normalize_pair(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        max_val: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize predicted and true spectra by target maximum if enabled."""
        if not self.normalized_by_target_max:
            return y_pred, y_true

        if max_val is None:
            raw_scale = torch.amax(torch.abs(y_true), dim=-1, keepdim=True)
        else:
            raw_scale = max_val.to(device=y_pred.device, dtype=y_pred.dtype)
            while raw_scale.dim() < y_pred.dim():
                raw_scale = raw_scale.unsqueeze(-1)

        raw_min, raw_max = torch.aminmax(raw_scale)
        scale_ref = max(abs(float(raw_min.item())), abs(float(raw_max.item())))
        eps = max(self.eps, 1e-7 * scale_ref)
        if float(raw_min.item()) <= eps:
            warnings.warn(
                f"Denominator scale <= eps ({eps:.4e}) encountered in loss "
                "normalization; denominator is tiny/near-zero and dynamic "
                "eps was used.",
                UserWarning,
                stacklevel=3,
            )
        scale = torch.clamp(raw_scale, min=eps)
        return y_pred / scale, y_true / scale

    def _compute_weighted_shape_loss(
        self,
        norm_pred: torch.Tensor,
        norm_true: torch.Tensor,
        pw: torch.Tensor,
    ) -> torch.Tensor:
        """Compute overlap-weighted cosine shape distance per patch."""
        sqrt_w = torch.sqrt(pw.clamp(min=0.0))
        wp = norm_pred * sqrt_w
        wt = norm_true * sqrt_w
        p_norm = torch.linalg.vector_norm(wp, dim=-1).clamp(min=self.eps)
        t_norm = torch.linalg.vector_norm(wt, dim=-1).clamp(min=self.eps)
        cos_sim = (torch.sum(wp * wt, dim=-1) / (p_norm * t_norm)).clamp(
            -1.0, 1.0
        )
        patch_mass = torch.sum(pw, dim=-1)
        return self.w_shape * torch.mean(patch_mass * (1.0 - cos_sim))

    def _compute_data_loss(
        self,
        norm_pred: torch.Tensor,
        norm_true: torch.Tensor,
        point_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sum weighted MSE, cosine shape, and central-difference gradient."""
        pw = (
            point_weights.to(device=norm_pred.device, dtype=norm_pred.dtype)
            if point_weights is not None
            else None
        )
        total: torch.Tensor | None = None
        if self.w_mse > 0.0:
            sq_err = (norm_pred - norm_true) ** 2
            mse_val = (
                torch.mean(sq_err)
                if pw is None
                else torch.mean(torch.sum(pw * sq_err, dim=-1))
            )
            total = self.w_mse * mse_val
        if self.w_shape > 0.0:
            if pw is not None:
                term = self._compute_weighted_shape_loss(
                    norm_pred, norm_true, pw
                )
            else:
                p_norm = torch.linalg.vector_norm(
                    norm_pred, dim=-1, keepdim=True
                ).clamp(min=self.eps)
                t_norm = torch.linalg.vector_norm(
                    norm_true, dim=-1, keepdim=True
                ).clamp(min=self.eps)
                cos_sim = torch.sum(
                    (norm_pred / p_norm) * (norm_true / t_norm), dim=-1
                ).clamp(-1.0, 1.0)
                term = self.w_shape * torch.mean(1.0 - cos_sim)
            total = term if total is None else total + term
        if self.w_gradient > 0.0 and norm_pred.shape[-1] >= 2:
            g_pred = torch.gradient(norm_pred, dim=-1)[0]
            g_true = torch.gradient(norm_true, dim=-1)[0]
            g_sq = (g_pred - g_true) ** 2
            grad_val = (
                torch.mean(g_sq)
                if pw is None
                else torch.mean(torch.sum(pw * g_sq, dim=-1))
            )
            term = self.w_gradient * grad_val
            total = term if total is None else total + term
        return total if total is not None else 0.0 * torch.sum(norm_pred)

    @staticmethod
    def _compute_model_l2(model: nn.Module) -> torch.Tensor:
        """Retrieve model L2 penalty via hook or multi-dim weight fallback."""
        l2_hook = getattr(model, "get_l2_regularization", None)
        if callable(l2_hook):
            res: torch.Tensor = l2_hook()
            return res
        terms = [
            torch.sum(p**2)
            for name, p in model.named_parameters()
            if "weight" in name and p.requires_grad and p.dim() > 1
        ]
        if not terms:
            return torch.zeros(())
        return torch.stack(terms).sum()

    @staticmethod
    def _compute_film_l2(model: nn.Module) -> torch.Tensor:
        """Retrieve FiLM linear-weight L2 penalty via hook or module scan."""
        film_l2_hook = getattr(model, "get_film_l2_regularization", None)
        if callable(film_l2_hook):
            res: torch.Tensor = film_l2_hook()
            return res
        return compute_film_l2_reg(model)

    def _apply_regularization_penalties(
        self, total_loss: torch.Tensor, model: nn.Module | None
    ) -> torch.Tensor:
        """Add backbone and FiLM L2 penalties when model is supplied."""
        if model is None:
            return total_loss
        if self.l2_weight > 0.0:
            total_loss = (
                total_loss + self.l2_weight * self._compute_model_l2(model)
            )
        if self.film_l2_weight > 0.0:
            total_loss = (
                total_loss + self.film_l2_weight * self._compute_film_l2(model)
            )
        return total_loss

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        model: nn.Module | None = None,
        loss_context: dict[str, Any] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute spectral loss between predicted and target spectra."""
        validate_3d_spectrum_tensor(y_pred, "y_pred")
        validate_3d_spectrum_tensor(y_true, "y_true")
        if y_pred.shape != y_true.shape:
            raise ValueError(
                f"Shape mismatch in SpectralLoss: y_pred {tuple(y_pred.shape)} "
                f"!= y_true {tuple(y_true.shape)}."
            )

        max_val = (
            loss_context.get("max_val")
            if isinstance(loss_context, dict)
            else loss_context
        )
        region = (
            loss_context.get("region")
            if isinstance(loss_context, dict)
            else None
        )
        raw_pw = (
            loss_context.get("point_weights")
            if isinstance(loss_context, dict)
            else None
        )
        point_weights = (
            raw_pw
            if (
                self.balance_sliding_window_loss
                and isinstance(raw_pw, torch.Tensor)
            )
            else None
        )

        norm_pred, norm_true = self._normalize_pair(y_pred, y_true, max_val)
        total_loss = self._compute_data_loss(
            norm_pred, norm_true, point_weights=point_weights
        )
        if region is not None and region in self.region_weights:
            total_loss = total_loss * float(self.region_weights[region])
        return self._apply_regularization_penalties(total_loss, model)
