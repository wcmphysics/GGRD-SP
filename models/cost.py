"""Cost functions for spectral sequence-to-sequence transformation."""

import math
import warnings
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from models.film import compute_film_l2_reg
from models.layers import (
    validate_3d_spectrum_tensor,
    validate_non_negative_finite_float,
    validate_positive_finite_float,
)
from schemas.training import CostConfig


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


@dataclass(frozen=True)
class TargetLossCache:
    """Precomputed static target tensors reused across SpectralLoss calls.

    Callers must pair a cache with the matching ``(y_true, max_val, point_weights)``.
    """

    scale: torch.Tensor | None
    norm_true: torch.Tensor
    t_unit: torch.Tensor | None = None
    sqrt_w: torch.Tensor | None = None
    wt: torch.Tensor | None = None
    t_norm_w: torch.Tensor | None = None
    patch_mass: torch.Tensor | None = None
    g_true: torch.Tensor | None = None
    eps: float = 0.0
    used_intrinsic_max_val: bool = False


def slice_target_cache(
    cache: TargetLossCache,
    indices: slice | torch.Tensor | list[int],
) -> TargetLossCache:
    """Slice every populated tensor in TargetLossCache along batch dim 0."""
    return TargetLossCache(
        scale=cache.scale[indices] if cache.scale is not None else None,
        norm_true=cache.norm_true[indices],
        t_unit=cache.t_unit[indices] if cache.t_unit is not None else None,
        sqrt_w=cache.sqrt_w[indices] if cache.sqrt_w is not None else None,
        wt=cache.wt[indices] if cache.wt is not None else None,
        t_norm_w=cache.t_norm_w[indices] if cache.t_norm_w is not None else None,
        patch_mass=cache.patch_mass[indices] if cache.patch_mass is not None else None,
        g_true=cache.g_true[indices] if cache.g_true is not None else None,
        eps=cache.eps,
        used_intrinsic_max_val=cache.used_intrinsic_max_val,
    )


def _target_cache_tensors_match(cache: TargetLossCache, y_pred: torch.Tensor) -> bool:
    """Return True when cached norm_true and scale match y_pred metadata."""
    if (
        cache.norm_true.shape != y_pred.shape
        or cache.norm_true.device != y_pred.device
        or cache.norm_true.dtype != y_pred.dtype
    ):
        return False
    if cache.scale is None:
        return True
    return (
        cache.scale.shape[0] == y_pred.shape[0]
        and cache.scale.device == y_pred.device
        and cache.scale.dtype == y_pred.dtype
    )


def _compute_raw_target_scale(
    y_true: torch.Tensor,
    max_val: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    target_dim: int,
) -> torch.Tensor:
    """Resolve raw per-sample target normalization denominator."""
    if max_val is None:
        return torch.amax(torch.abs(y_true), dim=-1, keepdim=True)
    raw_scale = max_val.to(device=device, dtype=dtype)
    while raw_scale.dim() < target_dim:
        raw_scale = raw_scale.unsqueeze(-1)
    return raw_scale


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
        defaults = CostConfig()
        cfg = config or {}
        self.w_mse = float(cfg.get("w_mse", defaults.w_mse))
        self.w_shape = float(cfg.get("w_shape", defaults.w_shape))
        self.w_gradient = float(cfg.get("w_gradient", defaults.w_gradient))
        self.l2_weight = float(cfg.get("l2_weight", defaults.l2_weight))
        self._folded_l2_weight: float = 0.0
        self.film_l2_weight = validate_non_negative_finite_float(
            cfg.get("film_l2_weight", defaults.film_l2_weight),
            "film_l2_weight",
        )
        self.eps = validate_positive_finite_float(cfg.get("eps", defaults.eps), "eps")
        self.region_weights = dict(cfg.get("region_weights") or {})
        self.normalized_by_target_max = bool(cfg.get("normalized_by_target_max", defaults.normalized_by_target_max))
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

        raw_scale = _compute_raw_target_scale(y_true, max_val, y_pred.device, y_pred.dtype, y_pred.dim())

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

    def _precompute_shape_cache(
        self,
        norm_true: torch.Tensor,
        pw: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Precompute static target terms for unweighted or weighted cosine loss."""
        if self.w_shape <= 0.0:
            return None, None, None, None, None
        if pw is not None:
            sqrt_w = torch.sqrt(pw.clamp(min=0.0))
            wt = norm_true * sqrt_w
            t_norm_w = torch.linalg.vector_norm(wt, dim=-1).clamp(min=self.eps)
            patch_mass = torch.sum(pw, dim=-1)
            return None, sqrt_w, wt, t_norm_w, patch_mass
        t_norm = torch.linalg.vector_norm(norm_true, dim=-1, keepdim=True).clamp(min=self.eps)
        return norm_true / t_norm, None, None, None, None

    def _prepare_target_scale(
        self,
        y_true: torch.Tensor,
        max_val: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor] | None:
        """Compute static normalization scale and normalized target, or None to fall back."""
        if not self.normalized_by_target_max:
            return None, y_true
        raw_scale = _compute_raw_target_scale(y_true, max_val, y_true.device, y_true.dtype, y_true.dim())
        raw_min, raw_max = torch.aminmax(raw_scale)
        global_max = max(abs(float(raw_min.item())), abs(float(raw_max.item())))
        # Fall back to dynamic per-batch scale_ref when relative floor can exceed self.eps.
        if 1e-7 * global_max > self.eps:
            return None
        if float(raw_min.item()) <= self.eps:
            warnings.warn(
                f"Denominator scale <= eps ({self.eps:.4e}) encountered in loss "
                "normalization; denominator is tiny/near-zero and dynamic "
                "eps was used.",
                UserWarning,
                stacklevel=3,
            )
        scale = torch.clamp(raw_scale, min=self.eps)
        if scale.shape[0] != y_true.shape[0]:
            scale = scale.expand(y_true.shape[0], *scale.shape[1:])
        return scale, y_true / scale

    def prepare_target_loss_cache(
        self,
        y_true: torch.Tensor,
        *,
        max_val: torch.Tensor | None = None,
        point_weights: torch.Tensor | None = None,
    ) -> TargetLossCache | None:
        """Precompute static target tensors for repeated SpectralLoss calls."""
        validate_3d_spectrum_tensor(y_true, "y_true")
        with torch.no_grad():
            scaled = self._prepare_target_scale(y_true, max_val)
            if scaled is None:
                return None
            scale, norm_true = scaled
            pw = (
                point_weights.to(device=y_true.device, dtype=y_true.dtype)
                if (self.balance_sliding_window_loss and isinstance(point_weights, torch.Tensor))
                else None
            )
            if pw is not None and pw.shape != norm_true.shape:
                pw = pw.expand_as(norm_true)
            t_unit, sqrt_w, wt, t_norm_w, patch_mass = self._precompute_shape_cache(norm_true, pw)
            need_grad = self.w_gradient > 0.0 and norm_true.shape[-1] >= 2
            g_true = torch.gradient(norm_true, dim=-1)[0] if need_grad else None
            return TargetLossCache(
                scale=scale,
                norm_true=norm_true,
                t_unit=t_unit,
                sqrt_w=sqrt_w,
                wt=wt,
                t_norm_w=t_norm_w,
                patch_mass=patch_mass,
                g_true=g_true,
                eps=self.eps,
                used_intrinsic_max_val=(max_val is None),
            )

    def _compute_weighted_shape_loss(
        self,
        norm_pred: torch.Tensor,
        norm_true: torch.Tensor,
        pw: torch.Tensor,
        target_cache: TargetLossCache | None = None,
    ) -> torch.Tensor:
        """Compute overlap-weighted cosine shape distance per patch."""
        if (
            target_cache is not None
            and target_cache.sqrt_w is not None
            and target_cache.wt is not None
            and target_cache.t_norm_w is not None
            and target_cache.patch_mass is not None
        ):
            wp = norm_pred * target_cache.sqrt_w
            p_norm = torch.linalg.vector_norm(wp, dim=-1).clamp(min=self.eps)
            cos_sim = (torch.sum(wp * target_cache.wt, dim=-1) / (p_norm * target_cache.t_norm_w)).clamp(-1.0, 1.0)
            return self.w_shape * torch.mean(target_cache.patch_mass * (1.0 - cos_sim))
        sqrt_w = torch.sqrt(pw.clamp(min=0.0))
        wp = norm_pred * sqrt_w
        wt = norm_true * sqrt_w
        p_norm = torch.linalg.vector_norm(wp, dim=-1).clamp(min=self.eps)
        t_norm = torch.linalg.vector_norm(wt, dim=-1).clamp(min=self.eps)
        cos_sim = (torch.sum(wp * wt, dim=-1) / (p_norm * t_norm)).clamp(-1.0, 1.0)
        patch_mass = torch.sum(pw, dim=-1)
        return self.w_shape * torch.mean(patch_mass * (1.0 - cos_sim))

    def _compute_unweighted_shape_loss(
        self,
        norm_pred: torch.Tensor,
        norm_true: torch.Tensor,
        target_cache: TargetLossCache | None = None,
    ) -> torch.Tensor:
        """Compute unweighted cosine shape distance per spectrum."""
        p_norm = torch.linalg.vector_norm(norm_pred, dim=-1, keepdim=True).clamp(min=self.eps)
        if target_cache is not None and target_cache.t_unit is not None:
            t_unit = target_cache.t_unit
        else:
            t_norm = torch.linalg.vector_norm(norm_true, dim=-1, keepdim=True).clamp(min=self.eps)
            t_unit = norm_true / t_norm
        cos_sim = torch.sum((norm_pred / p_norm) * t_unit, dim=-1).clamp(-1.0, 1.0)
        return self.w_shape * torch.mean(1.0 - cos_sim)

    def _compute_mse_term(
        self,
        norm_pred: torch.Tensor,
        norm_true: torch.Tensor,
        pw: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute weighted or unweighted MSE loss term."""
        sq_err = (norm_pred - norm_true) ** 2
        mse_val = torch.mean(sq_err) if pw is None else torch.mean(torch.sum(pw * sq_err, dim=-1))
        return self.w_mse * mse_val

    def _compute_gradient_term(
        self,
        norm_pred: torch.Tensor,
        norm_true: torch.Tensor,
        pw: torch.Tensor | None,
        target_cache: TargetLossCache | None,
    ) -> torch.Tensor:
        """Compute weighted or unweighted central-difference gradient loss term."""
        g_pred = torch.gradient(norm_pred, dim=-1)[0]
        g_true = (
            target_cache.g_true
            if (target_cache is not None and target_cache.g_true is not None)
            else torch.gradient(norm_true, dim=-1)[0]
        )
        g_sq = (g_pred - g_true) ** 2
        grad_val = torch.mean(g_sq) if pw is None else torch.mean(torch.sum(pw * g_sq, dim=-1))
        return self.w_gradient * grad_val

    def _compute_data_loss(
        self,
        norm_pred: torch.Tensor,
        norm_true: torch.Tensor,
        point_weights: torch.Tensor | None = None,
        target_cache: TargetLossCache | None = None,
    ) -> torch.Tensor:
        """Sum weighted MSE, cosine shape, and central-difference gradient."""
        pw = point_weights.to(device=norm_pred.device, dtype=norm_pred.dtype) if point_weights is not None else None
        terms: list[torch.Tensor] = []
        if self.w_mse > 0.0:
            terms.append(self._compute_mse_term(norm_pred, norm_true, pw))
        if self.w_shape > 0.0:
            shape_term = (
                self._compute_weighted_shape_loss(norm_pred, norm_true, pw, target_cache=target_cache)
                if pw is not None
                else self._compute_unweighted_shape_loss(norm_pred, norm_true, target_cache=target_cache)
            )
            terms.append(shape_term)
        if self.w_gradient > 0.0 and norm_pred.shape[-1] >= 2:
            terms.append(self._compute_gradient_term(norm_pred, norm_true, pw, target_cache))
        if not terms:
            return 0.0 * torch.sum(norm_pred)
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        return total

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

    def _apply_regularization_penalties(self, total_loss: torch.Tensor, model: nn.Module | None) -> torch.Tensor:
        """Add backbone and FiLM L2 penalties when model is supplied."""
        if model is None:
            return total_loss
        if self.l2_weight > 0.0:
            total_loss = total_loss + self.l2_weight * self._compute_model_l2(model)
        if self.film_l2_weight > 0.0 and bool(getattr(model, "use_film", False)):
            total_loss = total_loss + self.film_l2_weight * self._compute_film_l2(model)
        return total_loss

    def _should_use_target_cache(
        self,
        raw_cache: Any,
        y_pred: torch.Tensor,
        max_val: torch.Tensor | None,
        point_weights: torch.Tensor | None,
    ) -> bool:
        """Verify raw_cache matches criterion settings and current input presence."""
        if not isinstance(raw_cache, TargetLossCache) or raw_cache.eps != self.eps:
            return False
        if (raw_cache.scale is not None) != self.normalized_by_target_max:
            return False
        if self.normalized_by_target_max and (max_val is None) != raw_cache.used_intrinsic_max_val:
            return False
        if self.w_shape > 0.0 and self.balance_sliding_window_loss:
            if (point_weights is None) != (raw_cache.sqrt_w is None):
                return False
        return _target_cache_tensors_match(raw_cache, y_pred)

    def _unpack_loss_context(
        self,
        loss_context: dict[str, Any] | torch.Tensor | None,
    ) -> tuple[Any, Any, torch.Tensor | None, Any]:
        """Extract (max_val, region, point_weights, target_cache) from loss_context."""
        if not isinstance(loss_context, dict):
            return loss_context, None, None, None
        raw_pw = loss_context.get("point_weights")
        use_pw = self.balance_sliding_window_loss and isinstance(raw_pw, torch.Tensor)
        return (
            loss_context.get("max_val"),
            loss_context.get("region"),
            raw_pw if use_pw else None,
            loss_context.get("target_cache"),
        )

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        model: nn.Module | None = None,
        loss_context: dict[str, Any] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute spectral loss between predicted and target spectra.

        When ``loss_context["target_cache"]`` is provided, callers must pair it
        with the matching ``(y_true, max_val, point_weights)``.
        """
        validate_3d_spectrum_tensor(y_pred, "y_pred")
        validate_3d_spectrum_tensor(y_true, "y_true")
        if y_pred.shape != y_true.shape:
            raise ValueError(
                f"Shape mismatch in SpectralLoss: y_pred {tuple(y_pred.shape)} != y_true {tuple(y_true.shape)}."
            )

        max_val, region, point_weights, raw_cache = self._unpack_loss_context(loss_context)
        if self._should_use_target_cache(raw_cache, y_pred, max_val, point_weights):
            assert isinstance(raw_cache, TargetLossCache)
            norm_pred = y_pred / raw_cache.scale if raw_cache.scale is not None else y_pred
            norm_true = raw_cache.norm_true
            active_cache: TargetLossCache | None = raw_cache
        else:
            norm_pred, norm_true = self._normalize_pair(y_pred, y_true, max_val)
            active_cache = None

        total_loss = self._compute_data_loss(
            norm_pred,
            norm_true,
            point_weights=point_weights,
            target_cache=active_cache,
        )
        if region is not None and region in self.region_weights:
            total_loss = total_loss * float(self.region_weights[region])
        return self._apply_regularization_penalties(total_loss, model)
