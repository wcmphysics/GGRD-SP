"""High-level spectral prediction entrypoint and batched inference helper."""

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models.film import build_model_film_condition
from models.layers import (
    forward_spectral_model,
    model_encodes_energy,
    resolve_model_device,
)
from models.prediction_metadata import (
    assemble_prediction_metadata,
    filter_source_metadata,
)
from models.sliding_window_inference import (
    predict_sliding_window_spectra,
    predict_sliding_window_tensor,
)
from schemas.bundle import (
    SpectralDataBundle,
    _validate_strict_int_array,
    resolve_row_valid_lengths,
)
from schemas.common import GlobalConfig
from schemas.contracts import DatasetEncodingSpec, TrainedModelEntry
from utility.patching import (
    resolve_sw_context_halo,
    resolve_window_weight_mode,
)


def _default_tools() -> tuple[str, str]:
    """Return canonical default (source_tool, target_tool) from GlobalConfig."""
    defaults = GlobalConfig()
    return defaults.source_tool, defaults.target_tool


def _prepare_inference_film_records(
    sub_df: pd.DataFrame, target_tool: str, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Populate target_tool and missing scalar target_tool_index on records."""
    tool_map = cfg.get("tool_index_mapping")
    fallback_idx: int | None = (
        int(tool_map[target_tool])
        if tool_map and target_tool in tool_map
        else None
    )

    records: list[dict[str, Any]] = []
    for raw_rec in sub_df.to_dict("records"):
        rec = {**raw_rec, "target_tool": target_tool}
        if fallback_idx is not None and pd.isna(rec.get("target_tool_index")):
            rec["target_tool_index"] = fallback_idx
        records.append(rec)
    return records


def _extract_film_condition(
    model: nn.Module,
    sub_df: pd.DataFrame,
    target_tool: str,
    device: torch.device,
    cfg: dict[str, Any],
    energy_bounds: torch.Tensor | np.ndarray | None = None,
) -> dict[str, torch.Tensor] | None:
    """Extract unified FiLM condition dictionary, failing if energy missing."""
    if not getattr(model, "use_film", False):
        return None
    records = _prepare_inference_film_records(sub_df, target_tool, cfg)
    if energy_bounds is None and model_encodes_energy(model):
        raise ValueError(
            "Energy-conditioned FiLM inference requires explicit "
            "energy_bounds (None is not allowed)."
        )
    return build_model_film_condition(
        model,
        records,
        device=device,
        energy_bounds=energy_bounds,
        num_samples=len(records),
    )


def _resolve_batch_target_tool(
    cfg: dict[str, Any], group_df: pd.DataFrame
) -> str:
    """Resolve target tool name for batched inference from cfg or group."""
    if "target_tool" in cfg:
        return str(cfg["target_tool"])
    if "target_tool" in group_df.columns and not group_df.empty:
        return str(group_df["target_tool"].iloc[0])
    _, default_tgt = _default_tools()
    return default_tgt


def _forward_batch_model(
    model: nn.Module,
    bx: torch.Tensor,
    cond: dict[str, torch.Tensor] | None,
    be: torch.Tensor,
    residual_only: bool,
) -> torch.Tensor:
    """Dispatch residual-only or full-spectrum forward pass for one batch."""
    if residual_only:
        pred_res_fn = getattr(model, "predict_residual", None)
        if not callable(pred_res_fn):
            raise TypeError(
                f"residual_only=True requires predict_residual() on "
                f"{type(model).__name__}."
            )
        res: torch.Tensor = pred_res_fn(bx, cond=cond, energy=be)
        return res
    return forward_spectral_model(model, bx, cond=cond, energy=be)


def predict_batched_full_spectrum(
    model: nn.Module,
    x_arr: np.ndarray,
    e_arr: np.ndarray,
    group_df: pd.DataFrame,
    *,
    config: dict[str, Any] | None = None,
    residual_only: bool = False,
) -> np.ndarray:
    """Run mini-batched CPU-enforced full-spectrum forward inference."""
    if len(x_arr) == 0:
        n_cols = x_arr.shape[1] if x_arr.ndim == 2 else 0
        return np.zeros((0, n_cols), dtype=np.float32)

    cfg = config or {}
    batch_size = int(cfg.get("batch_size", 64))
    device = resolve_model_device(
        model=model, config=cfg, enforce_cpu=True, context_label="Prediction"
    )
    target_tool = _resolve_batch_target_tool(cfg, group_df)
    if model_encodes_energy(model) and e_arr is None:
        raise ValueError(
            "Energy-conditioned inference requires explicit energy array."
        )

    model.eval().to(device)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(x_arr), batch_size):
            bx = torch.as_tensor(
                x_arr[i : i + batch_size], dtype=torch.float32, device=device
            ).unsqueeze(1)
            batch_e = e_arr[i : i + batch_size]
            bounds = np.column_stack([batch_e[:, 0], batch_e[:, -1]])
            cond = _extract_film_condition(
                model,
                group_df.iloc[i : i + batch_size],
                target_tool,
                device,
                cfg,
                energy_bounds=bounds,
            )
            be = torch.as_tensor(
                batch_e, dtype=torch.float32, device=device
            ).unsqueeze(1)
            out = _forward_batch_model(model, bx, cond, be, residual_only)
            preds.append(out.squeeze(1).cpu().numpy())
    return np.vstack(preds)


def _predict_sw_region_with_film(
    m_obj: nn.Module,
    region_x: np.ndarray,
    orig_indices: np.ndarray,
    group: pd.DataFrame,
    m_dev: torch.device,
    sw_cfg: dict[str, Any],
    cfg: dict[str, Any],
) -> np.ndarray:
    """Predict sliding-window spectra vectorized across region with FiLM."""
    _, default_tgt = _default_tools()
    target_tool = str(cfg.get("target_tool", default_tgt))
    energy_arr = cfg.get("ary_energy")
    region_e = energy_arr[orig_indices] if energy_arr is not None else None
    sample_bounds = (
        np.column_stack([region_e[:, 0], region_e[:, -1]])
        if region_e is not None
        else None
    )
    cond = _extract_film_condition(
        m_obj,
        group,
        target_tool,
        m_dev,
        cfg,
        energy_bounds=sample_bounds,
    )
    vec_cfg = {**sw_cfg, "batch_size": max(int(sw_cfg["batch_size"]), 256)}
    recon = predict_sliding_window_tensor(
        m_obj,
        torch.as_tensor(region_x, dtype=torch.float32),
        config=vec_cfg,
        energy=region_e,
        cond=cond,
    )
    return recon.squeeze(1).cpu().numpy()


def _predict_sliding_window_region(
    entry: TrainedModelEntry,
    region_x: np.ndarray,
    orig_indices: np.ndarray,
    group: pd.DataFrame,
    device: torch.device,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Predict target spectra for a region using sliding-window patch models."""
    if len(region_x) == 0:
        n_cols = region_x.shape[1] if region_x.ndim == 2 else 0
        return np.zeros((0, n_cols), dtype=np.float32)

    m_obj = entry.model
    w_size = int(entry.window_size or cfg.get("window_size", 15))
    s_step = int(entry.stride or cfg.get("stride", max(1, w_size // 2)))
    m_dev = next((p.device for p in m_obj.parameters()), device)
    use_context_halo = (
        resolve_sw_context_halo(cfg)
        if cfg.get("use_sliding_window_context_halo") is not None
        else entry.use_sliding_window_context_halo
    )
    sw_cfg = {
        "window_size": w_size,
        "stride": s_step,
        "device": m_dev,
        "clamp_non_negative": bool(cfg.get("clamp_non_negative", True)),
        "window_weight_mode": resolve_window_weight_mode(cfg),
        "use_sliding_window_context_halo": use_context_halo,
        "batch_size": int(cfg.get("batch_size", 64)),
    }
    energy_arr = cfg.get("ary_energy")
    if not getattr(m_obj, "use_film", False):
        region_e = energy_arr[orig_indices] if energy_arr is not None else None
        return predict_sliding_window_spectra(
            m_obj, region_x, config=sw_cfg, energy=region_e
        )
    return _predict_sw_region_with_film(
        m_obj, region_x, orig_indices, group, m_dev, sw_cfg, cfg
    )


_VALID_UNSEEN_BEHAVIORS: tuple[str, ...] = (
    "use_source_for_prediction",
    "use_target_for_prediction",
    "just_predict",
)


def _resolve_unseen_region_behavior(cfg: dict[str, Any]) -> str:
    """Validate and return unseen_region_prediction_behavior."""
    behavior = str(
        cfg.get(
            "unseen_region_prediction_behavior", "use_source_for_prediction"
        )
    )
    if behavior not in _VALID_UNSEEN_BEHAVIORS:
        raise ValueError(
            f"Invalid unseen_region_prediction_behavior={behavior!r}; "
            f"expected one of {_VALID_UNSEEN_BEHAVIORS}."
        )
    return behavior


def _validate_just_predict_runtime(
    models_dict: dict[str, TrainedModelEntry],
    cfg: dict[str, Any],
) -> None:
    """Validate unified and sequence-length-agnostic model for just_predict."""
    if "all" not in models_dict:
        raise ValueError(
            "unseen_region_prediction_behavior='just_predict' requires a "
            f"unified model ('all'), got regional models "
            f"{sorted(models_dict.keys())}."
        )
    entry = models_dict["all"]
    is_sw = bool(cfg.get("use_sliding_window", False)) or (
        entry.is_sliding_window
    )
    if not is_sw and bool(
        getattr(entry.model, "requires_fixed_input_length", False)
    ):
        raise ValueError(
            "unseen_region_prediction_behavior='just_predict' is incompatible "
            f"with sequence-length-sensitive model "
            f"{type(entry.model).__name__} when use_sliding_window=False."
        )


def _resolve_trained_regions_set(
    source_df: pd.DataFrame,
    models_dict: dict[str, TrainedModelEntry],
    cfg: dict[str, Any],
) -> set[str]:
    """Resolve set of regions covered by trained models."""
    raw_trained = cfg.get("trained_regions")
    if raw_trained is not None:
        return {str(r) for r in raw_trained}
    if "all" not in models_dict:
        return set(models_dict.keys())
    return set(source_df["region"].dropna().astype(str).unique())


def _run_model_for_region_group(
    entry: TrainedModelEntry,
    group: pd.DataFrame,
    group_new_indices: np.ndarray,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    predicted_intensities: np.ndarray,
    device: torch.device,
    batch_size: int,
    cfg: dict[str, Any],
) -> None:
    """Run model inference for one region partitioned by valid n_points."""
    orig_indices = group["spectrum_index"].astype(int).to_numpy()
    row_lengths = resolve_row_valid_lengths(group, ary_intensity, orig_indices)
    is_sw = bool(cfg.get("use_sliding_window", False)) or (
        entry.is_sliding_window
    )
    for n_pts in np.unique(row_lengths):
        n_pts_int = int(n_pts)
        pos = np.flatnonzero(row_lengths == n_pts_int)
        sub_new = group_new_indices[pos]
        sub_orig = orig_indices[pos]
        sub_group = group.iloc[pos]
        sub_x = ary_intensity[sub_orig, :n_pts_int]
        if is_sw:
            sw_cfg = {**cfg, "ary_energy": ary_energy[:, :n_pts_int]}
            predicted_intensities[sub_new, :n_pts_int] = (
                _predict_sliding_window_region(
                    entry, sub_x, sub_orig, sub_group, device, sw_cfg
                )
            )
        else:
            predicted_intensities[sub_new, :n_pts_int] = (
                predict_batched_full_spectrum(
                    entry.model,
                    sub_x,
                    ary_energy[sub_orig, :n_pts_int],
                    sub_group,
                    config={
                        **cfg,
                        "device": device,
                        "batch_size": batch_size,
                    },
                )
            )


def _copy_fallback_spectra_for_region(
    reg_key: str,
    behavior: str,
    group: pd.DataFrame,
    group_new_indices: np.ndarray,
    ary_intensity: np.ndarray,
    predicted_intensities: np.ndarray,
) -> None:
    """Copy source or paired target spectra for an unseen region."""
    orig_indices = group["spectrum_index"].astype(int).to_numpy()
    row_lengths = resolve_row_valid_lengths(group, ary_intensity, orig_indices)
    if behavior == "use_source_for_prediction":
        warnings.warn(
            f"Region {reg_key!r} has no trained model; using source spectrum "
            "as prediction (unseen_region_prediction_behavior="
            "'use_source_for_prediction').",
            UserWarning,
            stacklevel=3,
        )
        copy_indices = orig_indices
    else:
        warnings.warn(
            f"Region {reg_key!r} has no trained model; using target spectrum "
            "as prediction (unseen_region_prediction_behavior="
            "'use_target_for_prediction').",
            UserWarning,
            stacklevel=3,
        )
        if (
            "target_spectrum_index" not in group.columns
            or group["target_spectrum_index"].isna().any()
        ):
            raise ValueError(
                f"Region {reg_key!r} uses 'use_target_for_prediction' but "
                "contains unpaired rows with missing 'target_spectrum_index'."
            )
        copy_indices = _validate_strict_int_array(
            group["target_spectrum_index"], "target_spectrum_index"
        )
        n_total = ary_intensity.shape[0]
        if (copy_indices < 0).any() or (copy_indices >= n_total).any():
            raise ValueError(
                f"Region {reg_key!r} has out-of-bounds "
                f"'target_spectrum_index' values outside [0, {n_total})."
            )
        tgt_lengths = np.sum(
            np.isfinite(ary_intensity[copy_indices]), axis=1
        ).astype(np.int64)
        if not np.array_equal(row_lengths, tgt_lengths):
            raise ValueError(
                f"Region {reg_key!r} uses 'use_target_for_prediction' but "
                "source and target valid lengths differ."
            )
    for n_pts in np.unique(row_lengths):
        n_pts_int = int(n_pts)
        pos = np.flatnonzero(row_lengths == n_pts_int)
        predicted_intensities[group_new_indices[pos], :n_pts_int] = (
            ary_intensity[copy_indices[pos], :n_pts_int]
        )


def _predict_all_regions(
    source_df: pd.DataFrame,
    models_dict: dict[str, TrainedModelEntry],
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    device: torch.device,
    batch_size: int,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, str]]:
    """Predict transformed intensities and record per-region prediction_mode."""
    behavior = _resolve_unseen_region_behavior(cfg)
    if behavior == "just_predict":
        _validate_just_predict_runtime(models_dict, cfg)
    trained_regions = _resolve_trained_regions_set(source_df, models_dict, cfg)
    predicted_intensities = np.full(
        (len(source_df), ary_intensity.shape[1]), np.nan, dtype=np.float32
    )
    prediction_modes: dict[str, str] = {}

    for region, group in source_df.groupby("region", sort=False):
        reg_key = str(region)
        group_new_indices = np.flatnonzero(
            (source_df["region"] == region).to_numpy()
        )
        is_seen = reg_key in trained_regions and (
            reg_key in models_dict or "all" in models_dict
        )
        if is_seen:
            entry = models_dict.get(reg_key, models_dict.get("all"))
            assert entry is not None
            _run_model_for_region_group(
                entry,
                group,
                group_new_indices,
                ary_intensity,
                ary_energy,
                predicted_intensities,
                device,
                batch_size,
                cfg,
            )
            prediction_modes[reg_key] = "trained_model"
        elif behavior == "just_predict":
            warnings.warn(
                f"Region {reg_key!r} was unseen during training; predicting "
                "with unified model (unseen_region_prediction_behavior="
                "'just_predict').",
                UserWarning,
                stacklevel=3,
            )
            _run_model_for_region_group(
                models_dict["all"],
                group,
                group_new_indices,
                ary_intensity,
                ary_energy,
                predicted_intensities,
                device,
                batch_size,
                cfg,
            )
            prediction_modes[reg_key] = "just_predict"
        else:
            _copy_fallback_spectra_for_region(
                reg_key,
                behavior,
                group,
                group_new_indices,
                ary_intensity,
                predicted_intensities,
            )
            prediction_modes[reg_key] = behavior
    return predicted_intensities, prediction_modes


def _extract_prediction_inputs(
    data: SpectralDataBundle,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Validate and unpack intensity, energy, and metadata from bundle."""
    if not isinstance(data, SpectralDataBundle):
        raise TypeError(
            "predict_spectra requires a SpectralDataBundle instance, "
            f"got {type(data).__name__}."
        )
    return data.ary_intensity, data.ary_energy, data.df_meta


def _normalize_prediction_models(
    models: Mapping[str, TrainedModelEntry | nn.Module]
    | TrainedModelEntry
    | nn.Module,
    device: torch.device,
) -> dict[str, TrainedModelEntry]:
    """Normalize model map into TrainedModelEntry instances on target device."""
    raw_dict = (
        {"all": models}
        if isinstance(models, (nn.Module, TrainedModelEntry))
        else dict(models)
    )
    normalized: dict[str, TrainedModelEntry] = {}
    for key, val in raw_dict.items():
        if isinstance(val, TrainedModelEntry):
            entry = val
        elif isinstance(val, nn.Module):
            entry = TrainedModelEntry(model=val)
        else:
            raise TypeError(
                f"Model entry for {key!r} must be TrainedModelEntry or "
                f"nn.Module, got {type(val).__name__}."
            )
        if isinstance(entry.model, nn.Module):
            entry.model.eval().to(device)
        normalized[str(key)] = entry
    return normalized


def _assemble_prediction_outputs(
    source_df: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    source_tool: str,
    target_tool: str,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Assemble prediction energies array and metadata dataframe."""
    pred_energies = np.array(
        ary_energy[source_df["spectrum_index"].astype(int).to_numpy()],
        dtype=np.float32,
    )
    df_meta_pred = assemble_prediction_metadata(
        source_df,
        {
            "source_tool": source_tool,
            "target_tool": target_tool,
            "session_splits": cfg.get("session_splits"),
            "prediction_modes": cfg.get("prediction_modes"),
            "n_points": ary_intensity.shape[1],
        },
    )
    return pred_energies, df_meta_pred


def predict_spectra(
    models: Mapping[str, TrainedModelEntry | nn.Module]
    | TrainedModelEntry
    | nn.Module,
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
    encoding_spec: DatasetEncodingSpec | None = None,
) -> SpectralDataBundle:
    """Apply trained models to source spectra to predict target spectra."""
    ary_intensity, ary_energy, df_meta = _extract_prediction_inputs(data)
    cfg = (
        encoding_spec.merge_into(config)
        if encoding_spec is not None
        else dict(config or {})
    )
    default_src, default_tgt = _default_tools()
    source_tool = str(cfg.get("source_tool", default_src))
    target_tool = str(cfg.get("target_tool", default_tgt))
    cfg.setdefault("target_tool", target_tool)
    batch_size = int(cfg.get("batch_size", 64))
    device = resolve_model_device(
        config=cfg, enforce_cpu=True, context_label="Prediction"
    )

    source_df = filter_source_metadata(df_meta, source_tool, cfg)
    models_dict = _normalize_prediction_models(models, device)
    pred_intensities, prediction_modes = _predict_all_regions(
        source_df,
        models_dict,
        ary_intensity,
        ary_energy,
        device,
        batch_size,
        cfg,
    )
    if bool(cfg.get("clamp_non_negative", True)):
        pred_intensities = np.clip(pred_intensities, 0.0, None)

    pred_energies, df_meta_pred = _assemble_prediction_outputs(
        source_df,
        ary_intensity,
        ary_energy,
        source_tool,
        target_tool,
        {**cfg, "prediction_modes": prediction_modes},
    )
    return SpectralDataBundle(
        pred_intensities, pred_energies, df_meta_pred
    ).validate()
