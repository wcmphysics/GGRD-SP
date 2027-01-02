"""Feature-wise Linear Modulation (FiLM) module.

Enables dynamic feature conditioning using metadata (scalar categorical
indices and ``element_bitmask``, physically scaled die position, standardized
time and source die flux, per-wafer ``t7_code`` elapsed time, relative regional
intensity, per-die major peak positions and chemical composition fractions,
wafer properties, and energy bounds) with a configurable MLP depth and zero
target leakage.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from schemas.model_specs import INTENSITY_COUPLED_FILM_KEYS


def _parse_required_float(val: Any, field_name: str) -> float:
    """Extract finite float metadata value or raise informative ValueError."""
    if val is None or pd.isna(val):
        raise ValueError(
            f"Metadata field '{field_name}' is missing or null. Please ensure '{field_name}' is populated in df_meta."
        )
    try:
        raw_val = val.item() if hasattr(val, "item") else val
        res = float(raw_val)
        if not np.isfinite(res):
            raise ValueError(f"Metadata field '{field_name}' must be finite, got {res}.")
        return res
    except (ValueError, TypeError) as err:
        raise ValueError(f"Invalid numeric value '{val}' in '{field_name}'.") from err


_VECTOR_META_KEYS: tuple[str, ...] = (
    "die_peak_positions",
    "die_chemical_composition",
    "energy_bounds",
)


def _is_sequence_like(val: Any) -> bool:
    """Return True for non-string sequence, ndarray, or Tensor containers."""
    return isinstance(val, (list, tuple, np.ndarray, torch.Tensor)) and not isinstance(val, (str, bytes))


def _is_nested_vector_seq(val: Any) -> bool:
    """Return True if a 1D sequence/object-array holds row vector entries."""
    return len(val) > 0 and any(_is_sequence_like(item) for item in val)


def _matches_expected_len(length: int, expected_n: int | None) -> bool:
    """Return True if expected_n is None or equals length."""
    return expected_n is None or length == expected_n


def _is_batched_vector_entry(val: Any, expected_n: int | None = None) -> bool:
    """Return True if val is a 2D array or nested sequence of row vectors."""
    if isinstance(val, torch.Tensor):
        return val.ndim >= 2 and _matches_expected_len(int(val.shape[0]), expected_n)
    if isinstance(val, np.ndarray):
        if val.ndim >= 2:
            return _matches_expected_len(int(val.shape[0]), expected_n)
        is_obj_nested = val.ndim == 1 and val.dtype == object and _is_nested_vector_seq(val)
        return is_obj_nested and _matches_expected_len(len(val), expected_n)
    if isinstance(val, (list, tuple)) and _is_nested_vector_seq(val):
        return _matches_expected_len(len(val), expected_n)
    return False


def _is_unbatched_vector_entry(val: Any) -> bool:
    """Return True if val is a 1D vector representing a single sample."""
    if isinstance(val, torch.Tensor):
        return val.ndim == 1
    if isinstance(val, np.ndarray):
        if val.ndim != 1:
            return False
        return val.dtype != object or not _is_nested_vector_seq(val)
    if isinstance(val, (list, tuple)):
        return not _is_nested_vector_seq(val)
    return False


def _extract_vector_column(val: Any, n: int) -> list[Any]:
    """Extract a length-n list for vector-valued metadata entries."""
    if val is None:
        return [None] * n
    if _is_batched_vector_entry(val, expected_n=n):
        return list(val)
    if _is_unbatched_vector_entry(val) and n == 1:
        return [val]
    return list(val) if _is_batched_vector_entry(val) else [val] * n


def _extract_dict_column(meta: dict[str, Any], key: str, n: int) -> list[Any]:
    """Extract a length-n list for a metadata key stored in a dict."""
    val = meta.get(key)
    if key in _VECTOR_META_KEYS:
        return _extract_vector_column(val, n)
    if val is None:
        return [None] * n
    is_seq = _is_sequence_like(val) and getattr(val, "ndim", 1) >= 1
    if is_seq and len(val) == n:
        return list(val)
    if n == 1:
        return [val]
    return list(val) if is_seq else [val] * n


def _extract_meta_column(meta: Any, key: str, n: int) -> list[Any]:
    """Extract a list of length n for a metadata key from dict or list."""
    if isinstance(meta, dict):
        return _extract_dict_column(meta, key, n)
    if isinstance(meta, list) and meta:
        return [m.get(key) if isinstance(m, dict) else None for m in meta]
    return [None] * n


def _require_num_classes(config: dict[str, Any], count_key: str, flag_key: str) -> int:
    """Validate and return positive integer class count for an encoding flag."""
    if count_key not in config or config[count_key] is None:
        raise KeyError(f"FiLM configuration with '{flag_key}=True' requires '{count_key}'.")
    raw = config[count_key]
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)) or int(raw) < 1:
        raise ValueError(f"'{count_key}' must be a positive integer, got {raw!r}.")
    return int(raw)


def _parse_required_int_index(val: Any, field_name: str) -> int:
    """Parse non-null integer index or bitmask value, rejecting bool/floats."""
    if val is None or pd.isna(val):
        raise ValueError(
            f"Metadata field '{field_name}' is missing or null. Ensure '{field_name}' is populated in df_meta."
        )
    raw_val = val.item() if hasattr(val, "item") else val
    if isinstance(raw_val, bool):
        raise ValueError(f"Metadata field '{field_name}' must be an integer, got bool {raw_val!r}.")
    if isinstance(raw_val, (int, np.integer)):
        return int(raw_val)
    if isinstance(raw_val, (float, np.floating)):
        f_val = float(raw_val)
        if np.isfinite(f_val) and f_val.is_integer() and abs(f_val) < (1 << 53):
            return int(f_val)
    raise ValueError(f"Invalid integer value {val!r} in metadata field '{field_name}'.")


def _extract_one_hot_from_index(
    meta: Any,
    key: str,
    num_classes: int,
    n: int,
    device: torch.device | None,
) -> torch.Tensor:
    """Materialize (N, num_classes) float32 one-hot tensor from scalar index."""
    raw_vals = _extract_meta_column(meta, key, n)
    if len(raw_vals) != n:
        raise ValueError(f"Metadata field '{key}' length ({len(raw_vals)}) does not match expected batch size ({n}).")
    indices = [_parse_required_int_index(v, key) for v in raw_vals]
    for idx in indices:
        if not (0 <= idx < num_classes):
            raise ValueError(f"Metadata field '{key}' index {idx} out of bounds for num_classes={num_classes}.")
    idx_t = torch.tensor(indices, dtype=torch.long, device=device)
    return F.one_hot(idx_t, num_classes=num_classes).to(torch.float32)


def _extract_multi_hot_from_bitmask(
    meta: Any,
    key: str,
    num_elements: int,
    n: int,
    device: torch.device | None,
) -> torch.Tensor:
    """Materialize (N, num_elements) float32 multi-hot tensor from bitmask."""
    raw_vals = _extract_meta_column(meta, key, n)
    if len(raw_vals) != n:
        raise ValueError(f"Metadata field '{key}' length ({len(raw_vals)}) does not match expected batch size ({n}).")
    masks = [_parse_required_int_index(v, key) for v in raw_vals]
    for mask in masks:
        if mask < 0:
            raise ValueError(f"Metadata field '{key}' must be non-negative, got {mask}.")
        if mask >= (1 << num_elements):
            raise ValueError(
                f"Metadata field '{key}' bitmask {mask} has bits outside "
                f"num_elements={num_elements} (max={(1 << num_elements) - 1})."
            )
    if num_elements < 63:
        mask_t = torch.tensor(masks, dtype=torch.int64, device=device).unsqueeze(-1)
        shifts = torch.arange(num_elements, dtype=torch.int64, device=device)
        return ((mask_t >> shifts) & 1).to(torch.float32)
    rows = [[float((mask >> bit) & 1) for bit in range(num_elements)] for mask in masks]
    return torch.tensor(rows, dtype=torch.float32, device=device)


def _extract_categorical_one_hot_tensors(
    meta: Any,
    n: int,
    device: torch.device | None,
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Materialize one-hot tensors for die, tools, and region from indices."""
    ret: dict[str, torch.Tensor] = {}
    if bool(config["encode_die"]):
        num_dies = _require_num_classes(config, "num_dies", "encode_die")
        ret["die_one_hot"] = _extract_one_hot_from_index(meta, "die_index", num_dies, n, device)
    if bool(config["encode_tool"]):
        num_tools = _require_num_classes(config, "num_tools", "encode_tool")
        ret["source_tool_one_hot"] = _extract_one_hot_from_index(meta, "source_tool_index", num_tools, n, device)
        ret["target_tool_one_hot"] = _extract_one_hot_from_index(meta, "target_tool_index", num_tools, n, device)
    if bool(config["encode_region"]):
        num_regions = _require_num_classes(config, "num_regions", "encode_region")
        ret["region_one_hot"] = _extract_one_hot_from_index(meta, "region_index", num_regions, n, device)
    return ret


def _extract_continuous_condition_tensors(
    meta: Any,
    n: int,
    device: torch.device | None,
    encode_flux: bool,
    encode_time: bool,
    encode_rel_int: bool,
) -> dict[str, torch.Tensor]:
    """Extract continuous numerical condition tensors (flux, time, rel_int)."""
    ret: dict[str, torch.Tensor] = {}

    if encode_flux:
        flux_vals = _extract_meta_column(meta, "total_flux_single_die_standardized", n)
        ret["total_flux_single_die_standardized"] = torch.tensor(
            [_parse_required_float(x, "total_flux_single_die_standardized") for x in flux_vals],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(-1)

    if encode_time:
        time_vals = [
            _parse_required_float(x, "time_standardized") for x in _extract_meta_column(meta, "time_standardized", n)
        ]
        ret["time_standardized"] = torch.tensor(time_vals, dtype=torch.float32, device=device).unsqueeze(-1)

    if encode_rel_int:
        rel_vals = _extract_meta_column(meta, "relative_intensity_single_region", n)
        ret["relative_intensity_single_region"] = torch.tensor(
            [_parse_required_float(x, "relative_intensity_single_region") for x in rel_vals],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(-1)

    return ret


def _validate_positive_scale(raw_scale: Any, key: str) -> float:
    """Validate finite strictly positive float scale parameter."""
    if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)):
        raise ValueError(f"{key} must be finite and > 0, got {raw_scale!r}.")
    scale = float(raw_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{key} must be finite and > 0, got {scale}.")
    return scale


def _validate_finite_offset(raw_offset: Any, key: str) -> float:
    """Validate finite float offset parameter."""
    if isinstance(raw_offset, bool) or not isinstance(raw_offset, (int, float)):
        raise ValueError(f"{key} must be finite, got {raw_offset!r}.")
    offset = float(raw_offset)
    if not np.isfinite(offset):
        raise ValueError(f"{key} must be finite, got {offset}.")
    return offset


def _extract_die_position_tensor(
    meta: Any,
    n: int,
    device: torch.device | None,
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Extract and scale wafer die coords [x, y, x^2 + y^2, z]."""
    if not bool(config.get("encode_die_position", False)):
        return {}
    scale_mm = _validate_positive_scale(config.get("die_position_scale_mm", 150.0), "die_position_scale_mm")
    offset_z = _validate_finite_offset(config.get("die_z_offset_mm", 0.0), "die_z_offset_mm")
    scale_z = _validate_positive_scale(config.get("die_z_scale_mm", 1.0), "die_z_scale_mm")
    x_vals = _extract_meta_column(meta, "die_x", n)
    y_vals = _extract_meta_column(meta, "die_y", n)
    z_vals = _extract_meta_column(meta, "die_z", n)
    for field_name, vals in (
        ("die_x", x_vals),
        ("die_y", y_vals),
        ("die_z", z_vals),
    ):
        if len(vals) != n:
            raise ValueError(
                f"Metadata field '{field_name}' length ({len(vals)}) does not match expected batch size ({n})."
            )
    coords: list[list[float]] = []
    for x, y, z in zip(x_vals, y_vals, z_vals, strict=True):
        sx = _parse_required_float(x, "die_x") / scale_mm
        sy = _parse_required_float(y, "die_y") / scale_mm
        sr2 = sx * sx + sy * sy
        sz = (_parse_required_float(z, "die_z") - offset_z) / scale_z
        coords.append([sx, sy, sr2, sz])
    return {
        "die_position_scaled": (
            torch.tensor(coords, dtype=torch.float32, device=device)
            if coords
            else torch.zeros((0, 4), dtype=torch.float32, device=device)
        )
    }


def _extract_wafer_condition_tensors(
    meta: Any,
    n: int,
    device: torch.device | None,
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Extract and physically scale wafer thickness and temperature tensors."""
    ret: dict[str, torch.Tensor] = {}
    if bool(config.get("encode_thickness", False)):
        scale_nm = float(config.get("thickness_scale_nm", 10.0))
        if not np.isfinite(scale_nm) or scale_nm <= 0.0:
            raise ValueError(f"thickness_scale_nm must be finite and > 0, got {scale_nm}.")
        vals = [_parse_required_float(x, "thickness") / scale_nm for x in _extract_meta_column(meta, "thickness", n)]
        ret["thickness_scaled"] = torch.tensor(vals, dtype=torch.float32, device=device).unsqueeze(-1)

    if bool(config.get("encode_temperature", False)):
        offset_c = float(config.get("temperature_offset_c", 400.0))
        scale_c = float(config.get("temperature_scale_c", 1000.0))
        if not np.isfinite(offset_c):
            raise ValueError(f"temperature_offset_c must be finite, got {offset_c}.")
        if not np.isfinite(scale_c) or scale_c <= 0.0:
            raise ValueError(f"temperature_scale_c must be finite and > 0, got {scale_c}.")
        vals = [
            (_parse_required_float(x, "temperature") - offset_c) / scale_c
            for x in _extract_meta_column(meta, "temperature", n)
        ]
        ret["temperature_scaled"] = torch.tensor(vals, dtype=torch.float32, device=device).unsqueeze(-1)

    return ret


def _parse_regional_vector_row(
    raw_vec: Any,
    field_name: str,
    num_regions: int,
) -> list[float]:
    """Parse one per-die regional vector of length num_regions into floats."""
    if raw_vec is None or not _is_sequence_like(raw_vec):
        raise ValueError(
            f"Metadata field '{field_name}' must be a 1D sequence of length {num_regions}, got {raw_vec!r}."
        )
    if isinstance(raw_vec, (np.ndarray, torch.Tensor)):
        if raw_vec.ndim != 1:
            raise ValueError(
                f"Metadata field '{field_name}' row must be 1D with length "
                f"{num_regions}, got shape {tuple(raw_vec.shape)}."
            )
        items = raw_vec.tolist()
    else:
        items = list(raw_vec)
    if len(items) != num_regions:
        raise ValueError(
            f"Metadata field '{field_name}' length ({len(items)}) does not match num_regions ({num_regions})."
        )
    parsed: list[float] = []
    for item in items:
        raw_item = item.item() if hasattr(item, "item") else item
        if isinstance(raw_item, bool):
            raise ValueError(f"Metadata field '{field_name}' must contain finite floats, got bool {raw_item!r}.")
        parsed.append(_parse_required_float(raw_item, field_name))
    return parsed


def _validate_composition_fraction_rows(rows: list[list[float]]) -> None:
    """Validate chemical composition entries are normalized fractions in [0, 1]."""
    for row_idx, row in enumerate(rows):
        for col_idx, val in enumerate(row):
            if val < 0.0 or val > 1.0 + 1e-5:
                raise ValueError(
                    "Metadata field 'die_chemical_composition' must contain "
                    f"fractions in [0.0, 1.0], got {val!r} at "
                    f"row={row_idx}, region_index={col_idx}."
                )


def _extract_peak_positions_tensor(
    meta: Any,
    n: int,
    device: torch.device | None,
    config: dict[str, Any],
) -> torch.Tensor:
    """Extract train-centered per-region peak shifts scaled to O(1)."""
    num_regions = _require_num_classes(config, "num_regions", "encode_peak_positions")
    raw_refs = config.get("region_peak_reference_ev")
    if raw_refs is None:
        raise KeyError("FiLM configuration with 'encode_peak_positions=True' requires 'region_peak_reference_ev'.")
    peak_refs = _parse_regional_vector_row(raw_refs, "region_peak_reference_ev", num_regions)
    shift_scale_ev = _validate_positive_scale(config.get("peak_shift_scale_ev", 1.0), "peak_shift_scale_ev")
    raw_peaks = _extract_meta_column(meta, "die_peak_positions", n)
    if len(raw_peaks) != n:
        raise ValueError(
            f"Metadata field 'die_peak_positions' length ({len(raw_peaks)}) does not match expected batch size ({n})."
        )
    rows = [
        [
            (val - ref) / shift_scale_ev
            for val, ref in zip(
                _parse_regional_vector_row(raw_row, "die_peak_positions", num_regions),
                peak_refs,
                strict=True,
            )
        ]
        for raw_row in raw_peaks
    ]
    return (
        torch.tensor(rows, dtype=torch.float32, device=device)
        if rows
        else torch.zeros((0, num_regions), dtype=torch.float32, device=device)
    )


def _extract_regional_die_condition_tensors(
    meta: Any,
    n: int,
    device: torch.device | None,
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Extract per-die regional peak positions and chemical composition."""
    ret: dict[str, torch.Tensor] = {}
    if bool(config.get("encode_peak_positions", False)):
        ret["die_peak_positions_scaled"] = _extract_peak_positions_tensor(meta, n, device, config)

    if bool(config.get("encode_chemical_composition", False)):
        num_regions = _require_num_classes(config, "num_regions", "encode_chemical_composition")
        raw_comp = _extract_meta_column(meta, "die_chemical_composition", n)
        if len(raw_comp) != n:
            raise ValueError(
                "Metadata field 'die_chemical_composition' length "
                f"({len(raw_comp)}) does not match expected batch size ({n})."
            )
        comp_rows = [
            _parse_regional_vector_row(raw_row, "die_chemical_composition", num_regions) for raw_row in raw_comp
        ]
        _validate_composition_fraction_rows(comp_rows)
        ret["die_chemical_composition"] = (
            torch.tensor(comp_rows, dtype=torch.float32, device=device)
            if comp_rows
            else torch.zeros((0, num_regions), dtype=torch.float32, device=device)
        )
    return ret


def _has_t7_code_key(meta: Any) -> bool:
    """Return True if metadata container explicitly supplies 't7_code'."""
    if isinstance(meta, dict):
        return "t7_code" in meta
    if isinstance(meta, list):
        return any(isinstance(m, dict) and "t7_code" in m for m in meta)
    return False


def _validate_present_t7_codes(meta: Any, n: int) -> None:
    """Reject missing, boolean, or blank t7_code entries when column exists."""
    if not _has_t7_code_key(meta):
        return
    raw_codes = _extract_meta_column(meta, "t7_code", n)
    if len(raw_codes) != n:
        raise ValueError(
            f"Metadata field 't7_code' length ({len(raw_codes)}) does not match expected batch size ({n})."
        )
    for idx, val in enumerate(raw_codes):
        if _is_sequence_like(val):
            raise ValueError(
                "Metadata field 't7_code' must be a scalar string per sample, "
                f"got sequence {val!r} at batch index {idx}."
            )
        raw_val = val.item() if hasattr(val, "item") else val
        if isinstance(raw_val, (bool, np.bool_)):
            raise ValueError(
                f"Metadata field 't7_code' must be a non-empty string, got bool {raw_val!r} at batch index {idx}."
            )
        if raw_val is None or pd.isna(raw_val) or not str(raw_val).strip():
            raise ValueError(
                f"Metadata field 't7_code' is missing or blank at batch index "
                f"{idx} (value={raw_val!r}); encode_t7_elapsed_time=True "
                "requires a valid wafer t7_code for every sample."
            )


def _extract_t7_elapsed_time_tensor(
    meta: Any,
    n: int,
    device: torch.device | None,
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Extract and scale elapsed hours from first wafer scan on same tool."""
    if not bool(config.get("encode_t7_elapsed_time", False)):
        return {}
    scale_hours = _validate_positive_scale(
        config.get("t7_elapsed_time_scale_hours", 24.0),
        "t7_elapsed_time_scale_hours",
    )
    _validate_present_t7_codes(meta, n)
    raw_vals = _extract_meta_column(meta, "t7_elapsed_hours", n)
    if len(raw_vals) != n:
        raise ValueError(
            f"Metadata field 't7_elapsed_hours' length ({len(raw_vals)}) does not match expected batch size ({n})."
        )
    scaled_vals: list[float] = []
    for idx, val in enumerate(raw_vals):
        if _is_sequence_like(val):
            raise ValueError(
                "Metadata field 't7_elapsed_hours' must be a scalar float per "
                f"sample, got sequence {val!r} at batch index {idx}."
            )
        raw_val = val.item() if hasattr(val, "item") else val
        if isinstance(raw_val, bool):
            raise ValueError(
                "Metadata field 't7_elapsed_hours' must contain finite "
                f"non-negative floats, got bool {raw_val!r} at index {idx}."
            )
        parsed = _parse_required_float(raw_val, "t7_elapsed_hours")
        if parsed < 0.0:
            raise ValueError(f"Metadata field 't7_elapsed_hours' must be >= 0.0, got {parsed!r} at batch index {idx}.")
        scaled_vals.append(parsed / scale_hours)
    tensor = (
        torch.tensor(scaled_vals, dtype=torch.float32, device=device).unsqueeze(-1)
        if scaled_vals
        else torch.zeros((0, 1), dtype=torch.float32, device=device)
    )
    return {"t7_elapsed_time_scaled": tensor}


def scale_energy_bounds_tensor(
    bounds_2d: torch.Tensor,
    energy_scale_ev: float,
    energy_span_scale_ev: float = 10.0,
) -> torch.Tensor:
    """Convert raw [e_start, e_end] eV bounds into scaled [E_center, E_span]."""
    center_scale = _validate_positive_scale(energy_scale_ev, "energy_scale_ev")
    span_scale = _validate_positive_scale(energy_span_scale_ev, "energy_span_scale_ev")
    if not torch.isfinite(bounds_2d).all():
        raise ValueError("energy_bounds contains non-finite (NaN/Inf) values.")
    e_center = 0.5 * (bounds_2d[:, 0] + bounds_2d[:, 1]) / center_scale
    e_span = torch.abs(bounds_2d[:, 1] - bounds_2d[:, 0]) / span_scale
    return torch.stack((e_center, e_span), dim=-1)


def resolve_model_energy_bound_scales(model: nn.Module) -> tuple[float, float]:
    """Return (energy_scale_ev, energy_span_scale_ev) configured on model."""
    energy_scale_ev = _validate_positive_scale(getattr(model, "energy_scale_ev", 1000.0), "energy_scale_ev")
    primary_gen = getattr(model, "film_gen", None) or getattr(model, "shortcut_film_gen", None)
    gen_cfg = getattr(primary_gen, "config", None)
    raw_span_scale = gen_cfg.get("energy_span_scale_ev", 10.0) if isinstance(gen_cfg, dict) else 10.0
    energy_span_scale_ev = _validate_positive_scale(raw_span_scale, "energy_span_scale_ev")
    return energy_scale_ev, energy_span_scale_ev


def _extract_energy_bounds_tensor(
    meta: Any,
    n: int,
    device: torch.device | None,
    energy_bounds: torch.Tensor | np.ndarray | None,
    energy_scale_ev: float,
    encode_energy: bool,
    energy_span_scale_ev: float = 10.0,
) -> torch.Tensor | None:
    """Extract and scale binding-energy interval as [E_center, E_span]."""
    we_data: Any = energy_bounds
    if we_data is None:
        we_from_meta = _extract_meta_column(meta, "energy_bounds", n)
        if any(x is not None for x in we_from_meta):
            we_data = we_from_meta

    if we_data is not None:
        we_t = (
            we_data.clone().detach().float()
            if isinstance(we_data, torch.Tensor)
            else torch.as_tensor(np.asarray(we_data), dtype=torch.float32)
        )
        we_2d = we_t.view(n, 2) if we_t.numel() == 2 * n else we_t.view(-1, 2)
        scaled_we = scale_energy_bounds_tensor(we_2d, energy_scale_ev, energy_span_scale_ev)
        return scaled_we.to(device) if device is not None else scaled_we
    elif encode_energy:
        raise ValueError("encode_energy=True but no energy bounds were provided to prepare_film_condition_tensor.")
    return None


def _has_matching_scalar_batch(d: dict[str, Any], n: int) -> bool:
    """Check if any scalar metadata entry has batch length n."""
    scalar_keys = (
        "die_index",
        "source_tool_index",
        "target_tool_index",
        "region_index",
        "element_bitmask",
        "t7_code",
        "time_standardized",
        "t7_elapsed_hours",
        "total_flux_single_die_standardized",
        "relative_intensity_single_region",
        "die_x",
        "die_y",
        "die_z",
        "thickness",
        "temperature",
    )
    has_scalar = False
    for k in scalar_keys:
        val = d.get(k)
        if isinstance(val, (list, tuple, np.ndarray, torch.Tensor)) and len(val) == n:
            has_scalar = True
            break
    return has_scalar or any(_is_batched_vector_entry(d.get(k), expected_n=n) for k in _VECTOR_META_KEYS)


def _is_multi_sample_batch(d: dict[str, Any], default_num_samples: int) -> bool:
    """Check if dictionary values match the multi-sample batch length."""
    return _has_matching_scalar_batch(d, default_num_samples)


def _is_single_value_entry(v: Any) -> bool:
    """Return True if a dict value is an unbatched scalar or 1D vector."""
    if v is None:
        return True
    if np.isscalar(v) and (pd.isna(v) or isinstance(v, (int, float, str, np.number))):
        return True
    return False


def _is_single_sample_record(d: dict[str, Any], default_num_samples: int) -> bool:
    """Return True when dict holds one sample instead of column batches."""
    if default_num_samples > 1:
        return not _is_multi_sample_batch(d, default_num_samples)
    if _has_matching_scalar_batch(d, 1):
        return False
    return any(
        _is_single_value_entry(v) or (k in _VECTOR_META_KEYS and _is_unbatched_vector_entry(v)) for k, v in d.items()
    )


def _extract_dict_seq_lengths(meta: dict[str, Any]) -> list[int]:
    """Return batch lengths for batched scalar or vector entries in a dict."""
    seq_lens: list[int] = []
    for k, v in meta.items():
        if k in _VECTOR_META_KEYS:
            if _is_batched_vector_entry(v):
                seq_lens.append(len(v))
        elif _is_sequence_like(v) and getattr(v, "ndim", 1) >= 1:
            seq_lens.append(len(v))
    return seq_lens


def _resolve_sample_count(
    metadata: list[dict[str, Any]] | dict[str, Any] | pd.DataFrame | None,
    default_num_samples: int,
) -> tuple[Any, int]:
    """Normalize metadata container and determine batch sample count."""
    meta = metadata.to_dict(orient="records") if isinstance(metadata, pd.DataFrame) else metadata
    if isinstance(meta, dict):
        if _is_single_sample_record(meta, default_num_samples):
            return [meta], 1
        seq_lens = _extract_dict_seq_lengths(meta)
        return meta, (seq_lens[0] if seq_lens else default_num_samples)
    if isinstance(meta, list) and meta:
        return meta, len(meta)
    return meta, default_num_samples


REQUIRED_FILM_ENCODE_KEYS = (
    "encode_die",
    "encode_tool",
    "encode_flux",
    "encode_time",
    "encode_energy",
    "encode_region",
    "encode_relative_intensity",
    "encode_elements",
)


def _validate_film_config_keys(cfg: dict[str, Any]) -> None:
    """Validate required encode_* flags are present without fallbacks."""
    missing = [k for k in REQUIRED_FILM_ENCODE_KEYS if k not in cfg]
    if missing:
        raise KeyError(
            f"FiLM configuration missing required keys: {missing}. "
            "Please ensure all encode_* keys are explicitly configured."
        )


def prepare_film_condition_tensor(
    metadata: list[dict[str, Any]] | dict[str, Any] | pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    *,
    device: torch.device | None = None,
    energy_bounds: torch.Tensor | np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Extract and pack metadata conditioning features without fallbacks.

    Guarantees zero target leakage: only source measurements, die one-hot,
    and explicit tool one-hot are used.
    """
    if config is None:
        raise KeyError("prepare_film_condition_tensor requires an explicit 'config' dict.")
    _validate_film_config_keys(config)

    dev_cfg = config.get("device")
    dev = torch.device(dev_cfg) if dev_cfg is not None else device
    meta, n = _resolve_sample_count(metadata, int(config.get("num_samples", 1)))

    cat_tensors = _extract_categorical_one_hot_tensors(meta, n, dev, config)
    cont_tensors = _extract_continuous_condition_tensors(
        meta,
        n,
        dev,
        encode_flux=bool(config["encode_flux"]),
        encode_time=bool(config["encode_time"]),
        encode_rel_int=bool(config["encode_relative_intensity"]),
    )
    die_pos_tensors = _extract_die_position_tensor(meta, n, dev, config)
    wafer_tensors = _extract_wafer_condition_tensors(meta, n, dev, config)
    t7_time_tensors = _extract_t7_elapsed_time_tensor(meta, n, dev, config)
    regional_die_tensors = _extract_regional_die_condition_tensors(meta, n, dev, config)

    elem_energy_tensors: dict[str, torch.Tensor] = {}
    if bool(config["encode_elements"]):
        num_elements = _require_num_classes(config, "num_elements", "encode_elements")
        elem_energy_tensors["element_multi_hot"] = _extract_multi_hot_from_bitmask(
            meta, "element_bitmask", num_elements, n, dev
        )

    eb = _extract_energy_bounds_tensor(
        meta,
        n,
        dev,
        energy_bounds,
        config.get("energy_scale_ev", 1000.0),
        bool(config["encode_energy"]),
        energy_span_scale_ev=config.get("energy_span_scale_ev", 10.0),
    )
    if eb is not None:
        elem_energy_tensors["energy_bounds"] = eb

    return {
        **cat_tensors,
        **die_pos_tensors,
        **cont_tensors,
        **wafer_tensors,
        **t7_time_tensors,
        **regional_die_tensors,
        **elem_energy_tensors,
    }


FILM_FEATURE_REGISTRY: tuple[tuple[str, bool, str | None, int, tuple[str, ...]], ...] = (
    ("encode_die", True, "num_dies", 1, ("die_one_hot",)),
    ("encode_die_position", False, None, 4, ("die_position_scaled",)),
    (
        "encode_tool",
        True,
        "num_tools",
        2,
        ("source_tool_one_hot", "target_tool_one_hot"),
    ),
    ("encode_region", True, "num_regions", 1, ("region_one_hot",)),
    ("encode_elements", True, "num_elements", 1, ("element_multi_hot",)),
    (
        "encode_peak_positions",
        False,
        "num_regions",
        1,
        ("die_peak_positions_scaled",),
    ),
    (
        "encode_chemical_composition",
        False,
        "num_regions",
        1,
        ("die_chemical_composition",),
    ),
    ("encode_flux", True, None, 1, ("total_flux_single_die_standardized",)),
    ("encode_time", True, None, 1, ("time_standardized",)),
    ("encode_t7_elapsed_time", False, None, 1, ("t7_elapsed_time_scaled",)),
    (
        "encode_relative_intensity",
        True,
        None,
        1,
        ("relative_intensity_single_region",),
    ),
    ("encode_thickness", False, None, 1, ("thickness_scaled",)),
    ("encode_temperature", False, None, 1, ("temperature_scaled",)),
    ("encode_energy", True, None, 2, ("energy_bounds",)),
)
_FILM_DIMENSION_SPECS: tuple[tuple[str, bool, str | None, int], ...] = tuple(
    (flag, req, cnt, fac) for flag, req, cnt, fac, _keys in FILM_FEATURE_REGISTRY
)
_INTENSITY_COUPLED_KEYS = INTENSITY_COUPLED_FILM_KEYS


def _compute_film_feature_dim(
    is_active: bool,
    config: dict[str, Any],
    count_key: str | None,
    width_factor: int,
    flag_key: str = "",
) -> int:
    """Compute input feature width contributed by one FiLM encoding flag."""
    if not is_active:
        return 0
    if count_key:
        return width_factor * _require_num_classes(config, count_key, flag_key)
    return width_factor


def _is_batched_dict_value(metadata: dict[str, Any], val: Any, key: str | None = None) -> bool:
    """Return True if a dict entry represents a multi-sample batch sequence."""
    if key in _VECTOR_META_KEYS:
        return _is_batched_vector_entry(val)
    if isinstance(val, (list, tuple)) and len(val) > 1:
        is_nested = isinstance(val[0], (list, tuple, np.ndarray, torch.Tensor))
        return is_nested or len(metadata) > 1
    if isinstance(val, (np.ndarray, torch.Tensor)) and val.ndim >= 1:
        if val.shape[0] <= 1:
            return False
        return val.ndim >= 2 or _has_matching_scalar_batch(metadata, val.shape[0])
    return False


def _infer_metadata_batch_size(metadata: Any) -> int:
    """Infer sample count from list, DataFrame, or dict metadata container."""
    if isinstance(metadata, (list, tuple, pd.DataFrame)) and len(metadata) > 0:
        return len(metadata)
    if isinstance(metadata, dict):
        for key, val in metadata.items():
            if _is_batched_dict_value(metadata, val, key=key):
                return len(val)
    return 1


def _resolve_num_hidden_layers(config: dict[str, Any]) -> int:
    """Validate and return FiLM MLP hidden layer count (>= 1)."""
    raw_layers = config.get("num_hidden_layers", 2)
    if isinstance(raw_layers, bool) or not isinstance(raw_layers, int) or raw_layers < 1:
        raise ValueError(f"num_hidden_layers must be an integer >= 1, got {raw_layers!r}.")
    return raw_layers


class SwiGLUResidualBlock(nn.Module):
    """Pre-LayerNorm residual SwiGLU block for FiLM metadata conditioning."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Pre-LN gated bilinear SwiGLU residual update."""
        u, v = self.gate_proj(self.norm(x)).chunk(2, dim=-1)
        return x + self.down_proj(F.silu(u) * v)


def _build_film_mlp(in_dim: int, hidden_dim: int, num_hidden_layers: int) -> nn.Sequential:
    """Build FiLM trunk: input projection, Pre-LN SwiGLU blocks, final LN."""
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim)]
    layers.extend(SwiGLUResidualBlock(hidden_dim) for _ in range(num_hidden_layers))
    layers.append(nn.LayerNorm(hidden_dim))
    return nn.Sequential(*layers)


def _resolve_scale_only_mask(scale_only: bool | Sequence[bool], num_layers: int) -> list[bool]:
    """Normalize bool or per-layer bool sequence into a validated mask list."""
    if isinstance(scale_only, bool):
        return [scale_only] * num_layers
    if len(scale_only) != num_layers or not all(isinstance(v, bool) for v in scale_only):
        raise ValueError(
            f"scale_only sequence must contain one bool per channel entry (expected {num_layers}, got {scale_only!r})."
        )
    return list(scale_only)


def _build_beta_projections(
    channels_list: list[int],
    scale_only_mask: list[bool],
    hidden_dim: int,
) -> tuple[nn.ModuleList, list[int]]:
    """Create shift linear heads only for non-scale-only modulation layers."""
    beta_modules: list[nn.Module] = []
    beta_indices: list[int] = []
    for channels, is_scale_only in zip(channels_list, scale_only_mask, strict=True):
        if is_scale_only:
            beta_indices.append(-1)
        else:
            beta_indices.append(len(beta_modules))
            beta_modules.append(nn.Linear(hidden_dim, channels))
    return nn.ModuleList(beta_modules), beta_indices


class FiLMGenerator(nn.Module):
    """Generates feature-wise linear modulation parameters via dense MLP.

    Initializes output projections to zero so that initial
    gamma=1.0 and beta=0.0 for strict identity modulation.
    """

    def __init__(
        self,
        channels_list: list[int],
        config: dict[str, Any] | None = None,
        *,
        scale_only: bool | Sequence[bool] = False,
    ) -> None:
        super().__init__()
        if config is None:
            raise KeyError("FiLMGenerator requires an explicit 'config' dict.")
        _validate_film_config_keys(config)
        if "hidden_dim" not in config:
            raise KeyError("FiLMGenerator requires 'hidden_dim' in config.")

        # Resolve encoding toggles and total conditioning feature width.
        in_dim = 0
        any_enabled = False
        for flag_key, is_req, count_key, factor in _FILM_DIMENSION_SPECS:
            active = bool(config[flag_key] if is_req else config.get(flag_key, False))
            setattr(self, flag_key, active)
            any_enabled = any_enabled or active
            in_dim += _compute_film_feature_dim(active, config, count_key, factor, flag_key=flag_key)

        if not any_enabled:
            raise ValueError(
                "FiLM is enabled, but all feature encodings are disabled. "
                "At least one feature encoding must be enabled when FiLM is active."
            )

        hidden_dim = int(config["hidden_dim"])
        num_hidden_layers = _resolve_num_hidden_layers(config)
        self.in_dim = in_dim
        self.num_hidden_layers = num_hidden_layers
        self.channels_list = list(channels_list)
        self.config = dict(config)

        # Resolve per-layer scale_only mask and build only live affine heads.
        self.scale_only_mask = _resolve_scale_only_mask(scale_only, len(self.channels_list))
        self.scale_only = all(self.scale_only_mask)
        self.mlp = _build_film_mlp(in_dim, hidden_dim, num_hidden_layers)
        self.gamma_projs = nn.ModuleList([nn.Linear(hidden_dim, c) for c in self.channels_list])
        self.beta_projs, self._beta_proj_indices = _build_beta_projections(
            self.channels_list, self.scale_only_mask, hidden_dim
        )
        for proj in (*self.gamma_projs, *self.beta_projs):
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    def _collect_conditioning_features(self, cond_dev: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """Collect and validate active conditioning feature tensors."""
        feat_list: list[torch.Tensor] = []
        for flag_key, _req, _cnt, _fac, keys in FILM_FEATURE_REGISTRY:
            if not getattr(self, flag_key):
                continue
            for k in keys:
                val = cond_dev.get(k)
                if val is None:
                    raise KeyError(f"FiLMGenerator expects '{k}' in conditioning dictionary.")
                feat_list.append(val)
        return feat_list

    def pack_condition(self, cond: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """Pack active conditioning dict fields into one 2D tensor."""
        first_layer = self.mlp[0]
        target_device = first_layer.weight.device if isinstance(first_layer, nn.Linear) else torch.device("cpu")
        if isinstance(cond, torch.Tensor):
            return cond if cond.device == target_device else cond.to(target_device)
        if any(isinstance(v, torch.Tensor) and v.device != target_device for v in cond.values()):
            cond_dev = {
                k: (v.to(target_device) if isinstance(v, torch.Tensor) and v.device != target_device else v)
                for k, v in cond.items()
            }
        else:
            cond_dev = cond
        feat_list = self._collect_conditioning_features(cond_dev)
        return torch.cat(feat_list, dim=-1)

    def forward(self, cond: dict[str, torch.Tensor] | torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Compute affine (gamma, beta) modulation parameters per layer."""
        h = self.mlp(self.pack_condition(cond))
        if self.scale_only:
            return [
                (1.0 + gamma_proj(h), torch.zeros(h.shape[0], c, device=h.device, dtype=h.dtype))
                for gamma_proj, c in zip(self.gamma_projs, self.channels_list, strict=True)
            ]
        if len(self.beta_projs) == len(self.channels_list):
            return [
                (1.0 + gamma_proj(h), beta_proj(h))
                for gamma_proj, beta_proj in zip(self.gamma_projs, self.beta_projs, strict=True)
            ]
        return [
            (
                1.0 + gamma_proj(h),
                torch.zeros(h.shape[0], c, device=h.device, dtype=h.dtype)
                if beta_idx < 0
                else self.beta_projs[beta_idx](h),
            )
            for gamma_proj, c, beta_idx in zip(
                self.gamma_projs, self.channels_list, self._beta_proj_indices, strict=True
            )
        ]

    def get_l2_regularization(self) -> torch.Tensor:
        """Compute sum of squared weights across trainable FiLM linear layers."""
        weights = [m.weight for m in self.modules() if isinstance(m, nn.Linear) and m.weight.requires_grad]
        if not weights:
            device = next((p.device for p in self.parameters()), torch.device("cpu"))
            return torch.tensor(0.0, device=device)
        norms = torch._foreach_norm(weights)
        return torch.stack([n * n for n in norms]).sum()

    def get_condition_config(
        self,
        num_samples: int = 1,
        energy_scale_ev: float | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Export canonical conditioning config matching this generator."""
        resolved_energy_scale = (
            self.config.get("energy_scale_ev", 1000.0) if energy_scale_ev is None else energy_scale_ev
        )
        base: dict[str, Any] = {
            **self.config,
            "num_samples": num_samples,
            "energy_scale_ev": resolved_energy_scale,
            "encode_die": self.encode_die,
            "encode_die_position": self.encode_die_position,
            "encode_tool": self.encode_tool,
            "encode_flux": self.encode_flux,
            "encode_time": self.encode_time,
            "encode_t7_elapsed_time": self.encode_t7_elapsed_time,
            "encode_region": self.encode_region,
            "encode_relative_intensity": self.encode_relative_intensity,
            "encode_elements": self.encode_elements,
            "encode_peak_positions": self.encode_peak_positions,
            "encode_chemical_composition": self.encode_chemical_composition,
            "encode_energy": self.encode_energy,
            "encode_thickness": self.encode_thickness,
            "encode_temperature": self.encode_temperature,
        }
        if extra_config:
            base.update(extra_config)
        return base

    def prepare_condition_tensor(
        self,
        metadata: list[dict[str, Any]] | dict[str, Any] | pd.DataFrame | None,
        *,
        device: torch.device | None = None,
        energy_bounds: torch.Tensor | np.ndarray | None = None,
        energy_scale_ev: float | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pack conditioning tensors using this generator's configuration."""
        cfg = self.get_condition_config(
            num_samples=_infer_metadata_batch_size(metadata),
            energy_scale_ev=energy_scale_ev,
            extra_config=extra_config,
        )
        return prepare_film_condition_tensor(
            metadata,
            config=cfg,
            device=device,
            energy_bounds=energy_bounds,
        )


def build_model_film_condition(
    model: nn.Module,
    metadata: Any,
    *,
    device: torch.device,
    energy_bounds: torch.Tensor | np.ndarray | None = None,
    region_energy_bounds: torch.Tensor | np.ndarray | None = None,
    num_samples: int | None = None,
) -> dict[str, torch.Tensor] | None:
    """Prepare merged internal + shortcut FiLM conditioning dict for a model."""
    if not getattr(model, "use_film", False):
        return None
    film_gen = getattr(model, "film_gen", None)
    shortcut_film_gen = getattr(model, "shortcut_film_gen", None)
    primary_gen = film_gen or shortcut_film_gen
    if primary_gen is None:
        return None

    # Extract primary and optional distinct shortcut FiLM condition dicts.
    energy_scale_ev = float(getattr(model, "energy_scale_ev", 1000.0))
    extra = {"num_samples": num_samples} if num_samples is not None else None
    cond = primary_gen.prepare_condition_tensor(
        metadata,
        device=device,
        energy_bounds=energy_bounds,
        energy_scale_ev=energy_scale_ev,
        extra_config=extra,
    )
    if shortcut_film_gen is not None and shortcut_film_gen is not primary_gen:
        shortcut_cond = shortcut_film_gen.prepare_condition_tensor(
            metadata,
            device=device,
            energy_bounds=energy_bounds,
            energy_scale_ev=energy_scale_ev,
            extra_config=extra,
        )
        cond = {**shortcut_cond, **cond}

    # Attach normalized regional energy bounds for sliding-window shortcuts.
    if region_energy_bounds is not None:
        e_scale, span_scale = resolve_model_energy_bound_scales(model)
        reg_t = torch.as_tensor(region_energy_bounds, dtype=torch.float32, device=device).view(-1, 2)
        cond["region_energy_bounds"] = scale_energy_bounds_tensor(reg_t, e_scale, span_scale)
    return cond


def compute_film_l2_reg(module: nn.Module) -> torch.Tensor:
    """Sum L2 linear-weight penalties across unique FiLMGenerator submodules."""
    film_modules = [m for m in module.modules() if isinstance(m, FiLMGenerator)]
    if not film_modules:
        device = next((p.device for p in module.parameters()), torch.device("cpu"))
        return torch.tensor(0.0, device=device)
    return torch.stack([fg.get_l2_regularization() for fg in film_modules]).sum()
