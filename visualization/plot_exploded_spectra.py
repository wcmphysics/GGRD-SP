"""Chronological exploded-view plots of standardized spectra by split and tool."""

import colorsys
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from visualization.common import build_category_color_map, check_meta, save_figure

__all__ = ["plot_exploded_spectra"]

_SPLIT_ORDER: tuple[str, ...] = ("train", "val", "test")
_VALID_MODES: tuple[str, ...] = ("spectrum", "difference", "both")
_REQUIRED_META_COLS: set[str] = {
    "spectrum_index",
    "measurement_id",
    "subject",
    "recipe",
    "tool",
    "t7_code",
    "time",
    "die",
    "region",
    "split",
}
_GOLDEN_RATIO_CONJUGATE: float = 0.618033988749895
_MAX_HEADER_LEGEND_CODES: int = 32
# Leave ~17% headroom under Matplotlib Agg's 65536 px limit for tight bbox.
_MAX_AGG_DIMENSION_PX: int = 56000
_AXES_WIDTH_IN: float = 8.05
_LEFT_MARGIN_IN: float = 0.94


@dataclass(frozen=True)
class _ExplodedPlotOptions:
    """Validated runtime options for plot_exploded_spectra."""

    die: int
    mode: str
    difference_scale: float
    offset_ratio: float
    invert_x: bool
    tools: tuple[str, ...] | None
    splits: tuple[str, ...]
    output_dir: str | None
    filename_suffix: str
    dpi: int
    show: bool
    peak_energies_ev: Mapping[int, float] | Sequence[float] | np.ndarray | None


@dataclass(frozen=True)
class _RegionCurve:
    """Single chronological regional spectrum entry."""

    measurement_id: str
    t7_code: str
    energy: np.ndarray
    intensity: np.ndarray
    peak_energy_ev: float


@dataclass(frozen=True)
class _DisplayCurve:
    """Transformed curve prepared for spectrum or difference rendering."""

    measurement_id: str
    t7_code: str
    energy: np.ndarray
    display_y: np.ndarray
    is_reference: bool
    label_text: str


@dataclass(frozen=True)
class _LayoutGeometry:
    """Adaptive physical figure and multi-column label gutter geometry."""

    n_label_cols: int
    label_fontsize: float
    min_gap_pt: float
    panel_height_in: float
    row_gap_in: float
    title_in: float
    legend_in: float
    header_in: float
    bottom_in: float
    fig_width_in: float
    fig_height_in: float
    left_frac: float
    right_frac: float
    col_step_axes: float


def _validate_int_option(val: Any, name: str, *, min_value: int) -> int:
    """Validate an integer option is not a boolean and meets min_value."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(
            f"{name} must be an integer >= {min_value}, got {val!r}."
        )
    parsed = int(val)
    if parsed < min_value:
        raise ValueError(
            f"{name} must be an integer >= {min_value}, got {parsed}."
        )
    return parsed


def _validate_positive_float_option(val: Any, name: str) -> float:
    """Validate a finite strictly positive real number option."""
    if isinstance(val, bool) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"{name} must be a finite positive float, got {val!r}."
        )
    parsed = float(val)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(
            f"{name} must be a finite positive float, got {val!r}."
        )
    return parsed


def _validate_bool_option(val: Any, name: str) -> bool:
    """Validate a strict boolean option without string coercion."""
    if not isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean, got {val!r}.")
    return bool(val)


def _validate_mode_option(val: Any) -> str:
    """Validate exploded view mode ('spectrum', 'difference', or 'both')."""
    if not isinstance(val, str):
        raise ValueError(
            f"mode must be one of {list(_VALID_MODES)}, got {val!r}."
        )
    mode = val.strip().lower()
    if mode not in _VALID_MODES:
        raise ValueError(
            f"Invalid mode {val!r}; expected one of {list(_VALID_MODES)}."
        )
    return mode


def _validate_str_seq_option(
    val: Any, name: str, *, lowercase: bool = False
) -> tuple[str, ...] | None:
    """Validate an optional sequence of strings, rejecting bare str/bytes."""
    if val is None:
        return None
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise ValueError(
            f"{name} must be a sequence of non-empty strings or None, "
            f"got {val!r}."
        )
    items: list[str] = []
    for entry in val:
        text = str(entry).strip()
        if not text:
            raise ValueError(f"{name} contains a blank entry: {val!r}.")
        items.append(text.lower() if lowercase else text)
    return tuple(dict.fromkeys(items))


def _validate_peak_energies_option(
    val: Any,
) -> Mapping[int, float] | Sequence[float] | np.ndarray | None:
    """Validate optional precomputed peak_energies_ev mapping or 1D sequence."""
    if val is None:
        return None
    if isinstance(val, Mapping):
        return val
    if isinstance(val, np.ndarray):
        if val.ndim != 1:
            raise ValueError(
                f"peak_energies_ev array must be 1D, got shape {val.shape}."
            )
        return val
    if isinstance(val, (str, bytes, bytearray, memoryview)) or not isinstance(
        val, Sequence
    ):
        raise ValueError(
            "peak_energies_ev must be a mapping, 1D array/sequence, or None, "
            f"got {type(val).__name__}."
        )
    return val


def _resolve_options(plot_config: dict[str, Any] | None) -> _ExplodedPlotOptions:
    """Validate and unpack plot configuration with explicit errors."""
    cfg = plot_config or {}
    die_val = _validate_int_option(cfg.get("die", 0), "die", min_value=0)
    mode = _validate_mode_option(cfg.get("mode", "difference"))
    difference_scale = _validate_positive_float_option(
        cfg.get("difference_scale", 1.0), "difference_scale"
    )
    offset_ratio = _validate_positive_float_option(
        cfg.get("offset_ratio", 0.45), "offset_ratio"
    )
    dpi_val = _validate_int_option(cfg.get("dpi", 200), "dpi", min_value=1)
    invert_x = _validate_bool_option(cfg.get("invert_x", True), "invert_x")
    show = _validate_bool_option(cfg.get("show", False), "show")
    tools = _validate_str_seq_option(cfg.get("tools"), "tools")
    splits = (
        _validate_str_seq_option(cfg.get("splits"), "splits", lowercase=True)
        or _SPLIT_ORDER
    )
    out_dir_raw = cfg.get("output_dir")
    output_dir = str(out_dir_raw) if out_dir_raw is not None else None
    peak_energies = _validate_peak_energies_option(cfg.get("peak_energies_ev"))
    return _ExplodedPlotOptions(
        die=die_val,
        mode=mode,
        difference_scale=difference_scale,
        offset_ratio=offset_ratio,
        invert_x=invert_x,
        tools=tools,
        splits=splits,
        output_dir=output_dir,
        filename_suffix=str(cfg.get("filename_suffix", "")),
        dpi=dpi_val,
        show=show,
        peak_energies_ev=peak_energies,
    )


def _sanitize_filename_token(token: str) -> str:
    """Sanitize a metadata identifier for safe cross-platform filenames."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", token).strip("_") or "group"


def _build_readable_t7_colors(t7_codes: Sequence[str]) -> dict[str, str]:
    """Assign distinct high-contrast colors for 1 to 100+ unique t7_codes."""
    unique = sorted({str(code) for code in t7_codes})
    if not unique:
        return {}
    if len(unique) <= 10:
        base_map = build_category_color_map(unique, cmap_name="tab10")
        colors: dict[str, str] = {}
        for code, rgba in base_map.items():
            hue, light, sat = colorsys.rgb_to_hls(*mcolors.to_rgb(rgba))
            light_adj = min(light, 0.46)
            sat_adj = max(sat, 0.55) if sat > 0.08 else sat
            colors[code] = mcolors.to_hex(
                colorsys.hls_to_rgb(hue, light_adj, sat_adj)
            )
        return colors

    # Golden-ratio hue + 3-tier lightness keeps 100+ adjacent codes distinct.
    tiers = ((0.36, 0.82), (0.45, 0.68), (0.28, 0.88))
    return {
        code: mcolors.to_hex(
            colorsys.hls_to_rgb(
                (idx * _GOLDEN_RATIO_CONJUGATE) % 1.0,
                tiers[idx % 3][0],
                tiers[idx % 3][1],
            )
        )
        for idx, code in enumerate(unique)
    }


def _filter_exploded_df(
    df_meta: pd.DataFrame, opts: _ExplodedPlotOptions
) -> pd.DataFrame:
    """Filter metadata rows to target die, active splits, and allowed tools."""
    check_meta(df_meta, _REQUIRED_META_COLS, name="df_meta")
    df = df_meta.copy()
    df["split_norm"] = df["split"].astype(str).str.lower()
    time_parsed = pd.to_datetime(df["time"])
    if bool(time_parsed.isna().any()):
        bad_row = int(np.flatnonzero(time_parsed.isna().to_numpy())[0])
        raise ValueError(
            f"df_meta['time'] contains missing/NaT value at row {bad_row}; "
            "expected valid timestamps for chronological ordering."
        )
    df["time_parsed"] = time_parsed
    if pd.api.types.is_numeric_dtype(df["die"]):
        df = df[df["die"] == opts.die]
    else:
        df = df[df["die"].astype(str) == str(opts.die)]
    df = df[df["split_norm"].isin(opts.splits)]
    if opts.tools is not None:
        df = df[df["tool"].astype(str).isin(opts.tools)]
    return df


def _order_sessions_chronologically(df_group: pd.DataFrame) -> list[str]:
    """Return unique measurement_ids sorted ascending by (time, measurement_id)."""
    time_by_id = df_group.groupby("measurement_id", sort=False)[
        "time_parsed"
    ].min()
    ordered = sorted(
        ((ts, str(mid)) for mid, ts in time_by_id.items()),
        key=lambda item: (item[0], item[1]),
    )
    return [mid for _, mid in ordered]


def _extract_from_peak_source(
    peak_source: Mapping[int, float] | Sequence[float] | np.ndarray,
    spec_idx: int,
    region: str,
    meas_id: str,
) -> Any:
    """Look up precomputed peak energy by spectrum_index."""
    if isinstance(peak_source, Mapping):
        if spec_idx not in peak_source:
            raise KeyError(
                f"peak_energies_ev missing spectrum_index={spec_idx} "
                f"(region='{region}', measurement_id='{meas_id}')."
            )
        return peak_source[spec_idx]
    if spec_idx < 0 or spec_idx >= len(peak_source):
        raise IndexError(
            f"spectrum_index={spec_idx} out of bounds for peak_energies_ev "
            f"of length {len(peak_source)} (region='{region}', "
            f"measurement_id='{meas_id}')."
        )
    return peak_source[spec_idx]


def _resolve_row_peak_energy_ev(
    row: Any,
    spec_idx: int,
    region: str,
    meas_id: str,
    sources: tuple[bool, bool],
    peak_override: Mapping[int, float] | Sequence[float] | np.ndarray | None,
) -> float:
    """Resolve and validate finite precomputed sub-grid peak energy in eV."""
    has_die_peaks, has_peak_col = sources
    raw_val: Any
    if peak_override is not None:
        raw_val = _extract_from_peak_source(
            peak_override, spec_idx, region, meas_id
        )
    elif has_die_peaks:
        die_peaks = row.die_peak_positions
        reg_idx = _validate_int_option(
            row.region_index,
            f"df_meta['region_index'] (region='{region}', measurement_id='{meas_id}')",
            min_value=0,
        )
        is_1d_seq = (
            isinstance(die_peaks, np.ndarray) and die_peaks.ndim == 1
        ) or (
            isinstance(die_peaks, Sequence)
            and not isinstance(die_peaks, (str, bytes, bytearray, memoryview))
        )
        if not is_1d_seq or reg_idx >= len(die_peaks):
            raise ValueError(
                f"Invalid die_peak_positions={die_peaks!r} for "
                f"region_index={reg_idx} (region='{region}', "
                f"measurement_id='{meas_id}'); expected a 1D sequence with "
                f"length > {reg_idx}."
            )
        raw_val = die_peaks[reg_idx]
    elif has_peak_col:
        raw_val = row.peak_energy_ev
    else:
        raise ValueError(
            "plot_exploded_spectra requires precomputed sub-grid peak energies "
            "via Stage 5 df_meta['die_peak_positions'] + df_meta['region_index'], "
            "df_meta['peak_energy_ev'], or plot_config['peak_energies_ev']."
        )
    if isinstance(raw_val, bool) or not isinstance(
        raw_val, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"Peak energy must be a finite real number for region='{region}', "
            f"measurement_id='{meas_id}', spectrum_index={spec_idx}; "
            f"got {raw_val!r}."
        )
    parsed = float(raw_val)
    if not math.isfinite(parsed):
        raise ValueError(
            f"Non-finite peak energy {raw_val!r} for region='{region}', "
            f"measurement_id='{meas_id}', spectrum_index={spec_idx}."
        )
    return parsed


def _collect_region_curves(
    data: SpectralDataBundle,
    df_group: pd.DataFrame,
    ordered_sessions: list[str],
    region: str,
    peak_override: Mapping[int, float] | Sequence[float] | np.ndarray | None,
) -> list[_RegionCurve]:
    """Collect valid 1D curves for one region in chronological session order."""
    df_reg = df_group[df_group["region"].astype(str) == region]
    if df_reg.empty:
        return []
    dup_ids = sorted(
        df_reg.loc[
            df_reg["measurement_id"].duplicated(keep=False), "measurement_id"
        ]
        .astype(str)
        .unique()
        .tolist()
    )
    if dup_ids:
        raise ValueError(
            f"Duplicate spectra found for region '{region}' at the selected "
            f"die for measurement_id(s): {dup_ids}. Expected at most one "
            "spectrum per (measurement_id, die, region)."
        )
    has_die_peaks = {"die_peak_positions", "region_index"}.issubset(
        df_reg.columns
    )
    has_peak_col = "peak_energy_ev" in df_reg.columns
    row_by_id = {
        str(row.measurement_id): row for row in df_reg.itertuples(index=False)
    }
    curves: list[_RegionCurve] = []
    for meas_id in ordered_sessions:
        row = row_by_id.get(meas_id)
        if row is None:
            continue
        spec_idx = _validate_int_option(
            row.spectrum_index,
            f"df_meta['spectrum_index'] (region='{region}', measurement_id='{meas_id}')",
            min_value=0,
        )
        inten, energy = data.valid_row(spec_idx)
        peak_ev = _resolve_row_peak_energy_ev(
            row,
            spec_idx,
            region,
            meas_id,
            (has_die_peaks, has_peak_col),
            peak_override,
        )
        curves.append(
            _RegionCurve(
                measurement_id=meas_id,
                t7_code=str(row.t7_code),
                energy=energy,
                intensity=inten,
                peak_energy_ev=peak_ev,
            )
        )
    return curves


def _format_relative_peak_metrics(
    curve: _RegionCurve, ref: _RegionCurve
) -> str:
    """Format peak energy shift (eV) and max-intensity ratio vs reference."""
    delta_e = curve.peak_energy_ev - ref.peak_energy_ev
    if not math.isfinite(delta_e):
        raise ValueError(
            f"Non-finite peak energy shift between '{ref.measurement_id}' "
            f"({ref.peak_energy_ev!r}) and '{curve.measurement_id}' "
            f"({curve.peak_energy_ev!r})."
        )
    if abs(delta_e) < 0.005:
        delta_e = 0.0
    ref_peak = float(np.max(ref.intensity))
    cur_peak = float(np.max(curve.intensity))
    ratio = cur_peak / ref_peak if ref_peak > 1e-12 else float("nan")
    ratio_str = f"{ratio:.2f}x" if math.isfinite(ratio) else "N/A"
    return f"{delta_e:+.2f}eV, {ratio_str}"


def _prepare_spectrum_curves(
    curves: list[_RegionCurve], region: str
) -> list[_DisplayCurve]:
    """Tag first scan of each t7_code and append peak shift/ratio on the rest."""
    ref_by_t7: dict[str, _RegionCurve] = {}
    output: list[_DisplayCurve] = []
    for curve in curves:
        if not bool(np.all(np.isfinite(curve.intensity))):
            raise ValueError(
                f"Non-finite intensity in region '{region}', "
                f"measurement_id='{curve.measurement_id}'; expected finite values."
            )
        ref = ref_by_t7.get(curve.t7_code)
        if ref is None:
            ref_by_t7[curve.t7_code] = curve
            label = f"{curve.measurement_id} [{curve.t7_code}]"
        else:
            metrics = _format_relative_peak_metrics(curve, ref)
            label = f"{curve.measurement_id} ({metrics})"
        output.append(
            _DisplayCurve(
                measurement_id=curve.measurement_id,
                t7_code=curve.t7_code,
                energy=curve.energy,
                display_y=curve.intensity,
                is_reference=True,
                label_text=label,
            )
        )
    return output


def _build_difference_entry(
    curve: _RegionCurve,
    ref: _RegionCurve,
    region: str,
    difference_scale: float,
    scale_tag: str,
) -> _DisplayCurve:
    """Validate grid alignment and compute scaled difference vs reference."""
    if len(curve.energy) != len(ref.energy) or not np.allclose(
        curve.energy, ref.energy, rtol=0.0, atol=1e-6
    ):
        raise ValueError(
            f"Energy grid mismatch in difference mode for region "
            f"'{region}', t7_code='{curve.t7_code}' between reference "
            f"'{ref.measurement_id}' and '{curve.measurement_id}'."
        )
    diff_y = (curve.intensity - ref.intensity) * difference_scale
    if not bool(np.all(np.isfinite(diff_y))):
        raise ValueError(
            f"Non-finite difference spectrum produced for region '{region}', "
            f"measurement_id='{curve.measurement_id}' with "
            f"difference_scale={difference_scale!r}."
        )
    metrics = _format_relative_peak_metrics(curve, ref)
    return _DisplayCurve(
        measurement_id=curve.measurement_id,
        t7_code=curve.t7_code,
        energy=curve.energy,
        display_y=diff_y,
        is_reference=False,
        label_text=f"{curve.measurement_id} ({scale_tag} | {metrics})",
    )


def _prepare_difference_curves(
    curves: list[_RegionCurve],
    region: str,
    difference_scale: float,
) -> list[_DisplayCurve]:
    """Keep first scan per t7_code as reference and subtract it from the rest."""
    scale_tag = (
        "Δ"
        if math.isclose(difference_scale, 1.0, rel_tol=1e-9, abs_tol=1e-12)
        else f"Δ×{difference_scale:g}"
    )
    ref_by_t7: dict[str, _RegionCurve] = {}
    output: list[_DisplayCurve] = []
    for curve in curves:
        if not bool(np.all(np.isfinite(curve.intensity))):
            raise ValueError(
                f"Non-finite intensity in region '{region}', "
                f"measurement_id='{curve.measurement_id}'."
            )
        ref = ref_by_t7.get(curve.t7_code)
        if ref is None:
            ref_by_t7[curve.t7_code] = curve
            output.append(
                _DisplayCurve(
                    measurement_id=curve.measurement_id,
                    t7_code=curve.t7_code,
                    energy=curve.energy,
                    display_y=curve.intensity,
                    is_reference=True,
                    label_text=f"{curve.measurement_id} [{curve.t7_code}, ref]",
                )
            )
        else:
            output.append(
                _build_difference_entry(
                    curve, ref, region, difference_scale, scale_tag
                )
            )
    return output


def _prepare_display_curves(
    curves: list[_RegionCurve],
    region: str,
    active_mode: str,
    difference_scale: float,
) -> list[_DisplayCurve]:
    """Convert raw region curves into spectrum or per-t7_code difference curves."""
    if active_mode == "spectrum":
        return _prepare_spectrum_curves(curves, region)
    return _prepare_difference_curves(curves, region, difference_scale)


def _compute_panel_offset_step(
    curves: list[_DisplayCurve], offset_ratio: float
) -> float:
    """Compute uniform vertical waterfall spacing from panel intensity range."""
    spans = [float(np.ptp(c.display_y)) for c in curves]
    max_span = max(spans, default=0.0)
    fallback = max(
        (float(np.max(np.abs(c.display_y))) for c in curves), default=1.0
    )
    base_span = (
        max_span if max_span > 1e-9 else (fallback if fallback > 1e-9 else 1.0)
    )
    step_y = offset_ratio * base_span
    if not math.isfinite(step_y):
        raise ValueError(
            f"offset_ratio={offset_ratio!r} overflowed vertical offset step "
            f"with base_span={base_span!r}."
        )
    return step_y


def _compute_pairwise_clearance(
    prev_curve: _DisplayCurve, curr_curve: _DisplayCurve
) -> float:
    """Compute exact clearance on matched energy grids, conservative otherwise."""
    same_grid = len(prev_curve.energy) == len(curr_curve.energy) and np.allclose(
        prev_curve.energy, curr_curve.energy, rtol=0.0, atol=1e-6
    )
    if same_grid:
        return max(0.0, float(np.max(prev_curve.display_y - curr_curve.display_y)))
    return max(
        0.0,
        float(np.max(prev_curve.display_y) - np.min(curr_curve.display_y)),
    )


def _compute_difference_offsets(
    curves: list[_DisplayCurve], opts: _ExplodedPlotOptions
) -> tuple[list[float], str]:
    """Compute 1:1 adaptive envelope-clearance offsets for difference mode."""
    ref_spans = [float(np.ptp(c.display_y)) for c in curves if c.is_reference]
    ref_abs = [
        float(np.max(np.abs(c.display_y))) for c in curves if c.is_reference
    ]
    ref_span = max(ref_spans, default=0.0)
    if ref_span <= 1e-9:
        ref_span = max(ref_abs, default=1.0)
    if ref_span <= 1e-9:
        ref_span = 1.0
    has_diffs = any(not c.is_reference for c in curves)
    diff_span = max(
        (float(np.ptp(c.display_y)) for c in curves if not c.is_reference),
        default=0.0,
    )
    diff_gap = opts.offset_ratio * max(diff_span, 0.10 * ref_span)
    ref_gap = opts.offset_ratio * max(diff_span, 0.18 * ref_span)
    if not (math.isfinite(diff_gap) and math.isfinite(ref_gap)):
        raise ValueError(
            f"offset_ratio={opts.offset_ratio!r} overflowed adaptive spacing "
            f"(ref_span={ref_span!r}, diff_span={diff_span!r})."
        )

    offsets = [0.0]
    for idx in range(1, len(curves)):
        clearance = _compute_pairwise_clearance(curves[idx - 1], curves[idx])
        either_ref = curves[idx - 1].is_reference or curves[idx].is_reference
        next_offset = offsets[-1] + clearance + (ref_gap if either_ref else diff_gap)
        if not math.isfinite(next_offset):
            raise ValueError(
                f"Adaptive vertical offset overflowed at curve index {idx}."
            )
        offsets.append(next_offset)

    if not has_diffs:
        return offsets, f"adaptive 1:1, Δy_ref={ref_gap:.3g}"
    scale_note = (
        ""
        if math.isclose(opts.difference_scale, 1.0, rel_tol=1e-9, abs_tol=1e-12)
        else f", scale={opts.difference_scale:g}×"
    )
    return offsets, f"adaptive 1:1, Δy_diff={diff_gap:.3g}{scale_note}"


def _compute_curve_offsets(
    curves: list[_DisplayCurve],
    active_mode: str,
    opts: _ExplodedPlotOptions,
) -> tuple[list[float], str]:
    """Compute per-curve vertical offsets and descriptive title spacing tag."""
    if not curves:
        return [], ""
    if active_mode == "spectrum":
        step_y = _compute_panel_offset_step(curves, opts.offset_ratio)
        return [idx * step_y for idx in range(len(curves))], f"Δy={step_y:.3g}"
    return _compute_difference_offsets(curves, opts)


def _solve_1d_min_gap(
    anchors: np.ndarray,
    y_low: float,
    y_high: float,
    min_gap: float,
) -> tuple[np.ndarray, float]:
    """Enforce non-crossing min_gap spacing along one sorted anchor column."""
    n_items = len(anchors)
    if n_items <= 1:
        return anchors.copy(), y_high
    pos = anchors.copy()
    for idx in range(1, n_items):
        pos[idx] = max(pos[idx], pos[idx - 1] + min_gap)
    top_lim = y_high - 0.35 * min_gap
    if pos[-1] > top_lim:
        pos[-1] = top_lim
        for idx in range(n_items - 2, -1, -1):
            pos[idx] = min(pos[idx], pos[idx + 1] - min_gap)
    bot_lim = y_low + 0.35 * min_gap
    if pos[0] < bot_lim:
        pos[0] = bot_lim
        for idx in range(1, n_items):
            pos[idx] = max(pos[idx], pos[idx - 1] + min_gap)
        y_high = max(y_high, float(pos[-1]) + 0.45 * min_gap)
    return pos, y_high


def _compute_multicolumn_label_positions(
    y_anchors: list[float],
    y_min_data: float,
    y_max_data: float,
    geom: _LayoutGeometry,
) -> tuple[np.ndarray, list[int], tuple[float, float]]:
    """Assign curves to staggered gutter columns with non-overlapping y coords."""
    total_span = max(y_max_data - y_min_data, 1e-9)
    y_low = y_min_data - 0.06 * total_span
    y_high = y_max_data + 0.06 * total_span
    anchors = np.asarray(y_anchors, dtype=np.float64)
    n_labels = len(anchors)
    col_assign = [0] * n_labels
    if n_labels <= 1:
        return anchors.copy(), col_assign, (y_low, y_high)

    # Sort by (y_anchor, chronological_index) and distribute across columns.
    order = np.argsort(anchors, kind="mergesort")
    for rank, curve_idx in enumerate(order.tolist()):
        col_assign[curve_idx] = rank % geom.n_label_cols

    max_col_len = math.ceil(n_labels / geom.n_label_cols)
    gap_frac = (geom.min_gap_pt / 72.0) / max(geom.panel_height_in, 1.0)
    if (max_col_len - 1) * gap_frac > 0.88:
        extra_span = ((max_col_len - 1) * gap_frac / 0.88 - 1.0) * (
            y_high - y_low
        )
        y_high += extra_span
    min_gap = gap_frac * (y_high - y_low)

    y_labels = np.empty(n_labels, dtype=np.float64)
    for col in range(geom.n_label_cols):
        col_indices = order[col :: geom.n_label_cols]
        if len(col_indices) == 0:
            continue
        solved, y_high = _solve_1d_min_gap(
            anchors[col_indices], y_low, y_high, min_gap
        )
        y_labels[col_indices] = solved
    return y_labels, col_assign, (y_low, y_high)


def _compute_layout_geometry(
    n_regions: int,
    n_sessions: int,
    n_t7_codes: int,
    max_label_chars: int,
) -> _LayoutGeometry:
    """Compute adaptive label columns, fonts, and physical figure dimensions."""
    # Choose staggered label column count and font size from session density.
    if n_sessions <= 30:
        n_label_cols, label_fontsize = 1, 7.5
    elif n_sessions <= 90:
        n_label_cols, label_fontsize = 2, 6.5
    elif n_sessions <= 180:
        n_label_cols, label_fontsize = 3, 6.5
    else:
        n_label_cols, label_fontsize = 4, 5.8

    min_gap_pt = label_fontsize * 1.52
    rows_per_col = max(1, math.ceil(n_sessions / n_label_cols))
    per_row_in = (min_gap_pt / 72.0) * 1.32
    panel_height_in = max(2.6, 1.05 + per_row_in * rows_per_col)
    row_gap_in = 0.58

    # Size header for swatch legend (<= 32 codes) or compact summary note (> 32).
    title_in = 0.34
    if n_t7_codes <= _MAX_HEADER_LEGEND_CODES:
        legend_cols = max(1, min(8, n_t7_codes))
        n_legend_rows = max(1, math.ceil(n_t7_codes / legend_cols))
        legend_fs = 8.0 if n_t7_codes <= 16 else 7.0
        legend_in = 0.14 + (0.24 if legend_fs >= 8.0 else 0.20) * n_legend_rows
    else:
        legend_in = 0.24
    header_in = title_in + legend_in + 0.32
    bottom_in = 0.56

    # Keep plotting axes width constant while growing right gutter for columns.
    col_width_in = max(1.8, (max_label_chars * 0.65 * label_fontsize / 72.0) + 0.34)
    gutter_in = n_label_cols * col_width_in + 0.35
    fig_width_in = _LEFT_MARGIN_IN + _AXES_WIDTH_IN + gutter_in
    fig_height_in = (
        header_in
        + bottom_in
        + n_regions * panel_height_in
        + max(0, n_regions - 1) * row_gap_in
    )
    return _LayoutGeometry(
        n_label_cols=n_label_cols,
        label_fontsize=label_fontsize,
        min_gap_pt=min_gap_pt,
        panel_height_in=panel_height_in,
        row_gap_in=row_gap_in,
        title_in=title_in,
        legend_in=legend_in,
        header_in=header_in,
        bottom_in=bottom_in,
        fig_width_in=fig_width_in,
        fig_height_in=fig_height_in,
        left_frac=_LEFT_MARGIN_IN / fig_width_in,
        right_frac=(_LEFT_MARGIN_IN + _AXES_WIDTH_IN) / fig_width_in,
        col_step_axes=col_width_in / _AXES_WIDTH_IN,
    )


def _compute_safe_dpi(
    requested_dpi: int, fig_width_in: float, fig_height_in: float
) -> int:
    """Clamp DPI so Agg output stays safely under Matplotlib's 2^16 px limit."""
    max_dim_in = max(fig_width_in, fig_height_in, 1.0)
    if max_dim_in * requested_dpi <= _MAX_AGG_DIMENSION_PX:
        return requested_dpi
    return max(50, int(_MAX_AGG_DIMENSION_PX // max_dim_in))


def _draw_gutter_labels_and_leaders(
    ax: plt.Axes,
    curves: list[_DisplayCurve],
    anchor_data: tuple[list[float], list[float], np.ndarray, list[int]],
    energy_bounds: tuple[float, float],
    t7_colors: dict[str, str],
    active_mode: str,
    opts: _ExplodedPlotOptions,
    geom: _LayoutGeometry,
) -> None:
    """Draw dotted leader lines and halo-backed multi-column gutter labels."""
    e_anchors, y_anchors, y_labels, col_assign = anchor_data
    e_panel_min, e_panel_max = energy_bounds
    e_span = max(e_panel_max - e_panel_min, 1e-12)
    blended = ax.get_yaxis_transform()
    leader_z = 2 * len(curves) + 3
    text_z = 2 * len(curves) + 6
    text_bbox = {"facecolor": "white", "edgecolor": "none", "pad": 0.55, "alpha": 0.90}

    for curve, e_anc, y_anc, y_lbl, col_idx in zip(
        curves, e_anchors, y_anchors, y_labels.tolist(), col_assign, strict=True
    ):
        color = t7_colors[curve.t7_code]
        x_anc_axes = (
            (e_panel_max - e_anc) / e_span
            if opts.invert_x
            else (e_anc - e_panel_min) / e_span
        )
        col_x = col_idx * geom.col_step_axes
        ax.plot(
            [x_anc_axes],
            [y_anc],
            marker="o",
            markersize=2.2,
            color=color,
            transform=blended,
            clip_on=False,
            zorder=leader_z + 1,
        )
        ax.plot(
            [x_anc_axes, 1.008 + col_x, 1.024 + col_x],
            [y_anc, y_anc, y_lbl],
            color=color,
            lw=0.65,
            ls=":",
            alpha=0.75,
            transform=blended,
            clip_on=False,
            zorder=leader_z,
        )
        is_bold_ref = active_mode == "difference" and curve.is_reference
        ax.text(
            1.030 + col_x,
            y_lbl,
            curve.label_text,
            color=color,
            fontsize=geom.label_fontsize,
            fontweight="bold" if is_bold_ref else "normal",
            ha="left",
            va="center",
            transform=blended,
            clip_on=False,
            bbox=text_bbox,
            zorder=text_z,
        )


def _render_region_panel(
    ax: plt.Axes,
    region: str,
    curves: list[_DisplayCurve],
    t7_colors: dict[str, str],
    active_mode: str,
    opts: _ExplodedPlotOptions,
    geom: _LayoutGeometry,
) -> None:
    """Draw exploded curves, zero guides, leaders, and gutter labels on ax."""
    offsets, spacing_note = _compute_curve_offsets(curves, active_mode, opts)
    y_anchors: list[float] = []
    e_anchors: list[float] = []
    y_min_data, y_max_data = float("inf"), float("-inf")
    e_panel_min, e_panel_max = float("inf"), float("-inf")
    right_idx = 0 if opts.invert_x else -1

    # Plot oldest curve at bottom through newest at top.
    for pos_idx, (curve, offset_y) in enumerate(
        zip(curves, offsets, strict=True)
    ):
        shifted_y = curve.display_y + offset_y
        color = t7_colors[curve.t7_code]
        if not curve.is_reference:
            ax.axhline(
                offset_y, color=color, ls="--", lw=0.6, alpha=0.38, zorder=1
            )
        line_w = (
            1.65
            if (active_mode == "difference" and curve.is_reference)
            else (1.20 if not curve.is_reference else 1.35)
        )
        ax.plot(
            curve.energy,
            shifted_y,
            color="white",
            lw=line_w + 1.15,
            alpha=0.88,
            zorder=2 * pos_idx + 2,
        )
        ax.plot(
            curve.energy,
            shifted_y,
            color=color,
            lw=line_w,
            alpha=0.95,
            zorder=2 * pos_idx + 3,
        )
        y_anchors.append(float(shifted_y[right_idx]))
        e_anchors.append(float(curve.energy[right_idx]))
        y_min_data = min(y_min_data, float(np.min(shifted_y)))
        y_max_data = max(y_max_data, float(np.max(shifted_y)))
        e_panel_min = min(e_panel_min, float(curve.energy[0]))
        e_panel_max = max(e_panel_max, float(curve.energy[-1]))

    ax.set_xlim(
        (e_panel_max, e_panel_min)
        if opts.invert_x
        else (e_panel_min, e_panel_max)
    )
    y_labels, col_assign, (y_low, y_high) = _compute_multicolumn_label_positions(
        y_anchors, y_min_data, y_max_data, geom
    )
    ax.set_ylim(y_low, y_high)
    _draw_gutter_labels_and_leaders(
        ax,
        curves,
        (e_anchors, y_anchors, y_labels, col_assign),
        (e_panel_min, e_panel_max),
        t7_colors,
        active_mode,
        opts,
        geom,
    )

    ax.set_title(
        f"Region: {region} (N={len(curves)} sessions, {spacing_note})",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
    )
    y_axis_label = (
        "Standardized Intensity / Δ + Offset"
        if active_mode == "difference"
        else "Standardized Intensity + Offset"
    )
    ax.set_ylabel(y_axis_label, fontsize=8.5)
    ax.set_xlabel("Binding Energy (eV)", fontsize=8.5)
    ax.tick_params(axis="both", labelsize=8.0)
    ax.grid(True, linestyle="--", alpha=0.40)


def _attach_figure_header(
    fig: plt.Figure,
    group_key: tuple[str, str, str, str],
    active_mode: str,
    fig_t7_codes: list[str],
    t7_colors: dict[str, str],
    opts: _ExplodedPlotOptions,
    geom: _LayoutGeometry,
) -> None:
    """Attach suptitle and adaptive t7_code legend or compact summary note."""
    subject, recipe, split_name, tool_name = group_key
    mode_label = (
        "Difference vs First per t7_code"
        if active_mode == "difference"
        else "Standardized Spectra"
    )
    fig.suptitle(
        f"Exploded {mode_label} — {subject} | {recipe} | "
        f"Split: {split_name.upper()} | Tool: {tool_name} | "
        f"Die {opts.die} (Chronological: bottom → top)",
        fontsize=10.5,
        fontweight="bold",
        y=1.0 - 0.10 / geom.fig_height_in,
    )
    if len(fig_t7_codes) <= _MAX_HEADER_LEGEND_CODES:
        legend_cols = max(1, min(8, len(fig_t7_codes)))
        legend_fs = 8.0 if len(fig_t7_codes) <= 16 else 7.0
        handles = [
            plt.Line2D([], [], color=t7_colors[code], lw=2.2, label=code)
            for code in fig_t7_codes
        ]
        if handles:
            legend_top_y = 1.0 - (geom.title_in + 0.04) / geom.fig_height_in
            fig.legend(
                handles=handles,
                title="t7_code",
                title_fontsize=8.0,
                loc="upper center",
                bbox_to_anchor=(0.5, legend_top_y),
                ncol=legend_cols,
                fontsize=legend_fs,
                frameon=True,
            )
        return

    tag_hint = "[t7_code, ref]" if active_mode == "difference" else "[t7_code]"
    note_y = 1.0 - (geom.title_in + 0.12) / geom.fig_height_in
    fig.text(
        0.5,
        note_y,
        f"{len(fig_t7_codes)} unique t7_codes — colored distinctly by t7_code "
        f"and tagged {tag_hint} inline on each code's first scan per region.",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#333333",
    )


def _render_single_group_figure(
    data: SpectralDataBundle,
    df_group: pd.DataFrame,
    group_key: tuple[str, str, str, str],
    t7_colors: dict[str, str],
    active_mode: str,
    opts: _ExplodedPlotOptions,
) -> plt.Figure:
    """Build, style, and optionally save one exploded-view figure."""
    subject, recipe, split_name, tool_name = group_key
    ordered_sessions = _order_sessions_chronologically(df_group)
    regions = sorted(df_group["region"].astype(str).unique())
    fig_t7_codes = sorted(df_group["t7_code"].astype(str).unique())

    # Precompute display curves so gutter width adapts to actual label lengths.
    display_by_region: dict[str, list[_DisplayCurve]] = {}
    max_label_chars = 16
    for region in regions:
        raw_curves = _collect_region_curves(
            data, df_group, ordered_sessions, region, opts.peak_energies_ev
        )
        disp_curves = _prepare_display_curves(
            raw_curves, region, active_mode, opts.difference_scale
        )
        display_by_region[region] = disp_curves
        for dc in disp_curves:
            max_label_chars = max(max_label_chars, len(dc.label_text))

    geom = _compute_layout_geometry(
        n_regions=len(regions),
        n_sessions=len(ordered_sessions),
        n_t7_codes=len(fig_t7_codes),
        max_label_chars=max_label_chars,
    )
    fig, axes = plt.subplots(
        len(regions),
        1,
        figsize=(geom.fig_width_in, geom.fig_height_in),
        squeeze=False,
    )
    for row_idx, region in enumerate(regions):
        _render_region_panel(
            axes[row_idx, 0],
            region,
            display_by_region[region],
            t7_colors,
            active_mode,
            opts,
            geom,
        )

    _attach_figure_header(
        fig, group_key, active_mode, fig_t7_codes, t7_colors, opts, geom
    )
    fig.subplots_adjust(
        left=geom.left_frac,
        right=geom.right_frac,
        top=1.0 - geom.header_in / geom.fig_height_in,
        bottom=geom.bottom_in / geom.fig_height_in,
        hspace=geom.row_gap_in / max(geom.panel_height_in, 1e-6),
    )

    if opts.output_dir is not None:
        safe_subj = _sanitize_filename_token(subject)
        safe_rcp = _sanitize_filename_token(recipe)
        safe_split = _sanitize_filename_token(split_name)
        safe_tool = _sanitize_filename_token(tool_name)
        prefix = (
            "exploded_spectra_difference"
            if active_mode == "difference"
            else "exploded_spectra"
        )
        save_path = (
            f"{opts.output_dir}/{prefix}_{safe_subj}_{safe_rcp}_"
            f"{safe_split}_{safe_tool}{opts.filename_suffix}.png"
        )
        safe_dpi = _compute_safe_dpi(
            opts.dpi, geom.fig_width_in, geom.fig_height_in
        )
        save_figure(
            fig,
            {"save_path": save_path, "dpi": safe_dpi},
            default_dpi=safe_dpi,
            bbox_inches="tight",
        )
    if opts.show:
        plt.show()
    return fig


def _render_pair_figures(
    data: SpectralDataBundle,
    df_pair: pd.DataFrame,
    pair_key: tuple[str, str],
    tool_order: tuple[str, ...],
    active_modes: tuple[str, ...],
    opts: _ExplodedPlotOptions,
) -> list[plt.Figure]:
    """Render all split, tool, and mode figures for one (subject, recipe)."""
    subject, recipe = pair_key
    # Share t7_code colors across all modes, splits, and tools in the pair.
    t7_colors = _build_readable_t7_colors(
        df_pair["t7_code"].astype(str).tolist()
    )
    figures: list[plt.Figure] = []
    for split_name in opts.splits:
        df_split = df_pair[df_pair["split_norm"] == split_name]
        for tool_name in tool_order:
            df_group = df_split[df_split["tool"].astype(str) == tool_name]
            if df_group.empty:
                continue
            for active_mode in active_modes:
                fig = _render_single_group_figure(
                    data,
                    df_group,
                    (subject, recipe, split_name, tool_name),
                    t7_colors,
                    active_mode,
                    opts,
                )
                figures.append(fig)
    return figures


def plot_exploded_spectra(
    data: SpectralDataBundle,
    plot_config: dict[str, Any] | None = None,
) -> list[plt.Figure]:
    """Render chronological exploded standardized spectra per (subject, recipe, split, tool).

    Supports ``mode='spectrum'``, ``mode='difference'`` (default: first scan per
    ``t7_code`` as reference, subsequent scans as ``(I - I_first) * scale`` with
    adaptive 1:1 spacing and zero-baseline guides), and ``mode='both'``. Adapts
    colors, header legends, gutter columns, and DPI for up to 100+ ``t7_code``s.
    """
    opts = _resolve_options(plot_config)
    df = _filter_exploded_df(data.df_meta, opts)
    if df.empty:
        warnings.warn(
            f"No spectra matched exploded_spectrum_view filters "
            f"(die={opts.die}, splits={list(opts.splits)}, "
            f"tools={list(opts.tools) if opts.tools is not None else 'all'}); "
            "skipping.",
            UserWarning,
            stacklevel=2,
        )
        return []

    active_modes: tuple[str, ...] = (
        ("spectrum", "difference") if opts.mode == "both" else (opts.mode,)
    )
    pair_keys = sorted(
        {
            (str(row.subject), str(row.recipe))
            for row in df[["subject", "recipe"]]
            .drop_duplicates()
            .itertuples(index=False)
        }
    )
    tool_order: tuple[str, ...] = (
        opts.tools
        if opts.tools is not None
        else tuple(sorted(df["tool"].astype(str).unique()))
    )
    figures: list[plt.Figure] = []
    for subject, recipe in pair_keys:
        df_pair = df[
            (df["subject"].astype(str) == subject)
            & (df["recipe"].astype(str) == recipe)
        ]
        figures.extend(
            _render_pair_figures(
                data, df_pair, (subject, recipe), tool_order, active_modes, opts
            )
        )
    return figures
