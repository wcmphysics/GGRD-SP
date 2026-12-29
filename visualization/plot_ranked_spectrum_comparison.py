"""Stage 14 Bottom/Middle/Top ranked test spectrum triptych comparison."""

import re
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from visualization.common import check_meta, finalize_plot, finish_fig
from visualization.plot_prediction_comparison import (
    _match_comparison_indices,
    _row_norm_scale,
)
from visualization.plot_second_stage_comparison import (
    _resolve_raw_intensity_mode,
)

__all__ = ["plot_ranked_spectrum_comparison"]

_COLOR_SOURCE = "#1A202C"
_COLOR_TARGET = "#C53030"
_COLOR_FIRST = "#2B6CB0"
_COLOR_SECOND = "#00D936"
_RANK_SLOTS: tuple[tuple[str, str], ...] = (
    ("bottom", "Bottom"),
    ("middle", "Middle"),
    ("top", "Top"),
)
_VALID_SLOT_KEYS: frozenset[str] = frozenset({"bottom", "middle", "top"})
_ATOMIC_REQUIRED_COLS: set[str] = {
    "split",
    "element",
    "die",
    "source_measurement_id",
    "target_measurement_id",
    "source_atomic_percentage",
    "target_atomic_percentage",
    "predicted_atomic_percentage",
}
_ORIG_REQUIRED_COLS: set[str] = {
    "spectrum_index",
    "measurement_id",
    "die",
    "region",
}
_PRED_REQUIRED_COLS: set[str] = {
    "spectrum_index",
    "source_measurement_id",
    "die",
    "region",
}
_METRICS_REQUIRED_COLS: set[str] = {
    "source_measurement_id",
    "region",
    "die",
    "chebyshev_error_peak_normalized_percentage",
}


@dataclass(frozen=True)
class _SelectedSession:
    """Resolved ranked or overridden session metadata for one column panel."""

    slot: str
    rank_label: str
    source_measurement_id: str
    target_measurement_id: str


@dataclass(frozen=True)
class _SessionAtomicStats:
    """Major-element AT% values, |delta|, and all-element die MAE."""

    source_at: float
    target_at: float
    first_at: float
    second_at: float | None
    source_abs_delta: float
    first_abs_delta: float
    second_abs_delta: float | None
    source_die_mae: float
    first_die_mae: float
    second_die_mae: float | None


@dataclass(frozen=True)
class _CellChebyshev:
    """Normalized-space peak-normalized Chebyshev error (%) for one cell."""

    source: float
    first: float
    second: float | None


_RegionCellEntry = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    _CellChebyshev,
]


@dataclass(frozen=True)
class _ColumnPayload:
    """Precomputed session info, AT% stats, and per-region curves/errors."""

    session: _SelectedSession
    atomic_stats: _SessionAtomicStats
    region_data: dict[str, _RegionCellEntry]


def _resolve_major_element(
    df_split_die: pd.DataFrame, configured_major: str | None
) -> str:
    """Resolve configured major element or highest mean Target AT% element."""
    available = sorted(df_split_die["element"].dropna().astype(str).unique())
    if not available:
        raise ValueError(
            "No elements found on the requested split and die for "
            "ranked_spectrum_comparison."
        )
    if configured_major is not None and str(configured_major).strip():
        chosen = str(configured_major).strip()
        if chosen not in available:
            raise ValueError(
                f"Configured major_element '{chosen}' not found in available "
                f"elements: {available}."
            )
        return chosen
    means = (
        df_split_die.groupby(df_split_die["element"].astype(str))[
            "target_atomic_percentage"
        ]
        .mean()
        .dropna()
    )
    if means.empty:
        raise ValueError(
            "All target_atomic_percentage values are NaN on the requested "
            "split die; cannot auto-select major_element."
        )
    max_val = float(means.max())
    top_candidates = sorted(means[means == max_val].index.tolist())
    return str(top_candidates[0])


def _validate_override_keys(overrides: dict[str, Any]) -> None:
    """Reject unknown keys in measurement_ids override mapping."""
    unknown = set(overrides) - _VALID_SLOT_KEYS
    if unknown:
        raise ValueError(
            f"Unknown measurement_ids key(s): {sorted(unknown)}. "
            f"Expected keys in {sorted(_VALID_SLOT_KEYS)}."
        )


def _lookup_override_session(
    df_die: pd.DataFrame,
    slot: str,
    rank_label: str,
    requested_id: str,
    major_element: str,
    die: int | str,
) -> _SelectedSession:
    """Resolve an explicit source or target measurement ID override on die."""
    requested = str(requested_id).strip()
    sub = df_die[
        (df_die["element"].astype(str) == major_element)
        & (
            (df_die["source_measurement_id"].astype(str) == requested)
            | (df_die["target_measurement_id"].astype(str) == requested)
        )
    ]
    if sub.empty:
        raise ValueError(
            f"Override measurement_ids['{slot}']='{requested}' not found for "
            f"element='{major_element}', die={die!r}."
        )
    row = sub.iloc[0]
    return _SelectedSession(
        slot=slot,
        rank_label=f"{rank_label} [pinned]",
        source_measurement_id=str(row["source_measurement_id"]),
        target_measurement_id=str(row["target_measurement_id"]),
    )


def _select_ranked_sessions(
    df_die: pd.DataFrame,
    df_split_die: pd.DataFrame,
    major_element: str,
    overrides: dict[str, str | None],
    die: int | str,
) -> list[_SelectedSession]:
    """Select Bottom, Middle, and Top sessions ranked by major Target AT%."""
    _validate_override_keys(overrides)
    major_rows = df_split_die[
        df_split_die["element"].astype(str) == major_element
    ].copy()
    major_rows["target_atomic_percentage"] = pd.to_numeric(
        major_rows["target_atomic_percentage"], errors="coerce"
    )
    major_rows = major_rows.dropna(subset=["target_atomic_percentage"])
    if major_rows.empty:
        raise ValueError(
            f"No finite target_atomic_percentage rows for "
            f"major_element='{major_element}' on die={die!r}."
        )
    ranked = (
        major_rows.groupby(
            ["source_measurement_id", "target_measurement_id"], as_index=False
        )["target_atomic_percentage"]
        .mean()
        .sort_values(
            ["target_atomic_percentage", "source_measurement_id"],
            ascending=[True, True],
        )
        .reset_index(drop=True)
    )
    n_sessions = len(ranked)
    default_indices = {
        "bottom": 0,
        "middle": n_sessions // 2,
        "top": n_sessions - 1,
    }
    selected: list[_SelectedSession] = []
    for slot, rank_label in _RANK_SLOTS:
        override_id = overrides.get(slot)
        if override_id is not None and str(override_id).strip():
            selected.append(
                _lookup_override_session(
                    df_die, slot, rank_label, str(override_id), major_element, die
                )
            )
            continue
        row = ranked.iloc[default_indices[slot]]
        selected.append(
            _SelectedSession(
                slot=slot,
                rank_label=rank_label,
                source_measurement_id=str(row["source_measurement_id"]),
                target_measurement_id=str(row["target_measurement_id"]),
            )
        )
    return selected


def _filter_session_atomic_rows(
    df_atomic: pd.DataFrame, session: _SelectedSession, die: int | str
) -> pd.DataFrame:
    """Filter atomic percentage table to exact (source, target, die) session."""
    return df_atomic[
        (df_atomic["die"].astype(str) == str(die))
        & (
            df_atomic["source_measurement_id"].astype(str)
            == session.source_measurement_id
        )
        & (
            df_atomic["target_measurement_id"].astype(str)
            == session.target_measurement_id
        )
    ]


def _mean_abs_diff(lhs: pd.Series, rhs: pd.Series) -> float:
    """Return finite mean absolute difference, or NaN if no finite pairs."""
    diffs = np.abs(
        lhs.to_numpy(dtype=np.float64) - rhs.to_numpy(dtype=np.float64)
    )
    finite = diffs[np.isfinite(diffs)]
    return float(np.mean(finite)) if finite.size else np.nan


def _compute_session_atomic_stats(
    df_first: pd.DataFrame,
    df_second: pd.DataFrame | None,
    session: _SelectedSession,
    major_element: str,
    die: int | str,
) -> _SessionAtomicStats:
    """Extract major-element AT%, |delta|, and all-element die MAE."""
    sub_first = _filter_session_atomic_rows(df_first, session, die)
    maj_first = sub_first[sub_first["element"].astype(str) == major_element]
    if maj_first.empty:
        raise ValueError(
            f"Missing 1st-stage atomic percentage row for "
            f"source='{session.source_measurement_id}', "
            f"target='{session.target_measurement_id}', die={die!r}, "
            f"element='{major_element}'."
        )
    source_at = float(maj_first["source_atomic_percentage"].mean())
    target_at = float(maj_first["target_atomic_percentage"].mean())
    first_at = float(maj_first["predicted_atomic_percentage"].mean())
    source_die_mae = _mean_abs_diff(
        sub_first["source_atomic_percentage"],
        sub_first["target_atomic_percentage"],
    )
    first_die_mae = _mean_abs_diff(
        sub_first["predicted_atomic_percentage"],
        sub_first["target_atomic_percentage"],
    )
    second_at: float | None = None
    second_delta: float | None = None
    second_die_mae: float | None = None
    if df_second is not None:
        sub_second = _filter_session_atomic_rows(df_second, session, die)
        maj_second = sub_second[
            sub_second["element"].astype(str) == major_element
        ]
        if maj_second.empty:
            raise ValueError(
                f"Missing 2nd-stage atomic percentage row for "
                f"source='{session.source_measurement_id}', "
                f"target='{session.target_measurement_id}', die={die!r}, "
                f"element='{major_element}'."
            )
        second_at = float(maj_second["predicted_atomic_percentage"].mean())
        second_target_at = float(maj_second["target_atomic_percentage"].mean())
        second_delta = abs(second_at - second_target_at)
        second_die_mae = _mean_abs_diff(
            sub_second["predicted_atomic_percentage"],
            sub_second["target_atomic_percentage"],
        )
    return _SessionAtomicStats(
        source_at=source_at,
        target_at=target_at,
        first_at=first_at,
        second_at=second_at,
        source_abs_delta=abs(source_at - target_at),
        first_abs_delta=abs(first_at - target_at),
        second_abs_delta=second_delta,
        source_die_mae=source_die_mae,
        first_die_mae=first_die_mae,
        second_die_mae=second_die_mae,
    )


def _compute_peak_normalized_chebyshev(
    target_arr: np.ndarray, predicted_arr: np.ndarray
) -> float:
    """Compute Chebyshev error (%) normalized by max(abs(target)) (Stage 12)."""
    if target_arr.size == 0 or not np.all(np.isfinite(target_arr)):
        raise ValueError(
            "Target spectrum must be non-empty and finite to compute "
            "Chebyshev error."
        )
    denom = float(np.max(np.abs(target_arr)))
    if denom <= 0.0:
        raise ValueError(
            f"Target spectrum peak magnitude must be > 0, got {denom}."
        )
    return float(np.max(np.abs(predicted_arr - target_arr)) / denom * 100.0)


def _interpolate_to_target_grid(
    source_energy: np.ndarray,
    source_intensity: np.ndarray,
    target_energy: np.ndarray,
) -> np.ndarray:
    """Interpolate source spectrum onto target grid regardless of BE direction."""
    order = np.argsort(source_energy)
    return np.interp(target_energy, source_energy[order], source_intensity[order])


def _lookup_metric_chebyshev(
    df_metrics: pd.DataFrame | None,
    session: _SelectedSession,
    region: str,
    die: int | str,
    label: str,
) -> float | None:
    """Look up precomputed Stage 12 Chebyshev error (%) or fail if malformed."""
    if df_metrics is None:
        return None
    check_meta(df_metrics, _METRICS_REQUIRED_COLS, label)
    mask = (
        (df_metrics["source_measurement_id"].astype(str) == session.source_measurement_id)
        & (df_metrics["region"].astype(str) == region)
        & (df_metrics["die"].astype(str) == str(die))
    )
    if "target_measurement_id" in df_metrics.columns:
        mask = mask & (
            df_metrics["target_measurement_id"].astype(str)
            == session.target_measurement_id
        )
    sub = df_metrics[mask]
    if sub.empty:
        return None
    val = float(sub.iloc[0]["chebyshev_error_peak_normalized_percentage"])
    return val if np.isfinite(val) else None


def _extract_second_stage_curve(
    data_pred_2nd: SpectralDataBundle | None,
    trip_2nd: tuple[int, int, int] | None,
    target_norm: np.ndarray,
    target_scale: float,
    session: _SelectedSession,
    region: str,
    die: int | str,
    df_metrics_2nd: pd.DataFrame | None,
) -> tuple[np.ndarray | None, float | None]:
    """Extract optional 2nd-stage display curve and normalized Chebyshev %."""
    if data_pred_2nd is None or trip_2nd is None:
        return None, None
    idx_p2 = trip_2nd[2]
    n_p2 = int(np.sum(np.isfinite(data_pred_2nd.ary_energy[idx_p2])))
    if target_norm.size != n_p2:
        raise ValueError(
            f"Target and 2nd-prediction length mismatch for {region}: "
            f"{target_norm.size} vs {n_p2}."
        )
    p2_norm = np.asarray(
        data_pred_2nd.ary_intensity[idx_p2, :n_p2], dtype=np.float64
    )
    cheb_2nd = _lookup_metric_chebyshev(
        df_metrics_2nd, session, region, die, "df_metrics_2nd"
    )
    if cheb_2nd is None:
        cheb_2nd = _compute_peak_normalized_chebyshev(target_norm, p2_norm)
    return p2_norm * target_scale, cheb_2nd


def _extract_region_arrays_and_chebyshev(
    data_original: SpectralDataBundle,
    data_pred_1st: SpectralDataBundle,
    data_pred_2nd: SpectralDataBundle | None,
    trip_1st: tuple[int, int, int],
    trip_2nd: tuple[int, int, int] | None,
    orig_by_idx: dict[int, Any],
    *,
    session: _SelectedSession,
    region: str,
    die: int | str,
    use_raw: bool,
    df_metrics_1st: pd.DataFrame | None,
    df_metrics_2nd: pd.DataFrame | None,
) -> _RegionCellEntry:
    """Extract display curves and normalized-space Chebyshev errors."""
    idx_s, idx_t, idx_p1 = trip_1st
    n_s = int(np.sum(np.isfinite(data_original.ary_energy[idx_s])))
    n_t = int(np.sum(np.isfinite(data_original.ary_energy[idx_t])))
    n_p1 = int(np.sum(np.isfinite(data_pred_1st.ary_energy[idx_p1])))
    if n_t != n_p1:
        raise ValueError(
            f"Target and 1st-prediction length mismatch for {region}: "
            f"{n_t} vs {n_p1}."
        )
    src_e = np.asarray(data_original.ary_energy[idx_s, :n_s], dtype=np.float64)
    tgt_e = np.asarray(data_original.ary_energy[idx_t, :n_t], dtype=np.float64)
    src_norm = np.asarray(
        data_original.ary_intensity[idx_s, :n_s], dtype=np.float64
    )
    tgt_norm = np.asarray(
        data_original.ary_intensity[idx_t, :n_t], dtype=np.float64
    )
    p1_norm = np.asarray(
        data_pred_1st.ary_intensity[idx_p1, :n_p1], dtype=np.float64
    )
    src_on_tgt = _interpolate_to_target_grid(src_e, src_norm, tgt_e)
    src_cheb = _compute_peak_normalized_chebyshev(tgt_norm, src_on_tgt)
    cheb_1st = _lookup_metric_chebyshev(
        df_metrics_1st, session, region, die, "df_metrics_1st"
    )
    if cheb_1st is None:
        cheb_1st = _compute_peak_normalized_chebyshev(tgt_norm, p1_norm)
    src_scale = _row_norm_scale(orig_by_idx.get(idx_s)) if use_raw else 1.0
    tgt_scale = _row_norm_scale(orig_by_idx.get(idx_t)) if use_raw else 1.0
    p2_display, cheb_2nd = _extract_second_stage_curve(
        data_pred_2nd,
        trip_2nd,
        tgt_norm,
        tgt_scale,
        session,
        region,
        die,
        df_metrics_2nd,
    )
    return (
        src_e,
        src_norm * src_scale,
        tgt_e,
        tgt_norm * tgt_scale,
        p1_norm * tgt_scale,
        p2_display,
        _CellChebyshev(source=src_cheb, first=cheb_1st, second=cheb_2nd),
    )


def _order_regions_with_major_first(
    regions: list[str], major_element: str
) -> tuple[list[str], str]:
    """Place major_element's matching region at Row 0 using boundary match."""
    exact = [r for r in regions if r == major_element]
    boundary = re.compile(rf"^{re.escape(major_element)}(?=[0-9]|$)")
    matched = [r for r in regions if boundary.match(r)]
    major_region = exact[0] if exact else (matched[0] if matched else regions[0])
    ordered = [major_region, *[r for r in regions if r != major_region]]
    return ordered, major_region


def _build_column_card_text(
    col: _ColumnPayload, major_element: str, die: int | str, major_region: str
) -> str:
    """Format multi-line summary callout card for one ranked column panel."""
    sess = col.session
    at = col.atomic_stats
    maj_entry = col.region_data.get(major_region)
    has_2nd = at.second_at is not None
    line1 = (
        f"{sess.rank_label} ({major_element} Target AT%) — Die {die}\n"
        f"{sess.source_measurement_id} -> {sess.target_measurement_id}"
    )
    line2 = (
        f"{major_element} AT%: Src {at.source_at:.2f}% | "
        f"Tgt {at.target_at:.2f}% | 1st {at.first_at:.2f}%"
    )
    line3 = (
        f"|ΔAT%| (Die MAE): Src {at.source_abs_delta:.2f}% "
        f"({at.source_die_mae:.2f}%) | 1st {at.first_abs_delta:.2f}% "
        f"({at.first_die_mae:.2f}%)"
    )
    line4 = (
        f"{major_element} Cheb Err: Src {maj_entry[6].source:.2f}% | "
        f"1st {maj_entry[6].first:.2f}%"
        if maj_entry is not None
        else f"{major_element} Cheb Err: N/A"
    )
    if has_2nd:
        line2 += f" | 2nd {at.second_at:.2f}%"
        line3 += (
            f" | 2nd {at.second_abs_delta:.2f}% ({at.second_die_mae:.2f}%)"
        )
        if maj_entry is not None and maj_entry[6].second is not None:
            line4 += f" | 2nd {maj_entry[6].second:.2f}%"
    return f"{line1}\n{line2}\n{line3}\n{line4}"


def _find_aligned_second_triplet(
    trip_1: tuple[int, int, int],
    trips_2: list[tuple[int, int, int]],
) -> tuple[int, int, int] | None:
    """Return 2nd-stage triplet matching trip_1's (source_idx, target_idx)."""
    target_key = (trip_1[0], trip_1[1])
    for trip in trips_2:
        if (trip[0], trip[1]) == target_key:
            return trip
    return None


def _build_all_column_payloads(
    sessions: list[_SelectedSession],
    regions: list[str],
    data_original: SpectralDataBundle,
    data_pred_1st: SpectralDataBundle,
    data_pred_2nd: SpectralDataBundle | None,
    *,
    df_atomic_1st: pd.DataFrame,
    df_atomic_2nd: pd.DataFrame | None,
    df_metrics_1st: pd.DataFrame | None,
    df_metrics_2nd: pd.DataFrame | None,
    matched_1st_all: dict[str, list[tuple[int, int, int]]],
    matched_2nd_all: dict[str, list[tuple[int, int, int]]] | None,
    major_element: str,
    die: int | str,
    use_raw: bool,
) -> list[_ColumnPayload]:
    """Precompute atomic stats, display curves, and Chebyshev per column."""
    orig_by_idx = {
        int(row.spectrum_index): row
        for row in data_original.df_meta.itertuples()
    }
    columns: list[_ColumnPayload] = []
    for session in sessions:
        at_stats = _compute_session_atomic_stats(
            df_atomic_1st, df_atomic_2nd, session, major_element, die
        )
        m1 = _match_comparison_indices(
            matched_1st_all,
            data_pred_1st.df_meta,
            session.source_measurement_id,
            die,
            regions,
        )
        m2 = (
            _match_comparison_indices(
                matched_2nd_all,
                data_pred_2nd.df_meta,
                session.source_measurement_id,
                die,
                regions,
            )
            if data_pred_2nd is not None and matched_2nd_all is not None
            else None
        )
        reg_map: dict[str, _RegionCellEntry] = {}
        for region in regions:
            trips_1 = m1.get(region, [])
            if not trips_1:
                continue
            trip_1 = trips_1[0]
            trip_2 = _find_aligned_second_triplet(
                trip_1, m2.get(region, []) if m2 is not None else []
            )
            reg_map[region] = _extract_region_arrays_and_chebyshev(
                data_original,
                data_pred_1st,
                data_pred_2nd,
                trip_1,
                trip_2,
                orig_by_idx,
                session=session,
                region=region,
                die=die,
                use_raw=use_raw,
                df_metrics_1st=df_metrics_1st,
                df_metrics_2nd=df_metrics_2nd,
            )
        columns.append(
            _ColumnPayload(
                session=session, atomic_stats=at_stats, region_data=reg_map
            )
        )
    return columns


def _render_single_cell(
    ax: plt.Axes,
    region: str,
    is_major: bool,
    show_ylabel: bool,
    ylabel: str,
    entry: _RegionCellEntry,
    invert_x: bool,
) -> None:
    """Plot Source, Target, 1st Model, and optional 2nd Model in one cell."""
    src_e, src_i, tgt_e, tgt_i, first_i, second_i, cheb = entry
    ax.plot(src_e, src_i, color=_COLOR_SOURCE, lw=1.3, label="Source")
    ax.plot(tgt_e, tgt_i, color=_COLOR_TARGET, lw=1.7, label="Target")
    ax.plot(
        tgt_e, first_i, color=_COLOR_FIRST, ls="--", lw=1.6, label="1st Model"
    )
    cheb_txt = f"Src {cheb.source:.2f}%, 1st {cheb.first:.2f}%"
    if second_i is not None and cheb.second is not None:
        ax.plot(
            tgt_e,
            second_i,
            color=_COLOR_SECOND,
            ls=":",
            lw=2.2,
            zorder=4,
            label="2nd Model",
        )
        cheb_txt += f", 2nd {cheb.second:.2f}%"
    tag = " [Major]" if is_major else ""
    ax.legend(loc="best", fontsize=7.0, ncol=2)
    finalize_plot(
        ax,
        title=f"{region}{tag} | Cheb: {cheb_txt}",
        xlabel="Binding Energy (eV)",
        ylabel=ylabel if show_ylabel else "",
        invert_x=invert_x,
        grid_alpha=0.45,
    )


def _render_triptych_grid(
    axes: np.ndarray,
    columns: list[_ColumnPayload],
    ordered_regions: list[str],
    major_region: str,
    major_element: str,
    die: int | str,
    ylabel: str,
    invert_x: bool,
) -> None:
    """Populate every subplot cell and attach per-column summary cards."""
    for col_idx, col in enumerate(columns):
        for row_idx, region in enumerate(ordered_regions):
            entry = col.region_data.get(region)
            if entry is None:
                axes[row_idx, col_idx].set_visible(False)
                continue
            _render_single_cell(
                axes[row_idx, col_idx],
                region,
                region == major_region,
                col_idx == 0,
                ylabel,
                entry,
                invert_x,
            )
        card = _build_column_card_text(col, major_element, die, major_region)
        axes[0, col_idx].text(
            0.5,
            1.22,
            card,
            transform=axes[0, col_idx].transAxes,
            ha="center",
            va="bottom",
            fontsize=7.6,
            linespacing=1.35,
            bbox={
                "boxstyle": "round,pad=0.42",
                "facecolor": "#F7FAFC",
                "edgecolor": "#CBD5E0",
                "linewidth": 1.0,
            },
        )


def _validate_ranked_inputs(
    data_original: SpectralDataBundle,
    data_pred_1st: SpectralDataBundle,
    df_atomic_1st: pd.DataFrame,
    data_pred_2nd: SpectralDataBundle | None,
    df_atomic_2nd: pd.DataFrame | None,
    cfg: dict[str, Any],
) -> tuple[
    dict[str, list[tuple[int, int, int]]],
    dict[str, list[tuple[int, int, int]]] | None,
]:
    """Validate metadata columns and matched index dicts before plotting."""
    check_meta(data_original.df_meta, _ORIG_REQUIRED_COLS, "data_original.df_meta")
    check_meta(data_pred_1st.df_meta, _PRED_REQUIRED_COLS, "data_predicted_1st.df_meta")
    check_meta(df_atomic_1st, _ATOMIC_REQUIRED_COLS, "df_atomic_1st")
    matched_1st = cfg.get("matched_indices_1st")
    if not isinstance(matched_1st, dict):
        raise ValueError(
            "plot_ranked_spectrum_comparison requires "
            "config['matched_indices_1st']."
        )
    if data_pred_2nd is None:
        return matched_1st, None
    check_meta(data_pred_2nd.df_meta, _PRED_REQUIRED_COLS, "data_predicted_2nd.df_meta")
    if df_atomic_2nd is None:
        raise ValueError(
            "df_atomic_2nd is required when data_predicted_2nd is provided."
        )
    check_meta(df_atomic_2nd, _ATOMIC_REQUIRED_COLS, "df_atomic_2nd")
    matched_2nd = cfg.get("matched_indices_2nd")
    if not isinstance(matched_2nd, dict):
        raise ValueError(
            "config['matched_indices_2nd'] is required when "
            "data_predicted_2nd is provided."
        )
    return matched_1st, matched_2nd


def _resolve_available_regions(
    data_original: SpectralDataBundle,
    sessions: list[_SelectedSession],
    die: int | str,
) -> list[str]:
    """Collect unique region names on die across the selected sessions."""
    source_ids = {s.source_measurement_id for s in sessions}
    meta = data_original.df_meta
    regions = list(
        meta[
            meta["measurement_id"].astype(str).isin(source_ids)
            & (meta["die"].astype(str) == str(die))
        ]["region"]
        .astype(str)
        .unique()
    )
    if not regions:
        raise ValueError(
            f"No spectral regions found on die={die!r} for selected sessions: "
            f"{sorted(source_ids)}."
        )
    return regions


def plot_ranked_spectrum_comparison(
    data_original: SpectralDataBundle,
    data_predicted_1st: SpectralDataBundle,
    *,
    df_atomic_1st: pd.DataFrame,
    data_predicted_2nd: SpectralDataBundle | None = None,
    df_atomic_2nd: pd.DataFrame | None = None,
    df_metrics_1st: pd.DataFrame | None = None,
    df_metrics_2nd: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot N_regions x 3 Bottom/Middle/Top ranked test spectra and errors."""
    cfg = dict(config or {})
    matched_1st, matched_2nd = _validate_ranked_inputs(
        data_original,
        data_predicted_1st,
        df_atomic_1st,
        data_predicted_2nd,
        df_atomic_2nd,
        cfg,
    )
    die: int | str = cfg.get("die", 0)
    split_name = str(cfg.get("split", "test")).lower()
    has_second = data_predicted_2nd is not None
    df_active = (
        df_atomic_2nd
        if has_second and df_atomic_2nd is not None
        else df_atomic_1st
    )
    df_die = df_active[df_active["die"].astype(str) == str(die)]
    df_split_die = df_die[df_die["split"].astype(str).str.lower() == split_name]
    if df_split_die.empty:
        raise ValueError(
            f"No atomic percentage records found for split='{split_name}', "
            f"die={die!r} in active "
            f"{'2nd-stage' if has_second else '1st-stage'} table."
        )
    major_element = _resolve_major_element(
        df_split_die, cfg.get("major_element")
    )
    sessions = _select_ranked_sessions(
        df_die,
        df_split_die,
        major_element,
        dict(cfg.get("measurement_ids") or {}),
        die,
    )
    ordered_regions, major_region = _order_regions_with_major_first(
        _resolve_available_regions(data_original, sessions, die), major_element
    )
    raw_cfg = {
        **cfg,
        "use_original_intensity": bool(cfg.get("use_original_intensity", False)),
    }
    use_raw, ylabel = _resolve_raw_intensity_mode(data_original, raw_cfg)
    columns = _build_all_column_payloads(
        sessions,
        ordered_regions,
        data_original,
        data_predicted_1st,
        data_predicted_2nd,
        df_atomic_1st=df_atomic_1st,
        df_atomic_2nd=df_atomic_2nd,
        df_metrics_1st=df_metrics_1st,
        df_metrics_2nd=df_metrics_2nd,
        matched_1st_all=matched_1st,
        matched_2nd_all=matched_2nd,
        major_element=major_element,
        die=die,
        use_raw=use_raw,
    )
    n_rows = len(ordered_regions)
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=cfg.get("figsize", (18.5, 2.75 * n_rows + 2.6)),
        squeeze=False,
    )
    try:
        _render_triptych_grid(
            axes,
            columns,
            ordered_regions,
            major_region,
            major_element,
            die,
            ylabel,
            bool(cfg.get("invert_x", True)),
        )
        stage_lbl = "2nd-Stage" if has_second else "1st-Stage"
        default_title = (
            f"Ranked {split_name.capitalize()} Spectra ({stage_lbl}) — "
            f"Ranked by {major_element} Target AT% (Die {die})"
        )
        fig_h = max(float(fig.get_size_inches()[1]), 1.0)
        top = max(0.55, 1.0 - 2.05 / fig_h)
        finish_cfg = {**cfg, "title": cfg.get("title", default_title)}
        finish_fig(fig, finish_cfg, tight_layout_rect=(0.0, 0.0, 1.0, top))
    except Exception:
        plt.close(fig)
        raise
    return fig, axes
