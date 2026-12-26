"""Chronological dumbbell pairing timeline plotting module for GGRD-SP."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.common import GlobalConfig
from visualization.common import check_meta, save_figure

__all__ = ["plot_pairing_timeline"]


def _build_pairing_events(
    src_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], int]:
    """Build chronologically sorted paired and unpaired session events."""
    has_tgt_cols = {"target_measurement_id", "target_time"}.issubset(
        src_df.columns
    )
    paired_rows = (
        src_df.dropna(subset=["target_measurement_id", "target_time"])
        if has_tgt_cols
        else pd.DataFrame()
    )
    paired_src = set(
        paired_rows.get("measurement_id", pd.Series(dtype=str)).astype(str)
    )
    paired_tgt = set(
        paired_rows.get("target_measurement_id", pd.Series(dtype=str)).astype(
            str
        )
    )

    events: list[dict[str, Any]] = []
    for _, row in paired_rows.iterrows():
        src_id = str(row["measurement_id"])
        tgt_id = str(row["target_measurement_id"])
        diff_h = row.get("time_diff_hours")
        diff_str = f" ({diff_h:.1f}h)" if pd.notna(diff_h) else ""
        events.append(
            {
                "kind": "paired",
                "sort_time": pd.Timestamp(row["time"]),
                "src_time": pd.Timestamp(row["time"]),
                "tgt_time": pd.Timestamp(row["target_time"]),
                "label": f"{src_id} \u2194 {tgt_id}{diff_str}",
            }
        )

    unpaired_src = src_df[~src_df["measurement_id"].astype(str).isin(paired_src)]
    for _, row in unpaired_src.iterrows():
        events.append(
            {
                "kind": "unpaired_src",
                "sort_time": pd.Timestamp(row["time"]),
                "src_time": pd.Timestamp(row["time"]),
                "label": f"{row['measurement_id']} \u2194 (unpaired)",
            }
        )

    unpaired_tgt = tgt_df[~tgt_df["measurement_id"].astype(str).isin(paired_tgt)]
    for _, row in unpaired_tgt.iterrows():
        events.append(
            {
                "kind": "unpaired_tgt",
                "sort_time": pd.Timestamp(row["time"]),
                "tgt_time": pd.Timestamp(row["time"]),
                "label": f"(unpaired) \u2194 {row['measurement_id']}",
            }
        )

    events.sort(key=lambda ev: ev["sort_time"])
    return events, len(paired_rows)


def _render_pairing_panel(
    ax: plt.Axes,
    material_name: str,
    src_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
    tools: tuple[str, str],
    label_fontsize: int,
) -> None:
    """Render one material's chronological dumbbell pairing panel."""
    src_tool, tgt_tool = tools
    events, n_paired = _build_pairing_events(src_df, tgt_df)
    n_events = len(events)
    used_labels: set[str] = set()

    def _lbl(name: str) -> str | None:
        """Return legend label once per unique entry name."""
        if name in used_labels:
            return None
        used_labels.add(name)
        return name

    # Place earliest session at the top row (n_events - 1) down to 0.
    y_positions: list[int] = []
    y_labels: list[str] = []
    for idx, ev in enumerate(events):
        y = n_events - 1 - idx
        y_positions.append(y)
        y_labels.append(ev["label"])
        kind = ev["kind"]
        if kind == "paired":
            ax.plot(
                [ev["src_time"], ev["tgt_time"]],
                [y, y],
                color="tab:purple",
                alpha=0.75,
                lw=1.8,
                zorder=2,
            )
            ax.scatter(
                ev["src_time"],
                y,
                color="tab:blue",
                marker="o",
                s=55,
                zorder=3,
                label=_lbl(f"{src_tool} (Paired)"),
            )
            ax.scatter(
                ev["tgt_time"],
                y,
                color="tab:green",
                marker="D",
                s=48,
                zorder=3,
                label=_lbl(f"{tgt_tool} (Paired)"),
            )
        elif kind == "unpaired_src":
            ax.scatter(
                ev["src_time"],
                y,
                facecolors="none",
                edgecolors="tab:blue",
                marker="o",
                s=55,
                lw=1.6,
                zorder=3,
                label=_lbl(f"{src_tool} (Unpaired)"),
            )
        else:
            ax.scatter(
                ev["tgt_time"],
                y,
                facecolors="none",
                edgecolors="tab:green",
                marker="D",
                s=48,
                lw=1.6,
                zorder=3,
                label=_lbl(f"{tgt_tool} (Unpaired)"),
            )

    ax.set_yticks(y_positions, y_labels)
    ax.tick_params(axis="y", labelsize=label_fontsize)
    ax.set_ylim(-0.7, max(n_events - 0.3, 0.3))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize="x-small", framealpha=0.9)
    ax.set_title(
        f"{material_name} | {src_tool} -> {tgt_tool} "
        f"(Paired: {n_paired}/{len(src_df)} src, {n_paired}/{len(tgt_df)} tgt)",
        fontsize=10,
    )


def _group_sessions_by_material(
    df: pd.DataFrame,
    src_tool: str,
    tgt_tool: str,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Group deduplicated source and target sessions by material."""
    if "material" not in df.columns or df["material"].dropna().empty:
        src_df = (
            df[df["tool"] == src_tool]
            .drop_duplicates("measurement_id")
            .sort_values("time")
        )
        tgt_df = (
            df[df["tool"] == tgt_tool]
            .drop_duplicates("measurement_id")
            .sort_values("time")
        )
        return (
            [("All Materials", src_df, tgt_df)]
            if not (src_df.empty and tgt_df.empty)
            else []
        )

    groups: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    for mat in sorted(df["material"].dropna().astype(str).unique()):
        mat_df = df[df["material"].astype(str) == mat]
        src_df = (
            mat_df[mat_df["tool"] == src_tool]
            .drop_duplicates("measurement_id")
            .sort_values("time")
        )
        tgt_df = (
            mat_df[mat_df["tool"] == tgt_tool]
            .drop_duplicates("measurement_id")
            .sort_values("time")
        )
        if not src_df.empty or not tgt_df.empty:
            groups.append((mat, src_df, tgt_df))
    return groups


def _create_pairing_canvas(
    cfg: dict[str, Any], event_counts: list[int]
) -> tuple[plt.Figure, list[plt.Axes]]:
    """Create or reuse figure and axes list for pairing timeline panels."""
    n_panels = len(event_counts)
    if cfg.get("ax") is not None and n_panels == 1:
        ax_arg = cfg["ax"]
        return ax_arg.figure, [ax_arg]
    fig_h = max(3.5, 0.28 * sum(event_counts) + 1.4 * n_panels)
    fig, axes_arr = plt.subplots(
        n_panels,
        1,
        figsize=(12.0, fig_h),
        sharex=True,
        gridspec_kw={"height_ratios": event_counts},
        squeeze=False,
    )
    return fig, list(axes_arr[:, 0])


def plot_pairing_timeline(
    df_meta: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, Any]:
    """Plot per-material chronological dumbbell timeline of 1-to-1 pairings."""
    check_meta(df_meta, {"tool", "measurement_id", "time"})
    global_defaults = GlobalConfig()
    cfg, df = plot_config or {}, df_meta.copy()
    src_tool = str(cfg.get("source_tool", global_defaults.source_tool))
    tgt_tool = str(cfg.get("target_tool", global_defaults.target_tool))
    for col in ("time", "target_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])

    # Group paired and unpaired measurement sessions per material.
    groups = _group_sessions_by_material(df, src_tool, tgt_tool)
    if not groups:
        raise ValueError(
            f"No measurements found for tools '{src_tool}' or '{tgt_tool}'."
        )

    # Render one chronological dumbbell panel per material group.
    label_fontsize = int(cfg.get("label_fontsize", 8))
    event_counts = [
        max(len(_build_pairing_events(s, t)[0]), 1) for _, s, t in groups
    ]
    fig, axes = _create_pairing_canvas(cfg, event_counts)
    for ax, (mat_name, src_df, tgt_df) in zip(axes, groups, strict=True):
        _render_pairing_panel(
            ax, mat_name, src_df, tgt_df, (src_tool, tgt_tool), label_fontsize
        )

    axes[-1].set_xlabel("Measurement Time", fontsize=9)
    fig_title = cfg.get("title") or (
        f"1-to-1 Measurement Pairing Timeline ({src_tool} -> {tgt_tool})"
    )
    fig.suptitle(fig_title, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    save_figure(fig, cfg, default_dpi=300, bbox_inches="tight")
    if cfg.get("show"):
        plt.show()
    return fig, (axes[0] if len(groups) == 1 else np.asarray(axes))
