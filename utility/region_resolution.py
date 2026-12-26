"""Shared region-resolution helpers for diagnostics and visualizations."""

from typing import Any

import pandas as pd

__all__ = [
    "resolve_non_anchor_regions",
    "resolve_regions",
]


def resolve_regions(
    df_ratios: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[str, str]:
    """Resolve target and anchor region names from df_ratios and config."""
    default_tgt = (
        str(df_ratios["target_region"].iloc[0])
        if "target_region" in df_ratios.columns
        else str(df_ratios["region"].iloc[0])
    )
    anchor_reg = (
        str(df_ratios["anchor_region"].iloc[0])
        if "anchor_region" in df_ratios.columns
        else ""
    )
    return str(cfg.get("target_region") or default_tgt), anchor_reg


def resolve_non_anchor_regions(
    df_ratios: pd.DataFrame,
    anchor_reg: str,
    cfg: dict[str, Any],
) -> list[str]:
    """Return configured regions or all sorted non-anchor regions."""
    explicit = cfg.get("regions")
    if explicit is not None:
        return [str(r) for r in explicit]
    unique_regs = sorted(df_ratios["region"].dropna().astype(str).unique())
    non_anchor = [r for r in unique_regs if r != anchor_reg]
    return non_anchor if non_anchor else unique_regs
