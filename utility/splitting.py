"""Measurement session splitting utilities for GGRD-SP."""

from typing import Any

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.common import resolve_subconfig
from schemas.contracts import SplitResult
from schemas.data import SplittingConfig

_VALID_SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


def _extract_code_name(
    measurement_id: str, level: str = "material_recipe"
) -> str:
    """Extract code name from hyphen-formatted or legacy underscore ID."""
    raw = str(measurement_id).strip()
    prefix, sep, _ = raw.rpartition("-M-")
    if sep:
        mat, rcp_sep, rcp = prefix.partition("-")
        if not mat or not rcp_sep or not rcp:
            raise ValueError(
                f"Malformed '{{material}}-{{recipe}}' prefix in {measurement_id!r}."
            )
        if level == "material_recipe":
            return prefix
        if level == "material":
            return mat
        if level == "recipe":
            return rcp
        raise ValueError(
            f"Unsupported code_name_level {level!r}; expected "
            "'material_recipe', 'material', or 'recipe'."
        )
    if level != "material_recipe":
        raise ValueError(
            f"code_name_level={level!r} requires '{{material}}-{{recipe}}-M-...' "
            f"measurement_id format, got {measurement_id!r}."
        )
    code = raw.split("_", 1)[0].strip()
    if not code:
        raise ValueError(
            f"Cannot extract code name from measurement_id {measurement_id!r}."
        )
    return code


def _invert_group_assignment(
    group_cfg: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Map each configured group name to its eligible split list."""
    group_to_splits: dict[str, list[str]] = {}
    for split_name in _VALID_SPLIT_NAMES:
        for raw_item in group_cfg.get(split_name, []):
            item = raw_item.strip()
            group_to_splits.setdefault(item, []).append(split_name)
    return group_to_splits


def _partition_session_group(
    group_name: str,
    sessions: list[str],
    eligible_splits: list[str],
    ratio_map: dict[str, float],
    rng: np.random.Generator,
    item_label: str = "code name",
) -> dict[str, set[str]]:
    """Partition sessions of one group across its eligible splits."""
    # Single-split groups receive 100% of their sessions directly.
    if len(eligible_splits) == 1:
        return {eligible_splits[0]: set(sessions)}

    # Validate positive active ratios and minimum session count.
    active_ratios = [ratio_map[s] for s in eligible_splits]
    if any(r <= 0.0 for r in active_ratios):
        raise ValueError(
            f"{item_label.capitalize()} '{group_name}' is assigned to splits "
            f"{eligible_splits}, so each must have a positive ratio; got {ratio_map}."
        )
    n_sessions = len(sessions)
    if n_sessions < len(eligible_splits):
        raise ValueError(
            f"{item_label.capitalize()} '{group_name}' has {n_sessions} paired "
            f"session(s), need >= {len(eligible_splits)} for splits {eligible_splits}."
        )

    # Shuffle and slice sessions using renormalized 2- or 3-way ratios.
    shuffled = [str(s) for s in rng.permutation(sessions)]
    total = sum(active_ratios)
    if len(eligible_splits) == 2:
        s0, s1 = eligible_splits
        n0 = max(1, min(n_sessions - 1, int(round(n_sessions * (ratio_map[s0] / total)))))
        return {s0: set(shuffled[:n0]), s1: set(shuffled[n0:])}

    s0, s1, s2 = eligible_splits
    n0 = max(1, min(n_sessions - 2, int(round(n_sessions * (ratio_map[s0] / total)))))
    n1 = max(1, min(n_sessions - n0 - 1, int(round(n_sessions * (ratio_map[s1] / total)))))
    return {
        s0: set(shuffled[:n0]),
        s1: set(shuffled[n0 : n0 + n1]),
        s2: set(shuffled[n0 + n1 :]),
    }


def _execute_grouped_split(
    grouped: dict[str, list[str]],
    cfg: dict[str, Any],
    field_name: str,
    item_label: str,
) -> tuple[set[str], set[str], set[str]]:
    """Validate group assignment coverage and partition grouped sessions."""
    group_to_splits = _invert_group_assignment(cfg[field_name])
    ratio_map = {
        "train": cfg["train_ratio"],
        "val": cfg["val_ratio"],
        "test": cfg["test_ratio"],
    }

    # Enforce strict bidirectional coverage between config and paired data.
    configured_groups = set(group_to_splits.keys())
    data_groups = set(grouped.keys())
    unknown_groups = sorted(configured_groups - data_groups)
    if unknown_groups:
        raise ValueError(
            f"{field_name} references unknown {item_label}(s) {unknown_groups} "
            f"not found in paired measurements. Available: {sorted(data_groups)}."
        )
    unassigned_groups = sorted(data_groups - configured_groups)
    if unassigned_groups and not cfg.get("allow_unassigned", False):
        raise ValueError(
            f"Paired measurements contain unassigned {item_label}(s): "
            f"{unassigned_groups}. All paired {item_label}s must be assigned "
            f"in {field_name}."
        )

    # Partition each group across its assigned splits with shared RNG.
    rng = np.random.default_rng(cfg.get("seed"))
    split_sets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for group_name in sorted(data_groups & configured_groups):
        partitioned = _partition_session_group(
            group_name,
            grouped[group_name],
            group_to_splits[group_name],
            ratio_map,
            rng,
            item_label=item_label,
        )
        for split_name, sess_set in partitioned.items():
            split_sets[split_name].update(sess_set)

    return split_sets["train"], split_sets["val"], split_sets["test"]


def _execute_code_name_split(
    source_sessions: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[set[str], set[str], set[str]]:
    """Partition paired source sessions by measurement_id code name."""
    code_level = str(cfg.get("code_name_level", "material_recipe"))
    grouped: dict[str, list[str]] = {}
    for session_id in sorted(str(s) for s in source_sessions):
        code = _extract_code_name(session_id, level=code_level)
        grouped.setdefault(code, []).append(session_id)
    return _execute_grouped_split(
        grouped, cfg, "code_name_assignment", "code name"
    )


def _filter_paired_source_rows(
    df_meta: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Return paired source rows matching optional tool filters."""
    source_tool = cfg.get("source_tool")
    target_tool = cfg.get("target_tool")
    condition = df_meta["target_measurement_id"].notna()
    if source_tool is not None:
        condition = condition & (df_meta["tool"] == str(source_tool))
    if target_tool is not None:
        condition = condition & (df_meta["target_tool"] == str(target_tool))
    return df_meta[condition]


def _group_sessions_by_material(
    df_meta: pd.DataFrame,
    source_sessions: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, list[str]]:
    """Group paired source measurement IDs by their df_meta 'material' value."""
    # Verify the material column exists and isolate paired source rows.
    if "material" not in df_meta.columns:
        raise ValueError(
            "method='material' requires a 'material' column in df_meta, "
            f"got columns {sorted(df_meta.columns.tolist())}."
        )
    paired_df = _filter_paired_source_rows(df_meta, cfg)
    session_set = {str(s) for s in source_sessions}
    src_mask = paired_df["measurement_id"].astype(str).isin(session_set)
    src_df = paired_df.loc[src_mask, ["measurement_id", "material"]].copy()
    src_df["measurement_id"] = src_df["measurement_id"].astype(str)

    # Validate each paired session maps to exactly one non-empty material.
    grouped: dict[str, list[str]] = {}
    for session_id, group_df in src_df.groupby("measurement_id", sort=True):
        if group_df["material"].isna().any():
            raise ValueError(
                f"Paired session '{session_id}' contains missing (NaN) material "
                "values in df_meta; expected a non-empty material string."
            )
        cleaned = [str(m).strip() for m in group_df["material"].unique()]
        if any(not m for m in cleaned):
            raise ValueError(
                f"Paired session '{session_id}' contains an empty material value "
                "in df_meta; expected a non-empty material string."
            )
        unique_mats = sorted(set(cleaned))
        if len(unique_mats) != 1:
            raise ValueError(
                f"Paired session '{session_id}' has multiple materials "
                f"{unique_mats}; expected exactly one material per session."
            )
        grouped.setdefault(unique_mats[0], []).append(str(session_id))
    return grouped


def _execute_material_split(
    df_meta: pd.DataFrame,
    source_sessions: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[set[str], set[str], set[str]]:
    """Partition paired source sessions by df_meta 'material' column."""
    grouped = _group_sessions_by_material(df_meta, source_sessions, cfg)
    material_ratios: dict[str, dict[str, float]] = {
        mat.strip(): ratios for mat, ratios in cfg["material_splits"].items()
    }

    # Enforce strict bidirectional coverage between config and paired data.
    configured_mats = set(material_ratios.keys())
    data_mats = set(grouped.keys())
    unknown_mats = sorted(configured_mats - data_mats)
    if unknown_mats:
        raise ValueError(
            f"material_splits references unknown material name(s) "
            f"{unknown_mats} not found in paired measurements. "
            f"Available: {sorted(data_mats)}."
        )
    unassigned_mats = sorted(data_mats - configured_mats)
    if unassigned_mats and not cfg.get("allow_unassigned", False):
        raise ValueError(
            f"Paired measurements contain unassigned material name(s): "
            f"{unassigned_mats}. All paired material names must be "
            f"configured in material_splits."
        )

    # Partition each material independently using its own explicit ratios.
    rng = np.random.default_rng(cfg.get("seed"))
    split_sets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for mat in sorted(data_mats & configured_mats):
        ratios = material_ratios[mat]
        eligible = [s for s in _VALID_SPLIT_NAMES if ratios[s] > 0.0]
        partitioned = _partition_session_group(
            mat,
            grouped[mat],
            eligible,
            ratios,
            rng,
            item_label="material name",
        )
        for split_name, sess_set in partitioned.items():
            split_sets[split_name].update(sess_set)

    return split_sets["train"], split_sets["val"], split_sets["test"]


def _to_session_str_set(raw_items: Any) -> set[str]:
    """Convert an iterable of session IDs to a set of strings."""
    return {str(s) for s in raw_items}


def _execute_direct_split(
    source_sessions: np.ndarray,
    direct_cfg: dict[str, list[str]],
    *,
    allow_unassigned: bool = False,
) -> tuple[set[str], set[str], set[str]]:
    """Validate runtime session coverage and return direct split sets."""
    set_train = _to_session_str_set(direct_cfg.get("train", []))
    set_val = _to_session_str_set(direct_cfg.get("val", []))
    set_test = _to_session_str_set(direct_cfg.get("test", []))

    # Assigned sessions must be paired (and complete unless opted out).
    all_assigned = set_train | set_val | set_test
    all_paired = set(source_sessions)
    extra = all_assigned - all_paired
    missing = set() if allow_unassigned else (all_paired - all_assigned)
    if missing or extra:
        raise ValueError(
            "Direct assignment must cover all paired measurements. "
            f"Missing: {missing}, Extra: {extra}"
        )
    return set_train, set_val, set_test


def _partition_three_way_random(
    shuffled: list[str], train_ratio: float, val_ratio: float
) -> tuple[set[str], set[str], set[str]]:
    """Split shuffled sessions into non-empty train, val, and test sets."""
    n_sessions = len(shuffled)
    if n_sessions < 3:
        raise ValueError(
            "Need >= 3 distinct sessions for train/val/test splits, "
            f"found {n_sessions}."
        )
    n_tr = min(n_sessions - 2, int(round(n_sessions * train_ratio)))
    if train_ratio > 0.0:
        n_tr = max(1, n_tr)
    n_va = max(1, min(n_sessions - n_tr - 1, int(round(n_sessions * val_ratio))))
    return (
        set(shuffled[:n_tr]),
        set(shuffled[n_tr : n_tr + n_va]),
        set(shuffled[n_tr + n_va :]),
    )


def _partition_two_way_random(
    shuffled: list[str], val_ratio: float, test_ratio: float
) -> tuple[set[str], set[str], set[str]]:
    """Split shuffled sessions into train and one active eval split."""
    n_sessions = len(shuffled)
    if n_sessions < 2:
        raise ValueError(
            f"Need >= 2 distinct sessions to split, found {n_sessions}."
        )
    eval_ratio = val_ratio if val_ratio > 0.0 else test_ratio
    if eval_ratio <= 0.0:
        return set(shuffled), set(), set()
    n_eval = max(1, min(n_sessions - 1, int(round(n_sessions * eval_ratio))))
    set_train = set(shuffled[: n_sessions - n_eval])
    eval_set = set(shuffled[n_sessions - n_eval :])
    if val_ratio > 0.0:
        return set_train, eval_set, set()
    return set_train, set(), eval_set


def _execute_random_split(
    source_sessions: np.ndarray,
    ratios: tuple[float, float, float],
    seed: int | None = None,
) -> tuple[set[str], set[str], set[str]]:
    """Partition session IDs randomly according to train/val/test ratios."""
    train_ratio, val_ratio, test_ratio = ratios
    rng = np.random.default_rng(seed)
    shuffled = [str(s) for s in rng.permutation(source_sessions)]
    if test_ratio > 0.0 and val_ratio > 0.0:
        return _partition_three_way_random(shuffled, train_ratio, val_ratio)
    return _partition_two_way_random(shuffled, val_ratio, test_ratio)


def _build_session_mapping(
    df_meta: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[dict[str, str], np.ndarray]:
    """Filter paired measurements and return mapping and sorted source IDs."""
    source_tool = cfg.get("source_tool")
    target_tool = cfg.get("target_tool")
    paired_df = _filter_paired_source_rows(df_meta, cfg)
    if paired_df.empty:
        raise ValueError(
            f"No paired measurements found in df_meta for {source_tool=}, {target_tool=}."
        )

    meas_pairs = (
        paired_df[["measurement_id", "target_measurement_id"]]
        .drop_duplicates()
    )
    mapping: dict[str, str] = dict(
        zip(
            meas_pairs["measurement_id"].astype(str).tolist(),
            meas_pairs["target_measurement_id"].astype(str).tolist(),
            strict=True,
        )
    )
    return mapping, np.array(sorted(mapping.keys()))


def _populate_split_column(
    df_meta: pd.DataFrame,
    session_splits: dict[str, set[str]],
    mapping: dict[str, str],
    split_column: str = "split",
) -> None:
    """Populate the target split column in df_meta for each split group."""
    df_meta[split_column] = "none"
    for split_name, src_set in session_splits.items():
        tgt_set = {mapping[s] for s in src_set if s in mapping}
        df_meta.loc[
            df_meta["measurement_id"].isin(src_set | tgt_set), split_column
        ] = split_name


def _resolve_session_split_sets(
    source_sessions: np.ndarray,
    cfg: dict[str, Any],
    df_meta: pd.DataFrame | None = None,
) -> dict[str, set[str]]:
    """Determine train, val, and test session sets from config."""
    # Dispatch to explicit, grouped, or random session splitting strategy.
    method = str(cfg.get("method", "random")).lower()
    if method == "direct":
        train_s, val_s, test_s = _execute_direct_split(
            source_sessions,
            cfg.get("direct_assignment"),
            allow_unassigned=bool(cfg.get("allow_unassigned", False)),
        )
    elif method == "code_name":
        train_s, val_s, test_s = _execute_code_name_split(
            source_sessions, cfg
        )
    elif method == "material":
        if df_meta is None:
            raise ValueError(
                "method='material' requires df_meta to read the 'material' column."
            )
        train_s, val_s, test_s = _execute_material_split(
            df_meta, source_sessions, cfg
        )
    elif method == "random":
        ratios = (
            float(cfg.get("train_ratio", 0.5)),
            float(cfg.get("val_ratio", 0.2)),
            float(cfg.get("test_ratio", 0.3)),
        )
        train_s, val_s, test_s = _execute_random_split(
            source_sessions, ratios, cfg.get("seed")
        )
    else:
        raise ValueError(
            f"Unknown splitting method '{method}'. Choose 'random', 'direct', "
            "'code_name', or 'material'."
        )
    return {"train": train_s, "val": val_s, "test": test_s}


def split_measurement_sessions(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> SplitResult:
    """Partition paired measurement sessions into train, val, and test splits.

    Assigns all dies and spectral regions belonging to a physical measurement
    session into the same split group, populating the split column in df_meta.

    Parameters
    ----------
    data : SpectralDataBundle
        Input bundle with 'measurement_id' and 'target_measurement_id'.
    config : dict[str, Any] | None, optional
        Configuration dictionary specifying splitting strategy and ratios.

    Returns
    -------
    SplitResult
        Typed container with updated ``bundle``, ``measurement_mapping``,
        and ``session_splits``.
    """
    cfg = resolve_subconfig(SplittingConfig, config)
    df_meta = data.df_meta.copy()
    split_column = cfg["split_column"]
    mapping, source_sessions = _build_session_mapping(df_meta, cfg)
    session_splits = _resolve_session_split_sets(
        source_sessions, cfg, df_meta=df_meta
    )
    _populate_split_column(
        df_meta, session_splits, mapping, split_column=split_column
    )
    bundle_out = SpectralDataBundle(
        data.ary_intensity, data.ary_energy, df_meta
    ).validate()
    return SplitResult(
        bundle=bundle_out,
        measurement_mapping=mapping,
        session_splits=session_splits,
    )
