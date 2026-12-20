"""Measurement session splitting utilities for GGRD-SP."""

from typing import Any
import numpy as np
import pandas as pd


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


def _validate_split_group_list(
    raw_items: Any,
    split_name: str,
    field_name: str,
    item_label: str,
) -> list[str]:
    """Validate and normalize one split's list of group names."""
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, (list, tuple, set)):
        raise ValueError(
            f"{field_name}['{split_name}'] must be a list of strings, "
            f"got {type(raw_items).__name__}."
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw_item in raw_items:
        item = str(raw_item).strip()
        if not item:
            raise ValueError(
                f"{field_name}['{split_name}'] contains an empty {item_label}."
            )
        if item in seen:
            raise ValueError(
                f"Duplicate {item_label} '{item}' in {field_name}['{split_name}']."
            )
        seen.add(item)
        cleaned.append(item)
    return cleaned


def _invert_group_assignment(
    group_cfg: Any,
    method_name: str,
    field_name: str,
    item_label: str,
) -> dict[str, list[str]]:
    """Validate group assignment dict and map each group to eligible splits."""
    # Validate top-level dict structure and split key names.
    if not isinstance(group_cfg, dict):
        raise ValueError(
            f"method='{method_name}' requires '{field_name}' dict with "
            "'train', 'val', and/or 'test' keys."
        )
    unknown_keys = set(group_cfg.keys()) - set(_VALID_SPLIT_NAMES)
    if unknown_keys:
        raise ValueError(
            f"Unknown split keys in {field_name}: {sorted(unknown_keys)}. "
            f"Expected subset of {_VALID_SPLIT_NAMES}."
        )

    # Invert split -> group lists into group -> eligible splits.
    group_to_splits: dict[str, list[str]] = {}
    has_eval = False
    for split_name in _VALID_SPLIT_NAMES:
        items = _validate_split_group_list(
            group_cfg.get(split_name, []), split_name, field_name, item_label
        )
        if split_name in ("val", "test") and items:
            has_eval = True
        for item in items:
            group_to_splits.setdefault(item, []).append(split_name)

    # Ensure both training and at least one evaluation split are populated.
    if not group_to_splits:
        raise ValueError(
            f"method='{method_name}' requires at least one {item_label} in '{field_name}'."
        )
    if not group_cfg.get("train"):
        raise ValueError(
            f"method='{method_name}' requires at least one {item_label} in 'train'."
        )
    if not has_eval:
        raise ValueError(
            f"method='{method_name}' requires at least one {item_label} in 'val' or 'test'."
        )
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

    # Shuffle and slice sessions using renormalized ratios for 2- or 3-way splits.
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
    method_name: str,
    field_name: str,
    item_label: str,
) -> tuple[set[str], set[str], set[str]]:
    """Validate group assignment coverage and partition grouped sessions."""
    # Validate assignment structure and non-negative split ratios.
    group_to_splits = _invert_group_assignment(
        cfg.get(field_name), method_name, field_name, item_label
    )
    ratio_map = {
        "train": float(cfg.get("train_ratio", 0.5)),
        "val": float(cfg.get("val_ratio", 0.2)),
        "test": float(cfg.get("test_ratio", 0.3)),
    }
    if any(r < 0.0 for r in ratio_map.values()):
        raise ValueError(f"Split ratios must be non-negative: {ratio_map}")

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
        grouped, cfg, "code_name", "code_name_assignment", "code name"
    )


def _filter_paired_source_rows(
    df_meta: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Return paired source rows matching optional source/target tool filters."""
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


def _parse_material_ratio_entry(mat_name: str, entry: Any) -> dict[str, float]:
    """Validate and normalize one material's train/val/test ratio dict."""
    if not isinstance(entry, dict):
        raise ValueError(
            f"material_splits['{mat_name}'] must be a dict of split ratios, "
            f"got {type(entry).__name__}."
        )
    unknown = sorted(set(entry.keys()) - set(_VALID_SPLIT_NAMES))
    if unknown:
        raise ValueError(
            f"Unknown split key(s) {unknown} in material_splits['{mat_name}']; "
            f"expected subset of {_VALID_SPLIT_NAMES}."
        )
    ratios: dict[str, float] = {}
    for split_name in _VALID_SPLIT_NAMES:
        val = entry.get(split_name, 0.0)
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not np.isfinite(val)
            or float(val) < 0.0
            or float(val) > 1.0
        ):
            raise ValueError(
                f"material_splits['{mat_name}']['{split_name}'] must be a "
                f"finite float in [0.0, 1.0], got {val!r}."
            )
        ratios[split_name] = float(val)
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-4:
        raise ValueError(
            f"material_splits['{mat_name}'] ratios must sum to 1.0, got "
            f"{total:.4f} ({ratios})."
        )
    return ratios


def _ensure_train_and_eval_present(validated: dict[str, dict[str, float]]) -> None:
    """Require at least one train material and one val/test material."""
    has_train = False
    has_eval = False
    for r in validated.values():
        if r["train"] > 0.0:
            has_train = True
        if r["val"] > 0.0 or r["test"] > 0.0:
            has_eval = True
    if not has_train:
        raise ValueError(
            "method='material' requires at least one material with train > 0.0 "
            "in 'material_splits'."
        )
    if not has_eval:
        raise ValueError(
            "method='material' requires at least one material with "
            "val > 0.0 or test > 0.0 in 'material_splits'."
        )


def _validate_material_splits(raw_splits: Any) -> dict[str, dict[str, float]]:
    """Validate material_splits and return normalized per-material ratios."""
    if not isinstance(raw_splits, dict) or not raw_splits:
        raise ValueError(
            "method='material' requires a non-empty 'material_splits' dict."
        )
    validated: dict[str, dict[str, float]] = {}
    for raw_mat, entry in raw_splits.items():
        mat = str(raw_mat).strip()
        if not mat:
            raise ValueError("material_splits contains an empty material name.")
        if mat in validated:
            raise ValueError(
                f"Duplicate material name '{mat}' in material_splits."
            )
        validated[mat] = _parse_material_ratio_entry(mat, entry)

    _ensure_train_and_eval_present(validated)
    return validated


def _execute_material_split(
    df_meta: pd.DataFrame,
    source_sessions: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[set[str], set[str], set[str]]:
    """Partition paired source sessions by df_meta 'material' column."""
    grouped = _group_sessions_by_material(df_meta, source_sessions, cfg)
    material_ratios = _validate_material_splits(cfg.get("material_splits"))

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
    direct_cfg: Any,
    *,
    allow_unassigned: bool = False,
) -> tuple[set[str], set[str], set[str]]:
    """Validate and return session split sets for direct assignment."""
    if not isinstance(direct_cfg, dict):
        raise ValueError(
            "method='direct' requires 'direct_assignment' dict with "
            "'train', 'val', and 'test' keys."
        )
    set_train = _to_session_str_set(direct_cfg.get("train", []))
    set_val = _to_session_str_set(direct_cfg.get("val", []))
    set_test = _to_session_str_set(direct_cfg.get("test", []))

    # Verification 1: Each measurement appears in only one group.
    overlap_tv = set_train & set_val
    overlap_tt = set_train & set_test
    overlap_vt = set_val & set_test
    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            "Direct assignment contains overlapping measurement sessions: "
            f"train&val={overlap_tv}, train&test={overlap_tt}, "
            f"val&test={overlap_vt}"
        )

    # Verification 2: Assigned sessions must be paired (and complete).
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
    if any(r < 0.0 for r in ratios):
        raise ValueError(f"Split ratios must be non-negative: {ratios}")
    total_ratio = sum(ratios)
    if total_ratio <= 0.0:
        raise ValueError(
            "Sum of train_ratio, val_ratio, and test_ratio must be positive."
        )
    train_ratio, val_ratio, test_ratio = [r / total_ratio for r in ratios]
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
    mapping: dict[str, str] = {
        str(row["measurement_id"]): str(row["target_measurement_id"])
        for _, row in meas_pairs.iterrows()
    }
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
    if method in ("direct", "direct_assignment"):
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
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, set[str]]]:
    """Partition paired measurement sessions into train, val, and test splits.

    Assigns all dies and spectral regions belonging to a physical measurement
    session into the same split group, populating the 'split' column in df_meta.

    Parameters
    ----------
    df_meta : pd.DataFrame
        Metadata DataFrame with 'measurement_id' and 'target_measurement_id'.
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'method': 'random' (default), 'direct', 'code_name', or 'material'.
        - 'train_ratio': fraction for training split (default 0.5).
        - 'val_ratio': fraction for validation split (default 0.2).
        - 'test_ratio': fraction for held-out test split (default 0.3).
        - 'seed': random seed for permutation (default None).
        - 'source_tool': optional source tool filter string.
        - 'target_tool': optional target tool filter string.
        - 'direct_assignment': dict of 'train', 'val', 'test' session ID lists.
        - 'code_name_assignment': dict of 'train', 'val', 'test' code lists.
        - 'material_splits': dict mapping material name to
          {'train', 'val', 'test'} ratios summing to 1.0.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, str], dict[str, set[str]]]
        Tuple of:
        - df_meta with 'split' column ('train', 'val', 'test', or 'none').
        - measurement_mapping: dict mapping source measurement ID to target ID.
        - session_splits: dict mapping 'train', 'val', 'test' to source ID sets.
    """
    cfg = config or {}
    df_meta = df_meta.copy()
    split_column = str(cfg.get("split_column", "split"))
    mapping, source_sessions = _build_session_mapping(df_meta, cfg)
    session_splits = _resolve_session_split_sets(
        source_sessions, cfg, df_meta=df_meta
    )
    _populate_split_column(
        df_meta, session_splits, mapping, split_column=split_column
    )
    return df_meta, mapping, session_splits
