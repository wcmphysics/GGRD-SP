"""Measurement session splitting utilities for GGRD-SP."""

from typing import Any

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.common import resolve_subconfig
from schemas.contracts import SplitResult
from schemas.data import SplittingConfig
from schemas.protocols import SplitAssignment, SplitSpec
from utility.pairing import parse_utc_timestamps

_VALID_SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


def _partition_session_group(
    group_name: str,
    sessions: list[str],
    eligible_splits: list[str],
    ratio_map: dict[str, float],
    rng: np.random.Generator,
    item_label: str = "subject name",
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


def _filter_paired_source_rows(df_meta: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Return paired source rows matching optional tool filters."""
    source_tool = cfg.get("source_tool")
    target_tool = cfg.get("target_tool")
    condition = df_meta["target_measurement_id"].notna()
    if source_tool is not None:
        condition = condition & (df_meta["tool"] == str(source_tool))
    if target_tool is not None:
        condition = condition & (df_meta["target_tool"] == str(target_tool))
    return df_meta[condition]


def _group_sessions_by_subject(
    df_meta: pd.DataFrame,
    source_sessions: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, list[str]]:
    """Group paired source measurement IDs by their df_meta 'subject' value."""
    # Verify the subject column exists and isolate paired source rows.
    if "subject" not in df_meta.columns:
        raise ValueError(
            f"method='subject' requires a 'subject' column in df_meta, got columns {sorted(df_meta.columns.tolist())}."
        )
    paired_df = _filter_paired_source_rows(df_meta, cfg)
    session_set = {str(s) for s in source_sessions}
    src_mask = paired_df["measurement_id"].astype(str).isin(session_set)
    src_df = paired_df.loc[src_mask, ["measurement_id", "subject"]].copy()
    src_df["measurement_id"] = src_df["measurement_id"].astype(str)

    # Validate each paired session maps to exactly one non-empty subject.
    grouped: dict[str, list[str]] = {}
    for session_id, group_df in src_df.groupby("measurement_id", sort=True):
        if group_df["subject"].isna().any():
            raise ValueError(
                f"Paired session '{session_id}' contains missing (NaN) subject "
                "values in df_meta; expected a non-empty subject string."
            )
        cleaned = [str(s).strip() for s in group_df["subject"].unique()]
        if any(not s for s in cleaned):
            raise ValueError(
                f"Paired session '{session_id}' contains an empty subject value "
                "in df_meta; expected a non-empty subject string."
            )
        unique_subjs = sorted(set(cleaned))
        if len(unique_subjs) != 1:
            raise ValueError(
                f"Paired session '{session_id}' has multiple subjects "
                f"{unique_subjs}; expected exactly one subject per session."
            )
        grouped.setdefault(unique_subjs[0], []).append(str(session_id))
    return grouped


def _execute_subject_split(
    df_meta: pd.DataFrame,
    source_sessions: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[set[str], set[str], set[str]]:
    """Partition paired source sessions by df_meta 'subject' column."""
    grouped = _group_sessions_by_subject(df_meta, source_sessions, cfg)
    subject_ratios: dict[str, dict[str, float]] = {
        subj.strip(): ratios for subj, ratios in cfg["subject_splits"].items()
    }

    # Enforce strict bidirectional coverage between config and paired data.
    configured_subjs = set(subject_ratios.keys())
    data_subjs = set(grouped.keys())
    unknown_subjs = sorted(configured_subjs - data_subjs)
    if unknown_subjs:
        raise ValueError(
            f"subject_splits references unknown subject name(s) "
            f"{unknown_subjs} not found in paired measurements. "
            f"Available: {sorted(data_subjs)}."
        )
    unassigned_subjs = sorted(data_subjs - configured_subjs)
    if unassigned_subjs and not cfg.get("allow_unassigned", False):
        raise ValueError(
            f"Paired measurements contain unassigned subject name(s): "
            f"{unassigned_subjs}. All paired subject names must be "
            f"configured in subject_splits."
        )

    # Partition each subject independently using its own explicit ratios.
    rng = np.random.default_rng(cfg.get("seed"))
    split_sets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for subj in sorted(data_subjs & configured_subjs):
        ratios = subject_ratios[subj]
        eligible = [s for s in _VALID_SPLIT_NAMES if ratios[s] > 0.0]
        partitioned = _partition_session_group(
            subj,
            grouped[subj],
            eligible,
            ratios,
            rng,
            item_label="subject name",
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
        raise ValueError(f"Direct assignment must cover all paired measurements. Missing: {missing}, Extra: {extra}")
    return set_train, set_val, set_test


def _partition_three_way_random(
    shuffled: list[str], train_ratio: float, val_ratio: float
) -> tuple[set[str], set[str], set[str]]:
    """Split shuffled sessions into non-empty train, val, and test sets."""
    n_sessions = len(shuffled)
    if n_sessions < 3:
        raise ValueError(f"Need >= 3 distinct sessions for train/val/test splits, found {n_sessions}.")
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
        raise ValueError(f"Need >= 2 distinct sessions to split, found {n_sessions}.")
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


def _build_session_mapping(df_meta: pd.DataFrame, cfg: dict[str, Any]) -> tuple[dict[str, str], np.ndarray]:
    """Filter paired measurements and return mapping and sorted source IDs."""
    source_tool = cfg.get("source_tool")
    target_tool = cfg.get("target_tool")
    paired_df = _filter_paired_source_rows(df_meta, cfg)
    if paired_df.empty:
        raise ValueError(f"No paired measurements found in df_meta for {source_tool=}, {target_tool=}.")

    meas_pairs = paired_df[["measurement_id", "target_measurement_id"]].drop_duplicates()
    mapping: dict[str, str] = {}
    seen_targets: dict[str, str] = {}
    for src_val, tgt_val in zip(
        meas_pairs["measurement_id"].astype(str).tolist(),
        meas_pairs["target_measurement_id"].astype(str).tolist(),
        strict=True,
    ):
        if src_val in mapping and mapping[src_val] != tgt_val:
            raise ValueError(
                f"Conflicting target_measurement_id for source session {src_val!r}: "
                f"{mapping[src_val]!r} vs {tgt_val!r}."
            )
        if tgt_val in seen_targets and seen_targets[tgt_val] != src_val:
            raise ValueError(
                f"Target session {tgt_val!r} is paired to multiple source sessions: "
                f"{seen_targets[tgt_val]!r} and {src_val!r}."
            )
        mapping[src_val] = tgt_val
        seen_targets[tgt_val] = src_val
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
        df_meta.loc[df_meta["measurement_id"].isin(src_set | tgt_set), split_column] = split_name


def _execute_chronological_split(
    df_meta: pd.DataFrame,
    source_sessions: np.ndarray,
    mapping: dict[str, str],
    ratios: tuple[float, float, float],
) -> tuple[set[str], set[str], set[str]]:
    """Partition paired sessions ordered chronologically by min(src, tgt)."""
    train_ratio, val_ratio, test_ratio = ratios
    if "time" not in df_meta.columns:
        raise ValueError("method='chronological' requires a 'time' column in df_meta.")
    session_times: dict[str, pd.Timestamp] = {}
    parsed_times = parse_utc_timestamps(df_meta["time"])
    time_by_mid = (
        pd.DataFrame(
            {
                "measurement_id": df_meta["measurement_id"].astype(str),
                "ts": parsed_times,
            }
        )
        .groupby("measurement_id")["ts"]
        .min()
        .to_dict()
    )
    for src_id in source_sessions:
        sid = str(src_id)
        tgt_id = mapping[sid]
        t_src = time_by_mid.get(sid)
        t_tgt = time_by_mid.get(tgt_id)
        if t_src is None or t_tgt is None:
            raise ValueError(f"Chronological split missing timestamp for session pair ({sid!r}, {tgt_id!r}).")
        session_times[sid] = min(t_src, t_tgt)

    ordered = sorted((str(s) for s in source_sessions), key=lambda s: (session_times[s], s))
    if test_ratio > 0.0 and val_ratio > 0.0:
        return _partition_three_way_random(ordered, train_ratio, val_ratio)
    return _partition_two_way_random(ordered, val_ratio, test_ratio)


def _resolve_session_split_sets(
    source_sessions: np.ndarray,
    cfg: dict[str, Any],
    df_meta: pd.DataFrame | None = None,
    mapping: dict[str, str] | None = None,
) -> dict[str, set[str]]:
    """Determine train, val, and test session sets from config."""
    # Dispatch to explicit, grouped, chronological, or random strategy.
    method = str(cfg.get("method", "random")).lower()
    if method == "direct":
        direct_cfg = cfg.get("direct_assignment")
        if not isinstance(direct_cfg, dict):
            raise ValueError("method='direct' requires a 'direct_assignment' mapping.")
        train_s, val_s, test_s = _execute_direct_split(
            source_sessions,
            direct_cfg,
            allow_unassigned=bool(cfg.get("allow_unassigned", False)),
        )
    elif method == "subject":
        if df_meta is None:
            raise ValueError("method='subject' requires df_meta to read the 'subject' column.")
        train_s, val_s, test_s = _execute_subject_split(df_meta, source_sessions, cfg)
    elif method == "chronological":
        if df_meta is None or mapping is None:
            raise ValueError("method='chronological' requires df_meta and session mapping.")
        ratios = (
            float(cfg.get("train_ratio", 0.5)),
            float(cfg.get("val_ratio", 0.2)),
            float(cfg.get("test_ratio", 0.3)),
        )
        train_s, val_s, test_s = _execute_chronological_split(df_meta, source_sessions, mapping, ratios)
    elif method == "random":
        ratios = (
            float(cfg.get("train_ratio", 0.5)),
            float(cfg.get("val_ratio", 0.2)),
            float(cfg.get("test_ratio", 0.3)),
        )
        train_s, val_s, test_s = _execute_random_split(source_sessions, ratios, cfg.get("seed"))
    else:
        raise ValueError(
            f"Unknown splitting method '{method}'. Choose 'random', 'direct', 'subject', or 'chronological'."
        )
    return {"train": train_s, "val": val_s, "test": test_s}


class DefaultSessionSplitter:
    """Default ``SessionSplitter`` supporting random, subject, direct, chronological."""

    def partition(self, df_meta: pd.DataFrame, spec: SplitSpec) -> SplitAssignment:
        """Assign each paired session to train/val/test according to spec."""
        cfg: dict[str, Any] = {
            "method": spec.method,
            "source_tool": spec.source_tool,
            "target_tool": spec.target_tool,
            "train_ratio": spec.train_ratio,
            "val_ratio": spec.val_ratio,
            "test_ratio": spec.test_ratio,
            "seed": spec.seed,
            "allow_unassigned": spec.allow_unassigned,
            "direct_assignment": (dict(spec.direct_assignment) if spec.direct_assignment is not None else None),
            "subject_splits": (
                {k: dict(v) for k, v in spec.subject_splits.items()} if spec.subject_splits is not None else None
            ),
        }
        mapping, source_sessions = _build_session_mapping(df_meta, cfg)
        session_splits = _resolve_session_split_sets(source_sessions, cfg, df_meta=df_meta, mapping=mapping)
        return SplitAssignment(
            measurement_mapping=mapping,
            session_splits=session_splits,
        )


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
    session_splits = _resolve_session_split_sets(source_sessions, cfg, df_meta=df_meta, mapping=mapping)
    _populate_split_column(df_meta, session_splits, mapping, split_column=split_column)
    bundle_out = SpectralDataBundle(data.ary_intensity, data.ary_energy, df_meta).validate()
    return SplitResult(
        bundle=bundle_out,
        measurement_mapping=mapping,
        session_splits=session_splits,
    )
