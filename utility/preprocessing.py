"""Preprocessing module for spectral metadata and conditioning features.

Consolidates physical flux and intensity integration, train-split continuous
feature standardization, and canonical scalar categorical index/bitmask mapping.
"""

from typing import Any, Self

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.contracts import DatasetEncodingSpec, PreprocessResult
from schemas.subjects import get_subject_elements
from utility.energy_shift import estimate_peak_energies_batch
from utility.flux_and_intensity import (
    calculate_flux_and_intensity,
    standardize_metadata_features,
)


def _compute_die_mappings(df_res: pd.DataFrame) -> tuple[dict[int, int], int]:
    """Establish fixed global die index mapping."""
    unique_dies = sorted(df_res["die"].dropna().unique())
    die_index_mapping = {die_val: idx for idx, die_val in enumerate(unique_dies)}
    df_res["die_index"] = df_res["die"].map(die_index_mapping)
    return die_index_mapping, len(die_index_mapping)


def _compute_tool_mappings(df_res: pd.DataFrame) -> tuple[dict[str, int], int]:
    """Establish fixed global tool index mapping from tool and target_tool."""
    tools_set = set(df_res["tool"].dropna().astype(str).unique())
    if "target_tool" in df_res.columns:
        tools_set.update(df_res["target_tool"].dropna().astype(str).unique())
    unique_tools = sorted(tools_set)
    tool_index_mapping = {tool_name: idx for idx, tool_name in enumerate(unique_tools)}
    df_res["source_tool_index"] = df_res["tool"].map(tool_index_mapping)
    if "target_tool" in df_res.columns:
        df_res["target_tool_index"] = df_res["target_tool"].map(tool_index_mapping)
    return tool_index_mapping, len(tool_index_mapping)


def _compute_region_mappings(
    df_res: pd.DataFrame,
) -> tuple[dict[str, int], int, list[str]]:
    """Establish fixed global region index mapping."""
    unique_regions = sorted(df_res["region"].dropna().astype(str).unique())
    region_index_mapping = {region_name: idx for idx, region_name in enumerate(unique_regions)}
    df_res["region_index"] = df_res["region"].map(region_index_mapping)
    return region_index_mapping, len(region_index_mapping), unique_regions


def _build_per_die_region_tuples(
    df_res: pd.DataFrame,
    values: np.ndarray,
    num_regions: int,
    *,
    field_label: str,
) -> pd.Series:
    """Aggregate per-row scalar values into immutable per-die region tuples."""
    if df_res["region_index"].isna().any():
        bad_rows = np.flatnonzero(df_res["region_index"].isna().to_numpy())
        first_bad = int(bad_rows[0])
        raise ValueError(
            f"Cannot build '{field_label}': df_meta['region'] is missing or "
            f"unmapped at row position {first_bad} "
            f"(value={df_res['region'].iloc[first_bad]!r})."
        )
    reg_indices = df_res["region_index"].astype(int).to_numpy()
    meas_ids = df_res["measurement_id"].tolist()
    dies = df_res["die"].tolist()
    die_vecs: dict[tuple[Any, Any], list[float]] = {}
    seen_slots: set[tuple[Any, Any, int]] = set()
    for meas_id, die_val, reg_idx, val in zip(meas_ids, dies, reg_indices.tolist(), values.tolist(), strict=True):
        key = (meas_id, die_val)
        slot = (meas_id, die_val, reg_idx)
        if slot in seen_slots:
            prev_val = die_vecs[key][reg_idx]
            raise ValueError(
                f"Duplicate entry for '{field_label}' at "
                f"measurement_id={meas_id!r}, die={die_val!r}, "
                f"region_index={reg_idx} (existing={prev_val!r}, "
                f"new={float(val)!r}); expected at most one row per "
                "(measurement_id, die, region)."
            )
        seen_slots.add(slot)
        if key not in die_vecs:
            die_vecs[key] = [0.0] * num_regions
        die_vecs[key][reg_idx] = float(val)
    die_tuples = {key: tuple(vec) for key, vec in die_vecs.items()}
    return pd.Series(
        [die_tuples[(m, d)] for m, d in zip(meas_ids, dies, strict=True)],
        index=df_res.index,
        dtype=object,
    )


def _resolve_fit_split_name(cfg: dict[str, Any]) -> str:
    """Resolve training split name used for leak-free reference statistics."""
    raw_prep = cfg.get("preprocessing")
    prep_split = raw_prep.get("fit_split") if isinstance(raw_prep, dict) else None
    return str(cfg.get("fit_split") or prep_split or "train")


def _resolve_optional_source_tool(cfg: dict[str, Any]) -> str | None:
    """Resolve optional source_tool filter from top-level or global config."""
    raw_global = cfg.get("global")
    tool = cfg.get("source_tool")
    if tool is None and isinstance(raw_global, dict):
        tool = raw_global.get("source_tool")
    if tool is None:
        return None
    cleaned = str(tool).strip()
    return cleaned if cleaned else None


def _compute_energy_window_midpoint_fallback(
    ary_energy: np.ndarray,
    spec_indices: np.ndarray,
    reg_mask: np.ndarray,
) -> float:
    """Compute mean binding-energy window midpoint without reading intensities."""
    if not reg_mask.any():
        return 0.0
    midpoints: list[float] = []
    for row_idx in spec_indices[reg_mask].tolist():
        row_e = ary_energy[int(row_idx)]
        valid_e = row_e[np.isfinite(row_e)]
        if valid_e.size > 0:
            midpoints.append(0.5 * float(valid_e[0] + valid_e[-1]))
    return float(np.mean(midpoints)) if midpoints else 0.0


def _compute_single_region_peak_ref(
    reg_idx: int,
    reg_indices: np.ndarray,
    peak_ev: np.ndarray,
    ary_energy: np.ndarray,
    spec_indices: np.ndarray,
    split_vals: np.ndarray | None,
    fit_split: str,
    tool_vals: np.ndarray | None,
    source_tool: str | None,
) -> float:
    """Compute leak-free peak reference (eV) for one region index."""
    reg_mask = reg_indices == reg_idx
    if not reg_mask.any():
        raise ValueError(f"Cannot compute peak reference for region_index={reg_idx}: no rows found in df_meta.")
    if split_vals is not None:
        ref_mask = reg_mask & (split_vals == fit_split)
    else:
        ref_mask = reg_mask
    if source_tool is not None and tool_vals is not None:
        ref_mask = ref_mask & (tool_vals == source_tool)
    if ref_mask.any():
        return float(np.mean(peak_ev[ref_mask]))
    return _compute_energy_window_midpoint_fallback(ary_energy, spec_indices, reg_mask)


def _compute_region_peak_references(
    df_res: pd.DataFrame,
    peak_ev: np.ndarray,
    ary_energy: np.ndarray,
    num_regions: int,
    cfg: dict[str, Any],
) -> tuple[float, ...]:
    """Compute leak-free per-region peak binding-energy references (eV)."""
    if df_res.empty or num_regions <= 0:
        return ()
    spec_indices = df_res["spectrum_index"].astype(int).to_numpy()
    reg_indices = df_res["region_index"].astype(int).to_numpy()
    has_split = "split" in df_res.columns and bool(df_res["split"].notna().any())
    fit_split = _resolve_fit_split_name(cfg) if has_split else ""
    split_vals = df_res["split"].to_numpy() if has_split else None
    source_tool = _resolve_optional_source_tool(cfg)
    tool_vals = df_res["tool"].astype(str).to_numpy() if "tool" in df_res.columns else None
    return tuple(
        _compute_single_region_peak_ref(
            reg_idx,
            reg_indices,
            peak_ev,
            ary_energy,
            spec_indices,
            split_vals,
            fit_split,
            tool_vals,
            source_tool,
        )
        for reg_idx in range(num_regions)
    )


def _compute_die_peak_positions(
    df_res: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    num_regions: int,
    cfg: dict[str, Any] | None = None,
) -> tuple[float, ...]:
    """Compute per-die major peak eV tuples and leak-free region references."""
    if df_res.empty:
        df_res["die_peak_positions"] = pd.Series(dtype=object)
        return ()
    spec_indices = df_res["spectrum_index"].astype(int).to_numpy()
    peak_ev = estimate_peak_energies_batch(ary_intensity[spec_indices], ary_energy[spec_indices])
    bad_rows = np.flatnonzero(~np.isfinite(peak_ev))
    if bad_rows.size > 0:
        first_bad = int(bad_rows[0])
        raise ValueError(
            "Failed to estimate finite major peak position at "
            f"spectrum_index={int(spec_indices[first_bad])} "
            f"(got {peak_ev[first_bad]!r}); expected finite binding energy in eV."
        )
    df_res["die_peak_positions"] = _build_per_die_region_tuples(
        df_res, peak_ev, num_regions, field_label="die_peak_positions"
    )
    return _compute_region_peak_references(df_res, peak_ev, ary_energy, num_regions, cfg or {})


def _compute_die_chemical_composition(
    df_res: pd.DataFrame,
    num_regions: int,
) -> None:
    """Compute per-die region-indexed Shirley fraction tuples in [0, 1]."""
    if "atomic_percentage" not in df_res.columns:
        return
    if df_res.empty:
        df_res["die_chemical_composition"] = pd.Series(dtype=object)
        return
    at_pct = df_res["atomic_percentage"].to_numpy(dtype=np.float64)
    bad_rows = np.flatnonzero(~np.isfinite(at_pct) | (at_pct < 0.0) | (at_pct > 100.0 + 1e-3))
    if bad_rows.size > 0:
        first_bad = int(bad_rows[0])
        raise ValueError(
            "df_meta['atomic_percentage'] contains invalid value "
            f"{at_pct[first_bad]!r} at row position {first_bad}; expected "
            "finite percentages in [0.0, 100.0]."
        )
    fractions = at_pct / 100.0
    df_res["die_chemical_composition"] = _build_per_die_region_tuples(
        df_res, fractions, num_regions, field_label="die_chemical_composition"
    )


def _clean_element_set(subj_name: str, raw_elems: Any) -> set[str]:
    """Validate and normalize a non-empty element symbol collection."""
    if not isinstance(raw_elems, (list, tuple, set)) or not raw_elems:
        raise ValueError(f"Subject '{subj_name}' must specify a non-empty element list, got {raw_elems!r}.")
    cleaned: set[str] = set()
    for elem in raw_elems:
        if not isinstance(elem, str) or not elem.strip():
            raise ValueError(
                f"Subject '{subj_name}' contains invalid element symbol {elem!r}; expected non-empty strings."
            )
        cleaned.add(elem.strip())
    return cleaned


def _extract_film_subject_elements(cfg: dict[str, Any]) -> dict[str, set[str]]:
    """Extract subject -> element set from film.subject_elements."""
    raw_film = cfg.get("film")
    film_cfg = raw_film if isinstance(raw_film, dict) else {}
    raw_subj_elems = film_cfg.get("subject_elements")
    if raw_subj_elems is None:
        return {}
    if not isinstance(raw_subj_elems, dict) or not raw_subj_elems:
        raise ValueError(
            "film.subject_elements must be a non-empty dict mapping "
            f"subject names to element lists, got {raw_subj_elems!r}."
        )
    return {str(subj): _clean_element_set(str(subj), elems) for subj, elems in raw_subj_elems.items()}


def _extract_subject_element_map(cfg: dict[str, Any]) -> dict[str, set[str]]:
    """Extract subject -> element mapping from config or SUBJECT_COMPOSITIONS."""
    from_film = _extract_film_subject_elements(cfg)
    if from_film:
        return from_film
    raw_dg = cfg.get("data_generation")
    data_gen = raw_dg if isinstance(raw_dg, dict) else {}
    raw_subjs = data_gen.get("subjects")
    if not isinstance(raw_subjs, dict) or not raw_subjs:
        return {}
    result: dict[str, set[str]] = {}
    for subj, spec in raw_subjs.items():
        name = str(subj)
        if not isinstance(spec, dict):
            raise ValueError(f"data_generation.subjects['{name}'] must be a dict, got {type(spec).__name__}: {spec!r}.")
        if spec.get("elements") is not None:
            result[name] = _clean_element_set(name, spec["elements"])
        else:
            result[name] = set(get_subject_elements(name))
    return result


def _resolve_measurement_elements(
    meas_id: Any,
    group: pd.DataFrame,
    subj_elem_map: dict[str, set[str]],
) -> set[str]:
    """Strictly resolve element set for one measurement session by subject."""
    if "subject" not in group.columns:
        raise ValueError("df_meta missing required 'subject' column for element mapping.")
    if group["subject"].isna().any():
        raise ValueError(
            f"Measurement '{meas_id}' contains missing (NaN) 'subject' values; "
            "expected a single non-empty subject identifier."
        )
    unique_subjs = sorted({str(s).strip() for s in group["subject"].unique()})
    if any(not s for s in unique_subjs):
        raise ValueError(
            f"Measurement '{meas_id}' contains an empty 'subject' value; "
            "expected a single non-empty subject identifier."
        )
    if len(unique_subjs) != 1:
        raise ValueError(
            f"Measurement '{meas_id}' has multiple 'subject' values "
            f"{unique_subjs}; expected exactly one subject per measurement."
        )
    subj_val = unique_subjs[0]
    if subj_val in subj_elem_map:
        return subj_elem_map[subj_val]
    return set(get_subject_elements(subj_val))


def _compute_element_mappings(
    df_res: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, int], int]:
    """Establish global element mapping and scalar measurement bitmask."""
    subj_elem_map = _extract_subject_element_map(cfg or {})
    meas_elements: dict[Any, set[str]] = {
        meas_id: _resolve_measurement_elements(meas_id, group, subj_elem_map)
        for meas_id, group in df_res.groupby("measurement_id")
    }
    elem_set: set[str] = set()
    for elems in meas_elements.values():
        elem_set.update(elems)
    unique_elements = sorted(elem_set)
    if len(unique_elements) > 53:
        raise ValueError(
            f"Found {len(unique_elements)} unique elements, exceeding the "
            "53-element limit required for lossless IEEE-754 float64 "
            "representation of element_bitmask."
        )
    element_index_mapping = {elem_name: idx for idx, elem_name in enumerate(unique_elements)}

    meas_bitmasks = {
        meas_id: sum(1 << element_index_mapping[elem] for elem in m_elems) for meas_id, m_elems in meas_elements.items()
    }
    df_res["element_bitmask"] = df_res["measurement_id"].map(meas_bitmasks)
    return element_index_mapping, len(element_index_mapping)


def _parse_t7_timestamps(time_series: pd.Series) -> pd.Series:
    """Parse metadata timestamps to UTC Timestamps, handling mixed formats."""
    try:
        return pd.to_datetime(time_series, utc=True)
    except (ValueError, TypeError):
        return pd.to_datetime(time_series, format="mixed", utc=True, errors="coerce")


def _extract_clean_t7_tool_keys(
    df_res: pd.DataFrame,
) -> list[tuple[str, str] | None]:
    """Build normalized (t7_code, tool) keys, keeping uncoded rows as None."""
    clean_keys: list[tuple[str, str] | None] = []
    for pos, (t7_val, tool_val) in enumerate(zip(df_res["t7_code"].tolist(), df_res["tool"].tolist(), strict=True)):
        if isinstance(t7_val, (bool, np.bool_)):
            raise ValueError(
                f"df_meta['t7_code'] must be a string identifier, got bool {t7_val!r} at row position {pos}."
            )
        if t7_val is None or pd.isna(t7_val) or not str(t7_val).strip():
            clean_keys.append(None)
            continue
        if tool_val is None or pd.isna(tool_val) or not str(tool_val).strip():
            raise ValueError(f"df_meta['tool'] is missing or blank at row position {pos} for t7_code={t7_val!r}.")
        clean_keys.append((str(t7_val).strip(), str(tool_val).strip()))
    return clean_keys


def _elapsed_hours_from_first_scan(
    clean_keys: list[tuple[str, str] | None],
    valid_positions: list[int],
    ts_list: list[pd.Timestamp],
) -> dict[int, float]:
    """Compute elapsed hours relative to min timestamp per (t7_code, tool)."""
    first_time_by_key: dict[tuple[str, str], pd.Timestamp] = {}
    for pos, ts in zip(valid_positions, ts_list, strict=True):
        key = clean_keys[pos]
        assert key is not None
        prev = first_time_by_key.get(key)
        if prev is None or ts < prev:
            first_time_by_key[key] = ts
    result: dict[int, float] = {}
    for pos, ts in zip(valid_positions, ts_list, strict=True):
        key = clean_keys[pos]
        assert key is not None
        result[pos] = float((ts - first_time_by_key[key]).total_seconds() / 3600.0)
    return result


def _compute_t7_elapsed_hours(df_res: pd.DataFrame) -> None:
    """Compute elapsed hours from first measurement per (t7_code, tool)."""
    if not {"t7_code", "time", "tool"}.issubset(df_res.columns):
        return
    if df_res.empty:
        df_res["t7_elapsed_hours"] = pd.Series(index=df_res.index, dtype=np.float64)
        return
    clean_keys = _extract_clean_t7_tool_keys(df_res)
    out = np.full(len(df_res), np.nan, dtype=np.float64)
    valid_positions = [i for i, k in enumerate(clean_keys) if k is not None]
    if not valid_positions:
        df_res["t7_elapsed_hours"] = pd.Series(out, index=df_res.index, dtype=np.float64)
        return

    valid_times = _parse_t7_timestamps(df_res["time"].iloc[valid_positions])
    if valid_times.isna().any():
        bad_local = int(np.flatnonzero(valid_times.isna().to_numpy())[0])
        bad_pos = valid_positions[bad_local]
        raise ValueError(
            f"df_meta['time'] is missing or unparseable at row position "
            f"{bad_pos} (value={df_res['time'].iloc[bad_pos]!r})."
        )

    elapsed_map = _elapsed_hours_from_first_scan(clean_keys, valid_positions, valid_times.tolist())
    for pos, hours in elapsed_map.items():
        out[pos] = hours
    df_res["t7_elapsed_hours"] = pd.Series(out, index=df_res.index, dtype=np.float64)


def _standardize_if_split_present(df_res: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Standardize continuous metadata features if split column is valid."""
    if "split" not in df_res.columns or not df_res["split"].notna().any():
        return df_res
    fit_split = _resolve_fit_split_name(cfg)
    return standardize_metadata_features(df_res, config={"fit_split": fit_split}, copy=False)


def preprocess(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> PreprocessResult:
    """Preprocess spectral metadata and conditioning features without mutation.

    Calculates physical regional and die-level flux/intensity metrics, assigns
    canonical zero-based scalar indices for dies, tools, regions, and an
    integer ``element_bitmask`` for elements, standardizes continuous features
    on the training split, and returns an immutable ``DatasetEncodingSpec``.
    """
    cfg = config or {}
    required_cols = [
        "spectrum_index",
        "measurement_id",
        "subject",
        "die",
        "region",
        "tool",
    ]
    missing_cols = [c for c in required_cols if c not in data.df_meta.columns]
    if missing_cols:
        raise ValueError(f"df_meta missing required columns for preprocessing: {missing_cols}")

    # Calculate physical flux and intensity metrics on a single metadata copy.
    df_res = calculate_flux_and_intensity(
        data.ary_intensity,
        data.ary_energy,
        data.df_meta.copy(),
        config={"standardize_die_flux": False},
        copy=False,
    )

    # Assign scalar categorical index mappings and element bitmask.
    die_index_mapping, num_dies = _compute_die_mappings(df_res)
    tool_index_mapping, num_tools = _compute_tool_mappings(df_res)
    region_index_mapping, num_regions, _ = _compute_region_mappings(df_res)
    region_peak_refs = _compute_die_peak_positions(df_res, data.ary_intensity, data.ary_energy, num_regions, cfg)
    _compute_die_chemical_composition(df_res, num_regions)
    element_index_mapping, num_elements = _compute_element_mappings(df_res, cfg)
    _compute_t7_elapsed_hours(df_res)

    # Standardize continuous metadata features on train split when available.
    df_res = _standardize_if_split_present(df_res, cfg)

    encoding_spec = DatasetEncodingSpec(
        num_dies=num_dies,
        num_tools=num_tools,
        num_regions=num_regions,
        num_elements=num_elements,
        die_index_mapping=die_index_mapping,
        tool_index_mapping=tool_index_mapping,
        region_index_mapping=region_index_mapping,
        element_index_mapping=element_index_mapping,
        region_peak_reference_ev=region_peak_refs,
    )
    bundle_out = SpectralDataBundle(data.ary_intensity, data.ary_energy, df_res).validate()
    return PreprocessResult(bundle=bundle_out, encoding_spec=encoding_spec)


class MetadataFeatureTransformer:
    """Stage 5a metadata preprocessing wrapper implementing BundleTransformer."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Store preprocessing configuration."""
        self.config = dict(config or {})
        self.encoding_spec: DatasetEncodingSpec | None = None

    def fit(self, bundle: SpectralDataBundle) -> Self:
        """Fit categorical encodings and reference stats via preprocess."""
        res = preprocess(bundle, config=self.config)
        self.encoding_spec = res.encoding_spec
        return self

    def transform(self, bundle: SpectralDataBundle) -> SpectralDataBundle:
        """Transform bundle metadata and record encoding_spec."""
        res = preprocess(bundle, config=self.config)
        self.encoding_spec = res.encoding_spec
        return res.bundle
