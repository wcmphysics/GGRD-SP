"""Preprocessing module for spectral metadata and conditioning features.

Consolidates physical flux and intensity integration, train-split continuous
feature standardization, and canonical scalar categorical index/bitmask mapping.
"""

from typing import Any

import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.contracts import DatasetEncodingSpec, PreprocessResult
from schemas.subjects import get_subject_elements
from utility.flux_and_intensity import (
    calculate_flux_and_intensity,
    standardize_metadata_features,
)


def _compute_die_mappings(df_res: pd.DataFrame) -> tuple[dict[int, int], int]:
    """Establish fixed global die index mapping."""
    unique_dies = sorted(df_res["die"].dropna().unique())
    die_index_mapping = {
        die_val: idx for idx, die_val in enumerate(unique_dies)
    }
    df_res["die_index"] = df_res["die"].map(die_index_mapping)
    return die_index_mapping, len(die_index_mapping)


def _compute_tool_mappings(df_res: pd.DataFrame) -> tuple[dict[str, int], int]:
    """Establish fixed global tool index mapping from tool and target_tool."""
    tools_set = set(df_res["tool"].dropna().astype(str).unique())
    if "target_tool" in df_res.columns:
        tools_set.update(df_res["target_tool"].dropna().astype(str).unique())
    unique_tools = sorted(tools_set)
    tool_index_mapping = {
        tool_name: idx for idx, tool_name in enumerate(unique_tools)
    }
    df_res["source_tool_index"] = df_res["tool"].map(tool_index_mapping)
    if "target_tool" in df_res.columns:
        df_res["target_tool_index"] = df_res["target_tool"].map(
            tool_index_mapping
        )
    return tool_index_mapping, len(tool_index_mapping)


def _compute_region_mappings(
    df_res: pd.DataFrame,
) -> tuple[dict[str, int], int, list[str]]:
    """Establish fixed global region index mapping."""
    unique_regions = sorted(df_res["region"].dropna().astype(str).unique())
    region_index_mapping = {
        region_name: idx for idx, region_name in enumerate(unique_regions)
    }
    df_res["region_index"] = df_res["region"].map(region_index_mapping)
    return region_index_mapping, len(region_index_mapping), unique_regions


def _clean_element_set(subj_name: str, raw_elems: Any) -> set[str]:
    """Validate and normalize a non-empty element symbol collection."""
    if not isinstance(raw_elems, (list, tuple, set)) or not raw_elems:
        raise ValueError(
            f"Subject '{subj_name}' must specify a non-empty element list, "
            f"got {raw_elems!r}."
        )
    cleaned: set[str] = set()
    for elem in raw_elems:
        if not isinstance(elem, str) or not elem.strip():
            raise ValueError(
                f"Subject '{subj_name}' contains invalid element symbol "
                f"{elem!r}; expected non-empty strings."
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
    return {
        str(subj): _clean_element_set(str(subj), elems)
        for subj, elems in raw_subj_elems.items()
    }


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
            raise ValueError(
                f"data_generation.subjects['{name}'] must be a dict, "
                f"got {type(spec).__name__}: {spec!r}."
            )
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
        raise ValueError(
            "df_meta missing required 'subject' column for element mapping."
        )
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
    for elems in subj_elem_map.values():
        elem_set.update(elems)
    for elems in meas_elements.values():
        elem_set.update(elems)
    unique_elements = sorted(elem_set)
    if len(unique_elements) > 53:
        raise ValueError(
            f"Found {len(unique_elements)} unique elements, exceeding the "
            "53-element limit required for lossless IEEE-754 float64 "
            "representation of element_bitmask."
        )
    element_index_mapping = {
        elem_name: idx for idx, elem_name in enumerate(unique_elements)
    }

    meas_bitmasks = {
        meas_id: sum(1 << element_index_mapping[elem] for elem in m_elems)
        for meas_id, m_elems in meas_elements.items()
    }
    df_res["element_bitmask"] = df_res["measurement_id"].map(meas_bitmasks)
    return element_index_mapping, len(element_index_mapping)


def _standardize_if_split_present(
    df_res: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Standardize continuous metadata features if split column is valid."""
    if "split" not in df_res.columns or not df_res["split"].notna().any():
        return df_res
    fit_split = str(
        cfg.get("fit_split")
        or (
            cfg.get("preprocessing", {}).get("fit_split")
            if isinstance(cfg.get("preprocessing"), dict)
            else None
        )
        or "train"
    )
    return standardize_metadata_features(
        df_res, config={"fit_split": fit_split}, copy=False
    )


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
        raise ValueError(
            f"df_meta missing required columns for preprocessing: {missing_cols}"
        )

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
    element_index_mapping, num_elements = _compute_element_mappings(
        df_res, cfg
    )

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
    )
    bundle_out = SpectralDataBundle(
        data.ary_intensity, data.ary_energy, df_res
    ).validate()
    return PreprocessResult(bundle=bundle_out, encoding_spec=encoding_spec)
