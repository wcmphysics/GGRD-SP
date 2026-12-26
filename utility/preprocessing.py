"""Preprocessing module for spectral metadata and conditioning features.

Consolidates physical flux and intensity integration, train-split continuous
feature standardization, and canonical scalar categorical index/bitmask mapping.
"""

from typing import Any

import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.contracts import DatasetEncodingSpec, PreprocessResult
from utility.config_io import parse_element_symbol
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


def _extract_film_material_elements(cfg: dict[str, Any]) -> dict[str, set[str]]:
    """Extract material -> element set from film.material_elements."""
    film_cfg = cfg.get("film") if isinstance(cfg.get("film"), dict) else {}
    raw_mat_elems = film_cfg.get("material_elements")
    if not isinstance(raw_mat_elems, dict):
        return {}
    return {
        str(mat): {str(e).strip() for e in elems}
        for mat, elems in raw_mat_elems.items()
        if isinstance(elems, (list, tuple, set))
    }


def _extract_material_element_map(cfg: dict[str, Any]) -> dict[str, set[str]]:
    """Extract material -> element mapping from pipeline configuration."""
    from_film = _extract_film_material_elements(cfg)
    if from_film:
        return from_film
    data_gen = (
        cfg.get("data_generation")
        if isinstance(cfg.get("data_generation"), dict)
        else {}
    )
    raw_mats = data_gen.get("materials")
    if not isinstance(raw_mats, dict):
        return {}
    return {
        str(mat): {parse_element_symbol(r) for r in spec["regions"]}
        for mat, spec in raw_mats.items()
        if isinstance(spec, dict) and isinstance(spec.get("regions"), list)
    }


def _resolve_measurement_elements(
    group: pd.DataFrame,
    has_material: bool,
    mat_elem_map: dict[str, set[str]],
) -> set[str]:
    """Determine element set for one measurement session."""
    mat_val = str(group["material"].iloc[0]) if has_material else ""
    if mat_val and mat_val in mat_elem_map:
        return mat_elem_map[mat_val]
    return {
        parse_element_symbol(r) for r in group["region"].dropna().unique()
    }


def _compute_element_mappings(
    df_res: pd.DataFrame,
    unique_regions: list[str],
    cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, int], int]:
    """Establish global element mapping and scalar measurement bitmask."""
    mat_elem_map = _extract_material_element_map(cfg or {})
    elem_set = {parse_element_symbol(r) for r in unique_regions}
    for elems in mat_elem_map.values():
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

    has_material = "material" in df_res.columns
    meas_bitmasks: dict[Any, int] = {}
    for meas_id, group in df_res.groupby("measurement_id"):
        m_elems = _resolve_measurement_elements(
            group, has_material, mat_elem_map
        )
        meas_bitmasks[meas_id] = sum(
            1 << element_index_mapping[elem]
            for elem in m_elems
            if elem in element_index_mapping
        )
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
    required_cols = ["spectrum_index", "measurement_id", "die", "region", "tool"]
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
    region_index_mapping, num_regions, unique_regions = (
        _compute_region_mappings(df_res)
    )
    element_index_mapping, num_elements = _compute_element_mappings(
        df_res, unique_regions, cfg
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
