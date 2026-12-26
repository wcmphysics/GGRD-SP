"""Dataset classes and regional dataset builders for spectral transfer."""

import warnings
from collections.abc import Sequence
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from schemas.bundle import SpectralDataBundle
from schemas.contracts import DatasetBundle
from utility.patching import calculate_window_points


def _compute_window_starts(n_points: int, window_size: int, stride: int) -> list[int]:
    """Compute right-anchored sliding window start indices without slicing."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if window_size > n_points:
        raise ValueError(
            f"window_size ({window_size}) cannot exceed spectrum length ({n_points})"
        )
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if stride > window_size:
        raise ValueError(
            f"stride ({stride}) cannot exceed window_size ({window_size}) "
            "as it creates reconstruction gaps."
        )
    starts = list(range(0, n_points - window_size + 1, stride))
    last_possible = n_points - window_size
    if starts and starts[-1] < last_possible:
        starts.append(last_possible)
    return starts


def _as_3d_tensor(arr: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert a 2D or 3D array/tensor to a 3D float32 tensor (N, 1, L)."""
    t = torch.as_tensor(arr, dtype=torch.float32)
    return t.unsqueeze(1) if t.dim() == 2 else t


class SpectrumPairDataset(Dataset):
    """PyTorch Dataset yielding paired source and target spectral vectors.

    Parameters
    ----------
    x_data : np.ndarray | torch.Tensor
        Array of source intensities of shape (N_samples, N_points).
    y_data : np.ndarray | torch.Tensor
        Array of target intensities of shape (N_samples, N_points).
    config : dict[str, Any] | None, optional
        Optional configuration dictionary containing 'energy' or 'metadata'.
    energy : np.ndarray | torch.Tensor | None, optional
        Array of binding energies of shape (N_samples, N_points).
    metadata : list[dict[str, Any]] | None, optional
        List of metadata dictionaries per sample.
    """

    def __init__(
        self,
        x_data: np.ndarray | torch.Tensor,
        y_data: np.ndarray | torch.Tensor,
        config: dict[str, Any] | None = None,
        *,
        energy: np.ndarray | torch.Tensor | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> None:
        if len(x_data) != len(y_data):
            raise ValueError(f"Lengths differ: {len(x_data)} vs {len(y_data)}")

        self.x = _as_3d_tensor(x_data)
        self.y = _as_3d_tensor(y_data)
        cfg = config or {}

        energy = energy if energy is not None else cfg.get("energy")
        metadata = metadata if metadata is not None else cfg.get("metadata")

        self.energy = _as_3d_tensor(energy) if energy is not None else None
        self.energy_bounds = (
            torch.stack([self.energy[:, 0, 0], self.energy[:, 0, -1]], dim=-1)
            if self.energy is not None and self.energy.shape[-1] > 0
            else None
        )
        self.metadata = metadata or []

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "x": self.x[idx],
            "y": self.y[idx],
        }
        if self.energy is not None:
            item["energy"] = self.energy[idx]
            if self.energy_bounds is not None:
                item["energy_bounds"] = self.energy_bounds[idx]
        if self.metadata and idx < len(self.metadata):
            item["meta"] = self.metadata[idx]
        return item


class SpectrumPatchDataset(Dataset):
    """PyTorch Dataset yielding paired sliding window spectral patches.

    Stores lightweight index tuples (spectrum_index, start_point, end_point)
    and slices patches on-the-fly during __getitem__ from the underlying
    SpectrumPairDataset without duplicating full arrays.

    Parameters
    ----------
    full_dataset : SpectrumPairDataset
        The full-spectrum paired dataset.
    window_size : int
        Window size in points.
    stride : int
        Stride in points.
    """

    def __init__(
        self, full_dataset: SpectrumPairDataset, window_size: int, stride: int
    ) -> None:
        self.full_dataset = full_dataset
        self.full_datasets: list[SpectrumPairDataset] = [full_dataset]
        self.cum_dataset_sizes: list[int] = [len(full_dataset)]
        self.window_size, self.stride = window_size, stride
        patch_indices: list[tuple[int, int, int]] = []
        max_vals_list: list[float] = []
        meta_list: list[dict[str, Any]] = []
        energy_bounds_list: list[list[float]] = []
        region_energy_bounds_list: list[list[float]] = []

        for idx in range(len(full_dataset)):
            item = full_dataset[idx]
            x_t = item["x"]
            y_t = item["y"]
            start_indices = _compute_window_starts(
                int(x_t.shape[-1]), window_size, stride
            )
            n_win = len(start_indices)

            for s in start_indices:
                patch_indices.append((idx, s, s + window_size))

            scale_ref = float(torch.amax(torch.abs(y_t)).item())
            max_val = max(scale_ref, 1e-12)
            max_vals_list.extend([max_val] * n_win)

            if "meta" in item:
                meta_list.extend([item["meta"]] * n_win)

            e_tensor = item.get("energy")
            if e_tensor is not None:
                e_arr = (
                    e_tensor.cpu().numpy().ravel()
                    if isinstance(e_tensor, torch.Tensor)
                    else np.asarray(e_tensor).ravel()
                )
                reg_b = [float(e_arr[0]), float(e_arr[-1])]
                region_energy_bounds_list.extend([reg_b] * n_win)
                for s in start_indices:
                    end_idx = min(s + window_size - 1, len(e_arr) - 1)
                    energy_bounds_list.append(
                        [float(e_arr[s]), float(e_arr[end_idx])]
                    )
            else:
                region_energy_bounds_list.extend([[0.0, 0.0]] * n_win)
                energy_bounds_list.extend([[0.0, 0.0]] * n_win)

        if not patch_indices:
            raise ValueError("No patches could be extracted from the dataset.")

        self.patch_indices = patch_indices
        self.max_vals = torch.tensor(
            max_vals_list, dtype=torch.float32
        ).view(-1, 1, 1)
        self.meta_list = meta_list
        self.energy_bounds = torch.tensor(
            energy_bounds_list, dtype=torch.float32
        )
        self.region_energy_bounds = torch.tensor(
            region_energy_bounds_list, dtype=torch.float32
        )

    def __len__(self) -> int:
        return len(self.patch_indices)

    def _get_full_spectrum_item(self, global_spec_idx: int) -> dict[str, Any]:
        """Retrieve full spectrum across single or concatenated datasets."""
        if len(self.full_datasets) == 1:
            return self.full_datasets[0][global_spec_idx]
        import bisect

        ds_idx = bisect.bisect_right(self.cum_dataset_sizes, global_spec_idx)
        prev_cum = self.cum_dataset_sizes[ds_idx - 1] if ds_idx > 0 else 0
        local_idx = global_spec_idx - prev_cum
        return self.full_datasets[ds_idx][local_idx]

    @property
    def x(self) -> torch.Tensor:
        """Dynamic stacked view of patches for backwards compatibility."""
        return torch.stack([self[i]["x"] for i in range(len(self))], dim=0)

    @property
    def y(self) -> torch.Tensor:
        """Dynamic stacked view of target patches for compatibility."""
        return torch.stack([self[i]["y"] for i in range(len(self))], dim=0)

    @staticmethod
    def _validate_concatenate_aux_fields(
        datasets: Sequence["SpectrumPatchDataset"],
    ) -> None:
        """Validate consistent metadata and energy presence across datasets."""
        has_meta = [len(d.meta_list) == len(d) for d in datasets]
        if any(has_meta) and not all(has_meta):
            raise ValueError(
                "Cannot concatenate patch datasets where only some carry "
                f"per-patch metadata (has_meta per dataset: {has_meta})."
            )
        has_energy = [
            all(fd.energy is not None for fd in d.full_datasets)
            for d in datasets
        ]
        if any(has_energy) and not all(has_energy):
            raise ValueError(
                "Cannot concatenate patch datasets where only some carry "
                f"energy grids (has_energy per dataset: {has_energy})."
            )

    @classmethod
    def _validate_concatenate_inputs(
        cls,
        datasets: list[Self],
    ) -> tuple[int, int]:
        """Validate shared geometry, metadata, and energy presence."""
        if not datasets:
            raise ValueError("Cannot concatenate an empty list of patch datasets.")
        geometries = {(d.window_size, d.stride) for d in datasets}
        if len(geometries) > 1:
            raise ValueError(
                "Patch datasets must share (window_size, stride) to be "
                f"concatenated, got {sorted(geometries)}."
            )
        cls._validate_concatenate_aux_fields(datasets)
        return geometries.pop()

    @staticmethod
    def _offset_patch_indices(
        datasets: Sequence["SpectrumPatchDataset"],
    ) -> list[tuple[int, int, int]]:
        """Re-index patch (spec_idx, start, end) tuples across merged sets."""
        merged_indices: list[tuple[int, int, int]] = []
        offset = 0
        for d in datasets:
            for spec_idx, s, e in d.patch_indices:
                merged_indices.append((spec_idx + offset, s, e))
            offset += sum(len(fd) for fd in d.full_datasets)
        return merged_indices

    @staticmethod
    def _build_merged_full_dataset(
        full_datasets: list[SpectrumPairDataset],
    ) -> SpectrumPairDataset:
        """Build a combined SpectrumPairDataset when sequence lengths match."""
        lengths = {int(fd.x.shape[-1]) for fd in full_datasets}
        if len(lengths) != 1:
            return full_datasets[0]
        merged_x = torch.cat([fd.x for fd in full_datasets], dim=0)
        merged_y = torch.cat([fd.y for fd in full_datasets], dim=0)
        has_all_e = all(fd.energy is not None for fd in full_datasets)
        merged_e = (
            torch.cat(
                [fd.energy for fd in full_datasets if fd.energy is not None],
                dim=0,
            )
            if has_all_e
            else None
        )
        merged_m = [m for fd in full_datasets for m in fd.metadata]
        return SpectrumPairDataset(
            merged_x, merged_y, energy=merged_e, metadata=merged_m
        )

    @classmethod
    def concatenate(
        cls, datasets: list[Self]
    ) -> Self:
        """Merge patch datasets that share one window size and stride."""
        window_size, stride = cls._validate_concatenate_inputs(datasets)
        merged = cls.__new__(cls)
        merged.window_size = window_size
        merged.stride = stride

        merged.full_datasets = [
            fd for d in datasets for fd in d.full_datasets
        ]
        cum_sizes: list[int] = []
        total = 0
        for fd in merged.full_datasets:
            total += len(fd)
            cum_sizes.append(total)
        merged.cum_dataset_sizes = cum_sizes
        merged.full_dataset = cls._build_merged_full_dataset(merged.full_datasets)

        merged.patch_indices = cls._offset_patch_indices(datasets)
        merged.max_vals = torch.cat([d.max_vals for d in datasets], dim=0)
        merged.energy_bounds = torch.cat(
            [d.energy_bounds for d in datasets], dim=0
        )
        merged.region_energy_bounds = torch.cat(
            [d.region_energy_bounds for d in datasets], dim=0
        )
        merged.meta_list = [m for d in datasets for m in d.meta_list]
        return merged

    def __getitem__(self, idx: int) -> dict[str, Any]:
        spec_idx, s, e = self.patch_indices[idx]
        item = self._get_full_spectrum_item(spec_idx)
        ret: dict[str, Any] = {
            "x": item["x"][..., s:e],
            "y": item["y"][..., s:e],
            "max_val": self.max_vals[idx],
            "energy_bounds": self.energy_bounds[idx],
            "region_energy_bounds": self.region_energy_bounds[idx],
        }
        if item.get("energy") is not None:
            ret["energy"] = item["energy"][..., s:e]
        if self.meta_list and idx < len(self.meta_list):
            ret["meta"] = self.meta_list[idx]
        return ret


def default_spectrum_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate function stacking tensors and safely keeping metadata
    lists.
    """
    if not batch:
        return {}

    def _collate_key(val: Any, key: str) -> Any:
        if isinstance(val, torch.Tensor):
            return torch.stack([b[key] for b in batch])
        if isinstance(val, np.ndarray):
            return torch.from_numpy(np.stack([b[key] for b in batch]))
        return [b.get(key) for b in batch]

    return {k: _collate_key(v, k) for k, v in batch[0].items()}


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: dict[str, Any] | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for training and validation datasets.

    Parameters
    ----------
    train_dataset : Dataset
        Training dataset.
    val_dataset : Dataset
        Validation dataset.
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'batch_size' (int): Batch size (default 16).
        - 'shuffle_train' (bool): Shuffle train set (default True).
        - 'num_workers' (int): Worker processes (default 0).
        - 'collate_fn' (Callable | None): Custom collate function.

    Returns
    -------
    tuple[DataLoader, DataLoader]
        (train_loader, val_loader)
    """
    cfg = config or {}
    loader_kwargs = {
        "batch_size": int(cfg.get("batch_size", 16)),
        "num_workers": int(cfg.get("num_workers", 0)),
        "collate_fn": cfg.get("collate_fn", default_spectrum_collate),
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=bool(cfg.get("shuffle_train", True)),
        **loader_kwargs,
    )
    return train_loader, DataLoader(val_dataset, shuffle=False, **loader_kwargs)


def _build_split_dataset_bundle(
    df_subset: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    use_sw: bool,
    sw_cfg: dict[str, Any],
) -> DatasetBundle:
    """Slice train/val/test rows and construct paired or patch datasets."""

    def _slice_rows(arr: np.ndarray, indices: np.ndarray) -> np.ndarray:
        if len(indices) > 0:
            return arr[indices]
        return np.empty((0, arr.shape[1]), dtype=np.float32)

    def _make_pair_ds(split_name: str) -> SpectrumPairDataset:
        df_split = df_subset[df_subset["split"] == split_name]
        x_idx = df_split["spectrum_index"].astype(int).to_numpy()
        y_idx = df_split["target_spectrum_index"].astype(int).to_numpy()
        return SpectrumPairDataset(
            _slice_rows(ary_intensity, x_idx),
            _slice_rows(ary_intensity, y_idx),
            energy=_slice_rows(ary_energy, x_idx),
            metadata=df_split.to_dict(orient="records"),
        )

    dataset_train_full = _make_pair_ds("train")
    dataset_val_full = _make_pair_ds("val")
    dataset_test_full = _make_pair_ds("test")

    full_spectrum_length = (
        int(dataset_train_full[0]["x"].shape[-1])
        if len(dataset_train_full) > 0
        else ary_intensity.shape[1]
    )

    if use_sw and len(dataset_train_full) > 0:
        sample_energy_tensor = dataset_train_full[0].get("energy")
        energy_grid = (
            sample_energy_tensor.cpu().numpy().ravel()
            if sample_energy_tensor is not None
            else np.linspace(0.0, 10.0, full_spectrum_length)
        )
        w_pts, s_pts = calculate_window_points(energy_grid, config=sw_cfg)
        window_size_points = min(full_spectrum_length, max(3, w_pts))
        sliding_stride_points = max(1, min(window_size_points, s_pts))
        dataset_train: Dataset = SpectrumPatchDataset(
            dataset_train_full,
            window_size=window_size_points,
            stride=sliding_stride_points,
        )
    else:
        window_size_points = sliding_stride_points = full_spectrum_length
        dataset_train = dataset_train_full

    return DatasetBundle(
        dataset_train=dataset_train,
        dataset_val=dataset_val_full,
        dataset_test=dataset_test_full,
        dataset_train_full=dataset_train_full,
        window_size_points=window_size_points,
        sliding_stride_points=sliding_stride_points,
        full_spectrum_length=full_spectrum_length,
    )


def _build_paired_tool_mask(
    df_meta: pd.DataFrame,
    source_tool: Any,
    target_tool: Any,
    *,
    filter_target_tool: bool = True,
) -> pd.Series:
    """Return boolean mask of paired source rows matching tool filters."""
    mask = df_meta["target_measurement_id"].notna()
    if source_tool is not None:
        mask = mask & (df_meta["tool"] == str(source_tool))
    if filter_target_tool and target_tool is not None:
        mask = mask & (df_meta["target_tool"] == str(target_tool))
    return mask


def _resolve_active_regions(
    df_meta: pd.DataFrame,
    paired_mask: pd.Series,
    configured_regions: list[str] | None,
    source_tool: Any,
    target_tool: Any,
) -> list[str]:
    """Resolve non-empty region list from config or paired df_meta rows."""
    regions = (
        configured_regions
        if configured_regions is not None
        else sorted(df_meta[paired_mask]["region"].dropna().unique().tolist())
    )
    if not regions:
        raise ValueError(
            f"No valid spectral regions found in df_meta for "
            f"{source_tool=}, {target_tool=}."
        )
    return regions


def _warn_unified_window_spans(
    df_paired: pd.DataFrame,
    ary_energy: np.ndarray,
    regions: list[str],
    w_pts: int,
    stacklevel: int = 3,
) -> None:
    """Warn with per-region physical eV spans of a fixed point window."""
    if df_paired.empty:
        return
    first_region = str(df_paired["region"].iloc[0])
    spans: dict[str, str] = {}
    for reg in regions:
        reg_rows = df_paired[df_paired["region"] == reg]
        if not reg_rows.empty:
            reg_e = ary_energy[int(reg_rows["spectrum_index"].iloc[0])]
            end_idx = min(w_pts - 1, len(reg_e) - 1)
            spans[reg] = f"{abs(float(reg_e[end_idx] - reg_e[0])):.2f} eV"
    warnings.warn(
        f"Sliding window in unified dataset: point conversion derived from "
        f"first region '{first_region}'. Physical eV span under {w_pts} "
        f"points across regions: {spans}.",
        UserWarning,
        stacklevel=stacklevel,
    )


def _extract_region_override(
    region_configs: dict[str, Any], region: str
) -> dict[str, Any]:
    """Validate and copy a per-region override dictionary."""
    raw_ov = region_configs.get(region)
    if raw_ov is not None and not isinstance(raw_ov, dict):
        raise TypeError(
            f"region_configs[{region!r}] must be a dict or None, "
            f"got {type(raw_ov).__name__}."
        )
    return dict(raw_ov or {})


def create_regional_datasets(
    df_meta: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    config: dict[str, Any] | None = None,
) -> dict[str, DatasetBundle]:
    """Create regional datasets partitioned by train, val, and test splits."""
    cfg = config or {}
    source_tool = cfg.get("source_tool")
    target_tool = cfg.get("target_tool")
    default_use_sw = bool(cfg.get("use_sliding_window", False))
    raw_reg_cfgs = cfg.get("region_configs")
    region_configs = raw_reg_cfgs if isinstance(raw_reg_cfgs, dict) else {}

    # Resolve active regions and dispatch unified layout when enabled.
    discovery_mask = _build_paired_tool_mask(
        df_meta, source_tool, target_tool, filter_target_tool=False
    )
    regions = _resolve_active_regions(
        df_meta, discovery_mask, cfg.get("regions"), source_tool, target_tool
    )
    if bool(cfg.get("unified_model", False)):
        return {
            "all": _create_unified_dataset_impl(
                df_meta, ary_intensity, ary_energy, cfg, warn_stacklevel=4
            )
        }

    if "region_index" not in df_meta.columns:
        unique_regs = sorted(df_meta["region"].dropna().astype(str).unique())
        df_meta = df_meta.copy()
        df_meta["region_index"] = df_meta["region"].map(
            {r: i for i, r in enumerate(unique_regs)}
        )

    # Build train/val/test dataset bundles independently per region.
    base_mask = _build_paired_tool_mask(df_meta, source_tool, target_tool)
    regional_datasets: dict[str, DatasetBundle] = {}
    for region in regions:
        df_region = df_meta[base_mask & (df_meta["region"] == region)]
        if df_region.empty:
            continue
        reg_ov = _extract_region_override(region_configs, region)
        use_sw = bool(reg_ov.get("use_sliding_window", default_use_sw))
        sw_cfg = {
            "window_size_ev": reg_ov.get(
                "window_size_ev", cfg.get("window_size_ev", 6.0)
            ),
            "sliding_stride_ev": reg_ov.get(
                "sliding_stride_ev", cfg.get("sliding_stride_ev", 2.0)
            ),
            "window_size": reg_ov.get("window_size", cfg.get("window_size")),
            "stride": reg_ov.get("stride", cfg.get("stride")),
        }
        regional_datasets[region] = _build_split_dataset_bundle(
            df_region, ary_intensity, ary_energy, use_sw, sw_cfg
        )
    return regional_datasets


def _create_unified_dataset_impl(
    df_meta: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    cfg: dict[str, Any],
    *,
    warn_stacklevel: int = 4,
) -> DatasetBundle:
    """Internal unified dataset builder supporting caller stacklevel."""
    source_tool = cfg.get("source_tool")
    target_tool = cfg.get("target_tool")
    use_sw = bool(cfg.get("use_sliding_window", False))

    # Filter paired multi-region records and attach canonical region_index.
    paired_mask = _build_paired_tool_mask(df_meta, source_tool, target_tool)
    regions = _resolve_active_regions(
        df_meta, paired_mask, cfg.get("regions"), source_tool, target_tool
    )
    region_index_mapping = cfg.get("region_index_mapping") or {
        r: i for i, r in enumerate(regions)
    }
    df_paired = df_meta[paired_mask & df_meta["region"].isin(regions)].copy()
    mapped_idx = df_paired["region"].map(region_index_mapping)
    if "region_index" not in df_paired.columns:
        df_paired["region_index"] = mapped_idx
    else:
        df_paired["region_index"] = (
            df_paired["region_index"].fillna(mapped_idx).astype(int)
        )

    # Slice unified dataset bundle and report physical eV spans when SW is on.
    sw_cfg = {
        "window_size_ev": cfg.get(
            "unified_window_size_ev", cfg.get("window_size_ev", 6.0)
        ),
        "sliding_stride_ev": cfg.get(
            "unified_window_stride_ev", cfg.get("sliding_stride_ev", 2.0)
        ),
        "window_size": cfg.get("window_size"),
        "stride": cfg.get("stride"),
    }
    bundle = _build_split_dataset_bundle(
        df_paired, ary_intensity, ary_energy, use_sw, sw_cfg
    )
    if use_sw:
        _warn_unified_window_spans(
            df_paired,
            ary_energy,
            regions,
            bundle.window_size_points,
            stacklevel=warn_stacklevel,
        )
    return DatasetBundle(
        dataset_train=bundle.dataset_train,
        dataset_val=bundle.dataset_val,
        dataset_test=bundle.dataset_test,
        dataset_train_full=bundle.dataset_train_full,
        window_size_points=bundle.window_size_points,
        sliding_stride_points=bundle.sliding_stride_points,
        full_spectrum_length=bundle.full_spectrum_length,
        regions=tuple(regions),
        region_index_mapping=dict(region_index_mapping),
    )


def create_unified_dataset(
    df_meta: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    config: dict[str, Any] | None = None,
) -> DatasetBundle:
    """Create a unified multi-region dataset partitioned by train/val/test."""
    return _create_unified_dataset_impl(
        df_meta, ary_intensity, ary_energy, config or {}, warn_stacklevel=4
    )


def _require_shared_region_value(
    bundles: list[DatasetBundle], field_name: str
) -> int:
    """Validate that all regional bundles share one scalar geometry value."""
    values = [int(getattr(b, field_name)) for b in bundles]
    if len(set(values)) > 1:
        raise ValueError(
            f"Regional bundles must share {field_name} for unified merging, "
            f"got {values}."
        )
    return values[0]


def _validate_pair_merge_compat(
    present: list[SpectrumPairDataset],
) -> bool:
    """Validate sequence length and energy presence; return all_have_energy."""
    lengths = {int(ds.x.shape[-1]) for ds in present}
    if len(lengths) > 1:
        raise ValueError(
            "SpectrumPairDatasets must share sequence length to merge, "
            f"got {sorted(lengths)}."
        )
    has_energy = [ds.energy is not None for ds in present]
    if any(has_energy) and not all(has_energy):
        raise ValueError(
            "Cannot merge SpectrumPairDatasets where only some carry energy "
            f"grids (has_energy={has_energy})."
        )
    return all(has_energy)


def _concat_present_pair_datasets(
    present: list[SpectrumPairDataset], all_have_energy: bool
) -> SpectrumPairDataset:
    """Concatenate validated non-empty SpectrumPairDatasets."""
    merged_x = torch.cat([ds.x for ds in present], dim=0)
    merged_y = torch.cat([ds.y for ds in present], dim=0)
    merged_e = (
        torch.cat([ds.energy for ds in present if ds.energy is not None], dim=0)
        if all_have_energy
        else None
    )
    merged_meta: list[dict[str, Any]] = []
    for ds in present:
        merged_meta.extend(ds.metadata)
    return SpectrumPairDataset(
        merged_x, merged_y, energy=merged_e, metadata=merged_meta
    )


def _merge_pair_datasets(
    datasets: list[SpectrumPairDataset | None],
) -> SpectrumPairDataset | None:
    """Concatenate compatible SpectrumPairDatasets across regions."""
    present = [ds for ds in datasets if ds is not None and len(ds) > 0]
    if not present:
        return None
    if len(present) == 1:
        return present[0]
    all_have_energy = _validate_pair_merge_compat(present)
    return _concat_present_pair_datasets(present, all_have_energy)


def _merge_regional_train_patches(
    bundles: list[DatasetBundle],
) -> tuple[Any, int, int]:
    """Merge regional train datasets using patch concatenation when SW is on."""
    train_sets = [b.dataset_train for b in bundles]
    is_patch = [isinstance(ds, SpectrumPatchDataset) for ds in train_sets]
    if any(is_patch) and not all(is_patch):
        raise ValueError(
            "Cannot merge mixed sliding-window and full-spectrum train "
            f"datasets (is_patch={is_patch})."
        )
    if all(is_patch):
        patch_sets = [
            ds for ds in train_sets if isinstance(ds, SpectrumPatchDataset)
        ]
        merged_patch = SpectrumPatchDataset.concatenate(patch_sets)
        return merged_patch, merged_patch.window_size, merged_patch.stride
    pair_sets = [
        ds if isinstance(ds, SpectrumPairDataset) else None for ds in train_sets
    ]
    merged_train = _merge_pair_datasets(pair_sets)
    if merged_train is None:
        raise ValueError("Cannot merge regional bundles with empty train sets.")
    w_pts = _require_shared_region_value(bundles, "window_size_points")
    s_pts = _require_shared_region_value(bundles, "sliding_stride_points")
    return merged_train, w_pts, s_pts


def combine_regional_bundles(
    regional_datasets: dict[str, DatasetBundle],
) -> DatasetBundle:
    """Combine regional DatasetBundles into a single unified DatasetBundle."""
    if not regional_datasets:
        raise ValueError("Cannot combine an empty regional_datasets dict.")
    if "all" in regional_datasets:
        return regional_datasets["all"]

    regions = tuple(sorted(regional_datasets.keys()))
    bundles = [regional_datasets[r] for r in regions]
    if len(bundles) == 1:
        b = bundles[0]
        return DatasetBundle(
            dataset_train=b.dataset_train,
            dataset_val=b.dataset_val,
            dataset_test=b.dataset_test,
            dataset_train_full=b.dataset_train_full,
            window_size_points=b.window_size_points,
            sliding_stride_points=b.sliding_stride_points,
            full_spectrum_length=b.full_spectrum_length,
            regions=regions,
            region_index_mapping=b.region_index_mapping,
        )

    merged_train, w_pts, s_pts = _merge_regional_train_patches(bundles)
    merged_train_full = _merge_pair_datasets(
        [b.dataset_train_full for b in bundles]
    )
    merged_val = _merge_pair_datasets([b.dataset_val for b in bundles])
    merged_test = _merge_pair_datasets([b.dataset_test for b in bundles])
    full_len = _require_shared_region_value(bundles, "full_spectrum_length")
    return DatasetBundle(
        dataset_train=merged_train,
        dataset_val=merged_val,
        dataset_test=merged_test,
        dataset_train_full=(
            merged_train_full if merged_train_full is not None else merged_train
        ),
        window_size_points=w_pts,
        sliding_stride_points=s_pts,
        full_spectrum_length=full_len,
        regions=regions,
    )


def _build_target_row_lookup(df_target: pd.DataFrame) -> dict[int, int]:
    """Map target spectrum_index values to row positions in ary_intensity."""
    if "spectrum_index" not in df_target.columns:
        return {idx: idx for idx in range(len(df_target))}
    return {
        int(spec_idx): row_pos
        for row_pos, spec_idx in enumerate(df_target["spectrum_index"])
    }


def _make_bundle_pair_dataset(
    df_subset: pd.DataFrame,
    bundle_x: SpectralDataBundle,
    bundle_y: SpectralDataBundle,
    target_lookup: dict[int, int],
) -> SpectrumPairDataset | None:
    """Construct a full-spectrum SpectrumPairDataset from paired bundles."""
    if df_subset.empty:
        return None
    x_rows = df_subset["spectrum_index"].astype(int).to_numpy()
    tgt_spec_ids = df_subset["target_spectrum_index"].astype(int).to_numpy()
    y_rows = np.array([target_lookup[sid] for sid in tgt_spec_ids], dtype=int)
    return SpectrumPairDataset(
        bundle_x.ary_intensity[x_rows],
        bundle_y.ary_intensity[y_rows],
        energy=bundle_x.ary_energy[x_rows],
        metadata=df_subset.to_dict(orient="records"),
    )


def build_pair_datasets_for_split_column(
    bundle_x: SpectralDataBundle,
    bundle_y: SpectralDataBundle,
    split_col: str,
    *,
    unified_model: bool = True,
) -> dict[str, DatasetBundle]:
    """Build DatasetBundles pairing bundle_x to bundle_y by split_col."""
    df_x = bundle_x.df_meta
    if split_col not in df_x.columns:
        raise KeyError(
            f"bundle_x.df_meta is missing split column {split_col!r}."
        )
    valid_mask = (
        df_x[split_col].isin(["train", "val", "test"])
        & df_x["target_spectrum_index"].notna()
    )
    df_active = df_x[valid_mask].copy()
    if df_active.empty:
        raise ValueError(
            f"No paired rows found with {split_col!r} in "
            "['train', 'val', 'test']."
        )

    target_lookup = _build_target_row_lookup(bundle_y.df_meta)
    groups = (
        [("all", df_active)]
        if unified_model
        else sorted(df_active.groupby("region"), key=lambda item: str(item[0]))
    )
    bundles: dict[str, DatasetBundle] = {}
    for key, df_group in groups:
        key_str = str(key)
        ds_train = _make_bundle_pair_dataset(
            df_group[df_group[split_col] == "train"],
            bundle_x,
            bundle_y,
            target_lookup,
        )
        if ds_train is None or len(ds_train) == 0:
            raise ValueError(
                f"Dataset group {key_str!r} has 0 training samples "
                f"({split_col} == 'train')."
            )
        ds_val = _make_bundle_pair_dataset(
            df_group[df_group[split_col] == "val"],
            bundle_x,
            bundle_y,
            target_lookup,
        )
        ds_test = _make_bundle_pair_dataset(
            df_group[df_group[split_col] == "test"],
            bundle_x,
            bundle_y,
            target_lookup,
        )
        seq_len = int(ds_train.x.shape[-1])
        regions = (
            tuple(sorted(df_group["region"].dropna().astype(str).unique()))
            if "region" in df_group.columns
            else ()
        )
        bundles[key_str] = DatasetBundle(
            dataset_train=ds_train,
            dataset_val=ds_val,
            dataset_test=ds_test,
            dataset_train_full=ds_train,
            window_size_points=seq_len,
            sliding_stride_points=seq_len,
            full_spectrum_length=seq_len,
            regions=regions,
        )
    return bundles


__all__ = [
    "SpectrumPairDataset",
    "SpectrumPatchDataset",
    "build_pair_datasets_for_split_column",
    "combine_regional_bundles",
    "default_spectrum_collate",
    "create_dataloaders",
    "create_regional_datasets",
    "create_unified_dataset",
]
