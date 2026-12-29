"""Dataset classes and regional dataset builders for spectral transfer."""

import bisect
import math
import warnings
from collections.abc import Iterator, Sequence
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from schemas.bundle import SpectralDataBundle, resolve_row_valid_lengths
from schemas.contracts import DatasetBundle
from utility.patching import (
    calculate_window_points,
    compute_window_overlap_counts,
)
from utility.seeding import make_torch_generator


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


class MultiLengthSpectrumPairDataset(Dataset):
    """Dataset holding dense SpectrumPairDataset buckets keyed by length L_k.

    Preserves zero-NaN, zero-padding storage across heterogeneous regional
    spectrum lengths while supporting index access and length-bucketed batching.
    """

    def __init__(self, buckets: Sequence[SpectrumPairDataset]) -> None:
        non_empty = [b for b in buckets if len(b) > 0]
        if not non_empty:
            raise ValueError(
                "MultiLengthSpectrumPairDataset requires at least one "
                "non-empty SpectrumPairDataset bucket."
            )
        grouped: dict[int, list[SpectrumPairDataset]] = {}
        for ds in non_empty:
            grouped.setdefault(int(ds.x.shape[-1]), []).append(ds)

        merged_buckets: list[SpectrumPairDataset] = []
        lengths: list[int] = []
        for seq_len in sorted(grouped):
            parts = grouped[seq_len]
            if len(parts) == 1:
                merged_buckets.append(parts[0])
            else:
                all_have_e = _validate_pair_merge_compat(parts)
                merged_buckets.append(
                    _concat_present_pair_datasets(parts, all_have_e)
                )
            lengths.append(seq_len)

        has_energy = [ds.energy is not None for ds in merged_buckets]
        if any(has_energy) and not all(has_energy):
            raise ValueError(
                "MultiLengthSpectrumPairDataset cannot mix buckets with and "
                f"without energy grids (has_energy={has_energy})."
            )
        self.buckets: tuple[SpectrumPairDataset, ...] = tuple(merged_buckets)
        self.bucket_lengths: tuple[int, ...] = tuple(lengths)
        self.min_length: int = lengths[0]
        self.max_length: int = lengths[-1]

        cum_sizes: list[int] = []
        metadata: list[dict[str, Any]] = []
        total = 0
        for ds in self.buckets:
            total += len(ds)
            cum_sizes.append(total)
            metadata.extend(ds.metadata)
        self.cum_sizes: list[int] = cum_sizes
        self.metadata: list[dict[str, Any]] = metadata

    def __len__(self) -> int:
        return self.cum_sizes[-1]

    def bucket_index_ranges(self) -> list[tuple[int, int]]:
        """Return contiguous (start, stop) global index ranges per bucket."""
        ranges: list[tuple[int, int]] = []
        prev = 0
        for cum in self.cum_sizes:
            ranges.append((prev, cum))
            prev = cum
        return ranges

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(
                f"Index {idx} out of range for dataset of length {len(self)}."
            )
        b_idx = bisect.bisect_right(self.cum_sizes, idx)
        prev = self.cum_sizes[b_idx - 1] if b_idx > 0 else 0
        return self.buckets[b_idx][idx - prev]


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Yield pure single-length mini-batches across contiguous index buckets."""

    def __init__(
        self,
        bucket_ranges: Sequence[tuple[int, int]],
        batch_size: int,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ) -> None:
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError(
                f"batch_size must be a positive integer, got {batch_size!r}."
            )
        self.bucket_ranges = [(int(s), int(e)) for s, e in bucket_ranges if e > s]
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.generator = generator

    def __iter__(self) -> Iterator[list[int]]:
        batches: list[list[int]] = []
        for start, stop in self.bucket_ranges:
            indices = list(range(start, stop))
            if self.shuffle:
                perm = torch.randperm(
                    len(indices), generator=self.generator
                ).tolist()
                indices = [indices[p] for p in perm]
            for pos in range(0, len(indices), self.batch_size):
                batches.append(indices[pos : pos + self.batch_size])
        if self.shuffle and len(batches) > 1:
            order = torch.randperm(
                len(batches), generator=self.generator
            ).tolist()
            batches = [batches[i] for i in order]
        yield from batches

    def __len__(self) -> int:
        return sum(
            math.ceil((stop - start) / self.batch_size)
            for start, stop in self.bucket_ranges
        )


def _iter_source_pair_datasets(
    full_dataset: SpectrumPairDataset | MultiLengthSpectrumPairDataset,
) -> list[SpectrumPairDataset]:
    """Flatten a single- or multi-length pair dataset into dense buckets."""
    if isinstance(full_dataset, MultiLengthSpectrumPairDataset):
        return list(full_dataset.buckets)
    return [full_dataset]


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
        self,
        full_dataset: SpectrumPairDataset | MultiLengthSpectrumPairDataset,
        window_size: int,
        stride: int,
    ) -> None:
        source_datasets = _iter_source_pair_datasets(full_dataset)
        self.full_datasets: list[SpectrumPairDataset] = source_datasets
        self.full_dataset = source_datasets[0]
        cum_sizes: list[int] = []
        running = 0
        for fd in source_datasets:
            running += len(fd)
            cum_sizes.append(running)
        self.cum_dataset_sizes: list[int] = cum_sizes
        self.window_size, self.stride = window_size, stride
        patch_indices: list[tuple[int, int, int]] = []
        max_vals_list: list[float] = []
        meta_list: list[dict[str, Any]] = []
        energy_bounds_list: list[list[float]] = []
        region_energy_bounds_list: list[list[float]] = []
        raw_weights_list: list[np.ndarray] = []
        spec_lengths_list: list[int] = []

        for idx in range(running):
            item = self._get_full_spectrum_item(idx)
            x_t = item["x"]
            y_t = item["y"]
            spec_len = int(x_t.shape[-1])
            start_indices = _compute_window_starts(
                spec_len, window_size, stride
            )
            n_win = len(start_indices)
            counts = compute_window_overlap_counts(
                spec_len, start_indices, window_size
            )

            for s in start_indices:
                patch_indices.append((idx, s, s + window_size))
                raw_weights_list.append(
                    1.0 / (float(spec_len) * counts[s : s + window_size])
                )
                spec_lengths_list.append(spec_len)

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
        self.num_source_spectra = running
        self.context_halo = 0
        self.spectrum_lengths = torch.tensor(
            spec_lengths_list, dtype=torch.long
        )
        self._raw_point_weights = torch.as_tensor(
            np.stack(raw_weights_list, axis=0), dtype=torch.float32
        ).unsqueeze(1)
        scale = float(len(patch_indices)) / float(max(running, 1))
        self.point_weights = self._raw_point_weights * scale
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

    def set_context_halo(self, halo: int) -> None:
        """Configure true-context halo points fetched per patch side."""
        if isinstance(halo, bool) or not isinstance(halo, int) or halo < 0:
            raise ValueError(
                f"context_halo must be a non-negative integer, got {halo!r}."
            )
        self.context_halo = halo

    def _get_full_spectrum_item(self, global_spec_idx: int) -> dict[str, Any]:
        """Retrieve full spectrum across single or concatenated datasets."""
        if len(self.full_datasets) == 1:
            return self.full_datasets[0][global_spec_idx]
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
        merged.num_source_spectra = sum(
            d.num_source_spectra for d in datasets
        )
        merged.context_halo = datasets[0].context_halo
        merged.spectrum_lengths = torch.cat(
            [d.spectrum_lengths for d in datasets], dim=0
        )
        merged._raw_point_weights = torch.cat(
            [d._raw_point_weights for d in datasets], dim=0
        )
        scale = float(len(merged.patch_indices)) / float(
            max(merged.num_source_spectra, 1)
        )
        merged.point_weights = merged._raw_point_weights * scale
        merged.max_vals = torch.cat([d.max_vals for d in datasets], dim=0)
        merged.energy_bounds = torch.cat(
            [d.energy_bounds for d in datasets], dim=0
        )
        merged.region_energy_bounds = torch.cat(
            [d.region_energy_bounds for d in datasets], dim=0
        )
        merged.meta_list = [m for d in datasets for m in d.meta_list]
        return merged

    def _slice_with_halo(
        self,
        tensor: torch.Tensor,
        start: int,
        end: int,
        halo: int,
    ) -> torch.Tensor:
        """Slice tensor with clamped halo neighbors on both ends."""
        seq_len = int(tensor.shape[-1])
        idx = torch.arange(
            start - halo, end + halo, dtype=torch.long, device=tensor.device
        ).clamp(0, seq_len - 1)
        return tensor[..., idx]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        spec_idx, s, e = self.patch_indices[idx]
        item = self._get_full_spectrum_item(spec_idx)
        halo = self.context_halo
        x_slice = (
            self._slice_with_halo(item["x"], s, e, halo)
            if halo > 0
            else item["x"][..., s:e]
        )
        ret: dict[str, Any] = {
            "x": x_slice,
            "y": item["y"][..., s:e],
            "max_val": self.max_vals[idx],
            "point_weights": self.point_weights[idx],
            "energy_bounds": self.energy_bounds[idx],
            "region_energy_bounds": self.region_energy_bounds[idx],
        }
        if halo > 0:
            spec_len = int(item["x"].shape[-1])
            ret["halo_bounds"] = torch.tensor(
                [halo - s, halo + (spec_len - 1) - s], dtype=torch.long
            )
        if item.get("energy") is not None:
            ret["energy"] = (
                self._slice_with_halo(item["energy"], s, e, halo)
                if halo > 0
                else item["energy"][..., s:e]
            )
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


def _make_single_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    collate_fn: Any,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Create a DataLoader using LengthBucketBatchSampler for multi-length."""
    if isinstance(dataset, MultiLengthSpectrumPairDataset):
        sampler = LengthBucketBatchSampler(
            dataset.bucket_index_ranges(),
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
        )
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=generator,
    )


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
    batch_size = int(cfg.get("batch_size", 16))
    num_workers = int(cfg.get("num_workers", 0))
    collate_fn = cfg.get("collate_fn", default_spectrum_collate)
    generator = make_torch_generator(cfg.get("seed"))
    train_loader = _make_single_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=bool(cfg.get("shuffle_train", True)),
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=generator,
    )
    val_loader = _make_single_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader


def _build_bucketed_pair_dataset(
    df_subset: pd.DataFrame,
    x_intensity: np.ndarray,
    y_intensity: np.ndarray,
    x_energy: np.ndarray,
    x_rows: np.ndarray,
    y_rows: np.ndarray,
) -> SpectrumPairDataset | MultiLengthSpectrumPairDataset:
    """Build a dense single- or multi-length pair dataset without padding."""
    row_lengths = resolve_row_valid_lengths(df_subset, x_intensity, x_rows)
    unique_lengths = [int(v) for v in np.unique(row_lengths)]
    if len(unique_lengths) == 1:
        seq_len = unique_lengths[0]
        return SpectrumPairDataset(
            x_intensity[x_rows, :seq_len],
            y_intensity[y_rows, :seq_len],
            energy=x_energy[x_rows, :seq_len],
            metadata=df_subset.to_dict(orient="records"),
        )
    buckets = [
        SpectrumPairDataset(
            x_intensity[x_rows[pos], :seq_len],
            y_intensity[y_rows[pos], :seq_len],
            energy=x_energy[x_rows[pos], :seq_len],
            metadata=df_subset.iloc[pos].to_dict(orient="records"),
        )
        for seq_len in unique_lengths
        for pos in (np.flatnonzero(row_lengths == seq_len),)
    ]
    return MultiLengthSpectrumPairDataset(buckets)


def _build_pair_dataset_from_indices(
    df_split: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    x_idx: np.ndarray,
    y_idx: np.ndarray,
) -> SpectrumPairDataset | MultiLengthSpectrumPairDataset:
    """Build dense single- or multi-length pair dataset without padding."""
    if len(x_idx) == 0:
        return SpectrumPairDataset(
            np.empty((0, ary_intensity.shape[1]), dtype=np.float32),
            np.empty((0, ary_intensity.shape[1]), dtype=np.float32),
            energy=np.empty((0, ary_energy.shape[1]), dtype=np.float32),
            metadata=[],
        )
    return _build_bucketed_pair_dataset(
        df_split, ary_intensity, ary_intensity, ary_energy, x_idx, y_idx
    )


def _collect_split_lengths(
    datasets: Sequence[Any], fallback_len: int
) -> tuple[int, ...]:
    """Return sorted distinct sequence lengths across all non-empty splits."""
    lengths: set[int] = set()
    for dataset in datasets:
        if isinstance(dataset, MultiLengthSpectrumPairDataset):
            lengths.update(dataset.bucket_lengths)
        elif isinstance(dataset, SpectrumPairDataset) and len(dataset) > 0:
            lengths.add(int(dataset.x.shape[-1]))
    return tuple(sorted(lengths)) if lengths else (int(fallback_len),)


def _build_split_dataset_bundle(
    df_subset: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    use_sw: bool,
    sw_cfg: dict[str, Any],
) -> DatasetBundle:
    """Slice train/val/test rows and construct paired or patch datasets."""

    def _make_pair_ds(
        split_name: str,
    ) -> SpectrumPairDataset | MultiLengthSpectrumPairDataset:
        df_split = df_subset[df_subset["split"] == split_name]
        x_idx = df_split["spectrum_index"].astype(int).to_numpy()
        y_idx = df_split["target_spectrum_index"].astype(int).to_numpy()
        return _build_pair_dataset_from_indices(
            df_split, ary_intensity, ary_energy, x_idx, y_idx
        )

    dataset_train_full = _make_pair_ds("train")
    dataset_val_full = _make_pair_ds("val")
    dataset_test_full = _make_pair_ds("test")

    spectrum_lengths = _collect_split_lengths(
        (dataset_train_full, dataset_val_full, dataset_test_full),
        ary_intensity.shape[1],
    )
    full_spectrum_length = min(spectrum_lengths)

    if use_sw and len(dataset_train_full) > 0:
        first_bucket = (
            dataset_train_full.buckets[0]
            if isinstance(dataset_train_full, MultiLengthSpectrumPairDataset)
            else dataset_train_full
        )
        sample_energy_tensor = first_bucket[0].get("energy")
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
        spectrum_lengths=spectrum_lengths,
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
    """Resolve non-empty region list preserving first-appearance order."""
    if configured_regions is not None:
        regions = list(configured_regions)
    else:
        raw_regs = df_meta.loc[paired_mask, "region"].dropna().tolist()
        regions = list(dict.fromkeys(str(r) for r in raw_regs))
    if not regions:
        raise ValueError(
            f"No valid spectral regions found in df_meta for "
            f"{source_tool=}, {target_tool=}."
        )
    return regions


def _filter_regions_with_train_rows(
    df_paired: pd.DataFrame,
    regions: list[str],
    split_col: str = "split",
) -> list[str]:
    """Return regions having >= 1 row in train split (preserving order)."""
    if split_col not in df_paired.columns or df_paired.empty:
        return regions
    train_regs = set(
        df_paired.loc[df_paired[split_col] == "train", "region"]
        .dropna()
        .astype(str)
        .unique()
    )
    if not train_regs:
        return regions
    kept = [r for r in regions if r in train_regs]
    skipped = [r for r in regions if r not in train_regs]
    if skipped:
        warnings.warn(
            f"Skipping unseen region(s) with 0 training pairs: {skipped}. "
            "Prediction will apply prediction.unseen_region_prediction_behavior.",
            UserWarning,
            stacklevel=3,
        )
    return kept if kept else regions


def _warn_unified_window_spans(
    df_paired: pd.DataFrame,
    ary_energy: np.ndarray,
    regions: list[str],
    w_pts: int,
    stacklevel: int = 3,
) -> None:
    """Warn when a fixed point window yields mismatched physical eV spans."""
    if df_paired.empty:
        return
    first_region = str(df_paired["region"].iloc[0])
    spans: dict[str, str] = {}
    num_spans: list[float] = []
    for reg in regions:
        reg_rows = df_paired[df_paired["region"] == reg]
        if not reg_rows.empty:
            raw_e = ary_energy[int(reg_rows["spectrum_index"].iloc[0])]
            reg_e = raw_e[: int(np.sum(np.isfinite(raw_e)))]
            end_idx = min(w_pts - 1, len(reg_e) - 1)
            span_val = abs(float(reg_e[end_idx] - reg_e[0]))
            num_spans.append(span_val)
            spans[reg] = f"{span_val:.2f} eV"
    if len(num_spans) >= 2 and (max(num_spans) - min(num_spans)) <= 1e-3:
        return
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
    df_base = df_meta[base_mask]
    train_regions = _filter_regions_with_train_rows(df_base, regions)
    regional_datasets: dict[str, DatasetBundle] = {}
    for region in train_regions:
        df_region = df_base[df_base["region"] == region]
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
    df_candidate = df_meta[paired_mask & df_meta["region"].isin(regions)].copy()
    trained_regions = _filter_regions_with_train_rows(df_candidate, regions)
    df_paired = df_candidate[df_candidate["region"].isin(trained_regions)].copy()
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
            trained_regions,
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
        regions=tuple(trained_regions),
        region_index_mapping=dict(region_index_mapping),
        spectrum_lengths=bundle.spectrum_lengths,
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
    datasets: list[SpectrumPairDataset | MultiLengthSpectrumPairDataset | None],
) -> SpectrumPairDataset | MultiLengthSpectrumPairDataset | None:
    """Concatenate single- or multi-length pair datasets grouped by length."""
    flat_buckets: list[SpectrumPairDataset] = []
    for ds in datasets:
        if ds is None or len(ds) == 0:
            continue
        if isinstance(ds, MultiLengthSpectrumPairDataset):
            flat_buckets.extend(b for b in ds.buckets if len(b) > 0)
        else:
            flat_buckets.append(ds)
    if not flat_buckets:
        return None
    if len(flat_buckets) == 1:
        return flat_buckets[0]
    lengths = {int(ds.x.shape[-1]) for ds in flat_buckets}
    if len(lengths) == 1:
        all_have_energy = _validate_pair_merge_compat(flat_buckets)
        return _concat_present_pair_datasets(flat_buckets, all_have_energy)
    return MultiLengthSpectrumPairDataset(flat_buckets)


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
        ds
        if isinstance(ds, (SpectrumPairDataset, MultiLengthSpectrumPairDataset))
        else None
        for ds in train_sets
    ]
    merged_train = _merge_pair_datasets(pair_sets)
    if merged_train is None:
        raise ValueError("Cannot merge regional bundles with empty train sets.")
    w_pts = min(int(b.window_size_points) for b in bundles)
    s_pts = min(int(b.sliding_stride_points) for b in bundles)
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
            spectrum_lengths=b.spectrum_lengths or (b.full_spectrum_length,),
        )

    merged_train, w_pts, s_pts = _merge_regional_train_patches(bundles)
    merged_train_full = _merge_pair_datasets(
        [b.dataset_train_full for b in bundles]
    )
    merged_val = _merge_pair_datasets([b.dataset_val for b in bundles])
    merged_test = _merge_pair_datasets([b.dataset_test for b in bundles])
    all_lengths = tuple(
        sorted(
            {
                length
                for b in bundles
                for length in (b.spectrum_lengths or (int(b.full_spectrum_length),))
            }
        )
    )
    full_len = min(all_lengths)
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
        spectrum_lengths=all_lengths,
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
) -> SpectrumPairDataset | MultiLengthSpectrumPairDataset | None:
    """Construct a dense single- or multi-length dataset from paired bundles."""
    if df_subset.empty:
        return None
    x_rows = df_subset["spectrum_index"].astype(int).to_numpy()
    tgt_spec_ids = df_subset["target_spectrum_index"].astype(int).to_numpy()
    y_rows = np.array([target_lookup[sid] for sid in tgt_spec_ids], dtype=int)
    return _build_bucketed_pair_dataset(
        df_subset,
        bundle_x.ary_intensity,
        bundle_y.ary_intensity,
        bundle_x.ary_energy,
        x_rows,
        y_rows,
    )


def _ensure_pair_region_index(
    df_active: pd.DataFrame, df_full: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int] | None]:
    """Populate deterministic region_index on df_active when absent."""
    if "region" not in df_full.columns:
        return df_active, None
    unique_regs = sorted(df_full["region"].dropna().astype(str).unique())
    reg_map = {r: i for i, r in enumerate(unique_regs)}
    if "region_index" in df_active.columns:
        return df_active, reg_map
    df_out = df_active.copy()
    df_out["region_index"] = df_out["region"].astype(str).map(reg_map)
    return df_out, reg_map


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
    df_active, reg_map = _ensure_pair_region_index(df_active, df_x)

    target_lookup = _build_target_row_lookup(bundle_y.df_meta)
    groups = (
        [("all", df_active)]
        if unified_model
        else sorted(df_active.groupby("region"), key=lambda item: str(item[0]))
    )
    bundles: dict[str, DatasetBundle] = {}
    for key, df_group in groups:
        key_str = str(key)
        df_train_grp = df_group[df_group[split_col] == "train"]
        if not unified_model and df_train_grp.empty:
            warnings.warn(
                f"Skipping Stage 11 region {key_str!r} with 0 training pairs "
                f"({split_col} == 'train').",
                UserWarning,
                stacklevel=2,
            )
            continue
        ds_train = _make_bundle_pair_dataset(
            df_train_grp,
            bundle_x,
            bundle_y,
            target_lookup,
        )
        if ds_train is None or len(ds_train) == 0:
            raise ValueError(
                f"Dataset group {key_str!r} has 0 training samples "
                f"({split_col} == 'train')."
            )
        regions = (
            tuple(sorted(df_train_grp["region"].dropna().astype(str).unique()))
            if "region" in df_train_grp.columns
            else ()
        )
        df_eval_grp = (
            df_group[df_group["region"].isin(regions)]
            if unified_model and regions and "region" in df_group.columns
            else df_group
        )
        ds_val = _make_bundle_pair_dataset(
            df_eval_grp[df_eval_grp[split_col] == "val"],
            bundle_x,
            bundle_y,
            target_lookup,
        )
        ds_test = _make_bundle_pair_dataset(
            df_eval_grp[df_eval_grp[split_col] == "test"],
            bundle_x,
            bundle_y,
            target_lookup,
        )
        spectrum_lengths = _collect_split_lengths(
            (ds_train, ds_val, ds_test), bundle_x.ary_intensity.shape[1]
        )
        seq_len = min(spectrum_lengths)
        bundles[key_str] = DatasetBundle(
            dataset_train=ds_train,
            dataset_val=ds_val,
            dataset_test=ds_test,
            dataset_train_full=ds_train,
            window_size_points=seq_len,
            sliding_stride_points=seq_len,
            full_spectrum_length=seq_len,
            regions=regions,
            region_index_mapping=reg_map,
            spectrum_lengths=spectrum_lengths,
        )
    if not bundles:
        raise ValueError(
            f"No Stage 11 dataset group had >= 1 training sample "
            f"({split_col} == 'train')."
        )
    return bundles


__all__ = [
    "LengthBucketBatchSampler",
    "MultiLengthSpectrumPairDataset",
    "SpectrumPairDataset",
    "SpectrumPatchDataset",
    "build_pair_datasets_for_split_column",
    "combine_regional_bundles",
    "default_spectrum_collate",
    "create_dataloaders",
    "create_regional_datasets",
    "create_unified_dataset",
]
