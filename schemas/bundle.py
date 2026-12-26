"""Spectral data bundle container and validation."""

from typing import NamedTuple, Self

import numpy as np
import pandas as pd


def _validate_strict_int_array(
    raw_vals: pd.Series, col_name: str
) -> np.ndarray:
    """Validate a metadata Series contains strict non-bool integer values."""
    if raw_vals.isna().any():
        raise ValueError(f"df_meta['{col_name}'] contains NaN values")
    out = np.empty(len(raw_vals), dtype=np.int64)
    for pos, val in enumerate(raw_vals.tolist()):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise ValueError(
                f"df_meta['{col_name}'] must contain integers, got {val!r} "
                f"at row {pos}."
            )
        out[pos] = int(val)
    return out


def resolve_row_valid_lengths(
    df_rows: pd.DataFrame,
    ary_intensity: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Return per-row valid point counts from n_points or finite values."""
    if "n_points" in df_rows.columns and df_rows["n_points"].notna().all():
        return _validate_strict_int_array(df_rows["n_points"], "n_points")
    return np.sum(np.isfinite(ary_intensity[indices]), axis=1).astype(np.int64)


def infer_valid_lengths(
    ary: np.ndarray,
    df_meta: pd.DataFrame | None = None,
) -> np.ndarray:
    """Return 1D int64 valid point counts per row in a 2D spectral array."""
    if ary.ndim != 2:
        raise ValueError(f"Expected 2D spectral array, got shape {ary.shape}")
    n_rows, n_cols = ary.shape
    if n_rows == 0:
        return np.empty(0, dtype=np.int64)
    if np.all(np.isfinite(ary)):
        return np.full(n_rows, n_cols, dtype=np.int64)
    lengths = np.sum(np.isfinite(ary), axis=1).astype(np.int64)
    if (
        df_meta is not None
        and "n_points" in df_meta.columns
        and "spectrum_index" in df_meta.columns
        and not df_meta.empty
    ):
        idx_arr = _validate_strict_int_array(
            df_meta["spectrum_index"], "spectrum_index"
        )
        n_pts_arr = _validate_n_points_column(df_meta, n_cols)
        assigned: dict[int, int] = {}
        for row_idx, n_pt in zip(idx_arr.tolist(), n_pts_arr.tolist(), strict=True):
            if row_idx < 0 or row_idx >= n_rows:
                raise ValueError(
                    f"df_meta['spectrum_index'] value {row_idx} out of bounds "
                    f"[0, {n_rows})."
                )
            prev = assigned.get(row_idx)
            if prev is not None and prev != n_pt:
                raise ValueError(
                    f"Conflicting n_points ({prev} vs {n_pt}) for duplicate "
                    f"spectrum_index={row_idx}."
                )
            assigned[row_idx] = n_pt
            lengths[row_idx] = n_pt
    return lengths


def _validate_n_points_column(
    df_meta: pd.DataFrame, n_cols: int
) -> np.ndarray:
    """Validate df_meta['n_points'] as strict integer counts within bounds."""
    out = _validate_strict_int_array(df_meta["n_points"], "n_points")
    min_pts = 2 if n_cols >= 2 else 1
    bad_pos = np.flatnonzero((out < min_pts) | (out > n_cols))
    if bad_pos.size > 0:
        pos = int(bad_pos[0])
        raise ValueError(
            f"df_meta['n_points'] value {int(out[pos])} out of bounds "
            f"[{min_pts}, {n_cols}] at row {pos}."
        )
    return out


def _check_masked_error(
    bad_mask: np.ndarray,
    values: np.ndarray,
    idx_vals: np.ndarray,
    n_pts: np.ndarray,
    message_prefix: str,
) -> None:
    """Raise ValueError naming the first offending row, column, and value."""
    bad_pos = np.argwhere(bad_mask)
    if bad_pos.size == 0:
        return
    ord_row, col = int(bad_pos[0, 0]), int(bad_pos[0, 1])
    arr_row = int(idx_vals[ord_row])
    raise ValueError(
        f"{message_prefix} at spectrum_index={arr_row}, col={col} "
        f"(value={values[ord_row, col]!r}, n_points={int(n_pts[ord_row])})."
    )


class SpectralDataBundle(NamedTuple):
    """Container for matched spectral intensity, energy grid, and metadata.

    Fields
    ------
    ary_intensity : np.ndarray
        2D intensity array of shape (N_rows, N_points), optionally
        right-padded with NaN beyond each row's ``df_meta['n_points']``.
    ary_energy : np.ndarray
        2D energy array of shape (N_rows, N_points) in ascending eV,
        optionally right-padded with NaN beyond ``df_meta['n_points']``.
    df_meta : pd.DataFrame
        Metadata dataframe containing at least 'measurement_id', 'die',
        'region', and 'spectrum_index'.
    """

    ary_intensity: np.ndarray
    ary_energy: np.ndarray
    df_meta: pd.DataFrame

    def valid_row(self, spectrum_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return 1D finite (intensity, energy) views for spectrum_index."""
        e_row = self.ary_energy[spectrum_index]
        i_row = self.ary_intensity[spectrum_index]
        if (
            "n_points" in self.df_meta.columns
            and "spectrum_index" in self.df_meta.columns
        ):
            matches = self.df_meta.loc[
                self.df_meta["spectrum_index"] == spectrum_index, "n_points"
            ]
            if not matches.empty and pd.notna(matches.iloc[0]):
                n_pts = int(matches.iloc[0])
                return i_row[:n_pts], e_row[:n_pts]
        finite_mask = np.isfinite(e_row)
        n_pts = int(np.sum(finite_mask))
        if not np.all(finite_mask[:n_pts]):
            raise ValueError(
                f"ary_energy row spectrum_index={spectrum_index} has interior "
                "non-finite values before trailing padding."
            )
        return i_row[:n_pts], e_row[:n_pts]

    def _validate_array_shapes(self) -> None:
        """Validate 2D shapes and matching dimensions of spectral arrays."""
        if self.ary_intensity.ndim != 2:
            raise ValueError(
                f"ary_intensity must be 2D, got shape {self.ary_intensity.shape}"
            )
        if self.ary_energy.ndim != 2:
            raise ValueError(
                f"ary_energy must be 2D, got shape {self.ary_energy.shape}"
            )
        if self.ary_intensity.shape != self.ary_energy.shape:
            raise ValueError(
                f"Shape mismatch: ary_intensity {self.ary_intensity.shape} "
                f"vs ary_energy {self.ary_energy.shape}"
            )

    def _is_uniform_length(self) -> bool:
        """Return True when all rows span the full rectangular column width."""
        n_cols = self.ary_intensity.shape[1]
        if "n_points" not in self.df_meta.columns or self.df_meta.empty:
            return True
        n_pts = _validate_n_points_column(self.df_meta, n_cols)
        return bool(np.all(n_pts == n_cols))

    def _validate_uniform_arrays(self) -> None:
        """Validate finiteness and ascending energy on full rectangular grids."""
        if not np.all(np.isfinite(self.ary_intensity)):
            raise ValueError(
                "ary_intensity contains non-finite (NaN/Inf) values"
            )
        if not np.all(np.isfinite(self.ary_energy)):
            raise ValueError("ary_energy contains non-finite (NaN/Inf) values")
        if self.ary_energy.shape[1] >= 2 and not np.all(
            np.diff(self.ary_energy, axis=1) > 0
        ):
            raise ValueError("ary_energy must be strictly ascending along axis 1")

    def _validate_ragged_arrays(self) -> None:
        """Validate finite prefixes, NaN suffixes, and ascending energy."""
        n_rows, n_cols = self.ary_intensity.shape
        n_pts = _validate_n_points_column(self.df_meta, n_cols)
        idx_vals = _validate_strict_int_array(
            self.df_meta["spectrum_index"], "spectrum_index"
        )
        if len(np.unique(idx_vals)) != n_rows:
            raise ValueError(
                "Ragged SpectralDataBundle requires unique 'spectrum_index' "
                f"values covering all {n_rows} array rows."
            )

        # Reorder rows to align with df_meta['n_points'] and build validity mask.
        i_ord = self.ary_intensity[idx_vals]
        e_ord = self.ary_energy[idx_vals]
        cols = np.arange(n_cols)[None, :]
        valid_mask = cols < n_pts[:, None]
        _check_masked_error(
            valid_mask & ~np.isfinite(i_ord),
            i_ord,
            idx_vals,
            n_pts,
            "ary_intensity contains non-finite value within valid n_points",
        )
        _check_masked_error(
            valid_mask & ~np.isfinite(e_ord),
            e_ord,
            idx_vals,
            n_pts,
            "ary_energy contains non-finite value within valid n_points",
        )
        _check_masked_error(
            ~valid_mask & ~np.isnan(i_ord),
            i_ord,
            idx_vals,
            n_pts,
            "ary_intensity trailing padding beyond n_points must be NaN",
        )
        _check_masked_error(
            ~valid_mask & ~np.isnan(e_ord),
            e_ord,
            idx_vals,
            n_pts,
            "ary_energy trailing padding beyond n_points must be NaN",
        )
        if n_cols >= 2:
            diffs = np.diff(e_ord, axis=1)
            step_mask = cols[:, :-1] < (n_pts[:, None] - 1)
            _check_masked_error(
                step_mask & ~(diffs > 0),
                diffs,
                idx_vals,
                n_pts,
                "ary_energy must be strictly ascending along axis 1",
            )

    def _validate_arrays(self) -> None:
        """Validate 2D shapes, finiteness, padding, and ascending energies."""
        self._validate_array_shapes()
        if self._is_uniform_length():
            self._validate_uniform_arrays()
        else:
            self._validate_ragged_arrays()

    def _validate_metadata(self) -> None:
        """Validate metadata row count, required columns, and index bounds."""
        n_rows = self.ary_intensity.shape[0]
        if len(self.df_meta) > n_rows:
            raise ValueError(
                f"Metadata rows {len(self.df_meta)} exceed intensity rows {n_rows}"
            )
        if len(self.df_meta) < n_rows:
            raise ValueError(
                f"Metadata rows {len(self.df_meta)} fewer than intensity rows "
                f"{n_rows}"
            )
        required_cols = {"measurement_id", "die", "region", "spectrum_index"}
        missing_cols = required_cols - set(self.df_meta.columns)
        if missing_cols:
            raise ValueError(
                f"df_meta missing required columns: {sorted(missing_cols)}"
            )
        if len(self.df_meta) > 0:
            idx = self.df_meta["spectrum_index"]
            if idx.isna().any():
                raise ValueError("df_meta['spectrum_index'] contains NaN values")
            idx_vals = idx.to_numpy()
            if (idx_vals < 0).any() or (idx_vals >= n_rows).any():
                raise ValueError(
                    "df_meta['spectrum_index'] contains out-of-range indices"
                )

    def validate(self) -> Self:
        """Validate shapes, finiteness, energy order, metadata; freeze arrays."""
        self._validate_array_shapes()
        self._validate_metadata()
        self._validate_arrays()
        self.ary_intensity.flags.writeable = False
        self.ary_energy.flags.writeable = False
        return self
