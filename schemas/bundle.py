"""Spectral data bundle container and validation."""

from typing import NamedTuple, Self

import numpy as np
import pandas as pd


class SpectralDataBundle(NamedTuple):
    """Container for matched spectral intensity, energy grid, and metadata.

    Fields
    ------
    ary_intensity : np.ndarray
        2D intensity array of shape (N_rows, N_points).
    ary_energy : np.ndarray
        2D energy array of shape (N_rows, N_points) in ascending eV.
    df_meta : pd.DataFrame
        Metadata dataframe containing at least 'measurement_id', 'die',
        'region', and 'spectrum_index'.
    """

    ary_intensity: np.ndarray
    ary_energy: np.ndarray
    df_meta: pd.DataFrame

    def _validate_arrays(self) -> None:
        """Validate 2D shapes, finiteness, and ascending energy grids."""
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
        if not np.all(np.isfinite(self.ary_intensity)):
            raise ValueError("ary_intensity contains non-finite (NaN/Inf) values")
        if not np.all(np.isfinite(self.ary_energy)):
            raise ValueError("ary_energy contains non-finite (NaN/Inf) values")
        if self.ary_energy.shape[1] >= 2 and not np.all(
            np.diff(self.ary_energy, axis=1) > 0
        ):
            raise ValueError("ary_energy must be strictly ascending along axis 1")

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
        self._validate_arrays()
        self._validate_metadata()
        self.ary_intensity.flags.writeable = False
        self.ary_energy.flags.writeable = False
        return self
