"""Shared synthetic builders and fixtures for GGRD-SP unit tests."""

from typing import Any

import numpy as np
import pandas as pd
import torch

from schemas.bundle import SpectralDataBundle

__all__ = [
    "make_energy_tensor",
    "make_film_cond",
    "make_film_config",
    "make_gaussian_peak",
    "make_resnet_test_config",
    "wrap_meta_as_bundle",
]


def make_film_config(
    *, hardware_only: bool = False, **overrides: Any
) -> dict[str, Any]:
    """Return a canonical FiLM conditioning config dict for unit tests."""
    if hardware_only:
        cfg: dict[str, Any] = {
            "encode_die": True,
            "encode_tool": True,
            "encode_time": True,
            "encode_flux": False,
            "encode_region": False,
            "encode_relative_intensity": False,
            "encode_energy": True,
            "encode_elements": False,
            "num_dies": 9,
            "num_tools": 2,
            "num_regions": 4,
            "num_elements": 4,
            "hidden_dim": 16,
            "num_hidden_layers": 1,
        }
    else:
        cfg = {
            "encode_die": True,
            "encode_tool": True,
            "encode_time": True,
            "encode_flux": True,
            "encode_region": True,
            "encode_relative_intensity": True,
            "encode_energy": True,
            "encode_elements": True,
            "num_dies": 9,
            "num_tools": 2,
            "num_regions": 4,
            "num_elements": 4,
            "hidden_dim": 16,
            "num_hidden_layers": 1,
        }
    cfg.update(overrides)
    return cfg


def make_film_cond(
    batch_size: int = 2,
    *,
    num_dies: int = 9,
    num_tools: int = 2,
    num_regions: int = 4,
    num_elements: int = 4,
    include_energy: bool = True,
) -> dict[str, torch.Tensor]:
    """Build deterministic FiLM conditioning tensor dictionary."""
    cond: dict[str, torch.Tensor] = {
        "die_one_hot": torch.eye(num_dies)[:batch_size],
        "source_tool_one_hot": torch.eye(num_tools)[:1].repeat(batch_size, 1),
        "target_tool_one_hot": torch.eye(num_tools)[1:2].repeat(batch_size, 1),
        "time_standardized": torch.linspace(-0.5, 0.5, batch_size).unsqueeze(-1),
        "total_flux_single_die_standardized": torch.linspace(
            0.1, 0.9, batch_size
        ).unsqueeze(-1),
        "region_one_hot": torch.eye(num_regions)[:batch_size],
        "relative_intensity_single_region": torch.full((batch_size, 1), 0.75),
        "element_multi_hot": torch.ones(batch_size, num_elements),
    }
    if include_energy:
        cond["energy_bounds"] = torch.tensor(
            [[0.45, 0.47]], dtype=torch.float32
        ).repeat(batch_size, 1)
    return cond


def make_resnet_test_config(**overrides: Any) -> dict[str, Any]:
    """Return a minimal fast ResNet1D configuration dictionary."""
    cfg: dict[str, Any] = {
        "resnet_channel": 8,
        "kernel_size": 3,
        "dropout": 0.0,
        "use_batch_norm": True,
        "padding_mode": "reflect",
        "use_film": False,
    }
    cfg.update(overrides)
    return cfg


def make_energy_tensor(
    batch_size: int,
    seq_len: int,
    low_ev: float = 452.0,
    high_ev: float = 470.0,
) -> torch.Tensor:
    """Create a (B, 1, L) ascending binding-energy grid tensor."""
    row = torch.linspace(low_ev, high_ev, seq_len, dtype=torch.float32)
    return row.view(1, 1, seq_len).repeat(batch_size, 1, 1)


def make_gaussian_peak(
    energy: np.ndarray,
    center: float,
    amp: float,
    sigma: float = 0.7,
) -> np.ndarray:
    """Generate a baseline-offset Gaussian XPS peak over binding energy."""
    return 10.0 + amp * np.exp(-0.5 * ((energy - center) / sigma) ** 2)


def wrap_meta_as_bundle(
    df_meta: pd.DataFrame, n_points: int = 8
) -> SpectralDataBundle:
    """Wrap a metadata DataFrame with dummy intensity/energy arrays."""
    df = df_meta.copy()
    n_rows = len(df)
    if "spectrum_index" not in df.columns:
        df["spectrum_index"] = np.arange(n_rows)
    ary_i = np.ones((n_rows, n_points), dtype=np.float32)
    ary_e = np.tile(
        np.linspace(1.0, float(n_points), n_points, dtype=np.float32),
        (n_rows, 1),
    )
    return SpectralDataBundle(ary_i, ary_e, df)
