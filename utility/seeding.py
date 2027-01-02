"""Deterministic random number generator seeding helpers."""

import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch


@contextmanager
def scoped_cpu_threads(num_threads: int, *, cap_only: bool = False) -> Iterator[None]:
    """Temporarily set (or cap when cap_only=True) PyTorch CPU threads."""
    if isinstance(num_threads, bool) or num_threads < 1:
        raise ValueError(f"num_threads must be a positive integer, got {num_threads!r}.")
    previous = torch.get_num_threads()
    if previous == num_threads or (cap_only and previous < num_threads):
        yield
        return
    torch.set_num_threads(num_threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _validate_seed(seed: int | None) -> int | None:
    """Validate optional non-negative integer seed, rejecting booleans."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be None or a non-negative integer, got {seed!r}.")
    return seed


def seed_random_generators(seed: int | None) -> None:
    """Seed Python, NumPy, and PyTorch CPU RNGs when seed is provided."""
    validated = _validate_seed(seed)
    if validated is None:
        return
    random.seed(validated)
    np.random.seed(validated)
    torch.manual_seed(validated)


def make_torch_generator(seed: int | None) -> torch.Generator | None:
    """Return a seeded CPU torch.Generator when seed is provided, else None."""
    validated = _validate_seed(seed)
    if validated is None:
        return None
    generator = torch.Generator()
    generator.manual_seed(validated)
    return generator
