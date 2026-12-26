"""Declarative plot registry contracts for GGRD-SP visualization dispatch."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from schemas.contracts import VisualizationInputs

__all__ = [
    "DispatchContext",
    "PLOT_REGISTRY",
    "PlotSpec",
    "get_registered_plots",
    "register_plot",
]


@dataclass(frozen=True)
class DispatchContext:
    """Resolved shared display defaults for a visualization dispatch pass."""

    source_tool: str
    target_tool: str
    example_region: str
    die: int
    output_dir: str
    raw_config: dict[str, Any]


@dataclass(frozen=True)
class PlotSpec:
    """Declarative registration entry for one toggleable diagnostic plot."""

    name: str
    render_fn: Callable[[VisualizationInputs, DispatchContext], list[str]]
    order: int = 100


PLOT_REGISTRY: dict[str, PlotSpec] = {}


def register_plot(spec: PlotSpec) -> PlotSpec:
    """Register a PlotSpec in the global visualization registry."""
    if not isinstance(spec, PlotSpec):
        raise TypeError(
            f"register_plot requires a PlotSpec instance, "
            f"got {type(spec).__name__}."
        )
    if not spec.name or not isinstance(spec.name, str):
        raise ValueError(
            f"PlotSpec.name must be a non-empty string, got {spec.name!r}."
        )
    PLOT_REGISTRY[spec.name] = spec
    return spec


def get_registered_plots() -> tuple[PlotSpec, ...]:
    """Return registered PlotSpecs sorted deterministically by (order, name)."""
    return tuple(
        sorted(PLOT_REGISTRY.values(), key=lambda spec: (spec.order, spec.name))
    )
