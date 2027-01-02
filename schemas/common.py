"""Shared global schema, subconfig resolver, and JSON Schema helpers."""

import re
from collections.abc import Mapping
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.model_specs import validate_model_capabilities
from schemas.stage_contracts import thaw_config_copy


def sanitize_filename_token(value: str, fallback: str = "run") -> str:
    """Sanitize a metadata or experiment name for safe cross-platform filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return cleaned.strip("_") or fallback


def validate_strict_optional_seed(val: Any, field_label: str) -> int | None:
    """Validate optional non-negative integer seed, rejecting booleans."""
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{field_label} must be None or a non-negative integer, got {val!r}.")
    return val


class GlobalConfig(BaseModel):
    """Global experiment and pipeline execution parameters."""

    subject: str = "all"
    model_type: str = "resnet"
    use_sliding_window: bool = False
    use_energy_input_channels: bool = False
    apply_denoise: bool = False
    apply_noise_analysis: bool = False
    apply_gp_flux: bool = False
    unified_model: bool = True
    source_tool: str = "K4"
    target_tool: str = "J5"
    example_region: str = "Ti2p"
    output_directory: str = "output"
    seed: int | None = Field(None, ge=0)
    model_config = ConfigDict(extra="allow")

    @field_validator("seed", mode="before")
    @classmethod
    def validate_strict_seed(cls, val: Any) -> int | None:
        """Reject booleans and non-integers when seed is set."""
        return validate_strict_optional_seed(val, "global.seed")

    @model_validator(mode="after")
    def validate_model_and_capabilities(self) -> Self:
        """Validate model_type membership and global capability flags."""
        validate_model_capabilities(
            self.model_type,
            use_sliding_window=self.use_sliding_window,
            use_energy_input_channels=self.use_energy_input_channels,
        )
        return self


def strip_required_recursive(node: Any) -> Any:
    """Recursively remove 'required' keys from a JSON Schema dict."""
    if isinstance(node, dict):
        return {k: strip_required_recursive(v) for k, v in node.items() if k != "required"}
    if isinstance(node, list):
        return [strip_required_recursive(item) for item in node]
    return node


def resolve_subconfig(
    model_class: type[BaseModel],
    config: Mapping[str, Any] | BaseModel | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Validate and resolve a subconfiguration dictionary via Pydantic."""
    if isinstance(config, BaseModel):
        data = config.model_dump()
    elif isinstance(config, Mapping):
        data = thaw_config_copy(config)
    else:
        data = {}

    for key, val in overrides.items():
        if val is not None:
            data[key] = val

    instance = model_class.model_validate(data)
    if hasattr(instance, "to_dict"):
        return instance.to_dict()
    return instance.model_dump()
