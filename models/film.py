"""Feature-wise Linear Modulation (FiLM) module.

Enables dynamic feature conditioning using metadata (die one-hot,
physically scaled die position (die_x, die_y), tool one-hot, standardized
measurement time, standardized source die flux, relative regional intensity,
region one-hot, element multi-hot, and energy bounds) with a configurable
MLP depth and without target data leakage.
"""

from typing import Any
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def _parse_required_float(val: Any, field_name: str) -> float:
    """Extract finite float metadata value or raise informative ValueError."""
    if val is None or pd.isna(val):
        raise ValueError(
            f"Metadata field '{field_name}' is missing or null. "
            f"Please ensure '{field_name}' is populated in df_meta."
        )
    try:
        raw_val = val.item() if hasattr(val, "item") else val
        res = float(raw_val)
        if not np.isfinite(res):
            raise ValueError(
                f"Metadata field '{field_name}' must be finite, got {res}."
            )
        return res
    except (ValueError, TypeError) as err:
        raise ValueError(
            f"Invalid numeric value '{val}' in '{field_name}'."
        ) from err


def _extract_meta_column(meta: Any, key: str, n: int) -> list[Any]:
    """Extract a list of length n for a metadata key from dict or list."""
    if isinstance(meta, dict):
        val = meta.get(key)
        if n == 1:
            return [val]
        if isinstance(val, (list, tuple, np.ndarray, torch.Tensor)) and not isinstance(
            val, (str, bytes)
        ):
            return list(val)
        return [val] * n
    if isinstance(meta, list) and meta:
        return [m.get(key) if isinstance(m, dict) else None for m in meta]
    return [None] * n


def _extract_vector_column(
    meta: Any, key: str, n: int, device: torch.device | None
) -> torch.Tensor:
    """Extract 2D float tensor of shape (N, D) for pre-computed one-hot or multi-hot."""
    raw_vals = _extract_meta_column(meta, key, n)
    if any(x is None or (isinstance(x, float) and np.isnan(x)) for x in raw_vals):
        raise ValueError(
            f"Metadata field '{key}' contains missing, null, or unpaired entries. "
            f"Ensure '{key}' is properly populated in df_meta before FiLM conditioning."
        )
    try:
        arr = np.asarray(raw_vals, dtype=np.float32)
        if arr.ndim == 1 and n == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(
                f"Expected 2D array for '{key}', got shape {arr.shape}."
            )
        t = torch.from_numpy(arr)
        return t.to(device) if device is not None else t
    except Exception as exc:
        raise ValueError(f"Failed to convert '{key}' into float tensor: {exc}") from exc


def _extract_categorical_one_hot_tensors(
    meta: Any,
    n: int,
    device: torch.device | None,
    encode_die: bool,
    encode_tool: bool,
    encode_region: bool,
) -> dict[str, torch.Tensor]:
    """Extract pre-computed one-hot tensors for die, tools, and region."""
    ret: dict[str, torch.Tensor] = {}
    if encode_die:
        ret["die_one_hot"] = _extract_vector_column(meta, "die_one_hot", n, device)
    if encode_tool:
        ret["source_tool_one_hot"] = _extract_vector_column(
            meta, "source_tool_one_hot", n, device
        )
        ret["target_tool_one_hot"] = _extract_vector_column(
            meta, "target_tool_one_hot", n, device
        )
    if encode_region:
        ret["region_one_hot"] = _extract_vector_column(
            meta, "region_one_hot", n, device
        )
    return ret


def _extract_continuous_condition_tensors(
    meta: Any,
    n: int,
    device: torch.device | None,
    encode_flux: bool,
    encode_time: bool,
    encode_rel_int: bool,
) -> dict[str, torch.Tensor]:
    """Extract continuous numerical condition tensors (flux, time, rel_int)."""
    ret: dict[str, torch.Tensor] = {}

    if encode_flux:
        flux_vals = _extract_meta_column(
            meta, "total_flux_single_die_standardized", n
        )
        ret["total_flux_single_die_standardized"] = torch.tensor(
            [
                _parse_required_float(x, "total_flux_single_die_standardized")
                for x in flux_vals
            ],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(-1)

    if encode_time:
        time_vals = [
            _parse_required_float(x, "time_standardized")
            for x in _extract_meta_column(meta, "time_standardized", n)
        ]
        ret["time_standardized"] = torch.tensor(
            time_vals, dtype=torch.float32, device=device
        ).unsqueeze(-1)

    if encode_rel_int:
        rel_vals = _extract_meta_column(
            meta, "relative_intensity_single_region", n
        )
        ret["relative_intensity_single_region"] = torch.tensor(
            [
                _parse_required_float(x, "relative_intensity_single_region")
                for x in rel_vals
            ],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(-1)

    return ret


def _extract_die_position_tensor(
    meta: Any,
    n: int,
    device: torch.device | None,
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Extract and physically scale wafer die coordinates (die_x, die_y)."""
    if not bool(config.get("encode_die_position", False)):
        return {}
    raw_scale = config.get("die_position_scale_mm", 150.0)
    if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)):
        raise ValueError(
            "die_position_scale_mm must be finite and > 0, "
            f"got {raw_scale!r}."
        )
    scale_mm = float(raw_scale)
    if not np.isfinite(scale_mm) or scale_mm <= 0.0:
        raise ValueError(
            f"die_position_scale_mm must be finite and > 0, got {scale_mm}."
        )
    x_vals = _extract_meta_column(meta, "die_x", n)
    y_vals = _extract_meta_column(meta, "die_y", n)
    for field_name, vals in (("die_x", x_vals), ("die_y", y_vals)):
        if len(vals) != n:
            raise ValueError(
                f"Metadata field '{field_name}' length ({len(vals)}) does not "
                f"match expected batch size ({n})."
            )
    coords = [
        [
            _parse_required_float(x, "die_x") / scale_mm,
            _parse_required_float(y, "die_y") / scale_mm,
        ]
        for x, y in zip(x_vals, y_vals)
    ]
    return {
        "die_position_scaled": torch.tensor(
            coords, dtype=torch.float32, device=device
        )
    }


def _extract_wafer_condition_tensors(
    meta: Any,
    n: int,
    device: torch.device | None,
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Extract and physically scale wafer thickness and temperature tensors."""
    ret: dict[str, torch.Tensor] = {}
    if bool(config.get("encode_thickness", False)):
        scale_nm = float(config.get("thickness_scale_nm", 10.0))
        if not np.isfinite(scale_nm) or scale_nm <= 0.0:
            raise ValueError(
                f"thickness_scale_nm must be finite and > 0, got {scale_nm}."
            )
        vals = [
            _parse_required_float(x, "thickness") / scale_nm
            for x in _extract_meta_column(meta, "thickness", n)
        ]
        ret["thickness_scaled"] = torch.tensor(
            vals, dtype=torch.float32, device=device
        ).unsqueeze(-1)

    if bool(config.get("encode_temperature", False)):
        offset_c = float(config.get("temperature_offset_c", 400.0))
        scale_c = float(config.get("temperature_scale_c", 1000.0))
        if not np.isfinite(offset_c):
            raise ValueError(
                f"temperature_offset_c must be finite, got {offset_c}."
            )
        if not np.isfinite(scale_c) or scale_c <= 0.0:
            raise ValueError(
                f"temperature_scale_c must be finite and > 0, got {scale_c}."
            )
        vals = [
            (_parse_required_float(x, "temperature") - offset_c) / scale_c
            for x in _extract_meta_column(meta, "temperature", n)
        ]
        ret["temperature_scaled"] = torch.tensor(
            vals, dtype=torch.float32, device=device
        ).unsqueeze(-1)

    return ret


def _extract_energy_bounds_tensor(
    meta: Any,
    n: int,
    device: torch.device | None,
    energy_bounds: torch.Tensor | np.ndarray | None,
    energy_scale_ev: float,
    encode_energy: bool,
) -> torch.Tensor | None:
    """Extract and scale bounding binding energy interval."""
    we_data = energy_bounds
    if we_data is None:
        we_from_meta = _extract_meta_column(meta, "energy_bounds", n)
        if any(x is not None for x in we_from_meta):
            we_data = we_from_meta

    if we_data is not None:
        we_t = (
            we_data.clone().detach().float()
            if isinstance(we_data, torch.Tensor)
            else torch.as_tensor(np.asarray(we_data), dtype=torch.float32)
        )
        we_2d = we_t.view(n, 2) if we_t.numel() == 2 * n else we_t.view(-1, 2)
        scaled_we = we_2d / max(energy_scale_ev, 1e-6)
        return scaled_we.to(device) if device is not None else scaled_we
    elif encode_energy:
        raise ValueError(
            "encode_energy=True but no energy bounds were provided to "
            "prepare_film_condition_tensor."
        )
    return None


def _has_matching_scalar_batch(d: dict[str, Any], n: int) -> bool:
    """Check if any scalar metadata entry has batch length n."""
    scalar_keys = (
        "time_standardized",
        "total_flux_single_die_standardized",
        "relative_intensity_single_region",
        "die_x",
        "die_y",
        "thickness",
        "temperature",
    )
    return any(
        isinstance(d.get(k), (list, tuple, np.ndarray, torch.Tensor))
        and len(d.get(k)) == n  # type: ignore[arg-type]
        for k in scalar_keys
    )


def _has_matching_vector_batch(d: dict[str, Any], n: int) -> bool:
    """Check if any vector metadata entry has batch length n."""
    vector_keys = (
        "die_one_hot",
        "source_tool_one_hot",
        "target_tool_one_hot",
        "region_one_hot",
        "element_multi_hot",
    )
    for k in vector_keys:
        val = d.get(k)
        if isinstance(val, (list, tuple)) and len(val) == n and len(val) > 0:
            if isinstance(val[0], (list, tuple, np.ndarray, torch.Tensor)):
                return True
        if isinstance(val, (np.ndarray, torch.Tensor)) and val.ndim >= 2:
            return True
    return False


def _is_multi_sample_batch(d: dict[str, Any], default_num_samples: int) -> bool:
    """Check if dictionary values match the multi-sample batch length."""
    return _has_matching_scalar_batch(d, default_num_samples) or _has_matching_vector_batch(
        d, default_num_samples
    )


def _is_single_value_entry(v: Any) -> bool:
    """Check if a single dictionary value corresponds to an unbatched scalar or vector."""
    if v is None:
        return True
    if np.isscalar(v) and (pd.isna(v) or isinstance(v, (int, float, str, np.number))):
        return True
    if isinstance(v, (list, tuple)) and len(v) > 0 and not isinstance(
        v[0], (list, tuple, np.ndarray, torch.Tensor)
    ):
        return True
    return isinstance(v, (np.ndarray, torch.Tensor)) and v.ndim == 1


def _is_single_sample_record(d: dict[str, Any], default_num_samples: int) -> bool:
    """Check if dictionary represents a single sample record rather than column batches."""
    if default_num_samples > 1:
        return not _is_multi_sample_batch(d, default_num_samples)
    return any(_is_single_value_entry(v) for v in d.values())


def _resolve_sample_count(
    metadata: list[dict[str, Any]] | dict[str, Any] | pd.DataFrame | None,
    default_num_samples: int,
) -> tuple[Any, int]:
    """Normalize metadata container and determine batch sample count."""
    meta = (
        metadata.to_dict(orient="records")
        if isinstance(metadata, pd.DataFrame)
        else metadata
    )
    if isinstance(meta, dict):
        if _is_single_sample_record(meta, default_num_samples):
            return [meta], 1
        seq_lens = [
            len(v)
            for v in meta.values()
            if isinstance(v, (list, tuple, np.ndarray, torch.Tensor))
        ]
        return meta, (seq_lens[0] if seq_lens else default_num_samples)
    if isinstance(meta, list) and meta:
        return meta, len(meta)
    return meta, default_num_samples


REQUIRED_FILM_ENCODE_KEYS = (
    "encode_die",
    "encode_tool",
    "encode_flux",
    "encode_time",
    "encode_energy",
    "encode_region",
    "encode_relative_intensity",
    "encode_elements",
)


def _validate_film_config_keys(cfg: dict[str, Any]) -> None:
    """Strictly validate that required encode_* flags are present without fallbacks."""
    missing = [k for k in REQUIRED_FILM_ENCODE_KEYS if k not in cfg]
    if missing:
        raise KeyError(
            f"FiLM configuration missing required keys: {missing}. "
            "Please ensure all encode_* keys are explicitly configured."
        )


def prepare_film_condition_tensor(
    metadata: list[dict[str, Any]] | dict[str, Any] | pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    *,
    device: torch.device | None = None,
    energy_bounds: torch.Tensor | np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Extract and pack conditioning features from metadata directly without fallbacks.

    Guarantees zero target leakage: only source measurements, die one-hot,
    and explicit tool one-hot are used.
    """
    if config is None:
        raise KeyError("prepare_film_condition_tensor requires an explicit 'config' dict.")
    _validate_film_config_keys(config)

    dev_cfg = config.get("device")
    dev = torch.device(dev_cfg) if dev_cfg is not None else device
    meta, n = _resolve_sample_count(metadata, int(config.get("num_samples", 1)))

    cat_tensors = _extract_categorical_one_hot_tensors(
        meta,
        n,
        dev,
        encode_die=bool(config["encode_die"]),
        encode_tool=bool(config["encode_tool"]),
        encode_region=bool(config["encode_region"]),
    )
    cont_tensors = _extract_continuous_condition_tensors(
        meta,
        n,
        dev,
        encode_flux=bool(config["encode_flux"]),
        encode_time=bool(config["encode_time"]),
        encode_rel_int=bool(config["encode_relative_intensity"]),
    )
    die_pos_tensors = _extract_die_position_tensor(meta, n, dev, config)
    wafer_tensors = _extract_wafer_condition_tensors(meta, n, dev, config)

    elem_energy_tensors: dict[str, torch.Tensor] = {}
    if bool(config["encode_elements"]):
        elem_energy_tensors["element_multi_hot"] = _extract_vector_column(
            meta, "element_multi_hot", n, dev
        )

    eb = _extract_energy_bounds_tensor(
        meta,
        n,
        dev,
        energy_bounds,
        float(config["energy_scale_ev"]) if "energy_scale_ev" in config else 1000.0,
        bool(config["encode_energy"]),
    )
    if eb is not None:
        elem_energy_tensors["energy_bounds"] = eb

    return {
        **cat_tensors,
        **die_pos_tensors,
        **cont_tensors,
        **wafer_tensors,
        **elem_energy_tensors,
    }


_FILM_DIMENSION_SPECS: tuple[tuple[str, bool, str | None, int], ...] = (
    ("encode_die", True, "num_dies", 1),
    ("encode_die_position", False, None, 2),
    ("encode_tool", True, "num_tools", 2),
    ("encode_region", True, "num_regions", 1),
    ("encode_elements", True, "num_elements", 1),
    ("encode_flux", True, None, 1),
    ("encode_time", True, None, 1),
    ("encode_relative_intensity", True, None, 1),
    ("encode_energy", True, None, 2),
    ("encode_thickness", False, None, 1),
    ("encode_temperature", False, None, 1),
)


def _compute_film_feature_dim(
    is_active: bool,
    config: dict[str, Any],
    count_key: str | None,
    width_factor: int,
) -> int:
    """Compute input feature width contributed by one FiLM encoding flag."""
    if not is_active:
        return 0
    return width_factor * int(config[count_key]) if count_key else width_factor


def _is_batched_dict_value(metadata: dict[str, Any], val: Any) -> bool:
    """Return True if a dict entry represents a multi-sample batch sequence."""
    if isinstance(val, (list, tuple)) and len(val) > 1:
        is_nested = isinstance(
            val[0], (list, tuple, np.ndarray, torch.Tensor)
        )
        return is_nested or len(metadata) > 1
    if isinstance(val, (np.ndarray, torch.Tensor)) and val.ndim >= 1:
        if val.shape[0] <= 1:
            return False
        return val.ndim >= 2 or _has_matching_scalar_batch(
            metadata, val.shape[0]
        )
    return False


def _infer_metadata_batch_size(metadata: Any) -> int:
    """Infer sample count from list, DataFrame, or dict metadata container."""
    if isinstance(metadata, (list, tuple, pd.DataFrame)) and len(metadata) > 0:
        return len(metadata)
    if isinstance(metadata, dict):
        for val in metadata.values():
            if _is_batched_dict_value(metadata, val):
                return len(val)
    return 1


def _resolve_num_hidden_layers(config: dict[str, Any]) -> int:
    """Validate and return FiLM MLP hidden layer count (>= 1)."""
    raw_layers = config.get("num_hidden_layers", 2)
    if (
        isinstance(raw_layers, bool)
        or not isinstance(raw_layers, int)
        or raw_layers < 1
    ):
        raise ValueError(
            f"num_hidden_layers must be an integer >= 1, got {raw_layers!r}."
        )
    return raw_layers


def _build_film_mlp(
    in_dim: int, hidden_dim: int, num_hidden_layers: int
) -> nn.Sequential:
    """Build shared FiLM MLP trunk with num_hidden_layers Linear+ReLU blocks."""
    layers: list[nn.Module] = []
    layer_in = in_dim
    for _ in range(num_hidden_layers):
        layers.append(nn.Linear(layer_in, hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        layer_in = hidden_dim
    return nn.Sequential(*layers)


class FiLMGenerator(nn.Module):
    """Generates feature-wise linear modulation parameters via dense MLP.

    Initializes output projections to zero so that initial
    gamma=1.0 and beta=0.0 for strict identity modulation.
    """

    def __init__(
        self, channels_list: list[int], config: dict[str, Any] | None = None
    ) -> None:
        super().__init__()
        if config is None:
            raise KeyError("FiLMGenerator requires an explicit 'config' dict.")
        _validate_film_config_keys(config)
        if "hidden_dim" not in config:
            raise KeyError("FiLMGenerator requires 'hidden_dim' in config.")

        # Resolve encoding toggles and total conditioning feature width.
        in_dim = 0
        any_enabled = False
        for flag_key, is_req, count_key, factor in _FILM_DIMENSION_SPECS:
            active = bool(
                config[flag_key] if is_req else config.get(flag_key, False)
            )
            setattr(self, flag_key, active)
            any_enabled = any_enabled or active
            in_dim += _compute_film_feature_dim(
                active, config, count_key, factor
            )

        if not any_enabled:
            raise ValueError(
                "FiLM is enabled, but all feature encodings are disabled. "
                "At least one feature encoding must be enabled when FiLM is active."
            )

        hidden_dim = int(config["hidden_dim"])
        num_hidden_layers = _resolve_num_hidden_layers(config)
        self.in_dim = in_dim
        self.num_hidden_layers = num_hidden_layers
        self.channels_list = list(channels_list)
        self.config = dict(config)

        # Build shared configurable MLP trunk and zero-initialized affine heads.
        self.mlp = _build_film_mlp(in_dim, hidden_dim, num_hidden_layers)
        self.gamma_projs = nn.ModuleList(
            [nn.Linear(hidden_dim, c) for c in self.channels_list]
        )
        self.beta_projs = nn.ModuleList(
            [nn.Linear(hidden_dim, c) for c in self.channels_list]
        )
        for proj in (*self.gamma_projs, *self.beta_projs):
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    def _collect_conditioning_features(
        self, cond_dev: dict[str, torch.Tensor]
    ) -> list[torch.Tensor]:
        """Collect and validate active conditioning feature tensors."""
        encodings = (
            (self.encode_die, ("die_one_hot",)),
            (self.encode_die_position, ("die_position_scaled",)),
            (self.encode_tool, ("source_tool_one_hot", "target_tool_one_hot")),
            (self.encode_region, ("region_one_hot",)),
            (self.encode_elements, ("element_multi_hot",)),
            (self.encode_flux, ("total_flux_single_die_standardized",)),
            (self.encode_time, ("time_standardized",)),
            (self.encode_relative_intensity, ("relative_intensity_single_region",)),
            (self.encode_thickness, ("thickness_scaled",)),
            (self.encode_temperature, ("temperature_scaled",)),
            (self.encode_energy, ("energy_bounds",)),
        )
        feat_list: list[torch.Tensor] = []
        for is_active, keys in encodings:
            if not is_active:
                continue
            for k in keys:
                val = cond_dev.get(k)
                if val is None:
                    raise KeyError(
                        f"FiLMGenerator expects '{k}' in conditioning dictionary."
                    )
                feat_list.append(val)
        return feat_list

    def forward(
        self, cond: dict[str, torch.Tensor]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Compute affine (gamma, beta) modulation parameters per layer."""
        target_device = self.mlp[0].weight.device
        cond_dev = {
            k: (
                v.to(target_device)
                if isinstance(v, torch.Tensor) and v.device != target_device
                else v
            )
            for k, v in cond.items()
        }
        feat_list = self._collect_conditioning_features(cond_dev)
        h = self.mlp(torch.cat(feat_list, dim=-1))
        return [
            (1.0 + gamma_proj(h), beta_proj(h))
            for gamma_proj, beta_proj in zip(self.gamma_projs, self.beta_projs)
        ]

    def get_condition_config(
        self,
        num_samples: int = 1,
        energy_scale_ev: float = 1000.0,
        extra_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Export canonical conditioning configuration matching this generator."""
        base: dict[str, Any] = {
            **self.config,
            "num_samples": num_samples,
            "energy_scale_ev": energy_scale_ev,
            "encode_die": self.encode_die,
            "encode_die_position": self.encode_die_position,
            "encode_tool": self.encode_tool,
            "encode_flux": self.encode_flux,
            "encode_time": self.encode_time,
            "encode_region": self.encode_region,
            "encode_relative_intensity": self.encode_relative_intensity,
            "encode_elements": self.encode_elements,
            "encode_energy": self.encode_energy,
            "encode_thickness": self.encode_thickness,
            "encode_temperature": self.encode_temperature,
        }
        if extra_config:
            base.update(extra_config)
        return base

    def prepare_condition_tensor(
        self,
        metadata: list[dict[str, Any]] | dict[str, Any] | pd.DataFrame | None,
        *,
        device: torch.device | None = None,
        energy_bounds: torch.Tensor | np.ndarray | None = None,
        energy_scale_ev: float = 1000.0,
        extra_config: dict[str, Any] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pack conditioning tensors using this generator's configuration."""
        cfg = self.get_condition_config(
            num_samples=_infer_metadata_batch_size(metadata),
            energy_scale_ev=energy_scale_ev,
            extra_config=extra_config,
        )
        return prepare_film_condition_tensor(
            metadata,
            config=cfg,
            device=device,
            energy_bounds=energy_bounds,
        )


def build_model_film_condition(
    model: nn.Module,
    metadata: Any,
    *,
    device: torch.device,
    energy_bounds: torch.Tensor | np.ndarray | None = None,
    region_energy_bounds: torch.Tensor | np.ndarray | None = None,
    num_samples: int | None = None,
) -> dict[str, torch.Tensor] | None:
    """Prepare merged internal + shortcut FiLM conditioning dict for a model."""
    if not getattr(model, "use_film", False):
        return None
    film_gen = getattr(model, "film_gen", None)
    shortcut_film_gen = getattr(model, "shortcut_film_gen", None)
    primary_gen = film_gen or shortcut_film_gen
    if primary_gen is None:
        return None

    # Extract primary and optional distinct shortcut FiLM condition dicts.
    energy_scale_ev = float(getattr(model, "energy_scale_ev", 1000.0))
    extra = {"num_samples": num_samples} if num_samples is not None else None
    cond = primary_gen.prepare_condition_tensor(
        metadata,
        device=device,
        energy_bounds=energy_bounds,
        energy_scale_ev=energy_scale_ev,
        extra_config=extra,
    )
    if shortcut_film_gen is not None and shortcut_film_gen is not primary_gen:
        shortcut_cond = shortcut_film_gen.prepare_condition_tensor(
            metadata,
            device=device,
            energy_bounds=energy_bounds,
            energy_scale_ev=energy_scale_ev,
            extra_config=extra,
        )
        cond = {**shortcut_cond, **cond}

    # Attach normalized regional energy bounds for sliding-window shortcuts.
    if region_energy_bounds is not None:
        scale_floor = max(energy_scale_ev, 1e-6)
        reg_t = torch.as_tensor(
            region_energy_bounds, dtype=torch.float32, device=device
        ).view(-1, 2)
        cond["region_energy_bounds"] = reg_t / scale_floor
    return cond
