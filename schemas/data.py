"""Data generation, pairing, preprocessing, and splitting schemas (1-5)."""

import math
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from schemas.common import validate_strict_optional_seed

_VALID_SPLIT_NAMES: tuple[Literal["train", "val", "test"], ...] = (
    "train",
    "val",
    "test",
)


def _reject_bool_int(val: Any, info: Any) -> Any:
    """Reject booleans before Pydantic int coercion."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"{info.field_name} must be an integer, got {val!r}."
        )
    return val


def _reject_bool_number(val: Any, info: Any) -> Any:
    """Reject booleans and non-finite numbers before float coercion."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"{info.field_name} must be a finite number, got {val!r}."
        )
    if not math.isfinite(float(val)):
        raise ValueError(
            f"{info.field_name} must be finite, got {val!r}."
        )
    return val


def _reject_non_bool(val: Any, info: Any) -> bool:
    """Require strict boolean values without coercion."""
    if not isinstance(val, bool):
        raise ValueError(
            f"{info.field_name} must be a boolean, got {val!r}."
        )
    return val


CALIBRATION_ENERGY_REFERENCE_EV: float = 1000.0
MIN_CALIBRATION_DERIVATIVE: float = 0.05


def _validate_shift_coefficient_pair(pair: Any, order: int) -> tuple[float, float]:
    """Validate one [min_k, max_k] calibration coefficient range pair."""
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(
            f"shift_coefficient_ranges[{order}] must be a 2-element "
            f"[min, max] range, got {pair!r}."
        )
    lo_raw, hi_raw = pair
    for side, bound in (("min", lo_raw), ("max", hi_raw)):
        if (
            isinstance(bound, bool)
            or not isinstance(bound, (int, float))
            or not math.isfinite(float(bound))
        ):
            raise ValueError(
                f"shift_coefficient_ranges[{order}] {side} bound must be a "
                f"finite number, got {bound!r}."
            )
    lo, hi = float(lo_raw), float(hi_raw)
    if lo > hi:
        raise ValueError(
            f"shift_coefficient_ranges[{order}] must satisfy min <= max, "
            f"got ({lo}, {hi})."
        )
    return lo, hi


def _validate_shift_coefficient_ranges(val: Any) -> list[tuple[float, float]]:
    """Validate a non-empty list of [min_k, max_k] shift coefficient ranges."""
    if not isinstance(val, (list, tuple)) or len(val) == 0:
        raise ValueError(
            "shift_coefficient_ranges must be a non-empty list of "
            f"[min, max] pairs, got {val!r}."
        )
    return [
        _validate_shift_coefficient_pair(pair, order)
        for order, pair in enumerate(val)
    ]


def _monomial_power_bounds(u_lo: float, u_hi: float, power: int) -> tuple[float, float]:
    """Return exact (min, max) of u**power over the interval [u_lo, u_hi]."""
    if power == 0:
        return 1.0, 1.0
    p_lo = u_lo**power
    p_hi = u_hi**power
    if power % 2 == 0 and u_lo <= 0.0 <= u_hi:
        return 0.0, max(p_lo, p_hi)
    return min(p_lo, p_hi), max(p_lo, p_hi)


def _interval_derivative_lower_bound(
    u_lo: float,
    u_hi: float,
    ranges: list[tuple[float, float]],
) -> float:
    """Compute certified lower bound on g'(E) over u in [u_lo, u_hi]."""
    sum_min = 0.0
    for order in range(1, len(ranges)):
        lo, hi = ranges[order]
        p_lo, p_hi = _monomial_power_bounds(u_lo, u_hi, order - 1)
        scale = float(order)
        sum_min += min(
            lo * scale * p_lo,
            lo * scale * p_hi,
            hi * scale * p_lo,
            hi * scale * p_hi,
        )
    return 1.0 + sum_min / CALIBRATION_ENERGY_REFERENCE_EV


def _worst_case_calibration_derivative(
    energy_ev: float,
    ranges: list[tuple[float, float]],
) -> float:
    """Compute lower bound on g'(E) over all coefficient draws in ranges."""
    u = energy_ev / CALIBRATION_ENERGY_REFERENCE_EV
    sum_min = 0.0
    for order in range(1, len(ranges)):
        lo, hi = ranges[order]
        basis_deriv = order * (u ** (order - 1))
        sum_min += min(lo * basis_deriv, hi * basis_deriv)
    return 1.0 + sum_min / CALIBRATION_ENERGY_REFERENCE_EV


def _upper_bound_calibration_derivative(
    energy_ev: float,
    ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...],
) -> float:
    """Compute upper bound on g'(E) over all coefficient draws in ranges."""
    u = energy_ev / CALIBRATION_ENERGY_REFERENCE_EV
    sum_max = 0.0
    for order in range(1, len(ranges)):
        lo, hi = ranges[order]
        basis_deriv = order * (u ** (order - 1))
        sum_max += max(lo * basis_deriv, hi * basis_deriv)
    return 1.0 + sum_max / CALIBRATION_ENERGY_REFERENCE_EV


def _validate_calibration_monotonicity(
    ranges: list[tuple[float, float]],
    *,
    min_energy_ev: float = -50.0,
    max_energy_ev: float = 1500.0,
    tool_name: str | None = None,
) -> None:
    """Certify worst-case g'(E) >= MIN_CALIBRATION_DERIVATIVE via interval B&B."""
    if len(ranges) <= 1:
        return
    tool_label = f" for tool {tool_name!r}" if tool_name else ""
    u_stack: list[tuple[float, float]] = [
        (
            float(min_energy_ev) / CALIBRATION_ENERGY_REFERENCE_EV,
            float(max_energy_ev) / CALIBRATION_ENERGY_REFERENCE_EV,
        )
    ]
    max_boxes = 4096
    checked = 0
    while u_stack:
        u_lo, u_hi = u_stack.pop()
        if _interval_derivative_lower_bound(u_lo, u_hi, ranges) >= MIN_CALIBRATION_DERIVATIVE:
            continue
        u_mid = 0.5 * (u_lo + u_hi)
        e_mid = u_mid * CALIBRATION_ENERGY_REFERENCE_EV
        deriv_mid = _worst_case_calibration_derivative(e_mid, ranges)
        if deriv_mid < MIN_CALIBRATION_DERIVATIVE:
            raise ValueError(
                f"shift_coefficient_ranges{tool_label} ({ranges!r}) violates "
                f"strict monotonicity at E={e_mid:.2f} eV: worst-case "
                f"derivative={deriv_mid:.6f} < {MIN_CALIBRATION_DERIVATIVE}."
            )
        checked += 1
        if checked >= max_boxes or u_hi - u_lo <= 1e-12:
            raise ValueError(
                f"shift_coefficient_ranges{tool_label} ({ranges!r}) could not "
                f"be certified strictly monotonic (>= {MIN_CALIBRATION_DERIVATIVE}) "
                f"over [{u_lo * CALIBRATION_ENERGY_REFERENCE_EV:.2f}, "
                f"{u_hi * CALIBRATION_ENERGY_REFERENCE_EV:.2f}] eV."
            )
        u_stack.append((u_mid, u_hi))
        u_stack.append((u_lo, u_mid))


def _interval_shift_bounds(
    energy_ev: float,
    shift_coefficient_ranges: list[tuple[float, float]]
    | tuple[tuple[float, float], ...],
) -> tuple[float, float]:
    """Compute exact (min, max) polynomial shift at energy_ev over ranges."""
    u = energy_ev / CALIBRATION_ENERGY_REFERENCE_EV
    shift_min = 0.0
    shift_max = 0.0
    for order, (lo, hi) in enumerate(shift_coefficient_ranges):
        basis = u**order
        t_lo = lo * basis
        t_hi = hi * basis
        shift_min += min(t_lo, t_hi)
        shift_max += max(t_lo, t_hi)
    return shift_min, shift_max


def validate_peak_window_containment(
    *,
    subject_name: str,
    recipe_name: str,
    tool_name: str,
    region_name: str,
    region_bounds: tuple[float, float] | list[float],
    boundary_fluctuation_ev: float,
    shift_coefficient_ranges: list[tuple[float, float]]
    | tuple[tuple[float, float], ...],
    peaks: list[dict[str, Any]],
) -> None:
    """Ensure every peak stays within worst-case overlap bounds +/- 0.5*FWHM."""
    half_fluct = 0.5 * float(boundary_fluctuation_ev)
    e_start_worst = float(region_bounds[0]) + half_fluct
    e_end_worst = float(region_bounds[1]) - half_fluct
    for peak in peaks:
        center = float(peak["center"])
        fwhm = float(peak["fwhm"])
        shift_min, shift_max = _interval_shift_bounds(
            center, shift_coefficient_ranges
        )
        shifted_min = center + shift_min
        shifted_max = center + shift_max
        observed_fwhm_max = fwhm * _upper_bound_calibration_derivative(
            center, shift_coefficient_ranges
        )
        allowed_lo = e_start_worst + 0.5 * observed_fwhm_max
        allowed_hi = e_end_worst - 0.5 * observed_fwhm_max
        if shifted_min < allowed_lo or shifted_max > allowed_hi:
            raise ValueError(
                f"Calibration ranges {shift_coefficient_ranges!r} for "
                f"tool={tool_name!r}, subject={subject_name!r}, "
                f"recipe={recipe_name!r}, region={region_name!r} can shift "
                f"peak center={center} eV (FWHM={fwhm} eV) to "
                f"[{shifted_min:.4f}, {shifted_max:.4f}] eV, outside required "
                f"window [{allowed_lo:.4f}, {allowed_hi:.4f}] eV."
            )


class ToolOffsetConfig(BaseModel):
    """Synthetic energy calibration polynomial ranges and scale per tool."""

    shift_coefficient_ranges: list[tuple[float, float]] = Field(
        default_factory=lambda: [(0.0, 0.0)],
        min_length=1,
    )
    scale: float = Field(10000.0, gt=0.0)
    model_config = ConfigDict(extra="allow")

    _strict_scale = field_validator("scale", mode="before")(_reject_bool_number)

    @field_validator("shift_coefficient_ranges", mode="before")
    @classmethod
    def validate_shift_ranges(cls, val: Any) -> list[tuple[float, float]]:
        """Validate coefficient range pairs and default-domain monotonicity."""
        validated = _validate_shift_coefficient_ranges(val)
        _validate_calibration_monotonicity(
            validated, min_energy_ev=-50.0, max_energy_ev=1500.0
        )
        return validated


class ShirleyGenerationConfig(BaseModel):
    """Configuration for synthetic Shirley background generation."""

    enabled: bool = True
    step_ratio: float = Field(0.10, ge=0.0, le=1.0)
    model_config = ConfigDict(extra="allow")

    _strict_enabled = field_validator("enabled", mode="before")(_reject_non_bool)
    _strict_step_ratio = field_validator("step_ratio", mode="before")(
        _reject_bool_number
    )


def _validate_wafer_range(
    bounds: tuple[float, float] | list[float],
    name: str,
    *,
    strictly_positive: bool = False,
) -> None:
    """Validate a [min, max] wafer property range (allowing min == max)."""
    if len(bounds) != 2:
        raise ValueError(
            f"{name} must have 2 bounds [min, max], got {bounds!r}."
        )
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        raise ValueError(
            f"{name} must satisfy finite min <= max, got ({lo}, {hi})."
        )
    if strictly_positive and lo <= 0.0:
        raise ValueError(f"{name} must satisfy min > 0, got ({lo}, {hi}).")


def _reject_bool_wafer_bounds(val: Any) -> Any:
    """Reject boolean elements before Pydantic float coercion."""
    if isinstance(val, (tuple, list)) and any(isinstance(x, bool) for x in val):
        raise ValueError(
            f"Wafer property bounds must be numeric, got {val!r}."
        )
    return val


class WaferPropertiesConfig(BaseModel):
    """Wafer-level thickness (nm), temperature (C), and die_z (mm) ranges."""

    thickness_range: tuple[float, float] | list[float] = (3.0, 3.0)
    temperature_range: tuple[float, float] | list[float] = (350.0, 350.0)
    die_z_range: tuple[float, float] | list[float] = (0.0, 0.0)
    model_config = ConfigDict(extra="allow")

    reject_bool_bounds = field_validator(
        "thickness_range", "temperature_range", "die_z_range", mode="before"
    )(_reject_bool_wafer_bounds)

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        """Validate thickness_range > 0, temperature_range, and die_z_range."""
        _validate_wafer_range(
            self.thickness_range, "thickness_range", strictly_positive=True
        )
        _validate_wafer_range(self.temperature_range, "temperature_range")
        _validate_wafer_range(self.die_z_range, "die_z_range")
        return self


class WaferPropertiesOverrideConfig(BaseModel):
    """Optional per-subject override for wafer property ranges."""

    thickness_range: tuple[float, float] | list[float] | None = None
    temperature_range: tuple[float, float] | list[float] | None = None
    die_z_range: tuple[float, float] | list[float] | None = None
    model_config = ConfigDict(extra="allow")

    reject_bool_bounds = field_validator(
        "thickness_range", "temperature_range", "die_z_range", mode="before"
    )(_reject_bool_wafer_bounds)

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        """Validate any provided wafer property range overrides."""
        if self.thickness_range is not None:
            _validate_wafer_range(
                self.thickness_range, "thickness_range", strictly_positive=True
            )
        if self.temperature_range is not None:
            _validate_wafer_range(self.temperature_range, "temperature_range")
        if self.die_z_range is not None:
            _validate_wafer_range(self.die_z_range, "die_z_range")
        return self


def _validate_region_profile_shirley(
    region_name: str, profile: dict[str, Any]
) -> None:
    """Validate optional Shirley flags inside a subject region profile."""
    if "shirley_enabled" in profile and not isinstance(
        profile["shirley_enabled"], bool
    ):
        raise ValueError(
            f"Region '{region_name}' shirley_enabled must be a boolean, "
            f"got {profile['shirley_enabled']!r}."
        )
    if "shirley_step_ratio" in profile:
        ratio = profile["shirley_step_ratio"]
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(float(ratio))
            or float(ratio) < 0.0
            or float(ratio) > 1.0
        ):
            raise ValueError(
                f"Region '{region_name}' shirley_step_ratio must be a finite "
                f"float in [0.0, 1.0], got {ratio!r}."
            )


class SubjectGenerationSpec(BaseModel):
    """Active spectral regions and optional physics/element overrides for a subject."""

    regions: list[str] = Field(..., min_length=1)
    elements: list[str] | None = None
    relative_strengths: dict[str, float] = Field(default_factory=dict)
    region_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    wafer_properties: WaferPropertiesOverrideConfig | None = None
    model_config = ConfigDict(extra="allow")

    @field_validator("elements")
    @classmethod
    def validate_elements(cls, val: list[str] | None) -> list[str] | None:
        """Ensure optional explicit element symbol list is non-empty strings."""
        if val is None:
            return None
        if not val:
            raise ValueError(
                "Subject 'elements' override must be a non-empty list of strings."
            )
        cleaned: list[str] = []
        for elem in val:
            if not isinstance(elem, str) or not elem.strip():
                raise ValueError(
                    f"Subject 'elements' contains invalid symbol {elem!r}; "
                    "expected non-empty strings."
                )
            cleaned.append(elem.strip())
        return cleaned

    @field_validator("region_profiles")
    @classmethod
    def validate_region_profiles_shirley(
        cls, val: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """Validate optional Shirley overrides inside region profiles."""
        for reg_name, profile in val.items():
            _validate_region_profile_shirley(reg_name, profile)
        return val


def _validate_identifier_token(
    name: str, kind: str, *, forbid_underscore: bool = False
) -> None:
    """Ensure identifier tokens do not collide with ID delimiters."""
    if not name or not name.strip():
        raise ValueError(
            f"{kind} identifier must be a non-empty string, got {name!r}."
        )
    if "-" in name:
        raise ValueError(
            f"{kind} identifier {name!r} must not contain '-'; "
            "'-' is reserved as the measurement_id field delimiter."
        )
    if forbid_underscore and "_" in name:
        raise ValueError(
            f"{kind} identifier {name!r} must not contain '_'; "
            "'_' is reserved for predicted tool pairs '{source}_{target}'."
        )


class RecipeRegionSpec(BaseModel):
    """Binding-energy window bounds and optional raw point count per recipe."""

    bounds: tuple[float, float] | list[float]
    n_points: int | None = Field(None, gt=1)
    model_config = ConfigDict(extra="forbid")

    @field_validator("n_points", mode="before")
    @classmethod
    def validate_strict_n_points(cls, val: Any, info: Any) -> Any:
        """Reject booleans and non-integers when n_points is explicitly set."""
        if val is None:
            return None
        return _reject_bool_int(val, info)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        """Validate bounds has 2 finite elements with e_min < e_max."""
        if len(self.bounds) != 2:
            raise ValueError(
                f"Recipe region 'bounds' must have 2 values [e_min, e_max], "
                f"got {self.bounds!r}."
            )
        e_min, e_max = float(self.bounds[0]), float(self.bounds[1])
        if (
            not (math.isfinite(e_min) and math.isfinite(e_max))
            or e_min >= e_max
        ):
            raise ValueError(
                f"Recipe region 'bounds' must satisfy finite e_min < e_max, "
                f"got ({e_min}, {e_max})."
            )
        return self


RecipeRegionEntry = tuple[float, float] | list[float] | RecipeRegionSpec


def extract_recipe_region_bounds_and_points(
    spec: Any,
) -> tuple[tuple[float, float], int | None]:
    """Return ((e_min, e_max), optional_raw_n_points) from a recipe region entry."""
    if isinstance(spec, RecipeRegionSpec):
        return (float(spec.bounds[0]), float(spec.bounds[1])), spec.n_points
    if isinstance(spec, dict):
        if "bounds" not in spec:
            raise ValueError(
                f"Recipe region mapping must define 'bounds', got {spec!r}."
            )
        bounds = spec["bounds"]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(
                f"Recipe region 'bounds' must have 2 values [e_min, e_max], "
                f"got {bounds!r}."
            )
        n_pts_raw = spec.get("n_points")
        if n_pts_raw is not None and (
            isinstance(n_pts_raw, bool) or not isinstance(n_pts_raw, int)
        ):
            raise ValueError(
                f"Recipe region 'n_points' must be an integer > 1, "
                f"got {n_pts_raw!r}."
            )
        return (
            (float(bounds[0]), float(bounds[1])),
            int(n_pts_raw) if n_pts_raw is not None else None,
        )
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        return (float(spec[0]), float(spec[1])), None
    raise ValueError(
        f"Recipe region spec must be [e_min, e_max] or "
        f"{{bounds: [e_min, e_max], n_points: int}}, got {spec!r}."
    )


def _validate_recipe_bounds(
    recipes: dict[str, dict[str, RecipeRegionEntry]]
) -> None:
    """Validate recipe names, region lists, [e_min, e_max] bounds, and counts."""
    for recipe_name, region_map in recipes.items():
        _validate_identifier_token(recipe_name, "Recipe")
        if not region_map:
            raise ValueError(
                f"Recipe '{recipe_name}' must probe at least one spectral region."
            )
        for region_name, entry in region_map.items():
            bounds, raw_n_pts = extract_recipe_region_bounds_and_points(entry)
            e_min, e_max = float(bounds[0]), float(bounds[1])
            if (
                not (math.isfinite(e_min) and math.isfinite(e_max))
                or e_min >= e_max
            ):
                raise ValueError(
                    f"Recipe '{recipe_name}' region '{region_name}' energy range "
                    f"must satisfy finite e_min < e_max, got ({e_min}, {e_max})."
                )
            if raw_n_pts is not None and raw_n_pts <= 1:
                raise ValueError(
                    f"Recipe '{recipe_name}' region '{region_name}' n_points "
                    f"must be > 1, got {raw_n_pts!r}."
                )


def _validate_tool_counts(
    subj_name: str, recipe_name: str, tool_counts: dict[str, int]
) -> int:
    """Validate tool names and non-negative integer counts for one group."""
    if not tool_counts:
        raise ValueError(
            f"subject_recipes['{subj_name}']['{recipe_name}'] must specify "
            "at least one tool count."
        )
    subtotal = 0
    for tool_name, count in tool_counts.items():
        _validate_identifier_token(tool_name, "Tool", forbid_underscore=True)
        if count < 0:
            raise ValueError(
                f"Measurement count for ({subj_name!r}, {recipe_name!r}, "
                f"{tool_name!r}) must be a non-negative integer, got {count!r}."
            )
        subtotal += count
    return subtotal


def _validate_subject_recipe_schedule(
    subjects: dict[str, SubjectGenerationSpec],
    recipes: dict[str, dict[str, RecipeRegionEntry]],
    subject_recipes: dict[str, dict[str, dict[str, int]]],
) -> None:
    """Validate subject -> recipe -> {tool: count} schedule and tools."""
    total_measurements = 0
    for subj_name, recipe_map in subject_recipes.items():
        if subj_name not in subjects:
            raise ValueError(
                f"subject_recipes references unknown subject '{subj_name}'. "
                f"Defined subjects: {sorted(subjects.keys())}."
            )
        if not recipe_map:
            raise ValueError(
                f"subject_recipes['{subj_name}'] must assign at least one recipe."
            )
        for recipe_name, tool_counts in recipe_map.items():
            if recipe_name not in recipes:
                raise ValueError(
                    f"subject_recipes['{subj_name}'] references unknown recipe "
                    f"'{recipe_name}'. Defined recipes: {sorted(recipes.keys())}."
                )
            total_measurements += _validate_tool_counts(
                subj_name, recipe_name, tool_counts
            )
    if total_measurements <= 0:
        raise ValueError(
            "subject_recipes must specify at least one (subject, recipe, tool) "
            "group with measurement count > 0."
        )


def _validate_schedule_without_subjects(
    recipes: dict[str, dict[str, RecipeRegionEntry]],
    subject_recipes: dict[str, dict[str, dict[str, int]]],
) -> None:
    """Validate recipe references, tool counts, and tokens without subjects."""
    total_measurements = 0
    for subj_name, recipe_map in subject_recipes.items():
        _validate_identifier_token(subj_name, "Subject")
        if not recipe_map:
            raise ValueError(
                f"subject_recipes['{subj_name}'] must assign at least one recipe."
            )
        for recipe_name, tool_counts in recipe_map.items():
            if recipe_name not in recipes:
                raise ValueError(
                    f"subject_recipes['{subj_name}'] references unknown recipe "
                    f"'{recipe_name}'. Defined recipes: {sorted(recipes.keys())}."
                )
            total_measurements += _validate_tool_counts(
                subj_name, recipe_name, tool_counts
            )
    if total_measurements <= 0:
        raise ValueError(
            "subject_recipes must specify at least one (subject, recipe, tool) "
            "group with measurement count > 0."
        )


def _validate_interval_hours_range(
    interval_range: tuple[float, float] | list[float]
) -> None:
    """Validate interval_hours_range has 2 finite bounds with 0 <= min < max."""
    if len(interval_range) != 2:
        raise ValueError(
            f"interval_hours_range must have 2 bounds, got {interval_range!r}."
        )
    lo, hi = float(interval_range[0]), float(interval_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi <= lo:
        raise ValueError(
            "interval_hours_range must satisfy finite 0 <= min < max, "
            f"got ({lo}, {hi})."
        )


def _validate_boundary_fluctuation_and_delta_e(
    recipes: dict[str, dict[str, RecipeRegionEntry]],
    boundary_fluctuation_ev: float,
    delta_e_ev: float | None,
    n_points: int,
) -> None:
    """Validate worst-case overlap span (> 0) and target grid strictly ascending."""
    half_fluct = 0.5 * float(boundary_fluctuation_ev)
    step = float(delta_e_ev) if delta_e_ev is not None else None
    for recipe_name, region_map in recipes.items():
        for region_name, entry in region_map.items():
            bounds, _ = extract_recipe_region_bounds_and_points(entry)
            e_min, e_max = float(bounds[0]), float(bounds[1])
            span = e_max - e_min
            e_start_worst = e_min + half_fluct
            e_end_worst = e_max - half_fluct
            if boundary_fluctuation_ev >= span or e_start_worst >= e_end_worst:
                raise ValueError(
                    f"Recipe '{recipe_name}' region '{region_name}' nominal "
                    f"span ({span} eV) must exceed boundary_fluctuation_ev "
                    f"({boundary_fluctuation_ev} eV)."
                )
            if step is not None:
                compute_delta_e_point_count(
                    e_start_worst,
                    e_end_worst,
                    step,
                    recipe_name,
                    region_name,
                )
            elif (e_end_worst - e_start_worst) / (n_points - 1) <= math.ulp(
                max(abs(e_start_worst), abs(e_end_worst))
            ):
                raise ValueError(
                    f"Recipe '{recipe_name}' region '{region_name}' worst-case "
                    f"overlap [{e_start_worst}, {e_end_worst}] cannot resolve "
                    f"{n_points} distinct float64 grid points."
                )


def _validate_configured_profile_peaks_in_windows(
    cfg: "DataGenerationConfig",
    subjects: dict[str, SubjectGenerationSpec],
) -> None:
    """Validate peaks in explicitly configured region_profiles against windows."""
    for subj_name, recipe_map in cfg.subject_recipes.items():
        subj_spec = subjects[subj_name]
        if not subj_spec.region_profiles:
            continue
        active_subj_regions = set(subj_spec.regions)
        for recipe_name, tool_counts in recipe_map.items():
            rcp_regions = cfg.recipes[recipe_name]
            common_regions = active_subj_regions & set(rcp_regions)
            _validate_subject_recipe_profiles_for_tools(
                cfg,
                subj_name,
                recipe_name,
                tool_counts,
                common_regions,
                subj_spec.region_profiles,
            )


def _validate_subject_recipe_profiles_for_tools(
    cfg: "DataGenerationConfig",
    subj_name: str,
    recipe_name: str,
    tool_counts: dict[str, int],
    common_regions: set[str],
    region_profiles: dict[str, dict[str, Any]],
) -> None:
    """Check explicit region_profile peaks for all active tools in one group."""
    rcp_regions = cfg.recipes[recipe_name]
    for tool_name, count in tool_counts.items():
        if count <= 0:
            continue
        tool_cfg = cfg.tool_offsets.get(tool_name)
        ranges = (
            tool_cfg.shift_coefficient_ranges
            if tool_cfg is not None
            else [(0.0, 0.0)]
        )
        for region_name in common_regions:
            profile = region_profiles.get(region_name)
            peaks = profile.get("peaks") if isinstance(profile, dict) else None
            if not isinstance(peaks, list) or not peaks:
                continue
            bounds, _ = extract_recipe_region_bounds_and_points(
                rcp_regions[region_name]
            )
            validate_peak_window_containment(
                subject_name=subj_name,
                recipe_name=recipe_name,
                tool_name=tool_name,
                region_name=region_name,
                region_bounds=bounds,
                boundary_fluctuation_ev=cfg.boundary_fluctuation_ev,
                shift_coefficient_ranges=ranges,
                peaks=peaks,
            )


class DataGenerationConfig(BaseModel):
    """Synthetic multi-subject and recipe-driven generation parameters."""

    recipes: dict[str, dict[str, RecipeRegionEntry]] = Field(
        ..., min_length=1
    )
    subject_recipes: dict[str, dict[str, dict[str, int]]] = Field(
        ..., min_length=1
    )
    n_die: int = Field(9, ge=1)
    n_points: int = Field(100, gt=1)
    region_point_variation_ratio: float = Field(0.0, ge=0.0, lt=1.0)
    boundary_fluctuation_ev: float = Field(0.0, ge=0.0)
    delta_e_ev: float | None = Field(None, gt=0.0)
    measurements_per_t7_code: int = Field(10, gt=0)
    interval_hours_range: tuple[float, float] | list[float] = (4.0, 24.0)
    die_variation_std: float = Field(0.03, ge=0.0)
    noise_relative_std: float = Field(0.015, ge=0.0)
    background_relative_strength: float = Field(0.5, gt=0.0)
    seed: int | None = Field(None, ge=0)
    tool_offsets: dict[str, ToolOffsetConfig] = Field(default_factory=dict)
    shirley_background: ShirleyGenerationConfig = Field(
        default_factory=ShirleyGenerationConfig
    )
    wafer_properties: WaferPropertiesConfig = Field(
        default_factory=WaferPropertiesConfig
    )
    model_config = ConfigDict(extra="allow")

    _strict_ints = field_validator(
        "n_die", "n_points", "measurements_per_t7_code", mode="before"
    )(_reject_bool_int)
    _strict_floats = field_validator(
        "background_relative_strength",
        "region_point_variation_ratio",
        "boundary_fluctuation_ev",
        mode="before",
    )(_reject_bool_number)

    @field_validator("seed", mode="before")
    @classmethod
    def validate_strict_seed(cls, val: Any, info: Any) -> Any:
        """Reject booleans and non-integers when seed is set."""
        if val is None:
            return None
        return _reject_bool_int(val, info)

    @field_validator("delta_e_ev", mode="before")
    @classmethod
    def validate_strict_delta_e_ev(cls, val: Any, info: Any) -> Any:
        """Reject booleans and non-finite values when delta_e_ev is set."""
        if val is None:
            return None
        return _reject_bool_number(val, info)

    @field_validator("subject_recipes", mode="before")
    @classmethod
    def validate_strict_tool_counts(cls, val: Any) -> Any:
        """Reject boolean or non-integer counts before Pydantic coercion."""
        if not isinstance(val, dict):
            return val
        for subj_name, recipe_map in val.items():
            if not isinstance(recipe_map, dict):
                continue
            for recipe_name, tool_counts in recipe_map.items():
                if not isinstance(tool_counts, dict):
                    continue
                for tool_name, count in tool_counts.items():
                    if isinstance(count, bool) or not isinstance(count, int):
                        raise ValueError(
                            f"Measurement count for ({subj_name!r}, "
                            f"{recipe_name!r}, {tool_name!r}) must be an "
                            f"integer, got {count!r}."
                        )
        return val

    def _validate_extra_subjects(self) -> dict[str, SubjectGenerationSpec] | None:
        """Validate standalone inline 'subjects' mapping when supplied."""
        extra = self.model_extra or {}
        if "subjects" not in extra or extra["subjects"] is None:
            return None
        raw_subjects = extra["subjects"]
        if not isinstance(raw_subjects, dict) or not raw_subjects:
            raise ValueError(
                "data_generation.subjects must be a non-empty dict when provided."
            )
        parsed: dict[str, SubjectGenerationSpec] = {}
        for subj_name, spec in raw_subjects.items():
            _validate_identifier_token(str(subj_name), "Subject")
            parsed[str(subj_name)] = (
                spec
                if isinstance(spec, SubjectGenerationSpec)
                else SubjectGenerationSpec.model_validate(spec)
            )
        return parsed

    @model_validator(mode="after")
    def validate_generation_structure(self) -> Self:
        """Validate identifiers, bounds, intervals, and schedule."""
        for tool_name in self.tool_offsets:
            _validate_identifier_token(tool_name, "Tool", forbid_underscore=True)
        _validate_recipe_bounds(self.recipes)
        _validate_interval_hours_range(self.interval_hours_range)
        if self.region_point_variation_ratio > 0.0 and self.n_points < 4:
            raise ValueError(
                f"n_points must be >= 4 when region_point_variation_ratio > 0.0, "
                f"got n_points={self.n_points} with "
                f"region_point_variation_ratio={self.region_point_variation_ratio}."
            )
        inline_subjects = self._validate_extra_subjects()
        if inline_subjects is not None:
            _validate_subject_recipe_schedule(
                inline_subjects, self.recipes, self.subject_recipes
            )
        else:
            _validate_schedule_without_subjects(
                self.recipes, self.subject_recipes
            )
        _validate_boundary_fluctuation_and_delta_e(
            self.recipes,
            self.boundary_fluctuation_ev,
            self.delta_e_ev,
            self.n_points,
        )
        all_bounds = [
            extract_recipe_region_bounds_and_points(entry)[0]
            for region_map in self.recipes.values()
            for entry in region_map.values()
        ]
        min_recipe_energy = min((b[0] for b in all_bounds), default=0.0)
        max_recipe_energy = max((b[1] for b in all_bounds), default=1500.0)
        for tool_name, tool_cfg in self.tool_offsets.items():
            _validate_calibration_monotonicity(
                tool_cfg.shift_coefficient_ranges,
                min_energy_ev=min(-50.0, min_recipe_energy - 100.0),
                max_energy_ev=max(1500.0, max_recipe_energy + 100.0),
                tool_name=tool_name,
            )
        if inline_subjects is not None:
            _validate_configured_profile_peaks_in_windows(
                self, inline_subjects
            )
        return self


def compute_delta_e_point_count(
    e_min: float,
    e_max: float,
    delta_e_ev: float,
    recipe_name: str,
    region_name: str,
) -> int:
    """Return grid point count for [e_min, e_max] at fixed delta_e_ev."""
    step = float(delta_e_ev)
    n_pts = int(math.floor((float(e_max) - float(e_min)) / step + 1e-9)) + 1
    if n_pts < 3:
        raise ValueError(
            f"Recipe '{recipe_name}' region '{region_name}' "
            f"bounds [{e_min}, {e_max}] with delta_e_ev={step} "
            f"produce only {n_pts} point(s); expected >= 3."
        )
    return n_pts


class PairingConfig(BaseModel):
    """Source-to-target temporal bipartite matching parameters."""

    time_threshold_hours: float = Field(12.0, gt=0.0)
    subject_time_threshold_hours: dict[str, float] = Field(default_factory=dict)
    method: Literal["optimal", "greedy"] = "optimal"
    source_tool: str | None = None
    target_tool: str | None = None
    subject: str | None = None
    match_t7_code: bool = True
    match_recipe: bool = True
    model_config = ConfigDict(extra="allow")

    _strict_pairing_bool = field_validator(
        "match_t7_code", "match_recipe", mode="before"
    )(_reject_non_bool)

    @model_validator(mode="after")
    def validate_distinct_tools(self) -> Self:
        """Reject identical source_tool and target_tool values."""
        if (
            self.source_tool
            and self.target_tool
            and self.source_tool == self.target_tool
        ):
            raise ValueError(
                "source_tool and target_tool cannot be identical "
                f"('{self.source_tool}')."
            )
        return self

    @field_validator("subject_time_threshold_hours")
    @classmethod
    def validate_subject_time_thresholds(
        cls, val: dict[str, float]
    ) -> dict[str, float]:
        """Ensure per-subject pairing thresholds are positive floats."""
        for subj, thresh in val.items():
            if not str(subj).strip():
                raise ValueError(
                    "subject_time_threshold_hours keys must be non-empty strings."
                )
            if thresh <= 0.0:
                raise ValueError(
                    f"subject_time_threshold_hours[{subj!r}] must be > 0.0, "
                    f"got {thresh}."
                )
        return val


class NormalizationConfig(BaseModel):
    """Physical spectral flux and intensity normalization options."""

    normalization_mode: Literal[
        "by_total_flux_single_die",
        "by_regional_max_intensity",
        "by_regional_max_intensity_of_source",
        "by_mean_intensity_single_die",
        "no_normalization",
    ] = "by_total_flux_single_die"
    eps: float = Field(1e-6, gt=0.0)
    model_config = ConfigDict(extra="allow")


class StandardizationConfig(BaseModel):
    """Source-tool train-only spectral intensity RMS standardization options."""

    enabled: bool = False
    eps: float = Field(1e-6, gt=0.0)
    source_tool: str | None = None
    model_config = ConfigDict(extra="allow")


class SubjectSplitRatios(BaseModel):
    """Per-subject train/val/test split ratios summing to 1.0."""

    train: float = Field(0.0, ge=0.0, le=1.0)
    val: float = Field(0.0, ge=0.0, le=1.0)
    test: float = Field(0.0, ge=0.0, le=1.0)
    model_config = ConfigDict(extra="forbid")

    _strict_ratios = field_validator("train", "val", "test", mode="before")(
        _reject_bool_number
    )

    @model_validator(mode="after")
    def validate_sum_to_one(self) -> Self:
        """Ensure per-subject split ratios are finite and sum to 1.0."""
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-4:
            raise ValueError(
                f"Subject split ratios must sum to 1.0, got {total:.4f} "
                f"(train={self.train}, val={self.val}, test={self.test})."
            )
        return self


def _normalize_direct_split_ids(
    raw_items: list[str], split_name: str
) -> set[str]:
    """Strip IDs for one direct split and reject empty identifiers."""
    cleaned: set[str] = set()
    for raw_item in raw_items:
        item = str(raw_item).strip()
        if not item:
            raise ValueError(
                f"direct_assignment['{split_name}'] contains an empty "
                "measurement ID."
            )
        cleaned.add(item)
    return cleaned


def _validate_direct_assignment_mapping(
    assignment: dict[str, list[str]] | None,
) -> None:
    """Validate direct_assignment keys and reject cross-split overlaps."""
    if not assignment:
        raise ValueError(
            "method='direct' requires 'direct_assignment' mapping."
        )
    unknown = sorted(set(assignment.keys()) - set(_VALID_SPLIT_NAMES))
    if unknown:
        raise ValueError(
            f"Unknown split keys in direct_assignment: {unknown}. "
            f"Expected subset of {_VALID_SPLIT_NAMES}."
        )
    set_train = _normalize_direct_split_ids(assignment.get("train", []), "train")
    set_val = _normalize_direct_split_ids(assignment.get("val", []), "val")
    set_test = _normalize_direct_split_ids(assignment.get("test", []), "test")
    overlap_tv = set_train & set_val
    overlap_tt = set_train & set_test
    overlap_vt = set_val & set_test
    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            "Direct assignment contains overlapping measurement sessions: "
            f"train&val={overlap_tv}, train&test={overlap_tt}, "
            f"val&test={overlap_vt}"
        )


class SplittingConfig(BaseModel):
    """Session-level train-val-test partitioning parameters."""

    method: Literal["random", "direct", "subject"] = "random"
    train_ratio: float = Field(0.5, ge=0.0, le=1.0)
    val_ratio: float = Field(0.2, ge=0.0, le=1.0)
    test_ratio: float = Field(0.3, ge=0.0, le=1.0)
    seed: int | None = Field(None, ge=0)
    source_tool: str | None = None
    target_tool: str | None = None
    allow_unassigned: bool = False
    split_column: str = "split"
    direct_assignment: dict[str, list[str]] | None = None
    subject_splits: dict[str, SubjectSplitRatios] | None = None
    model_config = ConfigDict(extra="allow")

    _strict_ratios = field_validator(
        "train_ratio", "val_ratio", "test_ratio", mode="before"
    )(_reject_bool_number)

    @field_validator("seed", mode="before")
    @classmethod
    def validate_strict_seed(cls, val: Any) -> int | None:
        """Reject booleans and non-integers when seed is set."""
        return validate_strict_optional_seed(val, "splitting.seed")

    def _validate_subject_splits(self) -> None:
        """Validate per-subject split ratios and train/eval coverage."""
        if not self.subject_splits:
            raise ValueError(
                "method='subject' requires non-empty 'subject_splits' mapping."
            )
        seen: set[str] = set()
        has_train = False
        has_eval = False
        for raw_subj, ratios in self.subject_splits.items():
            subj = raw_subj.strip()
            if not subj:
                raise ValueError(
                    "subject_splits contains an empty subject name."
                )
            if subj in seen:
                raise ValueError(
                    f"Duplicate subject name '{subj}' in subject_splits."
                )
            seen.add(subj)
            if ratios.train > 0.0:
                has_train = True
            if ratios.val > 0.0 or ratios.test > 0.0:
                has_eval = True

        if not has_train:
            raise ValueError(
                "method='subject' requires at least one subject with "
                "train > 0.0 in 'subject_splits'."
            )
        if not has_eval:
            raise ValueError(
                "method='subject' requires at least one subject with "
                "val > 0.0 or test > 0.0 in 'subject_splits'."
            )

    @model_validator(mode="after")
    def validate_ratios_sum_to_one(self) -> Self:
        """Verify partition ratios sum to 1.0 or assignment mapping is set."""
        if self.method == "random":
            total = self.train_ratio + self.val_ratio + self.test_ratio
            if abs(total - 1.0) > 1e-4:
                raise ValueError(
                    f"Partition ratios must sum to 1.0, got {total:.4f} "
                    f"(train={self.train_ratio}, val={self.val_ratio}, "
                    f"test={self.test_ratio})."
                )
            if self.train_ratio == 0.0 or self.val_ratio + self.test_ratio == 0.0:
                raise ValueError(
                    f"Unsupported random split ratios: train={self.train_ratio}, "
                    f"val={self.val_ratio}, test={self.test_ratio}. Expected a "
                    "positive train_ratio and at least one positive evaluation "
                    "ratio."
                )
        elif self.method == "direct":
            _validate_direct_assignment_mapping(self.direct_assignment)
        elif self.method == "subject":
            self._validate_subject_splits()
        return self
