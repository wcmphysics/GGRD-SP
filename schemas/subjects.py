"""Immutable subject info catalog, chemical compositions, and registry."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.data import (
    WaferPropertiesOverrideConfig,
    _validate_region_profile_shirley,
)


def _validate_clean_elements(elements: list[str], context: str) -> list[str]:
    """Validate non-empty list of unique non-empty element symbols."""
    if not elements:
        raise ValueError(
            f"{context} must specify a non-empty list of element symbols."
        )
    deduped: list[str] = []
    seen: set[str] = set()
    for elem in elements:
        if not isinstance(elem, str) or not elem.strip():
            raise ValueError(
                f"{context} contains invalid element symbol {elem!r}; "
                "expected non-empty strings."
            )
        cleaned = elem.strip()
        if cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)
    return deduped


def _validate_estimated_atomic_percentage(
    pct_map: dict[str, float], elements: list[str]
) -> dict[str, float]:
    """Validate keys match elements, finite [0, 100], summing to 100 +/- 0.5."""
    elem_set = set(elements)
    pct_keys = set(pct_map.keys())
    if pct_keys != elem_set:
        raise ValueError(
            "estimated_atomic_percentage keys must match elements exactly: "
            f"missing={sorted(elem_set - pct_keys)}, "
            f"extra={sorted(pct_keys - elem_set)}."
        )
    validated: dict[str, float] = {}
    for elem, raw_val in pct_map.items():
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(
                f"estimated_atomic_percentage[{elem!r}] must be a finite "
                f"number in [0.0, 100.0], got {raw_val!r}."
            )
        val = float(raw_val)
        if not math.isfinite(val) or not (0.0 <= val <= 100.0):
            raise ValueError(
                f"estimated_atomic_percentage[{elem!r}] must lie in "
                f"[0.0, 100.0], got {val!r}."
            )
        validated[elem] = val
    total = sum(validated.values())
    if abs(total - 100.0) > 0.5:
        raise ValueError(
            f"estimated_atomic_percentage values must sum to 100.0 +/- 0.5, "
            f"got {total:.4f} ({validated})."
        )
    return validated


class SubjectInfoSpec(BaseModel):
    """Unified subject metadata and optional pseudo-data synthesis profile."""

    description: str = Field(..., min_length=1)
    elements: list[str] = Field(..., min_length=1)
    estimated_atomic_percentage: dict[str, float] = Field(..., min_length=1)
    regions: list[str] = Field(default_factory=list)
    relative_strengths: dict[str, float] = Field(default_factory=dict)
    region_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    wafer_properties: WaferPropertiesOverrideConfig | None = None
    model_config = ConfigDict(extra="allow")

    @field_validator("description")
    @classmethod
    def validate_description(cls, val: str) -> str:
        """Require a non-empty stripped description string."""
        cleaned = val.strip()
        if not cleaned:
            raise ValueError(
                "Subject 'description' must be a non-empty string."
            )
        return cleaned

    @field_validator("elements")
    @classmethod
    def validate_elements(cls, val: list[str]) -> list[str]:
        """Validate non-empty unique element symbol strings."""
        return _validate_clean_elements(val, "Subject 'elements'")

    @field_validator("region_profiles")
    @classmethod
    def validate_region_profiles_shirley(
        cls, val: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """Validate optional Shirley overrides inside region profiles."""
        for reg_name, profile in val.items():
            _validate_region_profile_shirley(reg_name, profile)
        return val

    @model_validator(mode="after")
    def validate_atomic_percentage_consistency(self) -> Self:
        """Ensure estimated_atomic_percentage matches elements and sums to ~100."""
        self.estimated_atomic_percentage = _validate_estimated_atomic_percentage(
            self.estimated_atomic_percentage, self.elements
        )
        return self


@dataclass(frozen=True)
class SubjectComposition:
    """Chemical element composition associated with a measurement subject."""

    subject: str
    elements: tuple[str, ...]
    description: str = ""

    def __post_init__(self) -> None:
        """Validate subject identifier and deduplicate non-empty elements."""
        if not isinstance(self.subject, str) or not self.subject.strip():
            raise ValueError(
                f"Subject identifier must be a non-empty string, got {self.subject!r}."
            )
        cleaned_subject = self.subject.strip()
        if "-" in cleaned_subject:
            raise ValueError(
                f"Subject identifier {cleaned_subject!r} must not contain '-'; "
                "'-' is reserved as the measurement_id field delimiter."
            )
        if isinstance(self.elements, (str, bytes)) or not self.elements:
            raise ValueError(
                f"Subject '{cleaned_subject}' must specify a non-empty tuple of "
                f"element symbols, got {self.elements!r}."
            )
        deduped = _validate_clean_elements(
            list(self.elements), f"Subject '{cleaned_subject}'"
        )
        object.__setattr__(self, "subject", cleaned_subject)
        object.__setattr__(self, "elements", tuple(deduped))


_PMG_ELEMENTS: tuple[str, ...] = ("Ti", "N", "O", "Cl", "Si")
_NMG_ELEMENTS: tuple[str, ...] = ("Ti", "Al", "C", "O", "Cl")
_LAO_ELEMENTS: tuple[str, ...] = ("La", "O", "C", "Hf", "Si", "N")
_ALO_ELEMENTS: tuple[str, ...] = ("Al", "O", "C", "Cl", "Hf", "Si")
_HFO_ELEMENTS: tuple[str, ...] = ("Hf", "O", "Si", "C", "Cl", "N")

SUBJECT_COMPOSITIONS: dict[str, SubjectComposition] = {
    "PMG_QC": SubjectComposition(
        "PMG_QC",
        _PMG_ELEMENTS,
        "ALD TiN on SiO2 (QC fixed recipe; Cl impurity from TiCl4 precursor)",
    ),
    "PMG_E": SubjectComposition(
        "PMG_E",
        _PMG_ELEMENTS,
        "ALD TiN on SiO2 (EXP varied thickness/temperature & surface oxidation; Cl impurity from TiCl4 precursor)",
    ),
    "PMG_E1": SubjectComposition(
        "PMG_E1",
        _PMG_ELEMENTS,
        "ALD TiN on SiO2 (EXP thin/low-temperature regime; Cl impurity from TiCl4 precursor)",
    ),
    "PMG_E2": SubjectComposition(
        "PMG_E2",
        _PMG_ELEMENTS,
        "ALD TiN on SiO2 (EXP thick/high-temperature regime; Cl impurity from TiCl4 precursor)",
    ),
    "NMG_QC": SubjectComposition(
        "NMG_QC",
        _NMG_ELEMENTS,
        "ALD TiAlC metal gate on SiO2 (QC fixed recipe; Cl precursor impurity)",
    ),
    "NMG_E": SubjectComposition(
        "NMG_E",
        _NMG_ELEMENTS,
        "ALD TiAlC metal gate on SiO2 (EXP Al-enriched varied thickness/temperature; Cl precursor impurity)",
    ),
    "LAO_QC": SubjectComposition(
        "LAO_QC",
        _LAO_ELEMENTS,
        "La2O3 cap on HfO2/SiON/Si stack (QC fixed recipe; adventitious C)",
    ),
    "LAO_E": SubjectComposition(
        "LAO_E",
        _LAO_ELEMENTS,
        "La2O3 cap on HfO2/SiON/Si stack (EXP La-rich varied thickness/temperature)",
    ),
    "ALO_QC": SubjectComposition(
        "ALO_QC",
        _ALO_ELEMENTS,
        "ALD Al2O3 on HfO2/SiO2/Si stack (QC fixed recipe; Cl precursor impurity)",
    ),
    "ALO_E": SubjectComposition(
        "ALO_E",
        _ALO_ELEMENTS,
        "ALD Al2O3 on HfO2/SiO2/Si stack (EXP thick Al2O3 varied thickness/temperature; Cl impurity)",
    ),
    "HFO_QC": SubjectComposition(
        "HFO_QC",
        _HFO_ELEMENTS,
        "ALD HfO2 on SiON/Si stack (QC fixed recipe; Cl impurity from HfCl4 precursor)",
    ),
    "HFO_E": SubjectComposition(
        "HFO_E",
        _HFO_ELEMENTS,
        "ALD HfO2 on SiON/Si stack (EXP thick HfO2 varied thickness/temperature; Cl impurity)",
    ),
    # Built-in thin-film physics profiles also used as synthetic test subjects.
    "TiAlC": SubjectComposition(
        "TiAlC",
        ("Al", "Ti", "C", "O", "Si", "Cl"),
        "Built-in TiAlC thin-film profile on SiO2/Si",
    ),
    "TiN": SubjectComposition(
        "TiN",
        ("Ti", "N", "O", "C", "Si", "Cl"),
        "Built-in TiN thin-film profile on SiO2/Si",
    ),
    "HfO2": SubjectComposition(
        "HfO2",
        ("Hf", "O", "Si", "C", "Cl"),
        "Built-in HfO2 thin-film profile on SiO2/Si",
    ),
    "HfO2_E": SubjectComposition(
        "HfO2_E",
        ("Hf", "O", "Si", "C", "Cl"),
        "Built-in HfO2 EXP thin-film profile on SiO2/Si",
    ),
}


def get_subject_composition(subject: str) -> SubjectComposition:
    """Return the registered SubjectComposition for a subject identifier."""
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError(
            f"Subject identifier must be a non-empty string, got {subject!r}."
        )
    key = subject.strip()
    if key not in SUBJECT_COMPOSITIONS:
        raise KeyError(
            f"Unknown subject '{key}' with no registered SubjectComposition. "
            f"Registered subjects: {sorted(SUBJECT_COMPOSITIONS)}. "
            "Register it in SUBJECT_COMPOSITIONS or specify explicit elements "
            "via film.subject_elements or data_generation.subjects.<subject>.elements."
        )
    return SUBJECT_COMPOSITIONS[key]


def get_subject_elements(subject: str) -> tuple[str, ...]:
    """Return the chemical element symbols tuple for a registered subject."""
    return get_subject_composition(subject).elements


def build_subject_elements_map(subjects: Iterable[str]) -> dict[str, list[str]]:
    """Build a sorted element-list mapping for registered subject identifiers."""
    return {
        str(s).strip(): sorted(get_subject_elements(str(s)))
        for s in subjects
    }
