"""Immutable subject chemical-element compositions and registry for GGRD-SP."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class SubjectComposition:
    """Chemical element composition associated with a measurement subject."""

    subject: str
    elements: tuple[str, ...]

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
        deduped: list[str] = []
        seen: set[str] = set()
        for elem in self.elements:
            if not isinstance(elem, str) or not elem.strip():
                raise ValueError(
                    f"Subject '{cleaned_subject}' contains invalid element symbol "
                    f"{elem!r}; expected non-empty strings."
                )
            cleaned_elem = elem.strip()
            if cleaned_elem not in seen:
                seen.add(cleaned_elem)
                deduped.append(cleaned_elem)
        object.__setattr__(self, "subject", cleaned_subject)
        object.__setattr__(self, "elements", tuple(deduped))


_PMG_ELEMENTS: tuple[str, ...] = ("Ti", "N", "O", "Cl", "Si")
_NMG_ELEMENTS: tuple[str, ...] = ("Ti", "Al", "C", "O", "Cl")
_LAO_ELEMENTS: tuple[str, ...] = ("La", "O", "C", "Hf", "Si", "N")
_ALO_ELEMENTS: tuple[str, ...] = ("Al", "O", "C", "Cl", "Hf", "Si")
_HFO_ELEMENTS: tuple[str, ...] = ("Hf", "O", "Si", "C", "Cl", "N")

SUBJECT_COMPOSITIONS: dict[str, SubjectComposition] = {
    "PMG_QC": SubjectComposition("PMG_QC", _PMG_ELEMENTS),
    "PMG_E": SubjectComposition("PMG_E", _PMG_ELEMENTS),
    "PMG_E1": SubjectComposition("PMG_E1", _PMG_ELEMENTS),
    "PMG_E2": SubjectComposition("PMG_E2", _PMG_ELEMENTS),
    "NMG_QC": SubjectComposition("NMG_QC", _NMG_ELEMENTS),
    "NMG_E": SubjectComposition("NMG_E", _NMG_ELEMENTS),
    "LAO_QC": SubjectComposition("LAO_QC", _LAO_ELEMENTS),
    "LAO_E": SubjectComposition("LAO_E", _LAO_ELEMENTS),
    "ALO_QC": SubjectComposition("ALO_QC", _ALO_ELEMENTS),
    "ALO_E": SubjectComposition("ALO_E", _ALO_ELEMENTS),
    "HFO_QC": SubjectComposition("HFO_QC", _HFO_ELEMENTS),
    "HFO_E": SubjectComposition("HFO_E", _HFO_ELEMENTS),
    # Built-in thin-film physics profiles also used as synthetic test subjects.
    "TiAlC": SubjectComposition("TiAlC", ("Al", "Ti", "C", "O", "Si", "Cl")),
    "TiN": SubjectComposition("TiN", ("Ti", "N", "O", "C", "Si", "Cl")),
    "HfO2": SubjectComposition("HfO2", ("Hf", "O", "Si", "C", "Cl")),
    "HfO2_E": SubjectComposition("HfO2_E", ("Hf", "O", "Si", "C", "Cl")),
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
