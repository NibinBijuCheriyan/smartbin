"""Canonical class contract shared by training, evaluation, and inference.

The deployed EfficientNet artifact is a legacy five-output model.  New models
should use ``TARGET_CLASSIFIER_CLASSES`` so that every routing class is
represented and abstention is explicit.
"""

from __future__ import annotations

from typing import Iterable


ROUTING_CLASSES = (
    "plastic",
    "paper",
    "metal",
    "glass",
    "organic_waste",
    "other",
)

UNKNOWN_CLASS = "unknown"
TARGET_CLASSIFIER_CLASSES = ROUTING_CLASSES + (UNKNOWN_CLASS,)

# Output order baked into the currently deployed TFLite model.
LEGACY_MODEL_CLASSES = (
    "plastic",
    "paper",
    "metal",
    "organic_waste",
    "none",
)

LABEL_ALIASES = {
    "cardboard": "paper",
    "organic": "organic_waste",
    "organic waste": "organic_waste",
    "food_waste": "organic_waste",
    "food waste": "organic_waste",
    "trash": "other",
    "e-waste": "other",
    "e_waste": "other",
    "background": UNKNOWN_CLASS,
    "empty": UNKNOWN_CLASS,
    "none": UNKNOWN_CLASS,
    "reject": UNKNOWN_CLASS,
}


def canonicalize_label(label: str) -> str:
    """Return the canonical label for a dataset or model label.

    Unknown strings are mapped to ``unknown`` rather than being allowed to
    become new classes accidentally.
    """
    normalized = str(label).strip().lower().replace("-", "_")
    normalized = LABEL_ALIASES.get(normalized, normalized)
    if normalized in TARGET_CLASSIFIER_CLASSES:
        return normalized
    return UNKNOWN_CLASS


def is_abstention(label: str) -> bool:
    """Whether *label* means the classifier declined to route the item."""
    return canonicalize_label(label) == UNKNOWN_CLASS


def validate_class_names(class_names: Iterable[str], *, target: bool = False) -> None:
    """Validate an ordered model vocabulary and raise a useful error."""
    actual = tuple(class_names)
    expected = TARGET_CLASSIFIER_CLASSES if target else LEGACY_MODEL_CLASSES
    if actual != expected:
        raise ValueError(
            f"Classifier class order mismatch: expected {expected}, got {actual}. "
            "Class order is part of the model artifact and must not be reordered."
        )
