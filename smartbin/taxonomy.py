"""Canonical class contract shared by training, evaluation, and inference.

Unified 5-class taxonomy for the Cashcrow Smartbin pipeline:
plastic, paper, metal, glass, organic.

The deployed EfficientNet TFLite model uses a legacy vocabulary
(plastic, paper, metal, organic_waste, none) — the ``LABEL_ALIASES``
map ensures its outputs are canonicalized to the 5-class contract.
"""

from __future__ import annotations

from typing import Iterable


ROUTING_CLASSES = (
    "plastic",
    "paper",
    "metal",
    "glass",
    "organic",
)

UNKNOWN_CLASS = "unknown"
TARGET_CLASSIFIER_CLASSES = ROUTING_CLASSES + (UNKNOWN_CLASS,)

# Output order baked into the legacy 5-class EfficientNet TFLite model.
# This model does NOT support ``glass``; detections of glass skip the refiner.
LEGACY_MODEL_CLASSES = (
    "plastic",
    "paper",
    "metal",
    "organic_waste",
    "none",
)

# Output order baked into the 6-class Hailo / ONNX EfficientNet-B0 classifier.
HAILO_6CLASS_MODEL_CLASSES = (
    "Glass",
    "Metal",
    "none",
    "Organic",
    "Paper",
    "Plastic",
)

LABEL_ALIASES = {
    # Paper variants
    "cardboard": "paper",
    # Organic variants — legacy model outputs "organic_waste"
    "organic_waste": "organic",
    "organic waste": "organic",
    "food_waste": "organic",
    "food waste": "organic",
    # Catch-all / removed classes → unknown
    "other": UNKNOWN_CLASS,
    "trash": UNKNOWN_CLASS,
    "e-waste": UNKNOWN_CLASS,
    "e_waste": UNKNOWN_CLASS,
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
