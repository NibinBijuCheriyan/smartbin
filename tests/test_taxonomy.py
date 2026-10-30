import pytest

from smartbin.taxonomy import (
    LEGACY_MODEL_CLASSES,
    TARGET_CLASSIFIER_CLASSES,
    UNKNOWN_CLASS,
    canonicalize_label,
    is_abstention,
    validate_class_names,
)


def test_target_contract_has_six_routes_and_one_abstention():
    assert len(TARGET_CLASSIFIER_CLASSES) == 7
    assert TARGET_CLASSIFIER_CLASSES[-1] == UNKNOWN_CLASS


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("cardboard", "paper"),
        ("trash", "other"),
        ("organic", "organic_waste"),
        ("none", "unknown"),
        ("background", "unknown"),
        ("unexpected-new-label", "unknown"),
    ],
)
def test_aliases_are_unambiguous(source, expected):
    assert canonicalize_label(source) == expected


def test_legacy_none_is_an_abstention():
    assert is_abstention("none")
    assert is_abstention("unknown")
    assert not is_abstention("other")


def test_model_order_validation_prevents_silent_reordering():
    validate_class_names(LEGACY_MODEL_CLASSES)
    with pytest.raises(ValueError, match="class order mismatch"):
        validate_class_names(reversed(LEGACY_MODEL_CLASSES))
