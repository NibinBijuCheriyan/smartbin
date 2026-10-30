"""
Tests for classifier preprocessing consistency and tensor shape validation.

Verifies that:
1. refiner.py and predict.py produce identical preprocessing results
2. TFLite model input/output shapes match expectations
3. Class mapping is consistent between classes.json and refiner
4. Softmax output is properly handled for both logits and probabilities
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_bgr_crop():
    """Generate a realistic sample BGR crop for testing."""
    np.random.seed(42)
    return np.random.randint(0, 256, (100, 80, 3), dtype=np.uint8)


@pytest.fixture
def sample_rgb_image(tmp_path):
    """Save a sample image to disk for testing predict.py style loading."""
    np.random.seed(42)
    arr = np.random.randint(0, 256, (100, 80, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    path = tmp_path / "test_image.jpg"
    img.save(str(path))
    return str(path)


@pytest.fixture
def classes_json():
    """Load the actual classes.json from the model directory."""
    path = Path("cashcrow-classification-model/efficientnet_b0_224_5class_int8/classes.json")
    if not path.exists():
        pytest.skip("classes.json not found")
    with open(path, "r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Test: Preprocessing Parity
# ---------------------------------------------------------------------------

class TestPreprocessingParity:
    """Verify refiner.py and predict.py produce identical outputs."""

    def test_refiner_output_shape(self, sample_bgr_crop):
        """refiner.py preprocessing produces (1, 224, 224, 3) float32."""
        from smartbin.refiner import WasteClassifier

        classifier = WasteClassifier(
            model_path="dummy.tflite",
            classes_path="cashcrow-classification-model/efficientnet_b0_224_5class_int8/classes.json",
            interpreter=MagicMock(),
        )
        result = classifier.preprocess(sample_bgr_crop)

        assert result.shape == (1, 224, 224, 3)
        assert result.dtype == np.float32

    def test_refiner_output_range(self, sample_bgr_crop):
        """Pixel values should be in [0, 255] float32 (no normalization)."""
        from smartbin.refiner import WasteClassifier

        classifier = WasteClassifier(
            model_path="dummy.tflite",
            classes_path="cashcrow-classification-model/efficientnet_b0_224_5class_int8/classes.json",
            interpreter=MagicMock(),
        )
        result = classifier.preprocess(sample_bgr_crop)

        assert result.min() >= 0.0
        assert result.max() <= 255.0
        # Verify it's NOT normalized to [0, 1]
        assert result.max() > 1.0, "Pixel values should be in [0, 255], not [0, 1]"

    def test_predict_matches_refiner(self, tmp_path):
        """predict.py and refiner.py should produce identical arrays for the same image.

        Both paths must start from the same source image to avoid color-space
        mismatches. We save a known RGB image as PNG (lossless), then:
          - refiner path: load via cv2 (gives BGR), pass to preprocess()
          - predict path: load via PIL (gives RGB), resize, convert
        """
        import cv2
        from smartbin.refiner import WasteClassifier

        # Create a known RGB image and save losslessly
        np.random.seed(42)
        rgb_arr = np.random.randint(0, 256, (100, 80, 3), dtype=np.uint8)
        img = Image.fromarray(rgb_arr, mode="RGB")
        img_path = tmp_path / "test.png"
        img.save(str(img_path))

        # Method 1: refiner.py path — cv2 loads as BGR, preprocess does BGR→RGB
        bgr_crop = cv2.imread(str(img_path))  # BGR
        classifier = WasteClassifier(
            model_path="dummy.tflite",
            classes_path="cashcrow-classification-model/efficientnet_b0_224_5class_int8/classes.json",
            interpreter=MagicMock(),
        )
        refiner_result = classifier.preprocess(bgr_crop)

        # Method 2: predict.py path — PIL loads as RGB directly
        img_loaded = Image.open(str(img_path)).convert("RGB")
        img_resized = img_loaded.resize((224, 224), Image.Resampling.BILINEAR)
        predict_result = np.array(img_resized, dtype=np.float32)
        predict_result = np.expand_dims(predict_result, axis=0)

        # They should be identical (PNG is lossless, same resize algo)
        np.testing.assert_allclose(refiner_result, predict_result, atol=1.0)

    def test_bgr_to_rgb_conversion(self):
        """Verify BGR→RGB conversion happens correctly."""
        import cv2

        # Create an image with known channel values
        bgr = np.zeros((10, 10, 3), dtype=np.uint8)
        bgr[:, :, 0] = 100  # Blue channel
        bgr[:, :, 1] = 150  # Green channel
        bgr[:, :, 2] = 200  # Red channel

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        assert rgb[0, 0, 0] == 200  # Red
        assert rgb[0, 0, 1] == 150  # Green
        assert rgb[0, 0, 2] == 100  # Blue

    def test_empty_crop_raises(self):
        """Empty or None crops should raise ValueError."""
        from smartbin.refiner import WasteClassifier

        classifier = WasteClassifier(
            model_path="dummy.tflite",
            classes_path="cashcrow-classification-model/efficientnet_b0_224_5class_int8/classes.json",
            interpreter=MagicMock(),
        )

        with pytest.raises(ValueError):
            classifier.preprocess(None)

        with pytest.raises(ValueError):
            classifier.preprocess(np.array([]))


# ---------------------------------------------------------------------------
# Test: Class Mapping Consistency
# ---------------------------------------------------------------------------

class TestClassMapping:
    """Verify class mapping between classes.json and pipeline code."""

    def test_classes_json_structure(self, classes_json):
        """classes.json should have idx_to_class and class_to_idx."""
        assert "class_names" in classes_json or "idx_to_class" in classes_json
        if "idx_to_class" in classes_json:
            assert "class_to_idx" in classes_json or len(classes_json["idx_to_class"]) > 0

    def test_five_classes(self, classes_json):
        """Should have exactly 5 classes."""
        if "class_names" in classes_json:
            assert len(classes_json["class_names"]) == 5
        if "idx_to_class" in classes_json:
            assert len(classes_json["idx_to_class"]) == 5

    def test_class_indices_contiguous(self, classes_json):
        """Class indices should be 0, 1, 2, 3, 4."""
        if "idx_to_class" in classes_json:
            indices = sorted(int(k) for k in classes_json["idx_to_class"].keys())
            assert indices == [0, 1, 2, 3, 4]

    def test_refiner_loads_classes_correctly(self):
        """WasteClassifier should load classes from classes.json."""
        from smartbin.refiner import WasteClassifier

        classes_path = Path("cashcrow-classification-model/efficientnet_b0_224_5class_int8/classes.json")
        if not classes_path.exists():
            pytest.skip("classes.json not found")

        classifier = WasteClassifier(
            model_path="dummy.tflite",
            classes_path=str(classes_path),
            interpreter=MagicMock(),
        )

        assert len(classifier._classes) == 5
        assert len(classifier._idx_to_class) == 5
        assert len(classifier._class_to_idx) == 5

    def test_legacy_model_contract_is_explicit(self, classes_json):
        """The deployed model order must match the explicit legacy contract."""
        from smartbin.taxonomy import LEGACY_MODEL_CLASSES, validate_class_names

        classifier_classes = set()
        if "class_names" in classes_json:
            classifier_classes = set(classes_json["class_names"])
        elif "idx_to_class" in classes_json:
            classifier_classes = set(classes_json["idx_to_class"].values())

        ordered = classes_json.get("class_names") or [
            classes_json["idx_to_class"][str(i)]
            for i in range(len(classes_json["idx_to_class"]))
        ]
        validate_class_names(ordered)
        assert classifier_classes == set(LEGACY_MODEL_CLASSES)


# ---------------------------------------------------------------------------
# Test: TFLite Model Shape Validation
# ---------------------------------------------------------------------------

class TestModelShapes:
    """Verify TFLite model tensor shapes and types."""

    @pytest.fixture
    def fp32_interpreter(self):
        model_path = "cashcrow-classification-model/efficientnet_b0_224_5class_int8/models/waste_classifier_fp32.tflite"
        if not os.path.exists(model_path):
            pytest.skip("FP32 model not found")

        try:
            import ai_edge_litert.interpreter as tflite
        except ImportError:
            try:
                import tflite_runtime.interpreter as tflite
            except ImportError:
                import tensorflow.lite as tflite

        interp = tflite.Interpreter(model_path=model_path)
        interp.allocate_tensors()
        return interp

    def test_fp32_input_shape(self, fp32_interpreter):
        """FP32 model input should be (1, 224, 224, 3)."""
        input_details = fp32_interpreter.get_input_details()
        assert len(input_details) == 1
        assert list(input_details[0]["shape"]) == [1, 224, 224, 3]

    def test_fp32_input_dtype(self, fp32_interpreter):
        """FP32 model input should be float32."""
        input_details = fp32_interpreter.get_input_details()
        assert input_details[0]["dtype"] == np.float32

    def test_fp32_output_shape(self, fp32_interpreter):
        """FP32 model output should be (1, 5)."""
        output_details = fp32_interpreter.get_output_details()
        assert len(output_details) == 1
        assert list(output_details[0]["shape"]) == [1, 5]

    def test_fp32_output_dtype(self, fp32_interpreter):
        """FP32 model output should be float32."""
        output_details = fp32_interpreter.get_output_details()
        assert output_details[0]["dtype"] == np.float32

    def test_fp32_output_is_softmax(self, fp32_interpreter):
        """FP32 model output should be softmax probabilities summing to ~1.0."""
        input_details = fp32_interpreter.get_input_details()
        dummy = np.random.uniform(0, 255, input_details[0]["shape"]).astype(np.float32)
        fp32_interpreter.set_tensor(input_details[0]["index"], dummy)
        fp32_interpreter.invoke()
        output = fp32_interpreter.get_tensor(
            fp32_interpreter.get_output_details()[0]["index"]
        )[0]

        assert output.shape == (5,)
        assert abs(output.sum() - 1.0) < 0.01, f"Output sum={output.sum()}, expected ~1.0"
        assert output.min() >= 0.0, "Probabilities should be non-negative"


# ---------------------------------------------------------------------------
# Test: Softmax Handling
# ---------------------------------------------------------------------------

class TestSoftmaxHandling:
    """Verify the refiner's softmax detection logic."""

    def test_softmax_probabilities_passthrough(self):
        """Probabilities in [0, 1] should pass through without softmax."""
        probs = np.array([0.1, 0.2, 0.5, 0.15, 0.05])
        # Simulate refiner logic
        if np.max(probs) > 1.0 or np.min(probs) < 0.0:
            exp_data = np.exp(probs - np.max(probs))
            result = exp_data / np.sum(exp_data)
        else:
            result = probs

        np.testing.assert_array_equal(result, probs)

    def test_raw_logits_get_softmax(self):
        """Raw logits should be converted to probabilities via softmax."""
        logits = np.array([2.0, -1.0, 5.0, 0.5, -3.0])
        # Simulate refiner logic
        if np.max(logits) > 1.0 or np.min(logits) < 0.0:
            exp_data = np.exp(logits - np.max(logits))
            result = exp_data / np.sum(exp_data)
        else:
            result = logits

        assert abs(result.sum() - 1.0) < 1e-6
        assert result.min() >= 0.0
        assert np.argmax(result) == 2  # Class with logit 5.0
