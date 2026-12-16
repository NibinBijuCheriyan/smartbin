"""
Second-stage waste classifier using EfficientNet-B0 TFLite model.

Takes bounding-box crops from the YOLO detector and runs full-frame
classification to refine/override YOLO's predicted label with the higher-accuracy
EfficientNet-B0 classifier.

The legacy model outputs 5 classes (plastic, paper, metal, organic_waste, none).
Labels are canonicalized to the unified 5-class taxonomy via
``taxonomy.canonicalize_label`` (e.g. organic_waste → organic, none → unknown).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from smartbin.config import RefinerConfig
from smartbin.taxonomy import canonicalize_label

logger = logging.getLogger(__name__)


# Classes that the current EfficientNet TFLite model does NOT support.
# If YOLO predicts one of these, the refiner is skipped and YOLO's label
# is used directly.  When the model is retrained with all 5 target classes
# this set should become empty.
UNSUPPORTED_REFINER_CLASSES = {"glass"}


class WasteClassifier:
    """
    EfficientNet-B0 second-stage classifier (TFLite or ONNX Runtime).

    Preprocesses image crops to 224x224 RGB float32 arrays and performs
    inference using either TFLite runtime (.tflite) or ONNX Runtime (.onnx).
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        classes_path: Union[str, Path],
        confidence_threshold: float = 0.25,
        preprocess_mode: str = "stretch",
        interpreter=None,
        onnx_session=None,
    ) -> None:
        if preprocess_mode not in ("stretch", "letterbox"):
            raise ValueError(
                f"Invalid preprocess_mode '{preprocess_mode}'. Expected 'stretch' or 'letterbox'."
            )
        self.model_path = Path(model_path)
        self.classes_path = Path(classes_path)
        self.confidence_threshold = confidence_threshold
        self.preprocess_mode = preprocess_mode
        self._interpreter = interpreter
        self._onnx_session = onnx_session
        self._onnx_input_name: Optional[str] = None
        self._onnx_output_name: Optional[str] = None
        self._classes: List[str] = []
        self._idx_to_class: dict[str, str] = {}
        self._class_to_idx: dict[str, int] = {}

        self._load_classes()

    @property
    def supported_classes(self) -> set[str]:
        """Return canonicalized non-abstention classes supported by this model."""
        from smartbin.taxonomy import UNKNOWN_CLASS
        return {
            c for c in (canonicalize_label(name) for name in self._classes)
            if c != UNKNOWN_CLASS
        }

    def supports_class(self, label: str) -> bool:
        """Return True if *label* is supported by the loaded classifier vocabulary."""
        return canonicalize_label(label) in self.supported_classes

    def _load_classes(self) -> None:
        """Load class index mapping from classes.json."""
        if not self.classes_path.exists():
            raise FileNotFoundError(f"Classes configuration file not found at {self.classes_path}")

        with open(self.classes_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "idx_to_class" in data:
            self._idx_to_class = {str(k): str(v) for k, v in data["idx_to_class"].items()}
            self._classes = [self._idx_to_class.get(str(i), "") for i in range(len(self._idx_to_class))]
            if "class_to_idx" in data:
                self._class_to_idx = {str(k): int(v) for k, v in data["class_to_idx"].items()}
            else:
                self._class_to_idx = {name: int(idx) for idx, name in self._idx_to_class.items()}
        elif "class_names" in data:
            self._classes = data["class_names"]
            self._idx_to_class = {str(i): name for i, name in enumerate(self._classes)}
            self._class_to_idx = {name: i for i, name in enumerate(self._classes)}
        else:
            raise ValueError(f"Invalid classes format in {self.classes_path}")

    def _is_onnx(self) -> bool:
        """Return True if this classifier uses an ONNX Runtime session."""
        return self._onnx_session is not None or self.model_path.suffix.lower() == ".onnx"

    def _ensure_loaded(self) -> None:
        """Eagerly load the TFLite interpreter or ONNX Runtime session."""
        if self._onnx_session is not None:
            if self._onnx_input_name is None:
                self._onnx_input_name = self._onnx_session.get_inputs()[0].name
                self._onnx_output_name = self._onnx_session.get_outputs()[0].name
            return

        if self._interpreter is not None:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(f"Classifier model weights not found at {self.model_path}")

        if self.model_path.suffix.lower() == ".onnx":
            try:
                import onnxruntime as ort
            except ImportError as e:
                raise ImportError(
                    "Could not import 'onnxruntime'. Please install onnxruntime to load .onnx classifiers."
                ) from e

            available = ort.get_available_providers()
            providers = [
                p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in available
            ] or ["CPUExecutionProvider"]
            self._onnx_session = ort.InferenceSession(str(self.model_path), providers=providers)
            self._onnx_input_name = self._onnx_session.get_inputs()[0].name
            self._onnx_output_name = self._onnx_session.get_outputs()[0].name
            logger.info("Loaded ONNX WasteClassifier model from %s (providers=%s)", self.model_path, providers)
            return

        try:
            import ai_edge_litert.interpreter as tflite
            self._interpreter = tflite.Interpreter(model_path=str(self.model_path))
        except ImportError:
            try:
                import tflite_runtime.interpreter as tflite
                self._interpreter = tflite.Interpreter(model_path=str(self.model_path))
            except ImportError:
                try:
                    import tensorflow.lite as tflite
                    self._interpreter = tflite.Interpreter(model_path=str(self.model_path))
                except ImportError as e:
                    raise ImportError(
                        "Could not import TFLite runtime ('ai-edge-litert', 'tflite-runtime', or 'tensorflow.lite'). "
                        "Please install ai-edge-litert or tflite-runtime or tensorflow."
                    ) from e

        self._interpreter.allocate_tensors()
        logger.info("Loaded TFLite WasteClassifier model from %s", self.model_path)

    def preprocess(self, crop: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """
        Preprocess BGR image crop for EfficientNet-B0.

        Converts BGR to RGB and resizes to ``target_size`` (224x224) as float32
        in [0, 255] with batch dimension (1, 224, 224, 3).

        - ``stretch``: directly resizes to ``target_size`` (legacy TFLite models).
        - ``letterbox``: preserves aspect ratio and centers on black/zero padding
          (required by the 6-class Hailo/ONNX model).
        """
        if crop is None or crop.size == 0:
            raise ValueError("Crop image is empty or None")

        # Convert BGR to RGB if 3-channel image
        if len(crop.shape) == 3 and crop.shape[2] == 3:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        else:
            crop_rgb = crop

        img = Image.fromarray(crop_rgb).convert("RGB")
        target_w, target_h = target_size

        if self.preprocess_mode == "letterbox":
            src_w, src_h = img.size
            scale = min(target_w / max(1, src_w), target_h / max(1, src_h))
            new_w = max(1, int(round(src_w * scale)))
            new_h = max(1, int(round(src_h * scale)))
            resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
            paste_x = (target_w - new_w) // 2
            paste_y = (target_h - new_h) // 2
            canvas.paste(resized, (paste_x, paste_y))
            img = canvas
        else:
            img = img.resize(target_size, Image.Resampling.BILINEAR)

        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array

    def classify(self, crop: np.ndarray) -> Tuple[str, float, int]:
        """
        Classify a single image crop.

        Args:
            crop: BGR image crop (np.ndarray).

        Returns:
            Tuple of (predicted_class_name, confidence_float, predicted_class_id).
            If confidence < confidence_threshold, returns ("unknown", confidence, -1).
        """
        if crop is None or crop.size == 0:
            return ("unknown", 0.0, -1)

        self._ensure_loaded()

        input_data = self.preprocess(crop)

        if self._is_onnx():
            output_data = self._onnx_session.run(
                [self._onnx_output_name],
                {self._onnx_input_name: input_data},
            )[0][0]
        else:
            input_details = self._interpreter.get_input_details()
            output_details = self._interpreter.get_output_details()

            expected_dtype = input_details[0]["dtype"]
            self._interpreter.set_tensor(input_details[0]["index"], input_data.astype(expected_dtype))
            self._interpreter.invoke()

            output_data = self._interpreter.get_tensor(output_details[0]["index"])[0]

        # Softmax if output raw logits, or read probabilities
        if np.max(output_data) > 1.0 or np.min(output_data) < 0.0:
            exp_data = np.exp(output_data - np.max(output_data))
            probs = exp_data / np.sum(exp_data)
        else:
            probs = output_data

        predicted_idx = int(np.argmax(probs))
        confidence = float(probs[predicted_idx])

        # Enforce confidence threshold
        if confidence < self.confidence_threshold:
            return ("unknown", confidence, -1)

        predicted_class = self._idx_to_class.get(str(predicted_idx), f"class_{predicted_idx}")

        # Canonicalize legacy model labels to the unified 5-class taxonomy
        # (e.g. "organic_waste" → "organic", "none" → "unknown")
        predicted_class = canonicalize_label(predicted_class)

        return (predicted_class, confidence, predicted_idx)


def create_refiner(config: RefinerConfig) -> Optional[WasteClassifier]:
    """
    Factory function to instantiate WasteClassifier if enabled in config.
    Eagerly loads model weights and fails startup if model files are missing or broken.
    """
    if not config.enabled:
        logger.info("Second-stage waste classifier disabled in configuration")
        return None

    classifier = WasteClassifier(
        model_path=config.model_path,
        classes_path=config.classes_path,
        confidence_threshold=config.confidence_threshold,
        preprocess_mode=config.preprocess_mode,
    )
    classifier._ensure_loaded()
    return classifier
