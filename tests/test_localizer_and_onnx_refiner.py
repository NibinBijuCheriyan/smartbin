"""Tests for 100DOH localizer mode, 6-class ONNX refiner, and letterbox preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from smartbin.config import (
    BufferConfig,
    CameraConfig,
    DisplayConfig,
    HandTrackingConfig,
    LoggingConfig,
    ModelConfig,
    RefinerConfig,
    SmartbinConfig,
    TrackerConfig,
    TriggerConfig,
    VoterConfig,
    load_config_from_yaml,
)
from smartbin.detector import BaseDetector, Detection
from smartbin.pipeline import SmartbinPipeline
from smartbin.refiner import WasteClassifier
from smartbin.taxonomy import HAILO_6CLASS_MODEL_CLASSES, canonicalize_label


ONNX_MODEL_PATH = Path(
    "data set 4/YOLO-localiser/Classifier/Cashcrow_Hailo_Waste_Classifier/source_model/waste_classifier_hailo_fp32.onnx"
)
ONNX_CLASSES_PATH = Path(
    "data set 4/YOLO-localiser/Classifier/Cashcrow_Hailo_Waste_Classifier/classes.json"
)


class _SequenceDetector(BaseDetector):
    """Test detector returning a canned list of detections per call."""

    def __init__(self, detections: List[Detection]) -> None:
        self._detections = detections

    def detect(
        self,
        frame: np.ndarray,
        crop_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[Detection]:
        return list(self._detections)

    def reset_tracker(self) -> None:
        pass


class TestLetterboxPreprocessing:
    """Verify aspect-ratio-preserving letterbox preprocessing."""

    def test_letterbox_preserves_aspect_ratio_and_pads_black(self):
        clf = WasteClassifier(
            model_path="dummy.onnx",
            classes_path=ONNX_CLASSES_PATH,
            preprocess_mode="letterbox",
            onnx_session=MagicMock(),
        )
        # Wide white rectangle: 100x200 (H=100, W=200) -> scaled to 112x224 centered vertically
        crop = np.full((100, 200, 3), 255, dtype=np.uint8)
        out = clf.preprocess(crop)

        assert out.shape == (1, 224, 224, 3)
        assert out.dtype == np.float32
        # Top and bottom padding bars must be black (0.0)
        assert np.all(out[0, :50, :, :] == 0.0)
        assert np.all(out[0, 174:, :, :] == 0.0)
        # Center strip must be white (255.0)
        assert np.all(out[0, 60:164, :, :] == 255.0)

    def test_invalid_preprocess_mode_raises(self):
        with pytest.raises(ValueError, match="preprocess_mode"):
            WasteClassifier(
                model_path="dummy.onnx",
                classes_path=ONNX_CLASSES_PATH,
                preprocess_mode="invalid",
            )


class TestOnnx6ClassRefiner:
    """Verify 6-class ONNX classifier loading, inference, and vocabulary."""

    def test_supported_classes_include_glass(self):
        clf = WasteClassifier(
            model_path="dummy.onnx",
            classes_path=ONNX_CLASSES_PATH,
            preprocess_mode="letterbox",
            onnx_session=MagicMock(),
        )
        assert clf.supported_classes == {"glass", "metal", "organic", "paper", "plastic"}
        assert clf.supports_class("glass")
        assert not clf.supports_class("none")

    def test_real_onnx_inference_smoke(self):
        if not ONNX_MODEL_PATH.exists():
            pytest.skip("ONNX model file not present")

        clf = WasteClassifier(
            model_path=ONNX_MODEL_PATH,
            classes_path=ONNX_CLASSES_PATH,
            confidence_threshold=0.0,
            preprocess_mode="letterbox",
        )
        crop = np.full((120, 80, 3), 128, dtype=np.uint8)
        label, conf, class_id = clf.classify(crop)

        assert label in {"glass", "metal", "organic", "paper", "plastic", "unknown"}
        assert 0.0 <= conf <= 1.0
        assert 0 <= class_id < len(HAILO_6CLASS_MODEL_CLASSES)
        assert canonicalize_label(HAILO_6CLASS_MODEL_CLASSES[class_id]) == label


class TestLocalizerPipelineMode:
    """Verify 100DOH localizer (hand + held_object) + refiner integration."""

    def _make_config(self, tmp_path) -> SmartbinConfig:
        return SmartbinConfig(
            model=ModelConfig(
                weights="dummy.pt",
                confidence_threshold=0.25,
                localizer_mode=True,
                allowed_classes=["hand", "held_object"],
            ),
            trigger=TriggerConfig(motion_threshold=1.0, area_fraction=0.001),
            buffer=BufferConfig(active_window_size=3, idle_timeout_frames=3, min_frames_for_decision=2),
            tracker=TrackerConfig(),
            voter=VoterConfig(min_consensus_ratio=0.5),
            camera=CameraConfig(source=0, fps_limit=0),
            logging=LoggingConfig(decision_log=str(tmp_path / "decisions.jsonl")),
            display=DisplayConfig(show=False),
            hand_tracking=HandTrackingConfig(enabled=False),
            refiner=RefinerConfig(
                enabled=True,
                model_path="dummy.onnx",
                classes_path=str(ONNX_CLASSES_PATH),
                confidence_threshold=0.25,
                preprocess_mode="letterbox",
            ),
        )

    def test_hand_ignored_and_held_object_refined_to_glass(self, tmp_path):
        cfg = self._make_config(tmp_path)
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock(name="image")]
        mock_session.get_inputs.return_value[0].name = "image"
        mock_session.get_outputs.return_value = [MagicMock(name="logits")]
        mock_session.get_outputs.return_value[0].name = "logits"
        # Index 0 is "Glass" in HAILO_6CLASS_MODEL_CLASSES
        mock_session.run.return_value = [np.array([[8.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)]

        det_hand = Detection(track_id=1, class_id=0, class_name="hand", confidence=0.92, bbox=(10, 10, 80, 80))
        det_obj = Detection(track_id=2, class_id=1, class_name="held_object", confidence=0.85, bbox=(60, 20, 160, 140))

        with patch("smartbin.pipeline.create_detector", return_value=_SequenceDetector([det_hand, det_obj])), \
             patch("smartbin.refiner.create_refiner", return_value=WasteClassifier(
                 model_path="dummy.onnx",
                 classes_path=ONNX_CLASSES_PATH,
                 confidence_threshold=0.25,
                 preprocess_mode="letterbox",
                 onnx_session=mock_session,
             )):
            pipeline = SmartbinPipeline(cfg)

        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        motion = np.full((240, 320, 3), 200, dtype=np.uint8)

        # Frame 0: IDLE -> motion triggers ACTIVE
        assert pipeline._process_frame(blank, 0) is None
        assert pipeline._process_frame(motion, 1) is None

        # Active frames: hand + held_object -> only glass reaches voter
        events = None
        for i in range(2, 6):
            res = pipeline._process_frame(motion, i)
            if res:
                events = res
                break

        assert events is not None and len(events) == 1
        assert events[0].item_class == "glass"
        assert events[0].hand_id == 1
        assert events[0].is_held_by_hand is True
        assert events[0].raw_yolo_class == "held_object"
        assert events[0].refiner_class == "glass"
        assert events[0].is_refined is True

    def test_held_object_abstention_dropped_not_voted(self, tmp_path):
        cfg = self._make_config(tmp_path)
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [MagicMock()]
        mock_session.get_inputs.return_value[0].name = "image"
        mock_session.get_outputs.return_value = [MagicMock()]
        mock_session.get_outputs.return_value[0].name = "logits"
        # Index 2 is "none" -> canonicalized to "unknown" (abstention)
        mock_session.run.return_value = [np.array([[0.0, 0.0, 9.0, 0.0, 0.0, 0.0]], dtype=np.float32)]

        det_obj = Detection(track_id=5, class_id=1, class_name="held_object", confidence=0.80, bbox=(60, 20, 160, 140))

        with patch("smartbin.pipeline.create_detector", return_value=_SequenceDetector([det_obj])), \
             patch("smartbin.refiner.create_refiner", return_value=WasteClassifier(
                 model_path="dummy.onnx",
                 classes_path=ONNX_CLASSES_PATH,
                 confidence_threshold=0.25,
                 preprocess_mode="letterbox",
                 onnx_session=mock_session,
             )):
            pipeline = SmartbinPipeline(cfg)

        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        motion = np.full((240, 320, 3), 200, dtype=np.uint8)
        pipeline._process_frame(blank, 0)
        pipeline._process_frame(motion, 1)

        # Feed active window — abstained held_object must not produce a "held_object" decision
        for i in range(2, 6):
            res = pipeline._process_frame(motion, i)
            assert not res

    def test_config_yaml_loads_localizer_and_onnx_refiner(self):
        cfg = load_config_from_yaml("config.yaml")
        assert cfg.model.localizer_mode is True
        assert "100DOH_YOLOv8s" in cfg.model.weights
        assert cfg.refiner.model_path.endswith(".onnx")
        assert cfg.refiner.preprocess_mode == "letterbox"
