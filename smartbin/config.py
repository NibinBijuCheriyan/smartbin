"""
Configuration loader for the Smartbin pipeline.

Loads parameters from a YAML config file and merges CLI overrides.
CLI arguments always take precedence over file values.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config dataclasses — frozen after construction for safety
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelConfig:
    weights: str = "yolo11n.pt"
    confidence_threshold: Union[float, Dict[str, float]] = 0.25
    device: str = "auto"
    allowed_classes: Optional[List[str]] = None
    min_box_area_fraction: float = 0.0005
    max_box_area_fraction: float = 0.75
    min_box_aspect_ratio: float = 0.1
    max_box_aspect_ratio: float = 10.0
    class_agnostic: bool = False
    localizer_mode: bool = False

    def get_confidence_threshold(self, class_name: str) -> float:
        """Return the confidence threshold for a given class name.

        If confidence_threshold is a dict, look up the class name (case-insensitive).
        Falls back to the minimum value in the dict if the class is unknown.
        If confidence_threshold is a scalar float, return it for all classes.
        """
        if isinstance(self.confidence_threshold, dict):
            key = class_name.lower()
            if key in self.confidence_threshold:
                return self.confidence_threshold[key]
            # Fallback for unknown classes: use minimum threshold to avoid
            # accidentally dropping valid detections.
            return min(self.confidence_threshold.values())
        return self.confidence_threshold

    def get_min_confidence_threshold(self) -> float:
        """Return the minimum confidence threshold across all classes.

        Used as the conf= parameter for YOLO inference (Ultralytics only
        accepts a single float), so no valid detections are prematurely
        dropped before per-class filtering in Python.
        """
        if isinstance(self.confidence_threshold, dict):
            return min(self.confidence_threshold.values())
        return self.confidence_threshold


@dataclass(frozen=True)
class TriggerConfig:
    method: str = "frame_diff"
    motion_threshold: float = 25.0
    area_fraction: float = 0.005
    roi: Optional[List[int]] = None  # [x1, y1, x2, y2]
    background_alpha: float = 0.05


@dataclass(frozen=True)
class BufferConfig:
    active_window_size: int = 30
    idle_timeout_frames: int = 8
    min_frames_for_decision: int = 5


@dataclass(frozen=True)
class TrackerConfig:
    type: str = "bytetrack"
    track_buffer: int = 30
    match_thresh: float = 0.8


@dataclass(frozen=True)
class VoterConfig:
    min_consensus_ratio: float = 0.4


@dataclass(frozen=True)
class CameraConfig:
    source: Union[int, str] = 0
    fps_limit: int = 15


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    output_file: Optional[str] = None
    decision_log: str = "decisions.jsonl"


@dataclass(frozen=True)
class DisplayConfig:
    show: bool = False


@dataclass(frozen=True)
class HandTrackingConfig:
    enabled: bool = False
    backend: str = "mediapipe"  # "mediapipe" (recommended) or "skin_color" (legacy)
    confidence_threshold: float = 0.3
    max_hand_distance_px: float = 150.0
    roi_padding_factor: float = 1.4
    roi_crop_enabled: bool = True


@dataclass(frozen=True)
class WebhookConfig:
    """Configuration for the HTTP webhook decision hook."""
    url: Optional[str] = None  # None = webhook disabled
    timeout: float = 5.0
    max_retries: int = 3


@dataclass(frozen=True)
class RefinerConfig:
    """Configuration for the second-stage EfficientNet-B0 waste classifier."""
    enabled: bool = True
    model_path: str = "cashcrow-classification-model/efficientnet_b0_224_5class_int8/models/waste_classifier_fp32.tflite"
    classes_path: str = "cashcrow-classification-model/efficientnet_b0_224_5class_int8/classes.json"
    confidence_threshold: float = 0.25
    # Fraction of the detector box dimensions retained as context on every
    # side of the crop. Validated on held-out detector crops; keeps shape and
    # nearby material cues that are lost by a tight crop.
    crop_padding_fraction: float = 0.15
    # Crop preprocessing mode: "stretch" (legacy TFLite) or "letterbox"
    # (aspect-ratio-preserving zero-padding required by 6-class Hailo/ONNX model).
    preprocess_mode: str = "stretch"


@dataclass(frozen=True)
class SmartbinConfig:
    """Top-level configuration for the entire pipeline."""

    model: ModelConfig = field(default_factory=ModelConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    buffer: BufferConfig = field(default_factory=BufferConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    voter: VoterConfig = field(default_factory=VoterConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    hand_tracking: HandTrackingConfig = field(default_factory=HandTrackingConfig)
    refiner: RefinerConfig = field(default_factory=RefinerConfig)
    webhook: WebhookConfig = field(default_factory=WebhookConfig)

    # CLI-only flags (not in YAML config)
    dry_run: bool = False
    allow_generic_model: bool = False


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------


def _load_yaml(path: Union[str, Path]) -> dict:
    """Load a YAML file and return its contents as a dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must be a YAML mapping, got {type(data)}")
    return data


def _build_section(cls, raw: dict, section_key: str):
    """Build a frozen dataclass from the corresponding YAML section."""
    section_data = raw.get(section_key, {})
    if section_data is None:
        section_data = {}
    # Only pass keys the dataclass actually expects
    valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in section_data.items() if k in valid_keys}
    return cls(**filtered)


def load_config_from_yaml(path: Union[str, Path]) -> SmartbinConfig:
    """Parse a YAML config file into a validated SmartbinConfig."""
    raw = _load_yaml(path)
    return SmartbinConfig(
        model=_build_section(ModelConfig, raw, "model"),
        trigger=_build_section(TriggerConfig, raw, "trigger"),
        buffer=_build_section(BufferConfig, raw, "buffer"),
        tracker=_build_section(TrackerConfig, raw, "tracker"),
        voter=_build_section(VoterConfig, raw, "voter"),
        camera=_build_section(CameraConfig, raw, "camera"),
        logging=_build_section(LoggingConfig, raw, "logging"),
        display=_build_section(DisplayConfig, raw, "display"),
        hand_tracking=_build_section(HandTrackingConfig, raw, "hand_tracking"),
        refiner=_build_section(RefinerConfig, raw, "refiner"),
        webhook=_build_section(WebhookConfig, raw, "webhook"),
    )


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser. CLI args override config-file values."""
    parser = argparse.ArgumentParser(
        prog="smartbin",
        description="Cashcrow Smartbin — AI waste detection pipeline",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML config file (default: config.yaml)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Video source: integer for webcam index, or path to video file",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to YOLO model weights (overrides config)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Detection confidence threshold (overrides config)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=None,
        help="Show annotated live preview window",
    )
    parser.add_argument(
        "--track-hands",
        action="store_true",
        default=None,
        help="Enable hand tracking and hand-held object detection",
    )
    parser.add_argument(
        "--hand-roi",
        action="store_true",
        default=None,
        help="Enable hand ROI cropping for efficient frame detection",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (overrides config)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate config and model weights, then exit without starting the camera loop",
    )
    parser.add_argument(
        "--allow-generic-model",
        action="store_true",
        default=False,
        help="Allow running with generic (COCO) weights instead of a fine-tuned waste model",
    )
    parser.add_argument(
        "--class-agnostic",
        action="store_true",
        default=False,
        help="Run YOLO as a class-agnostic object locator (bypass allowed_classes filter, "
             "let the EfficientNet refiner do waste classification on crops)",
    )
    parser.add_argument(
        "--localizer",
        action="store_true",
        default=False,
        help="Run YOLO in 100DOH localizer mode (hand + held_object -> EfficientNet refiner)",
    )
    return parser


def _parse_source(source_str: str) -> Union[int, str]:
    """Convert a source string to int (webcam index) or keep as path."""
    try:
        return int(source_str)
    except ValueError:
        return source_str


def load_config(argv: Optional[list] = None) -> SmartbinConfig:
    """
    Load configuration by merging YAML file with CLI overrides.

    Priority: CLI args > YAML file > dataclass defaults.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Load base config from YAML (fall back to defaults if file missing)
    config_path = Path(args.config)
    if config_path.exists():
        cfg = load_config_from_yaml(config_path)
        logger.info("Loaded config from %s", config_path)
    else:
        logger.warning(
            "Config file %s not found, using defaults", config_path
        )
        cfg = SmartbinConfig()

    hand_enabled = cfg.hand_tracking.enabled
    if args.track_hands is not None and args.track_hands:
        hand_enabled = True

    roi_enabled = cfg.hand_tracking.roi_crop_enabled
    if args.hand_roi is not None and args.hand_roi:
        roi_enabled = True

    ht_cfg = HandTrackingConfig(
        enabled=hand_enabled,
        confidence_threshold=cfg.hand_tracking.confidence_threshold,
        max_hand_distance_px=cfg.hand_tracking.max_hand_distance_px,
        roi_padding_factor=cfg.hand_tracking.roi_padding_factor,
        roi_crop_enabled=roi_enabled,
    )

    # Apply CLI overrides
    model_weights = args.weights if args.weights is not None else cfg.model.weights
    model_conf = args.confidence if args.confidence is not None else cfg.model.confidence_threshold
    source = _parse_source(args.source) if args.source is not None else cfg.camera.source
    show = args.show if args.show is not None else cfg.display.show
    log_lvl = args.log_level if args.log_level is not None else cfg.logging.level

    class_agnostic = args.class_agnostic or cfg.model.class_agnostic
    localizer_mode = args.localizer or cfg.model.localizer_mode

    cfg = SmartbinConfig(
        model=ModelConfig(
            weights=model_weights,
            confidence_threshold=model_conf,
            device=cfg.model.device,
            allowed_classes=cfg.model.allowed_classes,
            min_box_area_fraction=cfg.model.min_box_area_fraction,
            max_box_area_fraction=cfg.model.max_box_area_fraction,
            min_box_aspect_ratio=cfg.model.min_box_aspect_ratio,
            max_box_aspect_ratio=cfg.model.max_box_aspect_ratio,
            class_agnostic=class_agnostic,
            localizer_mode=localizer_mode,
        ),
        trigger=cfg.trigger,
        buffer=cfg.buffer,
        tracker=cfg.tracker,
        voter=cfg.voter,
        camera=CameraConfig(source=source, fps_limit=cfg.camera.fps_limit),
        logging=LoggingConfig(
            level=log_lvl,
            output_file=cfg.logging.output_file,
            decision_log=cfg.logging.decision_log,
        ),
        display=DisplayConfig(show=show),
        hand_tracking=ht_cfg,
        refiner=cfg.refiner,
        webhook=cfg.webhook,
        dry_run=args.dry_run,
        allow_generic_model=args.allow_generic_model,
    )

    return cfg


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def setup_logging(cfg: LoggingConfig) -> None:
    """Configure Python logging from the LoggingConfig."""
    level = getattr(logging, cfg.level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if cfg.output_file:
        os.makedirs(os.path.dirname(cfg.output_file) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(cfg.output_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=handlers,
        force=True,  # Override any existing config
    )
