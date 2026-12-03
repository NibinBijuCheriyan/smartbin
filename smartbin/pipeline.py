"""
Pipeline orchestrator — thin wiring layer.

Connects the trigger, state machine, detector, voter, and decision hooks
into a single processing loop. Contains no business logic itself — just
the frame-by-frame coordination.

This is the "main loop" of the Smartbin system. It:
1. Opens the video source (webcam or file).
2. Reads frames at a configurable FPS.
3. Routes each frame through the appropriate stage based on state.
4. Handles errors gracefully (camera disconnects, model failures).
"""

from __future__ import annotations

import logging
import platform
import time
from typing import List, Optional

import cv2
import numpy as np

from smartbin.config import SmartbinConfig
from smartbin.decision import (
    DecisionEvent,
    DecisionHook,
    JsonlFileHook,
    LoggingHook,
)
from smartbin.detector import BaseDetector, create_detector
from smartbin.state_machine import BinState, StateMachine
from smartbin.trigger import BaseTrigger, create_trigger

logger = logging.getLogger(__name__)


def expand_crop_bbox(
    bbox: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    padding_fraction: float,
) -> tuple[int, int, int, int]:
    """Expand a detector box by a bounded fraction for classifier context."""
    x1, y1, x2, y2 = bbox
    pad_x = max(0.0, x2 - x1) * max(0.0, padding_fraction)
    pad_y = max(0.0, y2 - y1) * max(0.0, padding_fraction)
    return (
        max(0, int(x1 - pad_x)),
        max(0, int(y1 - pad_y)),
        min(frame_width, int(x2 + pad_x)),
        min(frame_height, int(y2 + pad_y)),
    )


class SmartbinPipeline:
    """
    Main pipeline orchestrator for the Smartbin waste detection system.

    Wires together: trigger → state machine → detector → voter → hooks.

    Usage:
        config = load_config()
        pipeline = SmartbinPipeline(config)
        pipeline.run()  # Blocks until shutdown
    """

    def __init__(self, config: SmartbinConfig) -> None:
        self._config = config

        # Instantiate components
        self._trigger: BaseTrigger = create_trigger(config.trigger)
        self._state_machine = StateMachine(
            config.buffer, config.voter,
            confidence_thresholds=config.model.confidence_threshold,
        )
        self._detector: BaseDetector = create_detector(
            config.model, config.tracker
        )

        # Hand tracking component
        self._hand_tracker = None
        if config.hand_tracking.enabled:
            from smartbin.hand_tracker import create_hand_tracker
            self._hand_tracker = create_hand_tracker(
                backend=config.hand_tracking.backend,
                confidence_threshold=config.hand_tracking.confidence_threshold,
                max_distance_px=config.hand_tracking.max_hand_distance_px,
            )

        # Second-stage WasteClassifier component
        self._refiner = None
        if config.refiner.enabled:
            from smartbin.refiner import create_refiner
            self._refiner = create_refiner(config.refiner)

        self._current_hands = []
        self._current_detections = []

        # Decision output hooks
        self._hooks: List[DecisionHook] = self._create_hooks(config)

        # FPS limiting
        self._min_frame_interval = (
            1.0 / config.camera.fps_limit if config.camera.fps_limit > 0 else 0
        )

        # Display
        self._show = config.display.show

    def _create_hooks(self, config: SmartbinConfig) -> List[DecisionHook]:
        """Instantiate all configured decision output hooks."""
        hooks: List[DecisionHook] = [LoggingHook()]

        if config.logging.decision_log:
            hooks.append(JsonlFileHook(config.logging.decision_log))

        if config.webhook.url:
            from smartbin.decision import WebhookHook
            hooks.append(WebhookHook(
                url=config.webhook.url,
                timeout=config.webhook.timeout,
                max_retries=config.webhook.max_retries,
            ))

        return hooks

    def run(self) -> None:
        """
        Main processing loop. Blocks until the video source ends or
        KeyboardInterrupt is received.
        """
        source = self._config.camera.source
        logger.info("Opening video source: %s", source)

        cap = self._open_video_source(source)
        if not cap.isOpened():
            raise RuntimeError(
                f"Failed to open video source: {source}. "
                f"Check camera connection or file path."
            )

        try:
            self._process_loop(cap)
        except KeyboardInterrupt:
            logger.info("Shutdown requested (KeyboardInterrupt)")
        finally:
            self._shutdown(cap)

    def _open_video_source(self, source) -> cv2.VideoCapture:
        """
        Open a video source with platform-appropriate backend.

        On Windows, the default MSMF backend frequently fails for webcams
        (error -1072875772). We try DirectShow first for integer sources.
        """
        # Webcam source on Windows → prefer DirectShow over MSMF
        if isinstance(source, int) and platform.system() == "Windows":
            logger.info("Windows detected — trying DirectShow backend")
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            logger.warning("DirectShow failed, falling back to default backend")

        return cv2.VideoCapture(source)

    def _process_loop(self, cap: cv2.VideoCapture) -> None:
        """Core frame-by-frame processing loop."""
        frame_num = 0
        consecutive_failures = 0
        max_failures = 30  # Give up after this many consecutive read failures

        while True:
            loop_start = time.monotonic()

            # Read frame
            ret, frame = cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    logger.warning(
                        "Video source ended or %d consecutive read failures — stopping",
                        max_failures,
                    )
                    break
                # Brief pause before retry (camera might reconnect)
                time.sleep(0.1)
                continue

            consecutive_failures = 0
            frame_num += 1

            # Route frame based on current state
            events = self._process_frame(frame, frame_num)

            # Fire hooks for any finalized decisions
            if events:
                self._fire_hooks(events)

            # Display (optional)
            if self._show:
                try:
                    self._display_frame(frame, frame_num)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("Display window closed by user")
                        break
                except cv2.error:
                    logger.warning(
                        "GUI display unavailable — disabling --show"
                    )
                    self._show = False

            # FPS limiting
            elapsed = time.monotonic() - loop_start
            if elapsed < self._min_frame_interval:
                time.sleep(self._min_frame_interval - elapsed)

    def _process_frame(
        self, frame: np.ndarray, frame_num: int
    ) -> Optional[List[DecisionEvent]]:
        """
        Process a single frame through the pipeline.

        Routing depends on the current state:
        - IDLE: run trigger check only (cheap).
        - ACTIVE: run detector + feed to state machine.
        """
        state = self._state_machine.state

        # Run hand tracking if enabled
        crop_roi = None
        hands = []

        if self._hand_tracker is not None:
            hands = self._hand_tracker.detect_and_track(frame)
            self._current_hands = hands

            if hands and self._config.hand_tracking.roi_crop_enabled:
                from smartbin.hand_tracker import get_hand_roi
                crop_roi = get_hand_roi(
                    frame.shape,
                    hands,
                    padding_factor=self._config.hand_tracking.roi_padding_factor,
                )

        if state == BinState.IDLE:
            # Only run the trigger — detector stays dormant
            triggered = self._trigger.check(frame)
            if triggered or (self._hand_tracker and hands):
                logger.info("Trigger fired at frame %d — activating", frame_num)
                self._state_machine.activate()
                self._detector.reset_tracker()
                self._trigger.reset()
            return None

        elif state == BinState.ACTIVE:
            # Run detection + tracking
            try:
                detections = self._detector.detect(frame, crop_roi=crop_roi)

                # In 100DOH localizer mode, separate "hand" detections (supporting
                # localization evidence) from "held_object" candidate ROIs so hands
                # are never sent to the waste classifier or voter.
                if self._config.model.localizer_mode and detections:
                    hand_dets = [d for d in detections if d.class_name.lower() == "hand"]
                    detections = [d for d in detections if d.class_name.lower() != "hand"]
                    if hand_dets and not hands:
                        from smartbin.hand_tracker import HandDetection, associate_hands_and_objects
                        yolo_hands = [
                            HandDetection(
                                hand_id=hd.track_id if hd.track_id >= 0 else idx,
                                bbox=tuple(int(v) for v in hd.bbox),
                                center=(
                                    (hd.bbox[0] + hd.bbox[2]) / 2.0,
                                    (hd.bbox[1] + hd.bbox[3]) / 2.0,
                                ),
                                confidence=hd.confidence,
                            )
                            for idx, hd in enumerate(hand_dets)
                        ]
                        self._current_hands = yolo_hands
                        detections = associate_hands_and_objects(
                            yolo_hands,
                            detections,
                            max_dist_px=self._config.hand_tracking.max_hand_distance_px,
                        )

                # Associate hands and objects if hand tracking active
                if self._hand_tracker is not None and hands:
                    from smartbin.hand_tracker import associate_hands_and_objects
                    detections = associate_hands_and_objects(
                        hands,
                        detections,
                        max_dist_px=self._config.hand_tracking.max_hand_distance_px,
                    )

                # Run second-stage refinement using EfficientNet-B0
                if self._refiner is not None and detections:
                    from smartbin.taxonomy import is_abstention
                    is_locator = self._config.model.localizer_mode or self._config.model.class_agnostic
                    refined_detections = []
                    for det in detections:
                        # In standard waste-YOLO mode, skip classes not in the loaded
                        # classifier vocabulary (e.g., glass on legacy 5-class TFLite).
                        if not is_locator and not self._refiner.supports_class(det.class_name):
                            logger.debug(
                                "Skipping refiner for class '%s' (not in classifier vocabulary)",
                                det.class_name,
                            )
                            refined_detections.append(det)
                            continue

                        if is_locator:
                            logger.debug(
                                "Locator box candidate [track %d, YOLO '%s'] sent to EfficientNet refiner",
                                det.track_id,
                                det.class_name,
                            )

                        # Extract bounding box crop
                        x1, y1, x2, y2 = expand_crop_bbox(
                            det.bbox,
                            frame_width=frame.shape[1],
                            frame_height=frame.shape[0],
                            padding_fraction=self._config.refiner.crop_padding_fraction,
                        )

                        if x2 > x1 and y2 > y1:
                            crop = frame[y1:y2, x1:x2]
                            ref_class, ref_conf, ref_class_id = self._refiner.classify(crop)

                            if ref_conf >= self._config.refiner.confidence_threshold and not is_abstention(ref_class):
                                if ref_class.lower() != det.class_name.lower():
                                    logger.info(
                                        "Refiner overridden label for track %d: YOLO '%s' (conf=%.2f) -> Refiner '%s' (conf=%.2f)",
                                        det.track_id,
                                        det.class_name,
                                        det.confidence,
                                        ref_class,
                                        ref_conf,
                                    )
                                det = det.with_refinement(ref_class, ref_conf, ref_class_id)
                                refined_detections.append(det)
                                continue
                            elif is_abstention(ref_class) and not is_abstention(det.class_name) and ref_conf >= self._config.refiner.confidence_threshold:
                                logger.warning(
                                    "Refiner disagreement: refiner predicted 'none' (conf=%.2f) "
                                    "for YOLO detection '%s' (conf=%.2f)",
                                    ref_conf,
                                    det.class_name,
                                    det.confidence,
                                )

                        # In localizer_mode, unrefined "held_object" boxes (or 'none'
                        # abstentions) are not valid waste categories — drop them
                        # instead of feeding "held_object" to the voter.
                        if not self._config.model.localizer_mode:
                            refined_detections.append(det)
                    detections = refined_detections

                self._current_detections = detections
            except Exception:
                logger.exception(
                    "Detector error at frame %d — treating as empty", frame_num
                )
                detections = []
                self._current_detections = []

            # Feed to state machine (may trigger finalization)
            events = self._state_machine.feed(detections)
            return events

        return None

    def _fire_hooks(self, events: List[DecisionEvent]) -> None:
        """Dispatch decision events to all registered hooks."""
        for hook in self._hooks:
            try:
                hook.on_batch(events)
            except Exception:
                logger.exception("Hook %s failed", type(hook).__name__)

    def _display_frame(self, frame: np.ndarray, frame_num: int) -> None:
        """Draw state overlay, hand bboxes, and waste items on frame."""
        state = self._state_machine.state
        color = (0, 255, 0) if state == BinState.ACTIVE else (128, 128, 128)
        label = f"{state.name} | frame {frame_num}"

        if state == BinState.ACTIVE:
            label += (
                f" | buf {self._state_machine.buffer_size}"
                f"/{self._config.buffer.active_window_size}"
            )

        cv2.putText(
            frame, label, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
        )

        # Draw hands
        for hand in self._current_hands:
            hx1, hy1, hx2, hy2 = map(int, hand.bbox)
            cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (255, 165, 0), 2)
            cv2.putText(
                frame,
                f"Hand #{hand.hand_id}",
                (hx1, max(15, hy1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 165, 0),
                2,
            )

        # Draw waste item detections
        for det in self._current_detections:
            dx1, dy1, dx2, dy2 = map(int, det.bbox)
            box_color = (0, 255, 255) if det.is_held_by_hand else (0, 255, 0)
            cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), box_color, 2)
            held_str = f" [Hand #{det.hand_id}]" if det.is_held_by_hand else ""
            cv2.putText(
                frame,
                f"{det.class_name} {det.confidence:.2f}{held_str}",
                (dx1, max(15, dy1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2,
            )

        cv2.imshow("Smartbin", frame)

    def _shutdown(self, cap: cv2.VideoCapture) -> None:
        """Clean up resources on shutdown."""
        # Finalize any in-progress window
        events = self._state_machine.force_finalize()
        if events:
            self._fire_hooks(events)

        # Release resources
        cap.release()
        if self._show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass  # GUI backend unavailable — nothing to destroy

        self._detector.close()

        for hook in self._hooks:
            try:
                hook.close()
            except Exception:
                logger.exception("Hook cleanup failed for %s", type(hook).__name__)

        logger.info("Pipeline shutdown complete")
