r"""
Standalone webcam test for the 6-class ONNX waste classifier.

Uses the exact same letterbox preprocessing as smartbin.refiner.WasteClassifier
and displays the top prediction plus all 6 class probabilities live.

Usage:
    .\.venv\Scripts\python.exe test_onnx_webcam.py
    .\.venv\Scripts\python.exe test_onnx_webcam.py --source 1 --full-frame
"""

from __future__ import annotations

import argparse
import platform
import sys

import cv2
import numpy as np

from smartbin.refiner import WasteClassifier

DEFAULT_MODEL = (
    "data set 4/YOLO-localiser/Classifier/"
    "Cashcrow_Hailo_Waste_Classifier/source_model/waste_classifier_hailo_fp32.onnx"
)
DEFAULT_CLASSES = (
    "data set 4/YOLO-localiser/Classifier/"
    "Cashcrow_Hailo_Waste_Classifier/classes.json"
)


def softmax(logits: np.ndarray) -> np.ndarray:
    if np.max(logits) <= 1.0 and np.min(logits) >= 0.0:
        return logits
    exp = np.exp(logits - np.max(logits))
    return exp / np.sum(exp)


def open_camera(source: int) -> cv2.VideoCapture:
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(source)


def main() -> int:
    parser = argparse.ArgumentParser(description="Test ONNX waste classifier on webcam")
    parser.add_argument("--source", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to .onnx model")
    parser.add_argument("--classes", default=DEFAULT_CLASSES, help="Path to classes.json")
    parser.add_argument(
        "--preprocess",
        choices=("letterbox", "stretch"),
        default="letterbox",
        help="Preprocessing mode (default: letterbox)",
    )
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="Classify the full frame instead of the center square ROI",
    )
    args = parser.parse_args()

    classifier = WasteClassifier(
        model_path=args.model,
        classes_path=args.classes,
        confidence_threshold=0.0,
        preprocess_mode=args.preprocess,
    )
    classifier._ensure_loaded()

    cap = open_camera(args.source)
    if not cap.isOpened():
        print(f"Error: Could not open webcam {args.source}", file=sys.stderr)
        return 1

    print("Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            if args.full_frame:
                roi = frame
            else:
                # Center square ROI (60% of the shorter side)
                side = int(min(h, w) * 0.6)
                x1 = (w - side) // 2
                y1 = (h - side) // 2
                x2 = x1 + side
                y2 = y1 + side
                roi = frame[y1:y2, x1:x2]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

            input_data = classifier.preprocess(roi)
            raw_out = classifier._onnx_session.run(
                [classifier._onnx_output_name],
                {classifier._onnx_input_name: input_data},
            )[0][0]
            probs = softmax(raw_out)

            top_idx = int(np.argmax(probs))
            top_label = classifier._idx_to_class.get(str(top_idx), f"class_{top_idx}")
            top_conf = float(probs[top_idx])

            color = (0, 0, 255) if top_label.lower() == "none" else (0, 255, 0)
            cv2.putText(
                frame,
                f"Prediction: {top_label} ({top_conf:.1%})",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2,
            )

            # Show all class probabilities
            for i in range(len(probs)):
                name = classifier._idx_to_class.get(str(i), f"class_{i}")
                p = float(probs[i])
                y_pos = 70 + i * 26
                cv2.putText(
                    frame,
                    f"{name:10s}: {p:.1%}",
                    (15, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("ONNX Waste Classifier Test (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
