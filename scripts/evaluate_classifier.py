"""
Evaluate EfficientNet-B0 TFLite classifier: FP32 vs INT8 comparison.

Runs both models on the exact same image crops and reports:
- Overall accuracy, macro precision/recall/F1
- Per-class precision, recall, F1
- Confusion matrix
- Model input/output shapes and sizes
- Inference latency
- Per-image prediction comparison (changed predictions)

Usage:
    python scripts/evaluate_classifier.py
    python scripts/evaluate_classifier.py --int8-model path/to/int8.tflite
    python scripts/evaluate_classifier.py --output-dir evaluation_report/classifier
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smartbin.taxonomy import (  # noqa: E402
    TARGET_CLASSIFIER_CLASSES,
    UNKNOWN_CLASS,
    canonicalize_label,
)

# TrashNet → classifier class mapping
TRASHNET_TO_CLASSIFIER = {
    "glass": "glass",
    "paper": "paper",
    "cardboard": "paper",
    "plastic": "plastic",
    "metal": "metal",
    "trash": "other",
}

CLASSIFIER_CLASSES = list(TARGET_CLASSIFIER_CLASSES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSIFIER_CLASSES)}


def load_model_classes(classes_path: Path) -> list[str]:
    """Load the ordered output vocabulary baked into a model artifact."""
    with open(classes_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "class_names" in data:
        return [str(name) for name in data["class_names"]]
    mapping = data.get("idx_to_class", {})
    return [str(mapping[str(i)]) for i in range(len(mapping))]


def load_interpreter(model_path: str):
    """Load a TFLite interpreter from any available runtime."""
    try:
        import ai_edge_litert.interpreter as tflite
        return tflite.Interpreter(model_path=model_path)
    except ImportError:
        pass
    try:
        import tflite_runtime.interpreter as tflite
        return tflite.Interpreter(model_path=model_path)
    except ImportError:
        pass
    try:
        import tensorflow.lite as tflite
        return tflite.Interpreter(model_path=model_path)
    except ImportError:
        raise ImportError(
            "No TFLite runtime available. Install ai-edge-litert, tflite-runtime, or tensorflow."
        )


def preprocess_image(img_path: str, target_size=(224, 224)) -> np.ndarray:
    """Preprocess an image matching refiner.py / predict.py convention.

    Returns float32 array in [0, 255] with shape (1, 224, 224, 3).
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.array(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def run_inference(interpreter, input_data: np.ndarray) -> np.ndarray:
    """Run inference on a TFLite interpreter. Returns probability vector."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    expected_dtype = input_details[0]["dtype"]
    interpreter.set_tensor(
        input_details[0]["index"], input_data.astype(expected_dtype)
    )
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])[0]

    # Dequantize if needed (for INT8 models with uint8 output)
    if expected_dtype == np.uint8 or output.dtype == np.uint8:
        quant_params = output_details[0].get("quantization_parameters", {})
        scales = quant_params.get("scales", np.array([]))
        zero_points = quant_params.get("zero_points", np.array([]))
        if len(scales) > 0 and len(zero_points) > 0:
            output = (output.astype(np.float32) - zero_points[0]) * scales[0]

    # Apply softmax if needed
    output = output.astype(np.float32)
    if np.max(output) > 1.0 or np.min(output) < 0.0:
        exp_data = np.exp(output - np.max(output))
        output = exp_data / np.sum(exp_data)

    return output


def collect_evaluation_dataset(trashnet_dir: Path, max_per_class: int = 0) -> list:
    """Collect evaluation images from TrashNet.

    Returns list of (image_path, ground_truth_class_name, ground_truth_idx) tuples.
    Only includes classes the classifier supports.
    """
    dataset = []
    class_counts = defaultdict(int)

    for class_dir in sorted(trashnet_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        mapped = TRASHNET_TO_CLASSIFIER.get(class_dir.name)
        if mapped is None:
            print(f"  Skipping {class_dir.name} (no classifier mapping)")
            continue

        gt_idx = CLASS_TO_IDX.get(mapped)
        if gt_idx is None:
            print(f"  Warning: {mapped} not in classifier classes")
            continue

        images = sorted([
            p for p in class_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])

        if max_per_class > 0:
            images = images[:max_per_class]

        for img_path in images:
            dataset.append((str(img_path), mapped, gt_idx))
            class_counts[mapped] += 1

    print(f"\nEvaluation dataset:")
    for cls in CLASSIFIER_CLASSES:
        print(f"  {cls}: {class_counts.get(cls, 0)} images")
    print(f"  TOTAL: {len(dataset)} images")

    return dataset


def collect_folder_dataset(dataset_dir: Path, max_per_class: int = 0) -> list:
    """Collect a canonical folder-per-class evaluation dataset."""
    dataset = []
    class_counts = defaultdict(int)
    for class_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        mapped = canonicalize_label(class_dir.name)
        gt_idx = CLASS_TO_IDX[mapped]
        images = sorted(
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        )
        if max_per_class > 0:
            images = images[:max_per_class]
        for image_path in images:
            dataset.append((str(image_path), mapped, gt_idx))
            class_counts[mapped] += 1
    print("\nEvaluation dataset:")
    for cls in CLASSIFIER_CLASSES:
        print(f"  {cls}: {class_counts.get(cls, 0)} images")
    print(f"  TOTAL: {len(dataset)} images")
    return dataset


def calibration_error(confidences: list[float], correct: list[bool], bins: int = 10) -> float:
    """Expected calibration error using equal-width confidence bins."""
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=np.float32)
    corr = np.asarray(correct, dtype=np.float32)
    error = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (conf >= low) & (conf < high if high < 1.0 else conf <= high)
        if np.any(mask):
            error += float(mask.mean()) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))
    return error


def evaluate_model(
    interpreter, dataset: list, model_name: str, model_classes: list[str]
) -> dict:
    """Evaluate a TFLite model on the dataset.

    Returns dict with all metrics.
    """
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    num_classes = len(CLASSIFIER_CLASSES)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    correct = 0
    total = 0
    latencies = []
    confidences = []
    correctness = []
    predictions = []  # (img_path, gt_class, pred_class, confidence, probs)

    print(f"\nEvaluating {model_name}...")
    print(f"  Input dtype: {input_details[0]['dtype']}")
    print(f"  Input shape: {input_details[0]['shape']}")
    print(f"  Output dtype: {output_details[0]['dtype']}")
    print(f"  Output shape: {output_details[0]['shape']}")

    for i, (img_path, gt_class, gt_idx) in enumerate(dataset):
        try:
            input_data = preprocess_image(img_path)
        except Exception as e:
            print(f"  Warning: Could not load {img_path}: {e}")
            continue

        t0 = time.perf_counter()
        probs = run_inference(interpreter, input_data)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)

        raw_pred_idx = int(np.argmax(probs))
        if raw_pred_idx >= len(model_classes):
            raise ValueError(
                f"Model returned {len(probs)} outputs but classes file has "
                f"{len(model_classes)} entries"
            )
        confidence = float(probs[raw_pred_idx])
        pred_class = canonicalize_label(model_classes[raw_pred_idx])
        pred_idx = CLASS_TO_IDX[pred_class]

        confusion[gt_idx][pred_idx] += 1
        if pred_idx == gt_idx:
            correct += 1
        total += 1
        confidences.append(confidence)
        correctness.append(pred_idx == gt_idx)

        predictions.append({
            "image": os.path.basename(img_path),
            "gt_class": gt_class,
            "pred_class": pred_class,
            "confidence": confidence,
            "probs": probs.tolist(),
        })

        if (i + 1) % 200 == 0:
            print(f"  Progress: {i+1}/{len(dataset)} ({correct/total*100:.1f}% acc)")

    # Compute metrics
    accuracy = correct / total if total > 0 else 0.0

    per_class = {}
    for idx, cls_name in enumerate(CLASSIFIER_CLASSES):
        tp = confusion[idx][idx]
        fp = confusion[:, idx].sum() - tp
        fn = confusion[idx, :].sum() - tp
        tn = confusion.sum() - tp - fp - fn
        support = confusion[idx, :].sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[cls_name] = {
            "support": int(support),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    supported_metrics = [v for v in per_class.values() if v["support"] > 0]
    macro_precision = np.mean([v["precision"] for v in supported_metrics]) if supported_metrics else 0.0
    macro_recall = np.mean([v["recall"] for v in supported_metrics]) if supported_metrics else 0.0
    macro_f1 = np.mean([v["f1"] for v in supported_metrics]) if supported_metrics else 0.0

    unknown_idx = CLASS_TO_IDX[UNKNOWN_CLASS]
    routed = int(confusion[:, :unknown_idx].sum())
    correct_routed = int(sum(confusion[i, i] for i in range(unknown_idx)))
    routing_coverage = routed / total if total else 0.0
    routing_precision = correct_routed / routed if routed else 0.0

    model_size = os.path.getsize(interpreter._model_path) if hasattr(interpreter, '_model_path') else 0

    results = {
        "model_name": model_name,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "macro_average_support_classes": [
            name for name, values in per_class.items() if values["support"] > 0
        ],
        "expected_calibration_error": calibration_error(confidences, correctness),
        "routing_coverage": routing_coverage,
        "routing_precision": routing_precision,
        "total_samples": total,
        "correct": correct,
        "model_size_bytes": model_size,
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
        "mean_latency_ms": np.mean(latencies) if latencies else 0,
        "p50_latency_ms": np.percentile(latencies, 50) if latencies else 0,
        "p95_latency_ms": np.percentile(latencies, 95) if latencies else 0,
        "predictions": predictions,
    }

    # Print summary
    print(f"\n=== {model_name} Results ===")
    print(f"  Accuracy:        {accuracy*100:.2f}%")
    print(f"  Macro Precision: {macro_precision*100:.2f}%")
    print(f"  Macro Recall:    {macro_recall*100:.2f}%")
    print(f"  Macro F1:        {macro_f1*100:.2f}%")
    print(f"  Calibration ECE: {results['expected_calibration_error']*100:.2f}%")
    print(f"  Route coverage:  {routing_coverage*100:.2f}%")
    print(f"  Route precision: {routing_precision*100:.2f}%")
    print(f"  Mean Latency:    {results['mean_latency_ms']:.2f} ms")
    print(f"  P50 Latency:     {results['p50_latency_ms']:.2f} ms")
    print(f"  P95 Latency:     {results['p95_latency_ms']:.2f} ms")
    print()
    print(f"  {'Class':<15} {'Support':>8} {'Prec':>8} {'Recall':>8} {'F1':>8}")
    print(f"  {'-'*47}")
    for cls_name in CLASSIFIER_CLASSES:
        m = per_class[cls_name]
        print(f"  {cls_name:<15} {m['support']:>8} {m['precision']*100:>7.2f}% {m['recall']*100:>7.2f}% {m['f1']*100:>7.2f}%")

    print(f"\n  Confusion Matrix (rows=actual, cols=predicted):")
    header = "  " + f"{'':>15}" + "".join(f"{c:>10}" for c in CLASSIFIER_CLASSES)
    print(header)
    for i, cls_name in enumerate(CLASSIFIER_CLASSES):
        row = f"  {cls_name:>15}" + "".join(f"{confusion[i][j]:>10}" for j in range(num_classes))
        print(row)

    return results


def compare_models(fp32_results: dict, int8_results: dict) -> dict:
    """Compare FP32 and INT8 results and find changed predictions."""
    comparison = {
        "accuracy_delta_pp": int8_results["accuracy"] - fp32_results["accuracy"],
        "macro_f1_delta_pp": int8_results["macro_f1"] - fp32_results["macro_f1"],
        "per_class_delta": {},
        "changed_predictions": [],
        "total_changed": 0,
    }

    for cls_name in CLASSIFIER_CLASSES:
        fp32_f1 = fp32_results["per_class"][cls_name]["f1"]
        int8_f1 = int8_results["per_class"][cls_name]["f1"]
        comparison["per_class_delta"][cls_name] = {
            "f1_delta_pp": int8_f1 - fp32_f1,
            "precision_delta_pp": (
                int8_results["per_class"][cls_name]["precision"]
                - fp32_results["per_class"][cls_name]["precision"]
            ),
            "recall_delta_pp": (
                int8_results["per_class"][cls_name]["recall"]
                - fp32_results["per_class"][cls_name]["recall"]
            ),
        }

    # Find images where prediction changed
    fp32_preds = {p["image"]: p for p in fp32_results["predictions"]}
    int8_preds = {p["image"]: p for p in int8_results["predictions"]}

    for img_name in fp32_preds:
        if img_name in int8_preds:
            fp32_p = fp32_preds[img_name]
            int8_p = int8_preds[img_name]
            if fp32_p["pred_class"] != int8_p["pred_class"]:
                comparison["changed_predictions"].append({
                    "image": img_name,
                    "gt_class": fp32_p["gt_class"],
                    "fp32_pred": fp32_p["pred_class"],
                    "fp32_conf": fp32_p["confidence"],
                    "int8_pred": int8_p["pred_class"],
                    "int8_conf": int8_p["confidence"],
                })

    comparison["total_changed"] = len(comparison["changed_predictions"])

    print(f"\n{'='*60}")
    print(f"FP32 vs INT8 COMPARISON")
    print(f"{'='*60}")
    print(f"  Accuracy: {fp32_results['accuracy']*100:.2f}% -> {int8_results['accuracy']*100:.2f}% "
          f"(delta = {comparison['accuracy_delta_pp']*100:+.2f} pp)")
    print(f"  Macro F1: {fp32_results['macro_f1']*100:.2f}% -> {int8_results['macro_f1']*100:.2f}% "
          f"(delta = {comparison['macro_f1_delta_pp']*100:+.2f} pp)")
    print()
    print(f"  {'Class':<15} {'FP32 F1':>10} {'INT8 F1':>10} {'delta F1':>10}")
    print(f"  {'-'*45}")
    for cls_name in CLASSIFIER_CLASSES:
        fp32_f1 = fp32_results["per_class"][cls_name]["f1"]
        int8_f1 = int8_results["per_class"][cls_name]["f1"]
        delta = comparison["per_class_delta"][cls_name]["f1_delta_pp"]
        print(f"  {cls_name:<15} {fp32_f1*100:>9.2f}% {int8_f1*100:>9.2f}% {delta*100:>+9.2f} pp")

    print(f"\n  Predictions changed: {comparison['total_changed']} / {fp32_results['total_samples']}")

    if comparison["changed_predictions"]:
        print(f"\n  Sample changed predictions (first 20):")
        for cp in comparison["changed_predictions"][:20]:
            marker = "[X]" if cp["fp32_pred"] == cp["gt_class"] else "[?]"
            print(f"    {marker} {cp['image']}: GT={cp['gt_class']}, "
                  f"FP32={cp['fp32_pred']}({cp['fp32_conf']:.3f}) -> "
                  f"INT8={cp['int8_pred']}({cp['int8_conf']:.3f})")

    return comparison


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate EfficientNet-B0 classifier: FP32 vs INT8"
    )
    parser.add_argument(
        "--fp32-model",
        default="cashcrow-classification-model/efficientnet_b0_224_5class_int8/models/waste_classifier_fp32.tflite",
    )
    parser.add_argument(
        "--int8-model",
        default="cashcrow-classification-model/efficientnet_b0_224_5class_int8/models/waste_classifier_int8_regenerated.tflite",
    )
    parser.add_argument(
        "--trashnet-dir",
        default="data/trashnet_extracted/dataset-resized",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Canonical folder-per-class dataset; overrides --trashnet-dir",
    )
    parser.add_argument(
        "--classes",
        default="cashcrow-classification-model/efficientnet_b0_224_5class_int8/classes.json",
        help="Ordered output vocabulary for the supplied model artifacts",
    )
    parser.add_argument(
        "--output-dir", default="evaluation_report/classifier",
    )
    parser.add_argument(
        "--max-per-class", type=int, default=0,
        help="Max images per class (0 = use all)",
    )
    parser.add_argument(
        "--fp32-only", action="store_true",
        help="Only evaluate FP32 model (skip INT8 comparison)",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else Path(args.trashnet_dir)
    if not dataset_dir.exists():
        print(f"ERROR: Dataset dir not found: {dataset_dir}")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_classes = load_model_classes(Path(args.classes))

    # Collect dataset
    if args.dataset_dir:
        dataset = collect_folder_dataset(dataset_dir, max_per_class=args.max_per_class)
    else:
        dataset = collect_evaluation_dataset(dataset_dir, max_per_class=args.max_per_class)
    if not dataset:
        print("ERROR: No evaluation images found")
        sys.exit(1)

    # Evaluate FP32
    fp32_path = Path(args.fp32_model)
    if not fp32_path.exists():
        print(f"ERROR: FP32 model not found: {fp32_path}")
        sys.exit(1)

    fp32_interp = load_interpreter(str(fp32_path))
    fp32_interp._model_path = str(fp32_path)
    fp32_results = evaluate_model(fp32_interp, dataset, "FP32", model_classes)

    # Save FP32 results (without per-image predictions for size)
    fp32_summary = {k: v for k, v in fp32_results.items() if k != "predictions"}
    with open(output_dir / "fp32_evaluation.json", "w") as f:
        json.dump(fp32_summary, f, indent=2)

    # Evaluate INT8
    if not args.fp32_only:
        int8_path = Path(args.int8_model)
        if not int8_path.exists():
            print(f"\nWARNING: INT8 model not found: {int8_path}")
            print("Run 'python scripts/regenerate_int8_model.py' first.")
            print("Skipping INT8 evaluation.\n")
        else:
            int8_interp = load_interpreter(str(int8_path))
            int8_interp._model_path = str(int8_path)
            int8_results = evaluate_model(int8_interp, dataset, "INT8", model_classes)

            int8_summary = {k: v for k, v in int8_results.items() if k != "predictions"}
            with open(output_dir / "int8_evaluation.json", "w") as f:
                json.dump(int8_summary, f, indent=2)

            # Comparison
            comparison = compare_models(fp32_results, int8_results)
            with open(output_dir / "fp32_vs_int8_comparison.json", "w") as f:
                json.dump(comparison, f, indent=2, default=str)

            # Save changed predictions list
            if comparison["changed_predictions"]:
                with open(output_dir / "changed_predictions.json", "w") as f:
                    json.dump(comparison["changed_predictions"], f, indent=2)

    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    main()
