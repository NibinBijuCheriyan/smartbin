"""Audit a folder-per-class image dataset for quality and leakage risks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smartbin.taxonomy import TARGET_CLASSIFIER_CLASSES, canonicalize_label  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def difference_hash(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Folder containing one subdirectory per class")
    parser.add_argument("--output", default=None, help="JSON report path")
    parser.add_argument("--near-duplicate-distance", type=int, default=3)
    parser.add_argument("--max-near-duplicate-pairs", type=int, default=200)
    args = parser.parse_args()

    root = Path(args.dataset)
    if not root.is_dir():
        raise SystemExit(f"Dataset directory not found: {root}")

    class_counts: Counter[str] = Counter()
    corrupt: list[str] = []
    dimensions: dict[str, list[tuple[int, int]]] = defaultdict(list)
    exact_hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
    perceptual: list[tuple[int, str, str]] = []

    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        label = canonicalize_label(class_dir.name)
        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                payload = image_path.read_bytes()
                with Image.open(image_path) as image:
                    image.load()
                    dimensions[label].append(image.size)
                    perceptual.append((difference_hash(image), label, image_path.as_posix()))
                exact_hashes[hashlib.sha256(payload).hexdigest()].append((label, image_path.as_posix()))
                class_counts[label] += 1
            except Exception as exc:
                corrupt.append(f"{image_path}: {exc}")

    exact_duplicates = [
        {"files": [path for _, path in entries], "labels": sorted({label for label, _ in entries})}
        for entries in exact_hashes.values()
        if len(entries) > 1
    ]
    cross_label_exact = [entry for entry in exact_duplicates if len(entry["labels"]) > 1]

    near_duplicates = []
    for index, (left_hash, left_label, left_path) in enumerate(perceptual):
        for right_hash, right_label, right_path in perceptual[index + 1:]:
            if left_label == right_label:
                continue
            distance = (left_hash ^ right_hash).bit_count()
            if distance <= args.near_duplicate_distance:
                near_duplicates.append({
                    "left": left_path,
                    "left_label": left_label,
                    "right": right_path,
                    "right_label": right_label,
                    "distance": distance,
                })
                if len(near_duplicates) >= args.max_near_duplicate_pairs:
                    break
        if len(near_duplicates) >= args.max_near_duplicate_pairs:
            break

    report = {
        "dataset": str(root),
        "total_images": sum(class_counts.values()),
        "class_counts": {name: class_counts.get(name, 0) for name in TARGET_CLASSIFIER_CLASSES},
        "missing_classes": [name for name in TARGET_CLASSIFIER_CLASSES if class_counts.get(name, 0) == 0],
        "imbalance_ratio_max_to_min_present": (
            max(class_counts.values()) / min(class_counts.values()) if class_counts else 0.0
        ),
        "corrupt_images": corrupt,
        "exact_duplicate_groups": exact_duplicates,
        "cross_label_exact_duplicates": cross_label_exact,
        "cross_label_near_duplicates": near_duplicates,
        "dimension_summary": {
            label: {
                "min_width": min(width for width, _ in values),
                "max_width": max(width for width, _ in values),
                "min_height": min(height for _, height in values),
                "max_height": max(height for _, height in values),
            }
            for label, values in dimensions.items() if values
        },
    }
    output = Path(args.output) if args.output else root / "audit_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(output),
        "total_images": report["total_images"],
        "class_counts": report["class_counts"],
        "missing_classes": report["missing_classes"],
        "corrupt_images": len(corrupt),
        "exact_duplicate_groups": len(exact_duplicates),
        "cross_label_exact_duplicates": len(cross_label_exact),
        "cross_label_near_duplicates": len(near_duplicates),
    }, indent=2))


if __name__ == "__main__":
    main()
