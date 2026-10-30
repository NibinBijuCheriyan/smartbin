"""Build a classifier crop dataset from YOLO ground-truth annotations.

The output contains one folder per canonical class plus ``manifest.csv`` and
``summary.json``.  Empty labeled frames become unknown/background examples.
The command refuses to write into a non-empty output directory by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smartbin.taxonomy import TARGET_CLASSIFIER_CLASSES, canonicalize_label  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def source_group_id(stem: str) -> str:
    """Derive a day/session group to prevent adjacent captures crossing splits."""
    if stem.startswith("frame_") and len(stem) >= 16:
        return stem[6:16]
    if len(stem) >= 8 and stem[:8].isdigit() and stem.startswith("20"):
        return stem[:8]
    prefix = stem.split("_", 1)[0]
    if len(prefix) == 13 and prefix.isdigit():
        try:
            return datetime.fromtimestamp(int(prefix) / 1000, tz=timezone.utc).date().isoformat()
        except (OverflowError, OSError, ValueError):
            pass
    return stem


def load_yolo_names(dataset_root: Path) -> dict[int, str]:
    yaml_path = dataset_root / "data.yaml"
    if not yaml_path.exists() and (dataset_root.parent / "dataset.yaml").exists():
        yaml_path = dataset_root.parent / "dataset.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing dataset metadata: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    names = raw.get("names")
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(idx): str(name) for idx, name in names.items()}
    raise ValueError(f"Invalid or missing 'names' in {yaml_path}")


def resolve_dirs(dataset_root: Path, split: str | None) -> tuple[Path, Path]:
    if split:
        images = dataset_root / "images" / split
        labels = dataset_root / "labels" / split
    else:
        images = dataset_root / "images"
        labels = dataset_root / "labels"
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"Expected image/label directories: {images}, {labels}")
    return images, labels


def crop_box(image, cx: float, cy: float, width: float, height: float, padding: float):
    image_h, image_w = image.shape[:2]
    box_w, box_h = width * image_w, height * image_h
    pad_x, pad_y = box_w * padding, box_h * padding
    x1 = max(0, int(cx * image_w - box_w / 2 - pad_x))
    y1 = max(0, int(cy * image_h - box_h / 2 - pad_y))
    x2 = min(image_w, int(cx * image_w + box_w / 2 + pad_x))
    y2 = min(image_h, int(cy * image_h + box_h / 2 + pad_y))
    if x2 <= x1 or y2 <= y1:
        return None, (x1, y1, x2, y2)
    return image[y1:y2, x1:x2], (x1, y1, x2, y2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default="full_test_dataset_annotations")
    parser.add_argument("--split", default=None, help="YOLO split name, e.g. train/val/test")
    parser.add_argument("--output", default="data/classifier_deployment_test")
    parser.add_argument("--padding", type=float, default=0.08)
    parser.add_argument(
        "--allow-nonempty-output",
        action="store_true",
        help="Add new crops to an existing output directory (never deletes files)",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_root = Path(args.output)
    if output_root.exists() and any(output_root.iterdir()) and not args.allow_nonempty_output:
        raise SystemExit(
            f"Refusing to write into non-empty output directory: {output_root}. "
            "Choose a new path or pass --allow-nonempty-output."
        )

    images_dir, labels_dir = resolve_dirs(dataset_root, args.split)
    names = load_yolo_names(dataset_root)
    for class_name in TARGET_CLASSIFIER_CLASSES:
        (output_root / class_name).mkdir(parents=True, exist_ok=True)

    images_by_stem = {
        path.stem: path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    rows: list[dict[str, object]] = []

    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = images_by_stem.get(label_path.stem)
        if image_path is None:
            skipped["missing_image"] += 1
            continue
        image = cv2.imread(str(image_path))
        if image is None or image.size == 0:
            skipped["unreadable_image"] += 1
            continue
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        if not lines:
            destination = output_root / "unknown" / f"{image_path.stem}__background.jpg"
            if not destination.exists():
                cv2.imwrite(str(destination), image)
            counts["unknown"] += 1
            rows.append({
                "crop": destination.as_posix(),
                "label": "unknown",
                "source_image": image_path.as_posix(),
                "source_label": "empty_frame",
                "box_index": -1,
                "bbox_xyxy": "",
                "group_id": source_group_id(image_path.stem),
            })
            continue

        for box_index, line in enumerate(lines):
            parts = line.split()
            if len(parts) != 5:
                skipped["malformed_label"] += 1
                continue
            try:
                class_id = int(parts[0])
                cx, cy, width, height = map(float, parts[1:])
            except ValueError:
                skipped["malformed_label"] += 1
                continue
            source_label = names.get(class_id)
            if source_label is None:
                skipped["unknown_class_id"] += 1
                continue
            label = canonicalize_label(source_label)
            crop, bbox = crop_box(image, cx, cy, width, height, args.padding)
            if crop is None or crop.size == 0:
                skipped["empty_crop"] += 1
                continue
            destination = output_root / label / f"{image_path.stem}__box{box_index:02d}.jpg"
            if not destination.exists():
                cv2.imwrite(str(destination), crop)
            counts[label] += 1
            rows.append({
                "crop": destination.as_posix(),
                "label": label,
                "source_image": image_path.as_posix(),
                "source_label": source_label,
                "box_index": box_index,
                "bbox_xyxy": ",".join(str(value) for value in bbox),
                "group_id": source_group_id(image_path.stem),
            })

    manifest_path = output_root / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [
            "crop", "label", "source_image", "source_label", "box_index", "bbox_xyxy", "group_id"
        ])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "source": str(dataset_root),
        "split": args.split,
        "padding": args.padding,
        "total_crops": sum(counts.values()),
        "class_counts": {name: counts.get(name, 0) for name in TARGET_CLASSIFIER_CLASSES},
        "skipped": dict(skipped),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
