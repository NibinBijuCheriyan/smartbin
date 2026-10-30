"""Check whether a classifier dataset is safe to use for training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smartbin.taxonomy import TARGET_CLASSIFIER_CLASSES  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def count_images(path: Path) -> int:
    return sum(
        1 for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    ) if path.is_dir() else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Dataset root with train/val/test class folders")
    parser.add_argument("--min-train", type=int, default=300)
    parser.add_argument("--min-val", type=int, default=75)
    parser.add_argument("--min-test", type=int, default=100)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    root = Path(args.dataset)
    minimums = {"train": args.min_train, "val": args.min_val, "test": args.min_test}
    counts = {
        split: {
            name: count_images(root / split / name)
            for name in TARGET_CLASSIFIER_CLASSES
        }
        for split in minimums
    }
    blockers = []
    for split, minimum in minimums.items():
        for name, count in counts[split].items():
            if count < minimum:
                blockers.append({
                    "split": split,
                    "class": name,
                    "count": count,
                    "minimum": minimum,
                    "needed": minimum - count,
                })
    report = {
        "dataset": str(root),
        "ready": not blockers,
        "minimums": minimums,
        "counts": counts,
        "blockers": blockers,
    }
    output = Path(args.output) if args.output else root / "readiness_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ready"] else 2)


if __name__ == "__main__":
    main()
