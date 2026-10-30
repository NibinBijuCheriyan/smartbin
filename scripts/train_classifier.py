"""Train the seven-output SmartBin classifier after dataset readiness passes.

Expected layout::

    dataset/
      train/<class>/*.jpg
      val/<class>/*.jpg
      test/<class>/*.jpg

This script intentionally refuses incomplete class sets unless the explicit
development-only override is supplied.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smartbin.taxonomy import TARGET_CLASSIFIER_CLASSES  # noqa: E402


def class_counts(root: Path, split: str) -> dict[str, int]:
    suffixes = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return {
        name: sum(
            1 for path in (root / split / name).iterdir()
            if path.is_file() and path.suffix.lower() in suffixes
        ) if (root / split / name).is_dir() else 0
        for name in TARGET_CLASSIFIER_CLASSES
    }


def balanced_weights(counts: dict[str, int], cap: float = 5.0) -> dict[int, float]:
    total = sum(counts.values())
    class_total = len(counts)
    return {
        index: min(cap, total / (class_total * counts[name]))
        for index, name in enumerate(TARGET_CLASSIFIER_CLASSES)
        if counts[name] > 0
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--output", default="runs/classifier_v2")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=35)
    parser.add_argument("--fine-tune-layers", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-train-per-class", type=int, default=300)
    parser.add_argument("--min-val-per-class", type=int, default=75)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    root = Path(args.dataset)
    output = Path(args.output)
    train_counts = class_counts(root, "train")
    val_counts = class_counts(root, "val")
    blockers = [
        f"train/{name}: {train_counts[name]} < {args.min_train_per_class}"
        for name in TARGET_CLASSIFIER_CLASSES if train_counts[name] < args.min_train_per_class
    ] + [
        f"val/{name}: {val_counts[name]} < {args.min_val_per_class}"
        for name in TARGET_CLASSIFIER_CLASSES if val_counts[name] < args.min_val_per_class
    ]
    if blockers and not args.allow_incomplete:
        raise SystemExit("Dataset is not ready:\n  " + "\n  ".join(blockers))

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit("TensorFlow is required for training: pip install tensorflow") from exc

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    output.mkdir(parents=True, exist_ok=True)

    common = dict(
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        label_mode="categorical",
        class_names=list(TARGET_CLASSIFIER_CLASSES),
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(
        root / "train", shuffle=True, seed=args.seed, **common
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        root / "val", shuffle=False, **common
    )
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.12),
        tf.keras.layers.RandomZoom((-0.12, 0.12)),
        tf.keras.layers.RandomTranslation(0.10, 0.10),
        tf.keras.layers.RandomContrast(0.25),
    ], name="deployment_augmentation")
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(args.image_size, args.image_size, 3),
    )
    backbone.trainable = False
    inputs = tf.keras.Input((args.image_size, args.image_size, 3))
    x = augmentation(inputs)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(len(TARGET_CLASSIFIER_CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    metrics = [
        tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
        tf.keras.metrics.F1Score(average="macro", name="macro_f1"),
    ]
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            output / "best.keras", monitor="val_macro_f1", mode="max", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1", mode="max", patience=7, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1", mode="max", factor=0.3, patience=3, min_lr=1e-7
        ),
    ]
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    weights = balanced_weights(train_counts)

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=metrics)
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.head_epochs,
        class_weight=weights,
        callbacks=callbacks,
    )

    backbone.trainable = True
    freeze_until = max(0, len(backbone.layers) - args.fine_tune_layers)
    for layer in backbone.layers[:freeze_until]:
        layer.trainable = False
    for layer in backbone.layers[freeze_until:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss=loss, metrics=metrics)
    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=args.head_epochs,
        epochs=args.head_epochs + args.fine_tune_epochs,
        class_weight=weights,
        callbacks=callbacks,
    )

    model.save(output / "last.keras")
    (output / "classes.json").write_text(json.dumps({
        "class_names": list(TARGET_CLASSIFIER_CLASSES),
        "class_to_idx": {name: idx for idx, name in enumerate(TARGET_CLASSIFIER_CLASSES)},
        "idx_to_class": {str(idx): name for idx, name in enumerate(TARGET_CLASSIFIER_CLASSES)},
    }, indent=2), encoding="utf-8")
    (output / "training_summary.json").write_text(json.dumps({
        "train_counts": train_counts,
        "val_counts": val_counts,
        "class_weights": weights,
        "head_history": history_head.history,
        "fine_tune_history": history_fine.history,
        "seed": args.seed,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
