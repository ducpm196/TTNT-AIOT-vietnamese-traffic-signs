"""Train baseline MobileNet; save best weights to artifacts/mobilenet_base.h5."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import tensorflow as tf
from tensorflow import keras

from data_loader import get_datasets
from model import build_model


def _enable_gpu_memory_growth() -> None:
    physical_devices = tf.config.list_physical_devices("GPU")
    if physical_devices:
        try:
            tf.config.experimental.set_memory_growth(physical_devices[0], True)
        except RuntimeError:
            pass


def _ensure_dirs() -> None:
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--backbone-trainable",
        action="store_true",
        help="Unfreeze MobileNet (slower, more VRAM).",
    )
    args = parser.parse_args()

    _enable_gpu_memory_growth()
    _ensure_dirs()

    train_ds, val_ds, _, meta = get_datasets(data_root=args.data_root, batch_size=args.batch_size)
    num_classes = int(meta["num_classes"])

    def one_hot(x, y):
        y = tf.one_hot(tf.cast(y, tf.int32), depth=num_classes)
        return x, y

    train_ds = train_ds.map(one_hot, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(one_hot, num_parallel_calls=tf.data.AUTOTUNE)

    model = build_model(num_classes=num_classes, backbone_trainable=args.backbone_trainable)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss=keras.losses.CategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )

    ckpt_path = Path("artifacts") / "mobilenet_base.h5"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=False,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(log_dir="logs/", histogram_freq=1),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # Persist best checkpoint path already saved by ModelCheckpoint when improved.
    # If EarlyStopping ends before improvement, last epoch weights may not be best — load best file if exists.
    if ckpt_path.is_file():
        print(f"Best model checkpoint: {ckpt_path.resolve()}")
    else:
        model.save(ckpt_path)
        print(f"Saved model to {ckpt_path.resolve()}")


if __name__ == "__main__":
    main()
