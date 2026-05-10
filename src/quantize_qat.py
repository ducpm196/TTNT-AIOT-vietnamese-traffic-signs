"""Quantization-aware fine-tune + int8 TFLite export (strip_quantization before convert)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import tensorflow as tf
import tensorflow_model_optimization as tfmot
from tensorflow import keras

from data_loader import ensure_validation_nonempty, get_datasets, read_saved_backbone, representative_dataset_from_val
from model import flatten_trained_classifier_for_qat


def _file_size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _fmt_bytes(n: int) -> str:
    mb = n / (1024 * 1024)
    return f"{n} bytes ({mb:.2f} MiB)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="QAT fine-tune then export full int8 TFLite (strip fake-quant before convert)."
    )
    parser.add_argument("--model", default="artifacts/mobilenet_base.h5")
    parser.add_argument("--out", default="artifacts/mobilenet_qat.tflite")
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=150,
        help="Representative calibration samples from val for TFLite (100–200 recommended).",
    )
    parser.add_argument(
        "--backbone",
        choices=("mobilenet_v1", "mobilenet_v2"),
        default=None,
        help="Preprocess backbone; default: read train_backbone.json beside --model, else mobilenet_v1.",
    )
    parser.add_argument(
        "--no-balance-train",
        action="store_true",
        help="Disable train-path oversampling (match train.py if you used --no-balance-train).",
    )
    parser.add_argument(
        "--balance-max-ratio",
        type=float,
        default=None,
        help="Oversampling ratio for QAT train list (default: env or 3.0).",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    backbone = args.backbone or read_saved_backbone(model_path)

    keras.backend.clear_session()
    base = keras.models.load_model(str(model_path))
    base = flatten_trained_classifier_for_qat(base)

    qat_model = tfmot.quantization.keras.quantize_model(base)
    qat_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss=keras.losses.CategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )

    train_ds, val_ds, _, meta = get_datasets(
        data_root=args.data_root,
        batch_size=args.batch_size,
        balance_train=not args.no_balance_train,
        balance_max_ratio=args.balance_max_ratio,
        backbone=backbone,
    )
    try:
        ensure_validation_nonempty(meta)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
    num_classes = int(meta["num_classes"])

    def one_hot(x, y):
        y = tf.one_hot(tf.cast(y, tf.int32), depth=num_classes)
        return x, y

    train_ds = train_ds.map(one_hot, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(one_hot, num_parallel_calls=tf.data.AUTOTUNE)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=1,
            restore_best_weights=True,
            verbose=1,
        ),
    ]
    qat_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    strip_fn = getattr(tfmot.quantization.keras, "strip_quantization", None)
    if strip_fn is not None:
        stripped = strip_fn(qat_model)
    else:
        # tfmot<=0.7.x has no strip_quantization; TFLite folds QAT FakeQuant into int8.
        stripped = qat_model

    def representative_dataset():
        yield from representative_dataset_from_val(
            data_root=args.data_root,
            max_samples=args.max_samples,
            batch_size=1,
            backbone=backbone,
        )

    converter = tf.lite.TFLiteConverter.from_keras_model(stripped)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_model)

    h5_sz = _file_size(model_path)
    tflite_sz = len(tflite_model)
    print(f"Source Keras: {model_path.resolve()} — {_fmt_bytes(h5_sz)}")
    print(f"QAT TFLite:   {out_path.resolve()} — {_fmt_bytes(tflite_sz)}")
    if h5_sz:
        print(f"Size ratio (tflite / h5): {tflite_sz / h5_sz:.3f}")


if __name__ == "__main__":
    main()
