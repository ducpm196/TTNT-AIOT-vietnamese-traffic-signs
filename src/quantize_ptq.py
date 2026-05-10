"""Post-training full integer TFLite (int8) from trained Keras model."""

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

from data_loader import read_saved_backbone, representative_dataset_from_val


def _file_size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _fmt_bytes(n: int) -> str:
    mb = n / (1024 * 1024)
    return f"{n} bytes ({mb:.2f} MiB)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PTQ: float Keras model -> full int8 TFLite (representative data from val, MobileNet preprocess)."
    )
    parser.add_argument("--model", default="artifacts/mobilenet_base.h5")
    parser.add_argument("--out", default="artifacts/mobilenet_ptq.tflite")
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
    parser.add_argument(
        "--max-samples",
        type=int,
        default=150,
        help="Number of validation images for calibration (100–200 recommended; default 150).",
    )
    parser.add_argument(
        "--backbone",
        choices=("mobilenet_v1", "mobilenet_v2"),
        default=None,
        help="Preprocess for representative dataset; default: train_backbone.json beside --model.",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    backbone = args.backbone or read_saved_backbone(model_path)

    keras.backend.clear_session()
    model = keras.models.load_model(str(model_path))

    def representative_dataset():
        """Batches from val; float32 after MobileNet preprocess_input (~[-1, 1])."""
        yield from representative_dataset_from_val(
            data_root=args.data_root,
            max_samples=args.max_samples,
            batch_size=1,
            backbone=backbone,
        )

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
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
    print(f"PTQ TFLite:   {out_path.resolve()} — {_fmt_bytes(tflite_sz)}")
    if h5_sz:
        print(f"Size ratio (tflite / h5): {tflite_sz / h5_sz:.3f}")


if __name__ == "__main__":
    main()
