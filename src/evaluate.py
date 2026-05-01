"""Benchmark Base H5, PTQ TFLite, QAT TFLite on test set (CPU / Docker-friendly).

Uses get_datasets(batch_size=1, include_train=False) so latency matches edge inference
and the augmented training pipeline is not built.
Warm-up: first N images infer only (no latency / RAM). Measured: per-image
tracemalloc + gc cycle per spec.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import warnings
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, List, Tuple

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score
from tensorflow import keras

from data_loader import get_datasets

# (image float32 (1,224,224,3), sparse label int)
TestBatch = Tuple[np.ndarray, int]


def load_test_batches(data_root: str | Path, batch_size: int = 1) -> Tuple[List[TestBatch], dict[str, Any]]:
    """Load test (or val-as-test) via data_loader; images already MobileNet preprocess_input float32."""
    # Skip building train augment pipeline; suppress expected ImageFolder fallback noise in Docker/Kaggle layouts.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"No data/train/ found; using inferred ImageFolder root:",
            category=UserWarning,
        )
        _, _, test_ds, meta = get_datasets(
            data_root=data_root, batch_size=batch_size, include_train=False
        )
    batches: List[TestBatch] = []
    for xb, yb in test_ds:
        img = xb.numpy().astype(np.float32)
        y = int(np.asarray(yb).reshape(-1)[0])
        batches.append((img, y))
    return batches, meta


def predict_keras(model: keras.Model, image: np.ndarray) -> np.ndarray:
    """Float32 preprocessed image (1,224,224,3) -> probabilities (1, num_classes)."""
    out = model(image, training=False)
    return np.asarray(out, dtype=np.float32)


def _scale_zero_point_from_details(detail: dict[str, Any]) -> tuple[float, int]:
    qparams = detail.get("quantization_parameters") or {}
    scales = qparams.get("scales")
    zps = qparams.get("zero_points")
    if scales is not None and len(scales):
        zp = int(zps[0]) if zps is not None and len(zps) else 0
        return float(scales[0]), zp
    q = detail.get("quantization", (0.0, 0))
    return float(q[0]), int(q[1])


def predict_tflite(
    interpreter: tf.lite.Interpreter,
    input_details: list[dict[str, Any]],
    output_details: list[dict[str, Any]],
    image: np.ndarray,
) -> np.ndarray:
    """
    Float32 preprocessed image -> set int8 (or quantized) input, invoke, return float32 **logits**
    (one row per batch; apply softmax in the caller if probabilities are needed).

    For INT8 inputs: quantize with round+clip to match TFLite FakeQuant
    (spec: (image / scale + zero_point) with int8 cast; we use round+clip for stability).
    """
    inp = input_details[0]
    out_d = output_details[0]
    in_idx = inp["index"]
    out_idx = out_d["index"]

    if inp["dtype"] == np.float32:
        interpreter.set_tensor(in_idx, image.astype(np.float32))
    else:
        scale, zp = _scale_zero_point_from_details(inp)
        if scale == 0.0:
            interpreter.set_tensor(in_idx, image.astype(np.float32))
        else:
            # Assignment-style quant: round(x/scale + zp), clip, cast to tensor dtype
            q = np.round(image / scale + zp)
            info = np.iinfo(inp["dtype"])
            q = np.clip(q, info.min, info.max).astype(inp["dtype"])
            interpreter.set_tensor(in_idx, q)

    interpreter.invoke()

    tensor = interpreter.get_tensor(out_idx)
    if out_d["dtype"] == np.float32:
        return np.asarray(tensor, dtype=np.float32)

    scale_o, zp_o = _scale_zero_point_from_details(out_d)
    if scale_o == 0.0:
        return tensor.astype(np.float32)
    return (tensor.astype(np.float32) - zp_o) * scale_o


def benchmark_model(
    name: str,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    batches: List[TestBatch],
    warmup: int = 10,
) -> dict[str, float]:
    """
    Warm-up: first `warmup` inferences (no latency, no RAM trace).
    Then per image: gc.disable -> tracemalloc.start -> timed infer -> peak -> stop -> collect -> enable.
    Accuracy over all images.
    """
    n = len(batches)
    if n == 0:
        return {
            "Model": name,
            "Accuracy": float("nan"),
            "Latency_ms": float("nan"),
            "RAM_MB": float("nan"),
        }

    warm = min(warmup, n)
    preds: list[int] = []
    latencies_ms: list[float] = []
    ram_peak_bytes: list[int] = []

    for i, (image, _y) in enumerate(batches):
        if i < warm:
            prob = predict_fn(image)
            preds.append(int(np.argmax(prob, axis=-1)[0]))
            continue

        gc.disable()
        tracemalloc.start()
        try:
            t0 = time.perf_counter()
            prob = predict_fn(image)
            t1 = time.perf_counter()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
            gc.collect()
            gc.enable()

        preds.append(int(np.argmax(prob, axis=-1)[0]))
        latencies_ms.append((t1 - t0) * 1000.0)
        ram_peak_bytes.append(int(peak))

    y_true = [b[1] for b in batches]
    acc = float(accuracy_score(y_true, preds))
    lat_mean = float(np.mean(latencies_ms)) if latencies_ms else float("nan")
    ram_mean_mb = (
        float(np.mean(ram_peak_bytes)) / (1024.0 * 1024.0) if ram_peak_bytes else float("nan")
    )

    return {
        "Model": name,
        "Accuracy": acc,
        "Latency_ms": lat_mean,
        "RAM_MB": ram_mean_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Keras H5 and INT8 TFLite models (CPU; intended for Docker)."
    )
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
    parser.add_argument("--csv-out", default="artifacts/benchmark_results.csv")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--base-h5", default="artifacts/mobilenet_base.h5")
    parser.add_argument("--ptq", default="artifacts/mobilenet_ptq.tflite")
    parser.add_argument("--qat", default="artifacts/mobilenet_qat.tflite")
    args = parser.parse_args()

    try:
        batches, _meta = load_test_batches(args.data_root, batch_size=1)
    except Exception as e:
        print(f"Failed to load test data: {e}", file=sys.stderr)
        sys.exit(1)

    if not batches:
        print("No test/validation images found.", file=sys.stderr)
        sys.exit(1)

    rows: list[dict[str, float | str]] = []

    base_path = Path(args.base_h5)
    if base_path.is_file():
        try:
            keras.backend.clear_session()
            model = keras.models.load_model(str(base_path))

            def predict_fn(img: np.ndarray) -> np.ndarray:
                return predict_keras(model, img)

            r = benchmark_model("Base_H5", predict_fn, batches, warmup=args.warmup)
            r["Model_Size_MB"] = base_path.stat().st_size / (1024.0 * 1024.0)
            rows.append(r)
        except Exception as e:
            print(f"Skip Base_H5 — error: {e}", file=sys.stderr)
    else:
        print(f"Skip Base_H5 — missing {base_path}", file=sys.stderr)

    def run_tflite(path_tflite: Path, label: str) -> None:
        try:
            interpreter = tf.lite.Interpreter(model_path=str(path_tflite))
            interpreter.allocate_tensors()
            in_d = interpreter.get_input_details()
            out_d = interpreter.get_output_details()

            def predict_fn(img: np.ndarray) -> np.ndarray:
                return predict_tflite(interpreter, in_d, out_d, img)

            r = benchmark_model(label, predict_fn, batches, warmup=args.warmup)
            r["Model_Size_MB"] = path_tflite.stat().st_size / (1024.0 * 1024.0)
            rows.append(r)
        except Exception as e:
            print(f"Skip {label} — error: {e}", file=sys.stderr)

    ptq_path = Path(args.ptq)
    if ptq_path.is_file():
        run_tflite(ptq_path, "PTQ_TFLite")
    else:
        print(f"Skip PTQ — missing {ptq_path}", file=sys.stderr)

    qat_path = Path(args.qat)
    if qat_path.is_file():
        run_tflite(qat_path, "QAT_TFLite")
    else:
        print(f"Skip QAT — missing {qat_path}", file=sys.stderr)

    if not rows:
        print("No models evaluated — train and quantize first.", file=sys.stderr)
        sys.exit(1)

    try:
        df = pd.DataFrame(rows)
        cols = ["Model", "Accuracy", "Latency_ms", "RAM_MB", "Model_Size_MB"]
        df = df[cols]
        out_csv = Path(args.csv_out)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(df.to_string(index=False))
        print(f"Wrote {out_csv.resolve()}")
    except Exception as e:
        print(f"Failed to write CSV: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
