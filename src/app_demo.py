"""Gradio web demo: traffic sign classification with Base H5 / PTQ / QAT (TFLite INT8).

Uses the same TFLite quant path as ``src/evaluate.py`` (round+clip). Labels map
``class_indices`` codes to Vietnamese/English via ``data/classes*.txt``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Literal

import gradio as gr
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from tensorflow import keras

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import evaluate  # noqa: E402
from data_loader import preprocess_for_backbone, read_saved_backbone  # noqa: E402
from sign_labels import format_prediction_label, load_trilingual_sign_map, resolve_names  # noqa: E402

BackendKind = Literal["tflite", "keras"]


def _softmax_row(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def load_class_names(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    names = data.get("class_indices")
    if not isinstance(names, list) or not names:
        raise ValueError(f"Invalid or empty class_indices in {path}")
    return [str(x) for x in names]


def preprocess_batch(
    image: np.ndarray | Image.Image | None,
    preprocess_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray | None:
    """RGB uint8 HWC -> (1,224,224,3) float32 after backbone-specific ImageNet preprocess."""
    if image is None:
        return None
    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(image, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
    resized = tf.image.resize(arr, [224, 224])
    x = tf.cast(resized, tf.float32)
    x = preprocess_fn(x.numpy())
    return np.expand_dims(x.astype(np.float32), axis=0)


class ModelHub:
    """Lazy-loaded interpreters / Keras models keyed by absolute path string."""

    def __init__(self) -> None:
        self._tflite: dict[str, tuple[tf.lite.Interpreter, list, list]] = {}
        self._keras: dict[str, keras.Model] = {}
        self._warmed: set[str] = set()

    def get_tflite(self, path: Path) -> tuple[tf.lite.Interpreter, list, list]:
        key = str(path.resolve())
        if key not in self._tflite:
            itp = tf.lite.Interpreter(model_path=str(path))
            itp.allocate_tensors()
            self._tflite[key] = (itp, itp.get_input_details(), itp.get_output_details())
        return self._tflite[key]

    def get_keras(self, path: Path) -> keras.Model:
        key = str(path.resolve())
        if key not in self._keras:
            self._keras[key] = keras.models.load_model(str(path))
        return self._keras[key]

    def warmup(self, key: str, x: np.ndarray, kind: BackendKind, path: Path) -> None:
        if key in self._warmed:
            return
        if kind == "tflite":
            itp, ind, outd = self.get_tflite(path)
            logits = evaluate.predict_tflite(itp, ind, outd, x)
            _ = _softmax_row(logits)
        else:
            m = self.get_keras(path)
            _ = evaluate.predict_keras(m, x)
        self._warmed.add(key)

    def predict_probs(self, kind: BackendKind, path: Path, x: np.ndarray) -> np.ndarray:
        """Return (1, num_classes) float32 probabilities (TFLite path: dequant logits then softmax)."""
        if kind == "tflite":
            itp, ind, outd = self.get_tflite(path)
            logits = evaluate.predict_tflite(itp, ind, outd, x)
            return _softmax_row(logits)
        m = self.get_keras(path)
        return np.asarray(evaluate.predict_keras(m, x), dtype=np.float32)


def probs_to_top3_dict(
    probs: np.ndarray,
    class_names: list[str],
    sign_map: dict[str, tuple[str, str]],
    top_k: int = 3,
) -> dict[str, float]:
    row = probs[0].astype(np.float32)
    n_cls = min(len(class_names), int(row.shape[0]))
    row = row[:n_cls]
    names = class_names[:n_cls]
    k = min(top_k, n_cls)
    if k <= 0:
        return {}
    idx = np.argsort(row)[-k:][::-1]
    out: dict[str, float] = {}
    for i in idx:
        code = names[int(i)]
        vie, en, ok = resolve_names(sign_map, code)
        if ok:
            label = format_prediction_label(code, vie, en)
        else:
            label = f"{code} — (chưa map trong classes.txt / VN/EN)"
        out[label] = float(row[int(i)])
    return out


def load_benchmark_table(csv_path: Path) -> tuple[pd.DataFrame | None, str]:
    if not csv_path.is_file():
        return None, f"Chưa có `{csv_path}` — chạy: `python src/evaluate.py` để tạo benchmark."
    try:
        df = pd.read_csv(csv_path)
        return df, ""
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        return None, f"Không đọc được CSV: {e}"


def _resolve_path(root: Path, p: str) -> Path:
    return Path(p).resolve() if Path(p).is_absolute() else (root / p).resolve()


def _keras_output_classes(model: keras.Model) -> int:
    sh = model.output.shape
    last = sh[-1]
    if last is None:
        return 0
    return int(last)


def _tflite_output_classes(out_details: list[dict[str, Any]]) -> int:
    """Infer num_classes from TFLite output tensor shape (handles ndarray/list/tuple)."""
    shape = out_details[0].get("shape")
    if shape is None:
        return 0
    # TFLite may expose shape as np.ndarray — never use `shape or []` (ambiguous truth value).
    flat = np.asarray(shape, dtype=np.int64).ravel()
    dims = [int(x) for x in flat.tolist() if int(x) > 0]
    return int(dims[-1]) if dims else 0


def ensure_models_match_class_list(
    class_names: list[str],
    models: list[tuple[str, Path, BackendKind]],
    hub: ModelHub,
) -> None:
    """Fail-fast if any loaded model output size mismatches classes.json."""
    n_names = len(class_names)
    for label, path, kind in models:
        if kind == "keras":
            m = hub.get_keras(path)
            n_out = _keras_output_classes(m)
        else:
            _itp, _in_d, out_d = hub.get_tflite(path)
            n_out = _tflite_output_classes(out_d)
        if n_out != n_names:
            print(
                f"app_demo: model '{label}' ({path}) has output dim {n_out} but "
                f"class_indices has {n_names} entries — regenerate classes.json after training "
                f"or point --classes to the matching artifacts/classes.json.",
                file=sys.stderr,
            )
            sys.exit(1)


class DemoApp:
    def __init__(
        self,
        class_names: list[str],
        sign_map: dict[str, tuple[str, str]],
        hub: ModelHub,
        models: list[tuple[str, Path, BackendKind]],
        preprocess_fn: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        self.class_names = class_names
        self.sign_map = sign_map
        self.hub = hub
        self.models = models  # ordered display name, path, kind
        self._model_key = {m[0]: (m[1], m[2]) for m in models}
        self._preprocess_fn = preprocess_fn

    def choices(self) -> list[str]:
        return [m[0] for m in self.models]

    def predict_one(self, model_label: str, image: np.ndarray | Image.Image | None) -> tuple[dict[str, float], str]:
        x = preprocess_batch(image, self._preprocess_fn)
        if x is None:
            return {}, "_Chưa có ảnh._"
        path_kind = self._model_key.get(model_label)
        if not path_kind:
            return {}, f"_Không có mô hình: {model_label}_"
        path, kind = path_kind
        key = f"{model_label}:{path}"
        self.hub.warmup(key, x, kind, path)
        t0 = time.perf_counter()
        probs = self.hub.predict_probs(kind, path, x)
        ms = (time.perf_counter() - t0) * 1000.0
        top = probs_to_top3_dict(probs, self.class_names, self.sign_map, top_k=3)
        note = f"**Độ trễ (1 ảnh):** {ms:.2f} ms"
        return top, note

    def compare_all(self, image: np.ndarray | Image.Image | None) -> pd.DataFrame:
        x = preprocess_batch(image, self._preprocess_fn)
        if x is None:
            return pd.DataFrame(columns=["Model", "Top1", "Confidence", "Latency_ms"])
        rows: list[dict[str, Any]] = []
        for label, path, kind in self.models:
            key = f"{label}:{path}"
            self.hub.warmup(key, x, kind, path)
            t0 = time.perf_counter()
            probs = self.hub.predict_probs(kind, path, x)
            ms = (time.perf_counter() - t0) * 1000.0
            row = probs[0].astype(np.float32)
            n = min(len(self.class_names), int(row.shape[0]))
            row = row[:n]
            i1 = int(np.argmax(row))
            code = self.class_names[i1]
            vie, en, ok = resolve_names(self.sign_map, code)
            top1 = format_prediction_label(code, vie, en) if ok else f"{code} (chưa map)"
            rows.append(
                {
                    "Model": label,
                    "Top1": top1,
                    "Confidence": float(row[i1]),
                    "Latency_ms": round(ms, 3),
                }
            )
        return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio demo: traffic signs (H5 / PTQ / QAT TFLite).")
    parser.add_argument(
        "--classes",
        default=None,
        help="class_indices JSON (default: $ARTIFACTS_DIR/classes.json, usually artifacts/classes.json).",
    )
    parser.add_argument("--base-h5", default="artifacts/mobilenet_base.h5")
    parser.add_argument("--ptq", default="artifacts/mobilenet_ptq.tflite")
    parser.add_argument("--qat", default="artifacts/mobilenet_qat.tflite")
    parser.add_argument("--benchmark-csv", default="artifacts/benchmark_results.csv")
    parser.add_argument("--codes-txt", default="data/classes.txt")
    parser.add_argument("--vie-txt", default="data/classes_vie.txt")
    parser.add_argument("--en-txt", default="data/classes_en.txt")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--backbone",
        choices=("mobilenet_v1", "mobilenet_v2"),
        default=None,
        help="Input preprocess; default: train_backbone.json beside --base-h5.",
    )
    args = parser.parse_args()

    root = Path.cwd()
    art_dir = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
    classes_default = str(art_dir / "classes.json")
    classes_rel = args.classes if args.classes is not None else classes_default
    classes_path = _resolve_path(root, classes_rel)
    codes_p = _resolve_path(root, args.codes_txt)
    vie_p = _resolve_path(root, args.vie_txt)
    en_p = _resolve_path(root, args.en_txt)
    bench_p = _resolve_path(root, args.benchmark_csv)

    if not classes_path.is_file():
        print(f"Missing class names: {classes_path}", file=sys.stderr)
        sys.exit(1)
    for p, name in [(codes_p, "codes"), (vie_p, "vie"), (en_p, "en")]:
        if not p.is_file():
            print(f"Missing {name} file: {p}", file=sys.stderr)
            sys.exit(1)

    base_h5_p = _resolve_path(root, args.base_h5)
    env_bb = os.environ.get("BACKBONE", "").strip()
    env_bb = env_bb if env_bb in ("mobilenet_v1", "mobilenet_v2") else None
    backbone = args.backbone or env_bb or read_saved_backbone(base_h5_p)
    preprocess_fn = preprocess_for_backbone(backbone)

    class_names = load_class_names(classes_path)
    try:
        sign_map = load_trilingual_sign_map(codes_p, vie_p, en_p)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    candidates: list[tuple[str, Path, BackendKind]] = [
        ("QAT TFLite", _resolve_path(root, args.qat), "tflite"),
        ("PTQ TFLite", _resolve_path(root, args.ptq), "tflite"),
        ("Base H5", _resolve_path(root, args.base_h5), "keras"),
    ]
    models = [(lbl, p, k) for lbl, p, k in candidates if p.is_file()]
    if not models:
        print("No model weights found (need at least one of QAT .tflite, PTQ .tflite, Base .h5).", file=sys.stderr)
        sys.exit(1)

    hub = ModelHub()
    ensure_models_match_class_list(class_names, models, hub)
    demo_logic = DemoApp(class_names, sign_map, hub, models, preprocess_fn)
    bench_df, bench_hint = load_benchmark_table(bench_p)

    title = "Demo AIoT: Phân loại Biển Báo Giao Thông (H5 / PTQ / QAT INT8)"
    default_model = models[0][0]

    with gr.Blocks(title=title) as iface:
        gr.Markdown(f"## {title}")
        gr.Markdown(
            f"**Lớp:** {len(class_names)} | **Mô hình có sẵn:** {', '.join(demo_logic.choices())} | "
            f"Nhãn VN/EN từ `data/classes*.txt` (map theo mã lớp)."
        )
        with gr.Row():
            model_dd = gr.Dropdown(choices=demo_logic.choices(), value=default_model, label="Phiên bản mô hình")
        img = gr.Image(type="numpy", label="Ảnh biển báo (upload hoặc webcam)")
        with gr.Row():
            btn_pred = gr.Button("Phân tích", variant="primary")
            btn_cmp = gr.Button("So sánh tất cả mô hình (cùng ảnh)")
        label_out = gr.Label(label="Top 3 dự đoán")
        latency_md = gr.Markdown()
        gr.Markdown("### So sánh inference trên ảnh hiện tại")
        cmp_df = gr.Dataframe(label="Top-1 + độ trễ theo từng phiên bản")

        gr.Markdown("### Bảng benchmark (từ evaluate.py)")
        if bench_df is not None and not bench_df.empty:
            gr.Dataframe(value=bench_df, label="artifacts/benchmark_results.csv", interactive=False)
        gr.Markdown(bench_hint if bench_hint else "")

        btn_pred.click(
            fn=lambda m, im: demo_logic.predict_one(m, im),
            inputs=[model_dd, img],
            outputs=[label_out, latency_md],
        )
        btn_cmp.click(fn=demo_logic.compare_all, inputs=[img], outputs=[cmp_df])

    iface.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
