# Hợp đồng suy luận & benchmark

Tất cả đường dẫn inference trong repo **thống nhất** qua [`evaluate.py`](../../src/evaluate.py) để benchmark và [`app_demo.py`](../../src/app_demo.py) để Gradio.

## Keras (file `.h5`)

- Hàm: `predict_keras(model, image)`.
- **Đầu vào:** batch float32 `(1, 224, 224, 3)` đã **MobileNet preprocess_input**.
- **Đầu ra:** xác suất `(1, num_classes)` vì lớp cuối là `Dense(..., activation="softmax")` trong [`model.py`](../../src/model.py).

## TFLite INT8

- Hàm: `predict_tflite(interpreter, input_details, output_details, image)`.
- **Đầu vào:** cùng tensor float32 đã preprocess; hàm tự **quantize** sang int8 (round, clip) nếu tensor đầu vào là int8.
- **Đầu ra:** **float32 đã dequantize** — trong docstring gọi là **logits** (một hàng/batch).  
  - Phân loại top-1: `argmax` trên logits **tương đương** `argmax` trên softmax (đơn điệu).
  - Để có **xác suất**, caller gọi softmax (demo dùng `_softmax_row` trong `app_demo.py`).

**Lý do tách logits vs softmax:** benchmark `benchmark_model` dùng `np.argmax` trên output — hợp lệ cho cả softmax (Keras) và logits (TFLite dequant). `accuracy_score` so khớp nhãn với argmax.

## Vòng đời đo benchmark (`benchmark_model`)

1. **Warmup:** `warmup` ảnh đầu — chỉ chạy inference, **không** đo latency/RAM, vẫn tích luỹ dự đoán vào accuracy.
2. **Đo:** với mỗi ảnh sau warmup: tắt GC → `tracemalloc.start()` → `time.perf_counter()` bọc inference → peak memory → dừng trace → `gc.collect()`.
3. **Metric:**
   - `Latency_ms`: trung bình thời gian một ảnh (ms).
   - `RAM_MB`: trung bình **peak** `tracemalloc.get_traced_memory()[1]`, đơn vị MB — **không** phải RSS toàn process.
   - `Accuracy`: sklearn `accuracy_score` trên toàn bộ batch (gồm cả warmup).
   - `F1_macro` / `F1_weighted`: sklearn `f1_score` (macro / weighted, `zero_division=0`); nếu chỉ có một lớp xuất hiện trong nhãn và dự đoán thì **NaN**.

Nếu số ảnh ≤ `warmup`, `Latency_ms` và `RAM_MB` có thể là **NaN** (xem `tests/test_evaluate.py`).

## Cột CSV

`evaluate.py` ghi: `Model`, `Accuracy`, `F1_macro`, `F1_weighted`, `Latency_ms`, `RAM_MB`, `Model_Size_MB`. Nhãn model: `Base_H5`, `PTQ_TFLite`, `QAT_TFLite`. Thiếu file → skip in stderr.

## Demo Gradio

- Tiền xử lý ảnh: resize 224, `preprocess_for_backbone` (theo `--backbone` hoặc `train_backbone.json` cạnh `--base-h5`), batch `(1,224,224,3)` — khớp train/benchmark.
- TFLite: `predict_tflite` → softmax trong Python để hiển thị top-3 / confidence.
- Lazy-load model để giảm RAM khi khởi động.

## Đọc thêm

- [01-core-concepts](01-core-concepts.md) — INT8 và preprocess.
- [03-pipeline-phases](03-pipeline-phases.md) — Phase 5.
