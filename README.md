# Đồ án: Lượng tử hóa MobileNet — Phân loại biển báo giao thông Việt Nam

Pipeline **huấn luyện baseline (Keras H5)** → **PTQ / QAT TensorFlow Lite INT8** → **benchmark CPU** (latency, RAM trace, accuracy) → **trực quan hóa** từ CSV → **demo web Gradio** (Phase 7: chọn mô hình, độ trễ, so sánh trên ảnh, nhãn VN/EN).

| Thành phần | Phiên bản / ghi chú |
|-------------|---------------------|
| Python | **3.10** (khuyến nghị) |
| TensorFlow (host train) | **2.15.0** (`requirements.txt`) |
| TensorFlow Model Optimization | **0.7.5** |
| TensorFlow (Docker benchmark / demo) | **tensorflow-cpu 2.15.0** (`docker/requirements-benchmark.txt`) |
| Gradio + Pillow (Phase 7) | **Gradio 5.9+** (`gradio>=5.9,<6`), **Pillow ≥ 10** — tránh Gradio 4.44 với `huggingface_hub` mới (lỗi `HfFolder`) |

Tài liệu **từng bước, giải thích lý do, FAQ** (báo cáo / hướng dẫn tái hiện): **[docs/BAO_CAO_DO_AN_HUONG_DAN.md](docs/BAO_CAO_DO_AN_HUONG_DAN.md)**.

**Người mới — lộ trình học & kiến thức cốt lõi:** bắt đầu tại **[docs/knowledge/00-LEARNING-PATH.md](docs/knowledge/00-LEARNING-PATH.md)** và mục lục **[docs/knowledge/README.md](docs/knowledge/README.md)** (khái niệm PTQ/QAT, hợp đồng `data/`, quy trình phase 1→7, suy luận/benchmark).

---

## Yêu cầu môi trường

- **Host (WSL2 / Linux):** Python 3.10, GPU NVIDIA + CUDA (khuyến nghị cho `train.py` / `quantize_qat.py`).
- **Docker:** Docker Engine hoặc Docker Desktop — để chạy benchmark CPU cô lập (`docker compose … benchmark`).
- **Dataset:** ảnh đặt dưới `data/` (thư mục không có trong git mặc định — xem [.gitignore](.gitignore)). Cấu trúc khuyến nghị: `data/train/<class>/`, `data/val/<class>/`, tùy chọn `data/test/<class>/`. Repo hỗ trợ thêm **ImageFolder lồng nhau** (tự suy khi không có `data/train/`) — chi tiết trong `data_loader.py` và tài liệu trên.

---

## Cài đặt nhanh

```bash
cd vietnamese-traffic-signs
python3.10 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

Biến môi trường tùy chọn: `DATA_ROOT` (mặc định `data`), `ARTIFACTS_DIR` (mặc định `artifacts` — dùng khi ghi `classes.json` từ `get_datasets`).

---

## Luồng chạy đồ án (theo thứ tự)

Tất cả lệnh sau giả định **đang ở thư mục gốc repo** và đã `source .venv/bin/activate`.

### 1. Huấn luyện baseline

```bash
python src/train.py --data-root data --epochs 50 --batch-size 32 --lr 1e-4
```

**Ra:** `artifacts/mobilenet_base.h5`, log TensorBoard trong `logs/` (nếu bật callback).

### 2. PTQ → TFLite INT8

```bash
python src/quantize_ptq.py --data-root data --max-samples 150
```

**Ra:** `artifacts/mobilenet_ptq.tflite`.

### 3. QAT → TFLite INT8

```bash
python src/quantize_qat.py --data-root data --epochs 2 --batch-size 16 --lr 1e-5
```

**Ra:** `artifacts/mobilenet_qat.tflite`.

### 4. Benchmark (host CPU/GPU theo TF)

```bash
python src/evaluate.py --data-root data --csv-out artifacts/benchmark_results.csv --warmup 10
```

**Ra:** `artifacts/benchmark_results.csv` (cột: `Model`, `Accuracy`, `Latency_ms`, `RAM_MB`, `Model_Size_MB`).  
**Lưu ý:** `RAM_MB` là **trung bình peak `tracemalloc`** sau warmup (không phải RSS toàn process). Thiếu file model → dòng tương ứng bị bỏ qua.

### 5. Benchmark trong Docker (CPU, giới hạn tài nguyên)

```bash
docker compose -f docker/docker-compose.yml build benchmark
docker compose -f docker/docker-compose.yml run --rm benchmark
```

Compose mount **cả repo** vào `/app`, `cpus: 1.0`, `mem_limit: 1g`, chạy `python src/evaluate.py …`. Nếu OOM với tập ảnh lớn, tăng `mem_limit` trong [docker/docker-compose.yml](docker/docker-compose.yml).

### 6. Trực quan hóa (Phase 6)

```bash
cd notebooks
jupyter notebook visualization.ipynb
```

Chạy **Run All**: đọc `artifacts/benchmark_results.csv`, xuất `artifacts/acc_chart.png`, `mem_chart.png`, `tradeoff_chart.png`.

---

### 7. Web demo — Gradio (Phase 7)

**Điều kiện chạy**

| Thành phần | Ghi chú |
|-------------|--------|
| `artifacts/classes.json` | Bắt buộc; khóa `class_indices` (tên thư mục lớp, thứ tự giống `data_loader`). |
| Trọng số (≥ 1 file) | `artifacts/mobilenet_qat.tflite`, `mobilenet_ptq.tflite`, `mobilenet_base.h5` — chỉ các file **tồn tại** mới xuất hiện trong dropdown. |
| `data/classes.txt`, `classes_vie.txt`, `classes_en.txt` | Bắt buộc; **cùng số dòng** sau khi bỏ dòng trống; map **theo chuỗi mã** (một dòng `classes.txt` = một khóa), **không** map theo chỉ số lớp của mô hình. Mã trùng trong `classes.txt` → lỗi khi load. |

**Giao diện (`src/app_demo.py`):** Gradio **Blocks** — chọn phiên bản mô hình, ảnh (upload/webcam), nút **Phân tích** (top-3 + độ trễ ms), nút **So sánh tất cả mô hình** (bảng Top-1 + confidence + latency). Phía dưới: khối **so sánh inference trên ảnh** (DataFrame), sau đó khối **bảng benchmark** đọc `artifacts/benchmark_results.csv` nếu có (kèm hướng dẫn chạy `evaluate.py` nếu thiếu).

**Kỹ thuật:** Tiền xử lý giống train/benchmark (resize 224, `mobilenet.preprocess_input`). TFLite dùng `evaluate.predict_tflite` (quantize round+clip, dequant **logits**) rồi softmax trong demo; Keras dùng `evaluate.predict_keras`. Lazy-load từng backend để giảm RAM lúc khởi động.

**Host:**

```bash
python src/app_demo.py --host 0.0.0.0 --port 7860
```

**Tham số CLI (tất cả đường dẫn có thể tuyệt đối hoặc tương đối thư mục gốc repo):**

| Tham số | Mặc định |
|---------|----------|
| `--classes` | `artifacts/classes.json` |
| `--qat` | `artifacts/mobilenet_qat.tflite` |
| `--ptq` | `artifacts/mobilenet_ptq.tflite` |
| `--base-h5` | `artifacts/mobilenet_base.h5` |
| `--benchmark-csv` | `artifacts/benchmark_results.csv` |
| `--codes-txt` / `--vie-txt` / `--en-txt` | `data/classes.txt`, `data/classes_vie.txt`, `data/classes_en.txt` |
| `--host` / `--port` | `0.0.0.0` / `7860` |

Mở trình duyệt: `http://127.0.0.1:7860` (hoặc IP máy trong mạng LAN nếu `--host 0.0.0.0`).

**Docker:**

```bash
docker compose -f docker/docker-compose.yml build demo_app
docker compose -f docker/docker-compose.yml up demo_app
```

URL: `http://localhost:7860`. Service `demo_app` dùng cùng image `Dockerfile.benchmark` với `benchmark`, `mem_limit: 2g`, `command`: `python src/app_demo.py --host 0.0.0.0 --port 7860` (xem [docker/docker-compose.yml](docker/docker-compose.yml)).

---

## Cấu trúc thư mục chính

| Đường dẫn | Vai trò |
|-----------|---------|
| `src/data_loader.py` | `discover_dataset`, `get_datasets`, `representative_dataset_from_val`, preprocess MobileNet, augment train |
| `src/model.py` | `build_model`, `flatten_trained_classifier_for_qat` |
| `src/train.py` | Huấn luyện → `mobilenet_base.h5` |
| `src/quantize_ptq.py` | PTQ INT8 I/O |
| `src/quantize_qat.py` | QAT + strip + convert INT8 |
| `src/app_demo.py` | Gradio Blocks — chọn H5/PTQ/QAT, độ trễ, bảng benchmark CSV, so sánh đa mô hình |
| `src/sign_labels.py` | Map mã lớp → (tiếng Việt, tiếng Anh) từ `data/classes*.txt` |
| `data/classes.txt` (+ `_vie`, `_en`) | Mã biển và mô tả song ngữ (cùng số dòng; dùng với `sign_labels` / Phase 7) |
| `notebooks/visualization.ipynb` | Biểu đồ từ CSV |
| `docker/` | Image benchmark CPU + `docker-compose.yml` |
| `docs/BAO_CAO_DO_AN_HUONG_DAN.md` | Hướng dẫn chi tiết + phụ lục |
| `docs/knowledge/` | Lộ trình học, khái niệm cốt lõi, hợp đồng dữ liệu/suy luận ([README](docs/knowledge/README.md)) |
| `tests/test_evaluate.py` | Kiểm thử tối thiểu cho benchmark helpers |
| `tests/test_sign_labels.py` | Kiểm thử map nhãn ba ngôn ngữ |

---

## Kiểm thử (tuỳ chọn)

```bash
python -m unittest tests.test_evaluate tests.test_sign_labels -v
```

---

## Công nghệ cốt lõi

- **MobileNet** (ImageNet weights) + đầu `Dense` softmax đa lớp.
- **TFLite Converter** với `TFLITE_BUILTINS_INT8`, `inference_input_type` / `inference_output_type` = **int8**.
- **QAT:** `tfmot.quantization.keras.quantize_model` → fine-tune → `strip_quantization` trước convert (khi API có).

---

## Giấy phép & dataset

Dataset tham chiếu thường dùng: **Vietnamese Traffic Signs** trên Kaggle (tự tải, đặt vào `data/`). Tuân thủ giấy phép dataset và Kaggle API khi tái phân phối dữ liệu.

---

## Liên hệ tài liệu dài

- **Lộ trình & kiến thức rút gọn (phase, khái niệm, hợp đồng dữ liệu):** [docs/knowledge/00-LEARNING-PATH.md](docs/knowledge/00-LEARNING-PATH.md), hub [docs/knowledge/README.md](docs/knowledge/README.md)
- **Sơ đồ gọi hàm & thứ tự thực thi (`src/`):** [docs/knowledge/05-code-execution-map.md](docs/knowledge/05-code-execution-map.md)
- Báo cáo / hướng dẫn tái hiện đầy đủ: [docs/BAO_CAO_DO_AN_HUONG_DAN.md](docs/BAO_CAO_DO_AN_HUONG_DAN.md)  
- Kế hoạch phase (tham chiếu nội bộ): `.cursor/plans/traffic_sign_quantization_plan_6b7d3937.plan.md`
