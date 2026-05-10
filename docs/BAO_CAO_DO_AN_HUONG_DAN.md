# Báo cáo & hướng dẫn tái hiện đồ án  
## Lượng tử hóa MobileNet phân loại biển báo giao thông Việt Nam

**Phiên bản tài liệu:** 1.1 (cập nhật Phase 7 — Gradio `app_demo`, `sign_labels`, Docker `demo_app`; bám code repo)  
**Đối tượng:** Sinh viên có thể chưa quen Deep Learning / Docker; có thể làm lại từng bước theo thứ tự Phase 1 → **7**.

**Lộ trình đọc ngắn (kiến thức cốt lõi + checklist phase):** [docs/knowledge/00-LEARNING-PATH.md](knowledge/00-LEARNING-PATH.md) và hub [docs/knowledge/README.md](knowledge/README.md).

**Ước lượng độ dài khi in (A4, font 11–12pt, có bảng):** khoảng **22–40 trang** tùy mật độ (đã gồm Phase 7 + phụ lục); tài liệu gốc ~3000+ từ và các phụ lục mở rộng bên dưới. **Trần 40 trang:** chèn screenshot + bảng kết quả riêng của bạn có thể vượt — khi đó tách phụ lục ra file riêng hoặc rút phần “Câu hỏi thường gặp”.

---

## Mục lục & ước lượng trang

| Mục | Nội dung | ~Trang |
|------|-----------|--------|
| [0. Giới thiệu & thuật ngữ](#0-giới-thiệu--thuật-ngữ) | Bài toán, mục tiêu, từ viết tắt | 2 |
| [1. Kiến trúc repo & luồng end-to-end](#1-kiến-trúc-repo--luồng-end-to-end) | Thư mục, pipeline, sơ đồ | 2–3 |
| [2. Phase 1 — Môi trường](#2-phase-1--môi-trường) | Python, requirements, Docker benchmark | 3–4 |
| [3. Phase 2 — Dữ liệu](#3-phase-2--dữ-liệu-data_loader) | `data_loader`, preprocess, augment | 4–5 |
| [4. Phase 3 — Huấn luyện](#4-phase-3--huấn-luyện-baseline) | `model.py`, `train.py` | 3 |
| [5. Phase 4 — PTQ & QAT](#5-phase-4--ptq-và-qat) | TFLite int8, representative data | 4 |
| [6. Phase 5 — Benchmark](#6-phase-5--benchmark-evaluate) | Latency, RAM trace, CSV | 4 |
| [7. Phase 6 — Trực quan](#7-phase-6--trực-quan-hóa) | Notebook, PNG | 2 |
| [8. Phase 7 — Web demo (Gradio)](#8-phase-7--web-demo-gradio) | `app_demo`, nhãn VN/EN, Docker `demo_app` | 3–4 |
| [Phụ lục A–D](#phụ-lục-a-bảng-lệnh-nhanh) | Lệnh, biến môi trường, PDF, ghi chú psutil | 2–3 |
| [Phụ lục E–H](#phụ-lục-e-chuẩn-bị-dataset-kaggle--thư-mục) | Dataset, FAQ, tham số CLI, TensorBoard | 4–6 |
| [Phụ lục I](#phụ-lục-i--tham-số-app_demo) | CLI demo web Phase 7 | ~1 |

---

## 0. Giới thiệu & thuật ngữ

### 0.1. Bài toán là gì?

Ta cần **phân loại ảnh biển báo** (nhiều lớp) bằng mạng **MobileNet** (nhẹ, phù hợp thiết bị biên). Sau khi huấn luyện trên máy có GPU, ta **nén mô hình** xuống **TensorFlow Lite (TFLite)** dạng **INT8** để:

- Giảm **dung lượng file** (MB trên đĩa / flash).
- Giảm **thời gian suy luận (latency)** trên CPU.
- Dễ triển khai trên **thiết bị nhúng / edge** (ứng dụng thực tế IoT).

### 0.2. Hai hướng lượng tử hóa chính (cần hiểu trước khi đọc Phase 4)

| Thuật ngữ | Giải thích ngắn (sinh viên) |
|-----------|----------------------------|
| **PTQ** (Post-Training Quantization) | Lấy mô hình float đã train, dùng **vài trăm ảnh đại diện** để converter “học” scale INT8. **Nhanh**, không cần train lại lâu; đôi khi **mất độ chính xác** hơn QAT. |
| **QAT** (Quantization-Aware Training) | **Giả lập** lượng tử trong lúc fine-tune vài epoch; mô hình “quen” với sai số INT8. **Chậm hơn PTQ** nhưng thường **phục hồi accuracy** tốt hơn. |
| **TFLite** | Định dạng triển khai tối ưu cho mobile/edge; interpreter chạy trên CPU/GPU tùy nền. |
| **INT8** | Mỗi trọng số / kích hoạt (một phần) dùng 8 bit thay vì float 32 bit → nhỏ và nhanh hơn. |
| **Representative dataset** | Chuỗi batch ảnh (đã preprocess giống lúc train) đưa cho converter để **hiệu chỉnh (calibrate)** dải giá trị INT8. |
| **WSL2** | Windows Subsystem for Linux: chạy Linux trên Windows; thường dùng để train TF + GPU NVIDIA. |
| **Docker** | “Hộp” chạy Linux cô lập: repo này dùng image **CPU-only** để benchmark giống môi trường edge (giới hạn CPU/RAM). |

### 0.3. Bạn cần gì trước khi bắt đầu?

- [ ] **Python 3.10** + môi trường ảo (`.venv`) trên WSL hoặc Linux.
- [ ] **GPU + driver CUDA** (khuyến nghị) nếu train trên máy — không bắt buộc cho Docker benchmark (CPU).
- [ ] **Docker Desktop** (hoặc Docker Engine) nếu chạy Phase 5 trong container.
- [ ] **Dataset** ảnh biển báo đặt dưới thư mục `data/` (xem Phase 2 về cấu trúc thư mục).

---

## 1. Kiến trúc repo & luồng end-to-end

### 1.1. Cây thư mục chính (logic đồ án)

```text
vietnamese-traffic-signs/
  data/                 # Ảnh dataset (bạn tự thêm; không commit lên git nếu quá lớn)
  data/classes.txt      # Mã biển (một dòng một mã; dùng cho map nhãn Phase 7)
  data/classes_vie.txt  # Tên tiếng Việt (cùng thứ tự dòng với classes.txt)
  data/classes_en.txt   # Tên tiếng Anh (cùng thứ tự dòng với classes.txt)
  artifacts/            # mobilenet_base.h5, .tflite, benchmark_results.csv, evaluation_report.md, classes.json, train_backbone.json, *.png
  logs/                 # TensorBoard (tuỳ chọn)
  src/
    data_loader.py      # Đọc data, tf.data, preprocess MobileNet v1/v2
    model.py            # Kiến trúc MobileNet + đầu phân loại
    train.py            # Huấn luyện baseline → .h5 + train_backbone.json
    materialize_stratified_split.py  # Tuỳ chọn: ghi data/train|val|test 70/15/15 ra đĩa
    quantize_ptq.py      # PTQ → mobilenet_ptq.tflite
    quantize_qat.py      # QAT → mobilenet_qat.tflite
    evaluate.py          # Benchmark → benchmark_results.csv (+ Markdown tuỳ chọn)
    sign_labels.py       # Map mã lớp → (VN, EN) từ data/classes*.txt
    app_demo.py          # Gradio Phase 7 — inference + so sánh
  notebooks/
    visualization.ipynb  # Đọc CSV, vẽ biểu đồ, xuất PNG (acc, F1, mem, tradeoff)
  scripts/
    run_full_pipeline.sh   # Tuỳ chọn: GPU env + materialize + train→PTQ→QAT→evaluate
    tf_gpu_env.sh          # export LD_LIBRARY_PATH cho TF GPU trên WSL2
  docker/
    Dockerfile.benchmark
    docker-compose.yml
  requirements.txt
  docs/
    BAO_CAO_DO_AN_HUONG_DAN.md   # tài liệu này
```

**Tại sao tách `src/`?** Gom code Python một chỗ; chạy lệnh từ **root repo** (`python src/train.py`) hoặc trong Docker (`WORKDIR /app`).

### 1.2. Luồng dữ liệu (từ ảnh đến báo cáo)

```mermaid
flowchart LR
  subgraph dataLayer [Data]
    imgs[Anh JPG PNG]
  end
  subgraph pipe [Pipeline]
    dl[data_loader]
    tr[train.py]
    ptq[quantize_ptq]
    qat[quantize_qat]
    ev[evaluate.py]
  end
  subgraph out [Artifacts]
    h5[mobilenet_base.h5]
    t1[mobilenet_ptq.tflite]
    t2[mobilenet_qat.tflite]
    csv[benchmark_results.csv]
    md[evaluation_report.md]
    png[acc f1 mem tradeoff PNG]
    demo[Gradio app_demo]
  end
  imgs --> dl
  dl --> tr
  tr --> h5
  h5 --> ptq
  h5 --> qat
  ptq --> t1
  qat --> t2
  dl --> ev
  h5 --> ev
  t1 --> ev
  t2 --> ev
  ev --> csv
  ev --> md
  csv --> png
  csv --> demo
  h5 --> demo
  t1 --> demo
  t2 --> demo
```

**Demo web (Phase 7):** [`src/app_demo.py`](../src/app_demo.py) đọc `class_indices` trong `artifacts/classes.json` và map nhãn hiển thị qua [`src/sign_labels.py`](../src/sign_labels.py) cùng `data/classes.txt` / `classes_vie.txt` / `classes_en.txt` (tra cứu theo **chuỗi mã lớp**, không theo chỉ số dòng trong file). Suy luận TFLite/Keras **dùng lại** `predict_tflite` / `predict_keras` trong [`src/evaluate.py`](../src/evaluate.py) để khớp benchmark.

**Ý chính:** Cùng một pipeline **preprocess MobileNet** (`preprocess_input` → khoảng **[-1, 1]**) cho train, val, test và cho **representative dataset** khi convert TFLite — nếu lệch preprocess, accuracy trên TFLite sẽ “tụt” không đáng kể do mô hình mà do **sai bước tiền xử lý**.

---

## 2. Phase 1 — Môi trường

### 2.1. Mục tiêu

- Cố định phiên bản thư viện (tránh lệch Keras/TF).
- Chuẩn bị **Docker chỉ CPU** để đo benchmark thống nhất (giả lập edge).

### 2.2. Các bước

#### Bước 2.2.1 — Tạo virtualenv và cài dependency host

**Làm gì:** Từ root repo:

```bash
python3.10 -m venv .venv
source .venv/bin/activate   # Windows Git Bash/WSL: source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

**Tại sao:** `requirements.txt` ghim `tensorflow==2.15.0` và `tensorflow-model-optimization==0.7.5` — đồ án dùng API Keras 2.x trong TF 2.15; nếu tự động nâng TF lên 2.16+ có thể vỡ ví dụ QAT. Gói **Gradio 5.9+** và **Pillow** phục vụ Phase 7 (demo web); không dùng Gradio 4.44 cũ với `huggingface_hub` mới (lỗi `HfFolder`).

**Kết quả mong đợi:** `python -c "import tensorflow as tf; print(tf.__version__)"` in `2.15.0`.

**Lỗi thường gặp:** Không có GPU vẫn train được (chậm). Trên **WSL2 + NVIDIA**: cài `requirements.txt` (gồm wheel `nvidia-*-cu12`) và **`source scripts/tf_gpu_env.sh`** trước khi chạy Python — xem [README](../README.md). Kiểm tra dung lượng ổ đĩa cho venv.

#### Bước 2.2.2 — Hiểu `.cursorignore` (không chặn chạy code)

File [`.cursorignore`](../.cursorignore) chủ yếu phục vụ **Cursor index** (bỏ qua `artifacts/`, `logs/`, BMAD…). **Không** thay thế `.gitignore` nếu bạn dùng git cho đồ án.

#### Bước 2.2.3 — Docker benchmark

**File liên quan:**

- [`docker/Dockerfile.benchmark`](../docker/Dockerfile.benchmark): base `python:3.10-slim`, cài gói từ [`docker/requirements-benchmark.txt`](../docker/requirements-benchmark.txt) (TensorFlow **CPU**, OpenCV headless, Albumentations — vì `evaluate.py` import `data_loader` cần các gói này).
- [`docker/docker-compose.yml`](../docker/docker-compose.yml): mount cả repo vào `/app`. Service **`benchmark`**: `cpus: "1.0"`, `mem_limit: "1g"`, chạy `python src/evaluate.py ...`. Service **`demo_app`**: cùng image build, `mem_limit: "2g"`, map cổng `7860:7860`, chạy `python src/app_demo.py --host 0.0.0.0 --port 7860` (Phase 7).

**Làm gì (benchmark):**

```bash
docker compose -f docker/docker-compose.yml build benchmark
docker compose -f docker/docker-compose.yml run --rm benchmark
```

#### Bước 2.2.4 — Docker demo web (Phase 7, tuỳ chọn)

**Làm gì:**

```bash
docker compose -f docker/docker-compose.yml build demo_app
docker compose -f docker/docker-compose.yml up demo_app
```

Mở trình duyệt host: `http://localhost:7860`. Dừng: `Ctrl+C` hoặc `docker compose ... down`.

**Tại sao `mem_limit: 2g`:** Gradio + TensorFlow nạp interpreter/Keras cần RAM hơn job benchmark một shot; nếu OOM, tăng thêm trong compose.

**Tại sao mount repo:** Ảnh trong `data/` và model trong `artifacts/` trên máy host được thấy trong container; CSV/PNG ghi ra host luôn.

**Lỗi thường gặp:**

- **OOM (hết RAM 1 GiB):** tập test quá lớn + `evaluate.py` nạp toàn bộ batch vào RAM — tăng `mem_limit` trong compose (ví dụ `2g`) hoặc giảm tập benchmark.
- **Cảnh báo orphan containers:** không ảnh hưởng benchmark; có thể `docker compose down --remove-orphans`.

### 2.3. Checklist Phase 1

- [ ] `pip install -r requirements.txt` thành công (gồm **Gradio 5.9+** và Pillow cho Phase 7).
- [ ] `docker compose ... build benchmark` thành công (lần đầu tải TF CPU lâu).
- [ ] (Tuỳ chọn) `docker compose ... build demo_app` thành công — image chung với `benchmark`.

---

## 3. Phase 2 — Dữ liệu (`data_loader`)

### 3.1. Mục tiêu

Đọc ảnh từ `data/`, trả về `tf.data.Dataset` đã **resize 224×224**, **float32**, **preprocess MobileNet** cho val/test; train thêm **augment** (tăng tính tổng quát).

### 3.2. Các khái niệm trong [`src/data_loader.py`](../src/data_loader.py)

| Hàm / ý | Vai trò |
|---------|---------|
| `discover_dataset` | Tìm `train/`, `val/`, `test/`; nếu không có `train/` thì **duyệt cây** tìm thư mục kiểu ImageFolder (thư mục con là tên lớp, trong đó là ảnh). |
| `_split_train_val_test_stratified` | Khi chỉ có một pool ảnh: chia **70% / 15% / 15%** có stratify nếu đủ mẫu/lớp. |
| `get_datasets` | Trả `train_ds`, `val_ds`, `test_ds` + `meta` (`num_classes`, `class_names`). Tham số **`include_train=False`** dùng cho đường chỉ cần val/test (benchmark, representative) để **không** dựng pipeline augment train. Khi `include_train=True`, có thể **balance** tập train (oversampling lớp thiểu, tắt bằng env / CLI — xem `train.py`). |
| `representative_dataset_from_val` | Lặp `val_ds`, `yield [x]` với `x` shape `(1,224,224,3)` float đã preprocess — phục vụ PTQ/QAT. |

**Preprocess:** `tensorflow.keras.applications.mobilenet.preprocess_input` — **bắt buộc nhất quán** với MobileNet.

**Augment train:** dùng Albumentations; trong code hiện tại dùng **`A.Affine`** thay cho `ShiftScaleRotate` (tránh cảnh báo deprecated từ thư viện).

### 3.3. Cấu trúc thư mục `data/` (khuyến nghị)

**Cách A (rõ ràng nhất cho báo cáo):**

```text
data/train/<class_name>/*.jpg
data/val/<class_name>/*.jpg
data/test/<class_name>/*.jpg   # tuỳ chọn
```

**Cách B (dataset Kaggle dạng lồng nhau):** đặt gốc `data/` sao cho `discover_dataset` in ra đúng thư mục class root (đồ án đã hỗ trợ suy luận cây thư mục).

### 3.4. Checklist Phase 2

- [ ] Chạy thử import: `python -c "import sys; sys.path.insert(0,'src'); import data_loader"` không lỗi.
- [ ] Mở `artifacts/classes.json` sau lần gọi `get_datasets` — có danh sách lớp.
- [ ] (Tuỳ chọn) Đã chạy `materialize_stratified_split.py` hoặc pipeline nếu muốn thư mục `data/train|val|test` rõ ràng trên đĩa.

---

## 4. Phase 3 — Huấn luyện baseline

### 4.1. Mục tiêu

Huấn luyện phân loại softmax, lưu **`artifacts/mobilenet_base.h5`** (checkpoint tốt nhất theo `val_accuracy`).

### 4.2. Kiến trúc — [`src/model.py`](../src/model.py)

- `build_model`: `MobileNet` hoặc `MobileNetV2` (`include_top=False`, `--backbone`) → `GlobalAveragePooling2D` → `Dense(num_classes, softmax)`.
- `flatten_trained_classifier_for_qat`: dùng ở Phase 4 để **phẳng hóa** backbone lồng nhau — `quantize_model` không bọc được `nested Model` thuần.

### 4.3. Huấn luyện — [`src/train.py`](../src/train.py)

**Bước nhỏ (để bạn “đọc code như sách”):**

1. `_enable_gpu_memory_growth()` — nếu có GPU, không xin hết VRAM một lần.
2. `_ensure_dirs()` — tạo `artifacts/`, `logs/`.
3. `get_datasets` — lấy `train_ds`, `val_ds`, `test_ds` + `meta`.
4. `ensure_validation_nonempty(meta)` — thoát nếu val rỗng.
5. `map(one_hot)` — vì `Dense(..., softmax)` + `CategoricalCrossentropy(from_logits=False)` cần nhãn **one-hot**.
6. `build_model` — backbone `mobilenet_v1` (mặc định) hoặc `mobilenet_v2`; đóng băng mặc định; bật `--backbone-trainable` khi **cố ý** fine-tune sâu.
7. `callbacks` — **ModelCheckpoint** lưu epoch tốt nhất theo `val_accuracy`; **EarlyStopping**; **TensorBoard** ghi log.
8. `model.fit` — huấn luyện; **reload** checkpoint tốt nhất từ H5; ghi **`train_backbone.json`** (backbone đã dùng).

**Tại sao dùng softmax + categorical CE:** Đầu ra là xác suất lớp; nhãn one-hot khớp công thức loss chuẩn trong tài liệu Keras.

**Lệnh mẫu (từ root repo, đã kích hoạt `.venv`):**

```bash
python src/train.py --data-root data --epochs 50 --batch-size 32 --lr 1e-4
```

**Tham số hữu ích:**

- `--backbone mobilenet_v1|mobilenet_v2` (hoặc env `BACKBONE`).
- `--no-balance-train`, `--balance-max-ratio`: điều chỉnh oversampling lớp thiểu.
- `--backbone-trainable`: mở khóa backbone (cần nhiều VRAM, lâu hơn).

**Tại sao `memory_growth`:** Tránh TF chiếm hết VRAM ngay từ đầu trên GPU consumer.

### 4.4. Lỗi thường gặp

- **Không tìm thấy ảnh:** kiểm tra `data/` và thông báo `FileNotFoundError` từ `discover_dataset`.
- **OOM:** giảm `--batch-size` hoặc không bật `--backbone-trainable`.

### 4.5. Checklist Phase 3

- [ ] Tồn tại `artifacts/mobilenet_base.h5`.
- [ ] `val_accuracy` hội tụ hợp lý (tuỳ dataset).

---

## 5. Phase 4 — PTQ và QAT

### 5.1. PTQ — [`src/quantize_ptq.py`](../src/quantize_ptq.py)

**Bước:**

1. `load_model` từ `--model` (mặc định `artifacts/mobilenet_base.h5`).
2. `representative_dataset_from_val` với `--max-samples` (mặc định **150**).
3. `TFLiteConverter`: `Optimize.DEFAULT`, `TFLITE_BUILTINS_INT8`, **`inference_input_type` / `inference_output_type` = int8** (đúng spec đồ án int8 I/O).
4. Ghi `artifacts/mobilenet_ptq.tflite` và in kích thước file.

**Lệnh:**

```bash
python src/quantize_ptq.py --data-root data --max-samples 150
```

**Tại sao cần representative:** Converter cần thống kê dải giá trị để scale INT8; dùng **val đã preprocess** giống inference.

### 5.2. QAT — [`src/quantize_qat.py`](../src/quantize_qat.py)

**Bước:**

1. Load `.h5` → `flatten_trained_classifier_for_qat`.
2. `tfmot.quantization.keras.quantize_model`.
3. `compile` giống train (Adam, categorical CE).
4. `fit` vài epoch (mặc định **2**), `EarlyStopping(patience=1, restore_best_weights=True)`.
5. **`strip_quantization`** (nếu API có) trước `TFLiteConverter.from_keras_model`.
6. Representative giống PTQ; int8 I/O; ghi `artifacts/mobilenet_qat.tflite`.

**Lệnh:**

```bash
python src/quantize_qat.py --data-root data --epochs 2 --batch-size 16 --lr 1e-5
```

**Tại sao strip:** Gỡ các lớp “fake quant” trong graph Keras để converter TFLite gấp gọn thành int8 thực thụ (tránh lỗi / graph không tối ưu tùy phiên bản).

### 5.3. Lỗi thường gặp

- **Thiếu `mobilenet_base.h5`:** chạy Phase 3 trước.
- **Lỗi convert int8:** xem traceback — đôi khi do op không hỗ trợ int8; cần đơn giản hóa model (ngoài phạm vi đồ án tối thiểu).

### 5.4. Checklist Phase 4

- [ ] Có `artifacts/mobilenet_ptq.tflite` và `mobilenet_qat.tflite`.
- [ ] Log in ra tỉ lệ kích thước tflite/h5.

---

## 6. Phase 5 — Benchmark (`evaluate`)

### 6.1. Mục tiêu

So sánh **Base H5**, **PTQ TFLite**, **QAT TFLite** trên cùng tập **test** (hoặc **val** nếu không có test — logic nằm trong `get_datasets`).

### 6.2. Thiết kế đo (đọc [`src/evaluate.py`](../src/evaluate.py))

| Thành phần | Mô tả |
|-------------|--------|
| `load_test_batches` | `get_datasets(..., batch_size=1, include_train=False)` rồi duyệt `test_ds` — ảnh float đúng pipeline. |
| `predict_keras` | `model(image, training=False)` → xác suất. |
| `predict_tflite` | Quantize đầu vào float→int8 (round+clip), **invoke**, dequantize đầu ra → **logits** float (softmax do caller hoặc argmax trực tiếp). |
| Warmup | `min(10, n)` ảnh đầu: **chỉ infer**, không đo latency/RAM. |
| Đo sau warmup | Mỗi ảnh: `gc.disable` → `tracemalloc.start` → `perf_counter` → infer → peak `get_traced_memory()[1]` → dừng trace → `gc.collect` → `gc.enable`. |
| CSV | Cột: `Model`, `Accuracy`, `F1_macro`, `F1_weighted`, `Latency_ms`, `RAM_MB`, `Model_Size_MB`. Tuỳ chọn `--report-out` → Markdown tóm tắt. |

**Ghi chú quan trọng (đối chiếu tài liệu cũ / plan gốc):** Một số bản plan từng ghi **psutil** cho RAM. **Code hiện tại** dùng **`tracemalloc` peak (Python allocator)** trung bình sau warmup — **không** dùng RSS process. Khi viết báo cáo giảng viên, hãy **mô tả đúng metric** này để tránh hiểu nhầm “RAM vật lý máy”.

### 6.3. Lệnh

**Host:**

```bash
python src/evaluate.py --data-root data --csv-out artifacts/benchmark_results.csv --warmup 10 \
  --report-out artifacts/evaluation_report.md
```

**Docker (đã cấu hình sẵn trong compose):**

```bash
docker compose -f docker/docker-compose.yml run --rm benchmark
```

### 6.4. Lỗi thường gặp

- **Không có hàng model nào:** thiếu file `.h5`/`.tflite` trong `artifacts/`.
- **OOM 1 GiB trong Docker:** xem Phase 1/compose.

### 6.5. Checklist Phase 5

- [ ] `artifacts/benchmark_results.csv` tồn tại và có 3 dòng model (nếu đủ file).
- [ ] (Tuỳ chọn) `artifacts/evaluation_report.md` nếu đã chạy `evaluate.py` với `--report-out`.

---

## 7. Phase 6 — Trực quan hóa

### 7.1. Mục tiêu

Đọc CSV, vẽ **bốn biểu đồ** theo [`notebooks/visualization.ipynb`](../notebooks/visualization.ipynb), lưu:

- `artifacts/acc_chart.png` — accuracy, trục Y **0.8–1.0**, nhãn trên cột.
- `artifacts/f1_chart.png` — **F1 macro** vs **F1 weighted** (grouped bar, cùng thang 0.8–1.0).
- `artifacts/mem_chart.png` — grouped **Model size** vs **Peak RAM** (từ cột `Model_Size_MB` và `RAM_MB`).
- `artifacts/tradeoff_chart.png` — scatter latency (log X) vs accuracy, chú thích **QAT_TFLite**.

### 7.2. Bốn biểu đồ làm gì? (đọc trước khi mở notebook)

1. **acc_chart.png** — Cột accuracy theo model; trục Y **giới hạn 0.8–1.0** để “phóng đại” vùng sai khác giữa PTQ và QAT; mỗi cột có **nhãn phần trăm** trên đỉnh.
2. **f1_chart.png** — So sánh **F1_macro** và **F1_weighted** theo từng model (cùng CSV benchmark).
3. **mem_chart.png** — **Grouped bar**: cạnh nhau **kích thước file mô hình (MB)** và **Peak RAM (MB)** từ benchmark (`Model_Size_MB` vs `RAM_MB`). Giúp thấy TFLite nhỏ hơn H5 rất nhiều; RAM ở đây là **peak tracemalloc** (xem Phase 5 / Phụ lục D).
4. **tradeoff_chart.png** — Trục X **latency (ms) log**, trục Y accuracy; ba điểm khác màu/marker; có **annotate** “Optimal cho Edge Device” tại QAT nếu điểm đó nhanh và chính xác (điển hình của đồ án).

### 7.3. Cách chạy

```bash
cd notebooks
jupyter notebook visualization.ipynb
```

Hoặc từ **thư mục gốc repo** (không cần `cd notebooks`):

```bash
MPLBACKEND=Agg jupyter nbconvert --execute notebooks/visualization.ipynb --inplace
```

Chạy **Run All** (kernel Python có `pandas`, `seaborn`, `matplotlib` — đã có trong `requirements.txt` host).

**CWD:** Notebook dùng `_find_repo_root()` — tìm thư mục có `artifacts/benchmark_results.csv` trong **cwd** hoặc **thư mục cha** — hợp lệ khi mở từ **root repo** hoặc **`notebooks/`** (không còn phụ thuộc cứng `Path("..")` một cách mơ hồ).

### 7.4. Checklist Phase 6

- [ ] Bốn file PNG (`acc`, `f1`, `mem`, `tradeoff`) xuất hiện trong `artifacts/`.

---

## 8. Phase 7 — Web demo (Gradio)

### 8.1. Mục tiêu

- Cho hội đồng / người dùng **thử ảnh** (upload hoặc webcam) và xem **top-3** + **độ trễ** (ms) trên CPU.
- So sánh nhanh **Base H5**, **PTQ TFLite**, **QAT TFLite** (chỉ hiển thị phiên bản có file trong `artifacts/`).
- Hiển thị nhãn **mã + tiếng Việt + tiếng Anh** khi map được từ `data/classes*.txt`.
- Hiển thị **bảng benchmark** từ `artifacts/benchmark_results.csv` (nếu đã chạy Phase 5).

### 8.2. File nguồn & hợp đồng dữ liệu

| File | Vai trò |
|------|---------|
| [`src/app_demo.py`](../src/app_demo.py) | Gradio `Blocks`: dropdown mô hình, ảnh, nút Phân tích / So sánh tất cả, `Label`, Markdown độ trễ, hai vùng DataFrame/Markdown (xem 8.4). |
| [`src/sign_labels.py`](../src/sign_labels.py) | `load_trilingual_sign_map`: zip theo dòng ba file text → `dict[mã, (vie, en)]`; lỗi nếu lệch số dòng hoặc **mã trùng** trong `classes.txt`. |
| `artifacts/classes.json` | Khóa `class_indices`: danh sách tên lớp **theo thứ tự mô hình** (thường là tên thư mục lớp đã sort trong `data_loader`). |
| `data/classes.txt` | Mỗi dòng một **mã** (phải khớp đúng chuỗi với phần tử tương ứng trong `class_indices` nếu muốn có VN/EN). |
| `data/classes_vie.txt`, `data/classes_en.txt` | Dòng *i* mô tả cùng mã với dòng *i* của `classes.txt` (sau khi strip dòng trống). |

**Quan trọng:** Thứ tự lớp trong mô hình **không** nhất thiết bằng chỉ số dòng trong `classes.txt`. Chỉ tra cứu bằng **dictionary** `mã → (vie, en)`. Nếu một tên trong `class_indices` không có trong map → UI vẫn chạy, hiển thị “chưa map”.

### 8.3. Suy luận (khớp benchmark)

- Ảnh đầu vào: RGB, resize **224×224**, `mobilenet.preprocess_input`, batch `(1,224,224,3)` float32 — giống `evaluate` / train.
- **TFLite:** `evaluate.predict_tflite` trả **logits** đã dequantize; demo áp dụng **softmax** trên float32 rồi lấy top-k.
- **Keras H5:** `evaluate.predict_keras` — mô hình baseline có **softmax** ở đầu ra; dùng trực tiếp làm xác suất.
- **Quantize đầu vào INT8:** round + clip + cast như trong `evaluate.py` (khớp FakeQuant).

**Lazy-load:** Interpreter / `load_model` chỉ nạp khi lần đầu dùng từng đường dẫn file (giảm RAM lúc mở trang).

### 8.4. Bố cục UI (thứ tự trên trang)

1. Tiêu đề + mô tả ngắn (số lớp, danh sách mô hình có sẵn).
2. Dropdown **Phiên bản mô hình**, **Ảnh**, hai nút **Phân tích** / **So sánh tất cả mô hình (cùng ảnh)**.
3. **Top 3 dự đoán** (`gr.Label`) + Markdown **độ trễ (ms)** cho một lần bấm Phân tích.
4. **So sánh inference trên ảnh hiện tại** — `DataFrame`: mỗi hàng một phiên bản mô hình (Top-1 đã format, confidence, latency).
5. **Bảng benchmark (từ evaluate.py)** — đọc CSV tĩnh lúc khởi tạo UI; nếu không có file → một dòng Markdown hướng dẫn chạy `python src/evaluate.py ...`.

### 8.5. Lệnh host

```bash
python src/app_demo.py --host 0.0.0.0 --port 7860
```

**Tham số (mặc định tương đối root repo):** `--classes`, `--qat`, `--ptq`, `--base-h5`, `--benchmark-csv`, `--codes-txt`, `--vie-txt`, `--en-txt`, `--host`, `--port`. Đường dẫn tuyệt đối được chấp nhận.

**Thiếu toàn bộ trọng số:** chương trình thoát với thông báo trên stderr (cần ít nhất một trong `.h5` / hai `.tflite`).

### 8.6. Gradio & phiên bản

- `requirements.txt` / `docker/requirements-benchmark.txt` ghim **`gradio>=5.9,<6`** (tương thích `huggingface_hub` hiện tại).
- **Không** cài `gradio 4.44` cùng hub mới: lỗi `ImportError: cannot import name 'HfFolder' from 'huggingface_hub'`.

### 8.7. Kiểm thử tối thiểu

```bash
python -m unittest tests.test_sign_labels -v
```

### 8.8. Checklist Phase 7

- [ ] `artifacts/classes.json` và ba file `data/classes*.txt` tồn tại.
- [ ] Ít nhất một file `mobilenet_*.h5` / `*.tflite` trong `artifacts/`.
- [ ] (Tuỳ chọn) Đã chạy `evaluate.py` để có `benchmark_results.csv` hiển thị trong UI.
- [ ] Mở được `http://127.0.0.1:7860` sau khi chạy `app_demo.py`.

---

## Phụ lục A — Bảng lệnh nhanh

| Mục đích | Lệnh (từ root repo) |
|-----------|---------------------|
| Cài môi trường | `pip install -r requirements.txt` |
| Train | `python src/train.py --data-root data` |
| PTQ | `python src/quantize_ptq.py --data-root data` |
| QAT | `python src/quantize_qat.py --data-root data` |
| Benchmark | `python src/evaluate.py --data-root data --report-out artifacts/evaluation_report.md` |
| Pipeline đầy đủ (host) | `./scripts/run_full_pipeline.sh` |
| Ghi split 70/15/15 ra đĩa | `python src/materialize_stratified_split.py --data-root data` |
| Benchmark Docker | `docker compose -f docker/docker-compose.yml run --rm benchmark` |
| Demo web (host) | `python src/app_demo.py --host 0.0.0.0 --port 7860` |
| Demo web Docker | `docker compose -f docker/docker-compose.yml up demo_app` |
| Notebook | `cd notebooks && jupyter notebook visualization.ipynb` hoặc `jupyter nbconvert --execute notebooks/visualization.ipynb --inplace` (từ root) |
| Unit test (benchmark + nhãn) | `python -m unittest tests.test_evaluate tests.test_sign_labels -v` |

---

## Phụ lục B — Biến môi trường

| Biến | Ý nghĩa |
|------|---------|
| `DATA_ROOT` | Gốc dataset (mặc định `data`). |
| `ARTIFACTS_DIR` | Nơi ghi `classes.json` từ `get_datasets` (Docker compose đặt `artifacts`). |
| `BACKBONE` | `mobilenet_v1` hoặc `mobilenet_v2` (train / một số CLI). |
| `BALANCE_TRAIN` | `0`/`false`/`no`/`off` để tắt oversampling lớp thiểu trên train. |
| `BALANCE_MAX_RATIO` | Hệ số nhân tối đa mỗi lớp (mặc định `3.0`). |
| `MATERIALIZE` / `FORCE_MATERIALIZE` / `MATERIALIZE_COPY` | Điều khiển bước ghi `train/val/test` trong `run_full_pipeline.sh` — xem [README](../README.md). |

---

## Phụ lục C — Gợi ý xuất PDF (tuỳ chọn)

Nếu khoa yêu cầu file PDF:

```bash
# ví dụ với pandoc (cần cài pandoc + engine LaTeX tùy hệ điều hành)
pandoc docs/BAO_CAO_DO_AN_HUONG_DAN.md -o BAO_CAO_DO_AN.pdf --pdf-engine=xelatex -V geometry:margin=2.5cm
```

Kiểm tra **dung lượng** và **font tiếng Việt** (XeLaTeX + font hỗ trợ Unicode).

---

## Phụ lục D — Ghi chú “plan vs code” (trung thực khoa học)

| Chủ đề | Ghi chú |
|--------|---------|
| RAM trong benchmark | Code: **tracemalloc peak**, trung bình sau warmup — **không** phải RSS toàn process. |
| `psutil` | Còn trong `requirements.txt` host cho tiện ích khác; **evaluate.py** benchmark không phụ thuộc psutil. |
| Docker benchmark | Image cài `albumentations` + `opencv-python-headless` vì `import data_loader` kéo theo các thư viện này. |
| Docker demo | Cùng image; thêm **Gradio + Pillow** trong `docker/requirements-benchmark.txt`; service `demo_app` dùng **2g** RAM. |
| Gradio / hub | Dùng **Gradio 5.9+**; Gradio 4.44 + `huggingface_hub` mới gây lỗi `HfFolder`. |

---

## Phụ lục E — Chuẩn bị dataset (Kaggle / bản sao cục bộ)

### E.1. Tải Vietnamese Traffic Signs (ví dụ Kaggle)

**Bước 1 — Tạo tài khoản Kaggle** (nếu chưa có) và lấy API token (`kaggle.json`).

**Bước 2 — Cài CLI (trên host, ngoài venv đồ án cũng được):**

```bash
pip install kaggle
mkdir -p ~/.kaggle
cp /đường/dẫn/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

**Bước 3 — Tải dataset** (tên dataset thay bằng đúng slug trên Kaggle bạn dùng; ví dụ tham chiếu đồ án: *Vietnamese Traffic Signs*):

```bash
mkdir -p data
kaggle datasets download -d <owner>/<dataset-name> -p data/ -o
unzip data/<file-zip> -d data/
```

**Tại sao để dưới `data/`:** Toàn bộ script dùng `--data-root data` (hoặc biến `DATA_ROOT`).

### E.2. Khi không có `data/train/` — đồ án vẫn chạy được

`discover_dataset` sẽ **duyệt cây** tìm thư mục có nhiều con là “thư mục lớp chứa ảnh”. Bạn có thể thấy `UserWarning` khi infer — đó là **thông báo hợp lệ**. Trong `evaluate.load_test_batches`, cảnh báo kiểu này được **lọc** để log Docker gọn; khi debug, bạn có thể tạm tắt `warnings.catch_warnings` trong `evaluate.py` (chỉ dùng lúc phát triển).

### E.3. Kiểm tra nhanh sau khi copy dataset

```bash
python -c "
from pathlib import Path
import sys
sys.path.insert(0, 'src')
from data_loader import discover_dataset
m = discover_dataset('data')
print('num_classes', m['num_classes'])
print('n_train', len(m['train'][0]), 'n_val', len(m['val'][0]), 'n_test', len(m['test'][0]))
"
```

**Kết quả mong đợi:** `num_classes` > 1; số ảnh train/val > 0.

---

## Phụ lục F — Câu hỏi thường gặp (FAQ)

**F.1. Train chạy CPU rất lâu — có được không?**  
Được. Chỉ cần kiên nhẫn hoặc giảm `--epochs` để thử pipeline (không phải kết quả cuối đồ án).

**F.2. `ModuleNotFoundError: albumentations` trong Docker benchmark trước đây?**  
Image benchmark đã thêm dependency; nếu tự build Dockerfile cũ, hãy `docker compose build --no-cache benchmark`.

**F.3. TFLite chạy đúng trên Raspberry Pi không?**  
File `.tflite` int8 từ x86_64 **cùng kiến trúc TFLite** thường chạy trên ARM nếu interpreter và delegate hỗ trợ; cần benchmark lại trên thiết bị thật vì CPU khác hoàn toàn so với Docker x86.

**F.4. Vì sao PTQ accuracy thấp hơn QAT trong ví dụ benchmark?**  
PTQ chỉ hiệu chỉnh theo thống kê đại diện, không fine-tune trọng số; QAT cho mô hình thích nghi với lỗi lượng tử — đây là **bài học cốt lõi** để viết phần “Nhận xét” trong báo cáo giảng viên.

**F.5. `evaluate.py` có dùng GPU không?**  
Không ép GPU; trong Docker là **tensorflow-cpu**. Trên host có GPU, script vẫn có thể dùng GPU cho Keras nếu TF nhận — benchmark cross-model so sánh nên **giữ cùng máy / cùng Docker** cho công bằng.

**F.6. Lỗi import Gradio (`HfFolder` / `huggingface_hub`)?**  
Cài lại theo `requirements.txt` (`gradio>=5.9,<6`). Tránh ghim Gradio 4.x cũ.

---

## Phụ lục G — Tham số dòng lệnh `evaluate.py`

| Tham số | Mặc định | Ý nghĩa |
|---------|----------|---------|
| `--data-root` | `data` hoặc `DATA_ROOT` | Gốc dataset. |
| `--csv-out` | `artifacts/benchmark_results.csv` | File kết quả. |
| `--warmup` | `10` | Số ảnh đầu chỉ “làm nóng”, không đo latency/RAM. |
| `--base-h5` | `artifacts/mobilenet_base.h5` | Đường dẫn model Keras. |
| `--ptq` | `artifacts/mobilenet_ptq.tflite` | File PTQ. |
| `--qat` | `artifacts/mobilenet_qat.tflite` | File QAT. |

Thiếu file → dòng model đó bị **skip**; không còn dòng nào → thoát lỗi (theo thiết kế).

---

## Phụ lục I — Tham số app_demo

| Tham số | Mặc định | Ý nghĩa |
|---------|----------|---------|
| `--classes` | `artifacts/classes.json` | JSON có `class_indices`. |
| `--qat` | `artifacts/mobilenet_qat.tflite` | TFLite QAT. |
| `--ptq` | `artifacts/mobilenet_ptq.tflite` | TFLite PTQ. |
| `--base-h5` | `artifacts/mobilenet_base.h5` | Keras baseline. |
| `--benchmark-csv` | `artifacts/benchmark_results.csv` | Bảng tĩnh trong UI. |
| `--codes-txt` | `data/classes.txt` | Khóa map nhãn. |
| `--vie-txt` | `data/classes_vie.txt` | Nhãn tiếng Việt. |
| `--en-txt` | `data/classes_en.txt` | Nhãn tiếng Anh. |
| `--host` / `--port` | `0.0.0.0` / `7860` | Bind server Gradio. |

Chi tiết hành vi UI: [mục 8](#8-phase-7--web-demo-gradio).

---

## Phụ lục H — TensorBoard (tuỳ chọn)

Sau khi train:

```bash
tensorboard --logdir logs --bind_all
```

Mở trình duyệt tại URL in ra (thường `http://localhost:6006`). Xem đường cong `accuracy` / `val_accuracy` để viết phần “Phân tích hội tụ” trong báo cáo.

---

## Kết luận cho sinh viên

1. Làm **tuần tự** Phase 1 → **7**; mỗi phase có **checklist** ở trên.  
2. Nếu kết quả số không khớp tài liệu mẫu: **ưu tiên kiểm preprocess và đường dẫn `data/`** trước khi nghi ngờ mô hình.  
3. Khi viết báo cáo Word/PDF cho trường: có thể **copy cấu trúc chương** từ tài liệu này, bổ sung **hình ảnh** từ notebook, **bảng CSV** thực nghiệm, và **screenshot demo Gradio** (Phase 7) nếu khoa yêu cầu minh chứng triển khai.

**Hoàn thành đồ án** = có code chạy được + có số liệu benchmark + có hình minh họa + (khuyến nghị) demo web hoạt động + giải thích đúng metric (đặc biệt RAM/latency như trên).
