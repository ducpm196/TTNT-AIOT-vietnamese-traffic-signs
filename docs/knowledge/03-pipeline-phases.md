# Quy trình nghiệp vụ theo phase (1→7)

Mỗi phase có **đầu vào**, **lệnh tham chiếu**, **artifact / kết quả**, và **Definition of Done (DoD)**. CLI đầy đủ nằm trong [README](../../README.md); đây là bản rút gọn bám code.

**Giả định:** shell đã `cd` về gốc repo và (khi cần) `source .venv/bin/activate`.

---

### Phase 1 — Môi trường

| Mục | Nội dung |
|-----|----------|
| **Mục tiêu** | Python 3.10, dependency cố định (`requirements.txt` — gồm wheel `nvidia-*-cu12` cho GPU Linux/WSL2), tuỳ chọn Docker cho benchmark CPU. |
| **Lệnh** | `pip install -r requirements.txt`; Docker: build/run theo `docker/docker-compose.yml`. |
| **GPU (WSL2 / Linux)** | Trước khi chạy `python src/train.py` hoặc `./scripts/run_full_pipeline.sh`: `source scripts/tf_gpu_env.sh` (đặt `LD_LIBRARY_PATH` cho `libcuda` WSL + thư viện CUDA trong `.venv`). Chi tiết: [README](../../README.md). |
| **DoD** | `import tensorflow` thành công; TF version khớp README (2.15.x). Docker (nếu dùng): image build được. |

---

### Phase 2 — Dữ liệu

| Mục | Nội dung |
|-----|----------|
| **Đầu vào** | Ảnh dưới `data/` đúng [02-data-contracts](02-data-contracts.md). |
| **Code chính** | [`data_loader.py`](../../src/data_loader.py) — `discover_dataset`, `get_datasets`, augment train / preprocess val-test. |
| **Tùy chọn ghi split ra đĩa** | [`materialize_stratified_split.py`](../../src/materialize_stratified_split.py) hoặc bước đầu [`run_full_pipeline.sh`](../../scripts/run_full_pipeline.sh): tạo `data/train|val|test` stratified **70/15/15** (seed 42) khớp logic `discover_dataset` — symlink ảnh (tiết kiệm dung lượng). |
| **Artifact** | `artifacts/classes.json` (tạo khi chạy pipeline dùng `get_datasets`). |
| **DoD** | Train/val có ảnh; số lớp > 1; không crash `discover_dataset`. |

---

### Phase 3 — Huấn luyện baseline

| Mục | Nội dung |
|-----|----------|
| **Lệnh** | `python src/train.py --data-root data --epochs 50 --batch-size 32 --lr 1e-4` (tuỳ chỉnh). `--backbone mobilenet_v1|mobilenet_v2` (mặc định v1 / env `BACKBONE`). `--no-balance-train` / `--balance-max-ratio` tắt hoặc giới hạn oversampling lớp thiểu. |
| **Artifact** | `artifacts/mobilenet_base.h5` (best checkpoint theo `val_accuracy`), `artifacts/train_backbone.json` (backbone đã train). Thư mục `logs/` nếu TensorBoard. |
| **DoD** | File `.h5` tồn tại; `classes.json` nhất quán với tập train. |

---

### Phase 4a — PTQ (INT8)

| Mục | Nội dung |
|-----|----------|
| **Đầu vào** | `artifacts/mobilenet_base.h5`. |
| **Lệnh** | `python src/quantize_ptq.py --data-root data --max-samples 150` (mặc định `--model artifacts/mobilenet_base.h5`, `--out artifacts/mobilenet_ptq.tflite`). |
| **DoD** | `artifacts/mobilenet_ptq.tflite` tạo được; kích thước nhỏ hơn hoặc so sánh được với H5. |

---

### Phase 4b — QAT (INT8)

| Mục | Nội dung |
|-----|----------|
| **Đầu vào** | Cùng file H5 baseline. |
| **Lệnh** | `python src/quantize_qat.py --data-root data --epochs 2 --batch-size 16 --lr 1e-5` (mặc định `--out artifacts/mobilenet_qat.tflite`, `--max-samples 150` cho bước convert). |
| **DoD** | `artifacts/mobilenet_qat.tflite` tạo được. |

---

### Phase 5 — Benchmark

| Mục | Nội dung |
|-----|----------|
| **Lệnh** | `python src/evaluate.py --data-root data --csv-out artifacts/benchmark_results.csv --warmup 10` (thêm `--report-out artifacts/evaluation_report.md` nếu cần báo cáo Markdown). Mặc định đường dẫn H5/PTQ/QAT: README. |
| **Đặc biệt** | `load_test_batches` gọi `get_datasets(..., include_train=False)` — **không** build pipeline augment train; nếu không có test thì **dùng val làm test** ([`data_loader`](../../src/data_loader.py)). |
| **Artifact** | `artifacts/benchmark_results.csv` — cột: `Model`, `Accuracy`, `F1_macro`, `F1_weighted`, `Latency_ms`, `RAM_MB`, `Model_Size_MB`. Tuỳ chọn `artifacts/evaluation_report.md`. |
| **DoD** | CSV ghi được ít nhất một dòng model (sau khi có file trọng số tương ứng). |

**Đo RAM:** `RAM_MB` là **trung bình peak `tracemalloc`** sau warmup — không phải RSS process đầy đủ (xem [04-inference-contract](04-inference-contract.md)).

**Docker:** `docker compose -f docker/docker-compose.yml run --rm benchmark` — giới hạn CPU/RAM trong compose.

---

### Phase 6 — Trực quan hóa

| Mục | Nội dung |
|-----|----------|
| **Đầu vào** | `artifacts/benchmark_results.csv`. |
| **Thao tác** | Mở `notebooks/visualization.ipynb`, **Run All** — hoặc từ root: `MPLBACKEND=Agg jupyter nbconvert --execute notebooks/visualization.ipynb --inplace`. |
| **CWD** | Notebook tự tìm repo root (có `artifacts/benchmark_results.csv`) khi chạy từ **root repo** hoặc **`notebooks/`**. |
| **Artifact** | `acc_chart.png`, `f1_chart.png`, `mem_chart.png`, `tradeoff_chart.png` trong `artifacts/`. |
| **DoD** | Bốn file PNG tạo được, không lỗi validate cột/model trong notebook. |

---

### Pipeline một lệnh (tùy chọn)

| Mục | Nội dung |
|-----|----------|
| **Script** | [`run_full_pipeline.sh`](../../scripts/run_full_pipeline.sh) — `source scripts/tf_gpu_env.sh` → materialize (nếu `data/val/` chưa có ảnh) → train → PTQ → QAT → evaluate (CSV + Markdown). |
| **Biến** | `DATA_ROOT`, `EPOCHS`, `BATCH_SIZE`, `QAT_*`, `MATERIALIZE=0`, `FORCE_MATERIALIZE=1` — xem README. |

---

### Phase 7 — Web demo (Gradio)

| Mục | Nội dung |
|-----|----------|
| **Lệnh** | `python src/app_demo.py --host 0.0.0.0 --port 7860` (đường dẫn mặc định trong README). |
| **Điều kiện** | `classes.json` + ba file `classes*.txt` + ít nhất một file model (xem [02-data-contracts](02-data-contracts.md)). |
| **DoD** | Trình duyệt mở được UI; chọn model và ảnh cho kết quả; bảng benchmark hiển thị nếu có CSV. |

---

## Lỗi thường gặp (rút gọn)

| Triệu chứng | Hướng xử lý |
|-------------|-------------|
| Accuracy TFLite rất thấp | Kiểm tra preprocess (resize 224, `preprocess_input`); kiểm tra representative dataset cùng pipeline với train. |
| Demo báo thiếu file / duplicate codes | Đọc [02-data-contracts](02-data-contracts.md); đảm bảo không trùng dòng trong `classes.txt`. |
| Benchmark không có dòng | Kiểm tra đường dẫn `.h5`/`.tflite` và có ảnh test hoặc val. |
| Docker benchmark OOM | Tăng `mem_limit` trong `docker-compose.yml` hoặc giảm tập ảnh. |

Chi tiết FAQ: [Báo cáo](../BAO_CAO_DO_AN_HUONG_DAN.md).

## Sơ đồ luồng artifact

```mermaid
flowchart LR
  subgraph dataLayer [Data]
    imgs[Images under data/]
  end
  subgraph pipe [Scripts]
    dl[data_loader]
    tr[train.py]
    ptq[quantize_ptq]
    qat[quantize_qat]
    ev[evaluate.py]
  end
  subgraph out [artifacts]
    h5[mobilenet_base.h5]
    t1[mobilenet_ptq.tflite]
    t2[mobilenet_qat.tflite]
    csv[benchmark_results.csv]
    rep[evaluation_report.md]
    cj[classes.json]
  end
  imgs --> dl
  dl --> tr
  dl --> cj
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
  ev --> rep
```
