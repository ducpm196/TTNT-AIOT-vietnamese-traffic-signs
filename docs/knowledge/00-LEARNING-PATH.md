# Lộ trình học từ đầu

Tài liệu này trả lời: *đọc gì trước, khi nào chạy lệnh thật*, để người mới không bị lạc trong [Báo cáo dài](../BAO_CAO_DO_AN_HUONG_DAN.md).

## Bước 0 — Định vị (15 phút)

1. Đọc phần giới thiệu pipeline trong [README gốc](../../README.md) (bảng phiên bản, thứ tự lệnh 1→7).
2. Đọc [01-core-concepts](01-core-concepts.md) mục *Thuật ngữ* và *PTQ vs QAT* để có khung tư duy trước khi cài môi trường.
3. Nếu cần trả lời *“code gọi nhau thế nào / chạy ra sao”* (phỏng vấn, báo cáo): đọc [05-code-execution-map](05-code-execution-map.md) — sơ đồ module và chuỗi hàm từng file `src/`.

## Bước 1 — Hiểu dữ liệu và “hợp đồng” nhãn (30–45 phút)

1. [02-data-contracts](02-data-contracts.md): cách đặt ảnh dưới `data/`, vai trò `artifacts/classes.json`, và **ba file** `classes.txt` / `classes_vie.txt` / `classes_en.txt` (map theo **mã chuỗi**, không phải chỉ số lớp).
2. Nếu dùng dataset Kaggle kiểu lồng thư mục, đọc thêm mục ImageFolder trong [Báo cáo](../BAO_CAO_DO_AN_HUONG_DAN.md) Phase 2 (cùng logic với `data_loader.discover_dataset`).

**Thực hành tối thiểu:** chuẩn bị (hoặc mount) thư mục `data/` đúng cấu trúc; **chưa cần** GPU.

## Bước 2 — Môi trường (30–60 phút)

1. Cài Python 3.10, venv, `pip install -r requirements.txt` theo [README](../../README.md).
2. (Tuỳ chọn) Cài Docker nếu sẽ chạy benchmark CPU cô lập — xem [03-pipeline-phases](03-pipeline-phases.md) Phase 1 & 5.

**Thực hành:** `python -c "import tensorflow as tf; print(tf.__version__)"` khớp `requirements.txt` (2.15.x). Trên WSL2 có GPU: sau `source scripts/tf_gpu_env.sh`, `tf.config.list_physical_devices("GPU")` nên thấy GPU (xem [README](../../README.md)).

## Bước 3 — Chạy pipeline theo thứ tự (1–2 ngày, có GPU khuyến nghị)

Làm theo bảng phase trong [03-pipeline-phases](03-pipeline-phases.md), **theo đúng thứ tự** (train → PTQ / QAT → evaluate → notebook → demo).

Sau mỗi phase, kiểm **Definition of Done** (file artifact hoặc kết quả kỳ vọng) trước khi sang bước kế.

| Giai đoạn | Đọc thêm | Chạy |
|-----------|-----------|------|
| Train baseline | `model.py`, `train.py` trong báo cáo Phase 3 | `python src/train.py …` |
| PTQ / QAT | [01-core-concepts](01-core-concepts.md) | `quantize_ptq.py`, `quantize_qat.py` |
| Benchmark | [04-inference-contract](04-inference-contract.md) | `evaluate.py` |
| Trực quan | notebook | `notebooks/visualization.ipynb` |
| Web demo | [02-data-contracts](02-data-contracts.md) + Phase 7 trong báo cáo | `app_demo.py` |

## Bước 4 — Củng cố (tuần đầu)

- Đọc hết [Báo cáo](../BAO_CAO_DO_AN_HUONG_DAN.md) theo mục lục, đặc biệt FAQ và phụ lục CLI.
- Chạy test (nếu chỉnh code): `python -m unittest tests.test_evaluate tests.test_sign_labels -v`.

## Liên kết nhanh

- [Hub kiến thức](README.md)
- [README dự án](../../README.md)
- [Báo cáo / tái hiện đầy đủ](../BAO_CAO_DO_AN_HUONG_DAN.md)
