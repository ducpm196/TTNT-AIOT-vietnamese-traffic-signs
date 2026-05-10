# Sơ đồ module, gọi hàm và thứ tự thực thi

Tài liệu này trả lời: **code trong `src/` tổ chức thế nào** (phụ thuộc file) và **khi chạy từng lệnh thì thứ tự hàm ra sao**. Bổ sung cho [03-pipeline-phases](03-pipeline-phases.md) (nghiệp vụ/artifact) và [04-inference-contract](04-inference-contract.md) (hợp đồng suy luận).

Tất cả đường dẫn module giả định làm việc từ **thư mục gốc repo** và import qua `sys.path` đến [`src/`](../../src/).

---

## 1. Phụ thuộc giữa các file `src/`

Các file chạy trực tiếp: `train.py`, `quantize_ptq.py`, `quantize_qat.py`, `evaluate.py`, `app_demo.py`, và tùy chọn `materialize_stratified_split.py` (ghi `data/train|val|test` ra đĩa). Module dùng chung: `data_loader.py`, `model.py`, `sign_labels.py`. `evaluate.py` vừa là **entry** (`python src/evaluate.py` cho benchmark) vừa là **thư viện** (Gradio `import evaluate` dùng `predict_keras` / `predict_tflite`); benchmark **không** dùng `sign_labels` (chỉ cần nhãn số cho accuracy / F1).

Sơ đồ dưới tách **chạy script** vs **API suy luận** dùng lại.

```mermaid
flowchart TB
  subgraph lib [Modules và API suy luận]
    dl[data_loader]
    m[model]
    sl[sign_labels]
    evmod[evaluate predict helpers]
  end
  subgraph entry [Chạy trực tiếp]
    tr[train.py]
    ptq[quantize_ptq.py]
    qat[quantize_qat.py]
    evrun[evaluate.py main]
    ap[app_demo.py]
  end
  tr --> dl
  tr --> m
  ptq --> dl
  qat --> dl
  qat --> m
  evrun --> dl
  ap --> evmod
  ap --> sl
```

| Cạnh | Ý nghĩa |
|------|---------|
| `train` → `data_loader`, `model` | Train baseline MobileNet. |
| `quantize_ptq` → `data_loader` | Representative dataset từ val. |
| `quantize_qat` → `data_loader`, `model` | Flatten backbone + QAT + representative dataset. |
| `evaluate.py` (`main`) → `data_loader` | Benchmark: load test/val batches; không augment train. |
| `app_demo` → `evaluate` (import), `sign_labels` | Inference + map nhãn VN/EN. |

---

## 2. Pipeline vận hành (process-level)

Thứ tự người dùng chạy và **file đầu ra chính** (để đặt ngữ cảnh trước khi đọc chi tiết từng script).

```mermaid
flowchart LR
  tr[train.py] --> h5["mobilenet_base.h5"]
  tr --> tb["train_backbone.json"]
  h5 --> ptq[quantize_ptq.py]
  h5 --> qat[quantize_qat.py]
  ptq --> t1["mobilenet_ptq.tflite"]
  qat --> t2["mobilenet_qat.tflite"]
  h5 --> ev[evaluate.py]
  t1 --> ev
  t2 --> ev
  ev --> csv["benchmark_results.csv"]
  ev --> md["evaluation_report.md optional"]
  h5 --> ap[app_demo.py]
  t1 --> ap
  t2 --> ap
```

---

## 3. `train.py` — thứ tự thực thi

1. `main()` parse CLI (`--data-root`, `--epochs`, `--batch-size`, `--lr`, `--backbone-trainable`, `--backbone`, `--no-balance-train`, `--balance-max-ratio`).
2. `_enable_gpu_memory_growth()` (nếu có GPU).
3. `_ensure_dirs()` tạo `artifacts/`, `logs/`.
4. `get_datasets(..., backbone=args.backbone, balance_train=...)` → `discover_dataset`, ghi `classes.json`, build `tf.data` (có thể balance train paths).
5. `ensure_validation_nonempty(meta)` — thoát nếu val rỗng.
6. `train_ds` / `val_ds` map thêm one-hot theo `num_classes` từ `meta["num_classes"]`.
7. `build_model(num_classes, backbone_trainable, backbone=args.backbone)` → `model.compile` (Adam, `CategoricalCrossentropy`, `accuracy`).
8. `model.fit(..., callbacks=[ModelCheckpoint → artifacts/mobilenet_base.h5, EarlyStopping, TensorBoard])`.
9. Reload checkpoint tốt nhất từ H5 nếu file tồn tại; ghi `artifacts/train_backbone.json`.

```mermaid
flowchart TB
  m0[main] --> m1[_enable_gpu_memory_growth]
  m0 --> m2[_ensure_dirs]
  m0 --> m3["get_datasets"]
  m0 --> m4[one_hot map]
  m0 --> m5["build_model"]
  m0 --> m6[compile]
  m0 --> m7[model.fit + callbacks]
  m3 --> d0["discover_dataset ..."]
  m3 --> m3b[ensure_validation_nonempty]
  m3 --> w0["_write_classes.json"]
  m3 --> mk["_make_dataset_from_paths"]
```

---

## 4. `quantize_ptq.py` — thứ tự thực thi

1. `main()` — path model mặc định `artifacts/mobilenet_base.h5`, output `artifacts/mobilenet_ptq.tflite`.
2. `keras.models.load_model` (float H5).
3. Hàm lồng `representative_dataset()` `yield` từ `representative_dataset_from_val(data_root, max_samples, batch_size=1)`.
4. `TFLiteConverter.from_keras_model` + `optimizations`, `representative_dataset`, `TFLITE_BUILTINS_INT8`, `inference_input_type` / `inference_output_type` int8.
5. `converter.convert()` → ghi bytes ra `.tflite`.

```mermaid
flowchart TB
  p0[main] --> p1[load_model H5]
  p0 --> p2[representative_dataset generator]
  p2 --> p3["representative_dataset_from_val"]
  p0 --> p4[TFLiteConverter.convert]
  p3 --> gd["get_datasets include_train=False"]
```

---

## 5. `quantize_qat.py` — thứ tự thực thi

1. `main()` — load H5 → `flatten_trained_classifier_for_qat(base)` (phẳng nested MobileNet để `quantize_model` bọc được).
2. `tfmot.quantization.keras.quantize_model(base)` → compile → `get_datasets` + one-hot giống train.
3. `qat_model.fit` với `EarlyStopping`.
4. `strip_quantization(qat_model)` nếu API có; nếu không thì dùng model QAT trực tiếp cho convert (comment trong code).
5. `representative_dataset` giống PTQ → `TFLiteConverter.from_keras_model(stripped)` → int8 TFLite.

```mermaid
flowchart TB
  q0[main] --> q1[load_model]
  q0 --> q2["flatten_trained_classifier_for_qat"]
  q0 --> q3["quantize_model"]
  q0 --> q4[compile]
  q0 --> q5["get_datasets + one_hot"]
  q0 --> q6[qat_model.fit]
  q6 --> q7["strip_quantization optional"]
  q7 --> q8[TFLiteConverter convert]
  q9["representative_dataset_from_val"] --> q8
```

---

## 6. `evaluate.py` — thứ tự thực thi

1. `main()` parse `--data-root`, `--csv-out`, `--warmup`, đường dẫn H5/PTQ/QAT.
2. `load_test_batches(data_root, batch_size=1)`:
   - `get_datasets(..., include_train=False)` → train_ds rỗng, không build pipeline augment;
   - duyệt `test_ds` (hoặc val nếu không có test — logic trong `get_datasets`) thành list `(image_np, label_int)`.
3. Với mỗi file model tồn tại: load Keras hoặc `Interpreter` TFLite → bọc `predict_fn` gọi `predict_keras` hoặc `predict_tflite`.
4. `benchmark_model(name, predict_fn, batches, warmup)` — warmup rồi đo latency + `tracemalloc` peak (trung bình), accuracy / F1 trên toàn ảnh.
5. `DataFrame` cột cố định → `to_csv` (fallback `_host.csv` nếu `PermissionError`); tuỳ chọn `write_evaluation_report_md` khi có `--report-out`.

```mermaid
flowchart TB
  e0[main] --> e1["load_test_batches"]
  e1 --> e2["get_datasets include_train False"]
  e1 --> e3["iterate test_ds to batches"]
  e0 --> e4{each model file exists}
  e4 --> e5[predict_keras hoặc predict_tflite]
  e5 --> e6["benchmark_model"]
  e6 --> e7[to_csv optional report md]
```

---

## 7. `data_loader.py` — `discover_dataset` và `get_datasets` (tóm tắt nhánh)

**`discover_dataset(data_root)`** quyết định đường dẫn train/val/test:

1. Tìm `train`: `_discover_split_root(train)` hoặc `_find_imagefolder_class_root` (cảnh báo nếu suy luận).
2. `_collect_paths_labels(train_r)` → `class_names`, paths/labels train.
3. Nếu có `val/`: đọc val, kiểm tra tên lớp khớp train.
4. Sau khi có pool train, xử lý val (logic trong `discover_dataset`):
   - Có thư mục **`val/`**: đọc val bằng `_collect_paths_labels`, kiểm tra tên lớp khớp train.
   - **Không** có `val/` và **không** có `test/`: `_split_train_val_test_stratified` (70/15/15) trên toàn bộ ảnh train ban đầu.
   - **Không** có `val/` nhưng **có** `test/`: giữ nguyên train paths đã thu thập, dựng `val` bằng cách hold-out ~10% mỗi lớp từ train (phần `else` khi `val_r is None` và `test_r is not None`).
5. Nếu có thư mục **`test/`**: đọc test, kiểm tra tên lớp khớp train. Nếu không có `test/`, danh sách test rỗng — `get_datasets` sẽ dùng val làm tập đánh giá (xem [`data_loader.py`](../../src/data_loader.py)).

**`get_datasets`** gọi `discover_dataset`, `_write_classes_json` → `artifacts/classes.json`, rồi (khi `include_train=True` và bật balance) **`_balance_train_data`** trên list train — `meta["train"]`, `meta["train_num_samples_raw"]`, `meta["train_num_samples_effective"]` phản ánh đúng list đã dùng cho `train_ds`. Với `include_train=False` **không** chạy balance (tiết kiệm CPU); `meta["train"]` giữ nguyên tập gốc. Tham số `backbone` chọn `preprocess_input` MobileNet v1/v2 cho toàn pipeline val/test trong lần gọi đó. `_make_dataset_from_paths` dùng augment train / preprocess eval tương ứng.

```mermaid
flowchart TB
  ds0[discover_dataset] --> ds1{"train split exists?"}
  ds1 -->|no| ds2["_find_imagefolder_class_root"]
  ds1 -->|yes| ds3["_collect_paths_labels train"]
  ds2 --> ds3
  ds3 --> ds4{"val folder?"}
  ds4 -->|yes| ds5["collect val match classes"]
  ds4 -->|no| ds6{"test folder?"}
  ds6 -->|no| ds7["_split_train_val_test_stratified 70/15/15"]
  ds6 -->|yes| ds8["hold-out val from train"]
  ds5 --> ds9{"test folder?"}
  ds7 --> ds9
  ds8 --> ds9
  ds9 -->|yes| ds10["collect test match classes"]
  ds9 -->|no| ds11["test empty use val later"]
```

---

## 8. `app_demo.py` — thứ tự thực thi

1. Parse CLI (`--classes`, `--base-h5`, `--ptq`, `--qat`, `--benchmark-csv`, `--codes-txt`, `--vie-txt`, `--en-txt`, `--host`, `--port`, `--backbone`).
2. `load_class_names(classes.json)` — đọc `class_indices`.
3. `load_trilingual_sign_map(codes, vie, en)` — map mã → (VN, EN).
4. Lọc danh sách model `(label, path, kind)` chỉ những file tồn tại.
5. `preprocess_batch` (resize 224 + `preprocess_for_backbone` theo `--backbone` / `train_backbone.json`) → `hub.predict_probs` → `evaluate.predict_tflite` (rồi `_softmax_row` trên logits) hoặc `evaluate.predict_keras` (đã softmax).
6. `gr.Blocks` + `iface.launch`.

```mermaid
flowchart TB
  a0[main] --> a1["load_class_names JSON"]
  a0 --> a2["load_trilingual_sign_map"]
  a0 --> a3[build ModelHub + DemoApp]
  a0 --> a4[Gradio Blocks]
  a4 --> a5["on predict: preprocess_batch"]
  a5 --> a6["evaluate.predict_tflite or predict_keras"]
  a6 --> a7["TFLite: _softmax_row on logits; Keras: already softmax"]
```

---

## Liên kết

- [Hub kiến thức](README.md) · [03-pipeline-phases](03-pipeline-phases.md) · [04-inference-contract](04-inference-contract.md)
- Mã nguồn: [`src/`](../../src/)
