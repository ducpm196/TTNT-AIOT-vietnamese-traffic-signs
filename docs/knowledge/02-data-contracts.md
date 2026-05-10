# Hợp đồng dữ liệu & nhãn

Mọi script đều giả định **thư mục gốc repo** là working directory khi chạy `python src/...` (hoặc tương đương trong Docker `/app`).

## Thư mục `data/` và ảnh huấn luyện

Logic khám phá nằm trong [`data_loader.discover_dataset`](../../src/data_loader.py):

- **Chuẩn khuyến nghị:** `data/train/<class_name>/`, `data/val/<class_name>/`, tùy chọn `data/test/<class_name>/` với ảnh `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
- **Fallback:** nếu không có `data/train/`, repo **tìm** một root kiểu ImageFolder (thư mục con trực tiếp là các lớp có ảnh), ví dụ layout Kaggle lồng nhau — có cảnh báo log khi suy luận.
- **Ghi split ra đĩa (tuỳ chọn):** [`materialize_stratified_split.py`](../../src/materialize_stratified_split.py) hoặc bước đầu [`run_full_pipeline.sh`](../../scripts/run_full_pipeline.sh) tạo `data/train/`, `data/val/`, `data/test/` stratified **70/15/15** (seed 42), cùng logic với `discover_dataset` khi chưa có `val/` — giúp tái hiện và kiểm tra thư mục rõ ràng.

Biến môi trường tùy chọn:

- `DATA_ROOT` — mặc định `data`.
- `ARTIFACTS_DIR` — mặc định `artifacts`; ảnh hưởng nơi ghi `classes.json` từ `get_datasets`.

## `artifacts/classes.json`

Được **ghi / cập nhật** khi gọi `get_datasets` (train, evaluate, QAT, v.v.). Định dạng:

```json
{
  "class_indices": ["ma_lop_1", "ma_lop_2", "..."]
}
```

- `class_indices` là danh sách **tên thư mục lớp** (thứ tự = chỉ số output của softmax).
- **Bắt buộc** cho Phase 7 (`app_demo.py`): load dropdown và giải thích top-k theo **mã lớp** này.

## Ba file song ngữ: `classes.txt`, `classes_vie.txt`, `classes_en.txt`

Đặt dưới `data/` (hoặc chỉ định bằng CLI demo).

| Quy tắc | Chi tiết |
|---------|----------|
| **Số dòng** | Sau khi bỏ dòng trống, **ba file phải cùng số dòng** (`sign_labels.load_trilingual_sign_map`). |
| **Thứ tự dòng** | Dòng *i* trong `classes.txt` khớp dòng *i* trong `_vie` và `_en` — nghĩa là “một hàng = một mã biển có hai mô tả ngôn ngữ”. |
| **Map vào dự đoán** | Tra cứu theo **chuỗi mã** (ví dụ tên thư mục lớp), **không** map theo index 0..N-1 của model nếu thứ tự file txt khác thứ tự `class_indices`. |
| **Trùng mã** | Hai dòng cùng mã trong `classes.txt` → **lỗi** (duplicate keys). |

Demo Gradio: sau khi model dự đoán class index → lấy **mã** từ `class_indices[i]` → tra `sign_map[code]` → hiển thị VN/EN.

## Checklist trước khi chạy demo (Phase 7)

- [ ] `artifacts/classes.json` tồn tại (thường đã có sau `train` hoặc bất kỳ lần gọi `get_datasets` nào).
- [ ] Ít nhất một trong: `mobilenet_base.h5`, `mobilenet_ptq.tflite`, `mobilenet_qat.tflite`.
- [ ] `data/classes.txt`, `classes_vie.txt`, `classes_en.txt` tồn tại và hợp lệ.

## Đọc thêm

- [04-inference-contract](04-inference-contract.md) — cách demo gọi chung `evaluate.predict_*`.
- [Báo cáo](../BAO_CAO_DO_AN_HUONG_DAN.md) Phase 2 & Phase 7.
