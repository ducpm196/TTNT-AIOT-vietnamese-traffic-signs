# Khái niệm cốt lõi

Tài liệu này gom **ý tưởng kỹ thuật** dùng xuyên suốt đồ án. Chi tiết lệnh và phase nằm ở [03-pipeline-phases](03-pipeline-phases.md).

## Bảng thuật ngữ

| Thuật ngữ | Ý nghĩa trong repo này |
|-----------|------------------------|
| **Baseline** | Mô hình Keras MobileNet + đầu `Dense` softmax, huấn luyện float32, lưu `artifacts/mobilenet_base.h5`. |
| **PTQ** (Post-Training Quantization) | Lượng tử hóa **sau** khi đã train: converter TFLite dùng **representative dataset** để hiệu chỉnh INT8. Script: [`quantize_ptq.py`](../../src/quantize_ptq.py). |
| **QAT** (Quantization-Aware Training) | Fine-tune với lớp fake-quant (mô hình “thấy” sai số lượng tử), rồi export TFLite INT8. Script: [`quantize_qat.py`](../../src/quantize_qat.py). |
| **TFLite** | Định dạng `.tflite` tối ưu cho edge/mobile; interpreter CPU trong `evaluate` / demo. |
| **INT8 I/O** | Đầu vào/ra inference là int8; trong code NumPy vẫn **quantize/dequantize** để khớp converter (`round` + clip đầu vào; đầu ra đưa về float **logits** trước softmax — xem [04-inference-contract](04-inference-contract.md)). |
| **Representative dataset** | Chuỗi batch ảnh **đã preprocess giống train/val** (MobileNet `preprocess_input`, ~[-1, 1]) đưa cho TFLite Converter khi calibrate INT8. Hàm: `representative_dataset_from_val` trong [`data_loader.py`](../../src/data_loader.py). |
| **`class_indices`** | Danh sách **tên thư mục lớp** (mã biển), thứ tự khớp output softmax — lưu trong `artifacts/classes.json` khi gọi `get_datasets`. |
| **Map nhãn hiển thị** | Ba file `data/classes*.txt` map **mã chuỗi** → (VN, EN); **không** map theo index lớp 0..N-1. Xem [02-data-contracts](02-data-contracts.md). |

## PTQ vs QAT (chọn hướng hiểu)

| | PTQ | QAT |
|---|-----|-----|
| **Khi dùng** | Cần nhanh, ít train thêm | Cần giữ accuracy gần baseline sau khi nén INT8 |
| **Chi phí** | Chủ yếu convert + vài trăm ảnh calibration | Thêm vài epoch fine-tune + convert |
| **File ra** | `artifacts/mobilenet_ptq.tflite` | `artifacts/mobilenet_qat.tflite` |
| **Tham khảo code** | `TFLiteConverter.from_keras_model` + `representative_dataset` | `tfmot.quantization.keras.quantize_model` → `fit` → `strip_quantization` (nếu API có) → convert |

Cả hai đều dùng `TFLITE_BUILTINS_INT8`, `inference_input_type` / `inference_output_type` = int8 trong converter (xem `quantize_ptq.py` / `quantize_qat.py`).

## Preprocess MobileNet (hợp đồng sống còn)

- Kích thước: **224×224**, 3 kênh RGB.
- Chuẩn hóa: `tensorflow.keras.applications.mobilenet.preprocess_input` → giá trị float xấp xỉ **[-1, 1]**.
- **Train, val, test, representative dataset, benchmark, Gradio** đều phải **cùng một pipeline preprocess** với bài toán của bạn. Nếu chỉ một chỗ khác (ví dụ ảnh [0,1] thay vì preprocess MobileNet), accuracy TFLite có thể giảm mạnh **không phải do lượng tử** mà do **sai tiền xử lý**.

## Vì sao QAT cần “flatten” backbone?

`tensorflow_model_optimization.quantization.keras.quantize_model` **không bọc được** mô hình Keras lồng `MobileNet` dạng nested `Model`. Hàm [`flatten_trained_classifier_for_qat`](../../src/model.py) rebuild backbone thành một graph phẳng (primitive layers), copy trọng số, rồi mới `quantize_model`.

## Đọc thêm

- [03-pipeline-phases](03-pipeline-phases.md) — thứ tự chạy và artifact.
- [Báo cáo](../BAO_CAO_DO_AN_HUONG_DAN.md) mục 0 — giới thiệu & thuật ngữ mở rộng.
