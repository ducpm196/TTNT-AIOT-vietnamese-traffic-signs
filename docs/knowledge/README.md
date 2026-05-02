# Tài liệu kiến thức (hub)

Thư mục này tách **khái niệm kỹ thuật**, **hợp đồng dữ liệu**, **quy trình từng phase** và **hợp đồng suy luận** thành các trang ngắn, dễ tra cứu. Dùng cùng [README gốc](../../README.md) (lệnh nhanh) và [Báo cáo / hướng dẫn tái hiện đầy đủ](../BAO_CAO_DO_AN_HUONG_DAN.md) (chi tiết từng bước, FAQ, phụ lục). File báo cáo cũng trỏ ngược lại [lộ trình học](00-LEARNING-PATH.md) từ phần đầu.

## Mục lục

| Tài liệu | Mục đích |
|----------|----------|
| [00-LEARNING-PATH](00-LEARNING-PATH.md) | Lộ trình đọc và thực hành: 30–60 phút → vài ngày → tuần đầu |
| [01-core-concepts](01-core-concepts.md) | PTQ, QAT, TFLite INT8, representative dataset, flatten QAT, bảng thuật ngữ |
| [02-data-contracts](02-data-contracts.md) | Cấu trúc `data/`, `classes.json`, `classes.txt` / VN / EN (map theo mã) |
| [03-pipeline-phases](03-pipeline-phases.md) | Phase 1–7: lệnh, artifact, Definition of Done, lỗi thường gặp |
| [04-inference-contract](04-inference-contract.md) | Keras vs TFLite, logits/softmax, benchmark (warmup, latency, `tracemalloc`) |
| [05-code-execution-map](05-code-execution-map.md) | Sơ đồ phụ thuộc `src/`, thứ tự gọi hàm từng script, nhánh `discover_dataset` |

Khi mô tả trong tài liệu mâu thuẫn với hành vi thực tế, **ưu tiên đối chiếu mã nguồn** trong `src/`.

## Sơ đồ phụ thuộc tài liệu

```mermaid
flowchart TB
  readme[README.md]
  bao[BAO_CAO_DO_AN_HUONG_DAN]
  lp[00-LEARNING-PATH]
  cc[01-core-concepts]
  dc[02-data-contracts]
  pp[03-pipeline-phases]
  ic[04-inference-contract]
  ce[05-code-execution-map]
  readme --> lp
  lp --> cc
  lp --> dc
  lp --> pp
  pp --> ic
  lp --> ce
  pp --> ce
  bao -.-> cc
  bao -.-> pp
```
