# Evaluation report

- **Generated (UTC):** 2026-05-10T09:24:56.375189+00:00
- **DATA_ROOT:** `data`
- **Backbone (preprocess):** `mobilenet_v1`
- **num_classes:** 39
- **Benchmark images:** 792
- **Warmup (per model):** 10
- **CSV:** `/home/ducpm/projects/vietnamese-traffic-signs/artifacts/benchmark_results.csv`

## Metrics

```
     Model  Accuracy  F1_macro  F1_weighted  Latency_ms   RAM_MB  Model_Size_MB
   Base_H5  0.973485  0.970227     0.973064  269.764470 0.601797      12.945641
PTQ_TFLite  0.925505  0.893139     0.924691   24.505718 1.293375       3.391869
QAT_TFLite  0.965909  0.960968     0.965756   21.647574 1.293378       3.390770
```

## Notes

- **F1_macro / F1_weighted** are NaN when labels and predictions together span fewer than two classes.
- **Latency_ms** and **RAM_MB** are averaged only over images **after** warmup.
