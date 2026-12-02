# Deployment benchmark (CPU, batch 1)

torch threads: 2 · test steps: 447

| backend | p50 ms | p95 ms | size MB | test step acc | argmax agreement vs torch |
|---|---|---|---|---|---|
| torch | 2.16 | 3.09 | 8.1 | 66.4% | 100.0% |
| onnx_fp32 | 0.93 | 1.52 | 8.0 | 66.4% | 100.0% |
| onnx_int8 | 0.51 | 0.79 | 2.1 | 67.1% | 98.2% |

Latency covers the policy forward pass only (features already encoded). Encoder cost is reported separately by the API (`latency_ms.encode`).
