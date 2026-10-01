# Latency Evaluation & SLA Benchmark Guide

## Two-Tier Cascade Inference Architecture

Saggin-SER employs a two-tier inference routing strategy designed to balance sub-millisecond throughput with high-accuracy transformer fallbacks:

```
                          ┌───────────────────────────┐
                          │    Incoming Audio Signal  │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │  DSP Feature Extractor    │
                          │     (48 Acoustic Feats)   │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │  Tier 1: Optuna LightGBM  │
                          │   (<2 ms, 87.0% F1)       │
                          └─────────────┬─────────────┘
                                        │
                        Confidence >= 0.85?
                                       / \
                                 YES  /   \  NO
                                     /     \
                                    ▼       ▼
                       ┌────────────────┐  ┌───────────────────────────┐
                       │ Return Tier 1  │  │  Tier 2: Quantized ONNX   │
                       │ Prediction     │  │  Wav2Vec2 (~35-45 ms)     │
                       └────────────────┘  └─────────────┬─────────────┘
                                                         │
                                                         ▼
                                           ┌───────────────────────────┐
                                           │ Return Tier 2 Prediction  │
                                           └───────────────────────────┘
```

## Latency SLAs

| Pipeline Tier | Model / Engine | Latency SLA | Target Use Case |
| :--- | :--- | :---: | :--- |
| **Tier 1 (Cached)** | Numerical Cache ($O(1)$) | **< 0.1 ms** | Exact/quantized feature duplicates |
| **Tier 1 (Direct)** | Standalone Optuna LightGBM | **< 2.0 ms** | High-confidence clear audio |
| **DSP Feature Extraction** | 48/62 Acoustic Descriptors | **10–15 ms** | Raw waveform ingestion & temporal profiling |
| **Tier 2 (Cascade)** | ONNX INT8 Quantized emotion2vec+ | **~35–110 ms** | Ambiguous/noisy audio (confidence < 0.85, entropy > 1.25) |

## Running Benchmarks

### 1. Tabular Latency & Cache Evaluation
```bash
py src/evaluate_latency_hybrid.py
```

### 2. Full Pipeline Robustness & Concurrency Stress Test
```bash
py -m pytest tests/test_inference_robustness.py -v
```

### 3. Cascade SLA Unit Tests
```bash
py -m pytest tests/test_ssl_cascade_pipeline.py -v
```
