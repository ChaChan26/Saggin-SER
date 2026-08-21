# [ARCHIVED] Confidence-Routed Hybrid Pipeline Walkthrough

> [!NOTE]
> This document is archived for historical reference. The fallback ensemble described here was replaced in commit `93b321a` (2026-07-11) by standalone Optuna-tuned LightGBM, and further evolved into the Two-Tier Cascade (LightGBM + Quantized ONNX Wav2Vec2) in August 2026.

## What was Changed (Historical)

1. **`src/predict_latency_optimized.py`**:
   - Completed `Layer 3` fallback logic loading `ExtraTrees` meta-model with parallel base models (XGBoost, CatBoost, Random Forest, PyTorch MLP).
   - Resolved dimensionality bug on single sample predictions.

2. **`src/evaluate_latency_hybrid.py`**:
   - Test harness evaluating confidence thresholds on 80/20 test split.
