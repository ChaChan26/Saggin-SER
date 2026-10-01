# 🏆 Speech Emotion Recognition - Best Model Checkpoint

This directory contains the serialized assets for the absolute best-performing Speech Emotion Recognition model checkpoint found in this workspace (**LGBM Optuna Tuned**).

## Performance Metrics (Test Set)
* **Weighted F1-Score:** `0.869979` (87.00%)
* **Cohen's Kappa:** `0.843445` (84.34%)
* **Overall Accuracy:** `0.869597` (86.96%)

### Class-Specific F1-Scores
* **Anger:** `0.93` *(Easiest to classify)*
* **Sad:** `0.87`
* **Disgust:** `0.87`
* **Fear:** `0.86`
* **Happy:** `0.86`
* **Neutral:** `0.83` *(Significantly improved from deep learning MLP baseline of 0.76)*

---

## File Contents
1. `ser_optuna_lightgbm.joblib`: Serialized LightGBM classifier checkpoint (Tier 1 fast tree model).
2. `ser_optuna_imputer.joblib`: SimpleImputer (strategy="median") fitted on 48 features.
3. `ser_optuna_scaler.joblib`: StandardScaler fitted on 48 features of the training set.
4. `ser_optuna_encoder.joblib`: LabelEncoder mapping string categories back to indices.
5. `ser_optuna_temperature_scaler.joblib`: TemperatureScaler probability calibrator parameter ($T = 1.1515$).
6. `cascade_thresholds.json`: Multi-criteria routing policy configuration (per-class thresholds, margin, entropy, emotion2vec metadata).
7. `emotion2vec_ser_quantized.onnx`: Dynamic INT8 Quantized ONNX emotion2vec+ foundation model (Tier 2 primary).
8. `emotion2vec_ser_fp32.onnx`: Full-precision ONNX emotion2vec+ graph.
9. `wav2vec2_ser_quantized.onnx`: Dynamic INT8 Quantized ONNX Wav2Vec2 model graph (Tier 2 fallback).
10. `wav2vec2_ser_fp32.onnx`: Full-precision ONNX transformer fallback graph.
11. `wav2vec2_ser_finetuned/`: PyTorch fine-tuned Wav2Vec2 transformer checkpoint weights directory.

---

## How to Load and Predict (Production Cascade API)

```python
from src.predict_audio import SERAudioPredictor

# Initialize two-tier cascade predictor
predictor = SERAudioPredictor()

# Option A: Predict from raw audio file (.wav, .mp3, .flac)
result = predictor.predict_audio("sample_audio/sample_speech_tone.wav")
print(f"Predicted Emotion: {result['predicted_label']} ({result['confidence']*100:.1f}%)")
print(f"Active Tier: {result['tier_evaluated']}, Latency: {result['total_latency_ms']:.1f}ms")

# Option B: Predict directly from 48-feature acoustic vector
import numpy as np
dummy_features = np.random.randn(1, 48)
feat_result = predictor.predict_features(dummy_features)
print(f"Feature Prediction: {feat_result['predicted_label']}")
```
