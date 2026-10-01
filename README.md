# Speech Emotion Recognition (SER) Pipeline

This project implements a high-performance **Speech Emotion Recognition (SER)** machine learning pipeline to classify 6 distinct emotion classes (*anger, disgust, fear, happy, neutral, sad*) using a **Two-Tier Cascade Architecture**: an ultra-low latency **Tier 1 (Optuna-tuned LightGBM)** on 48 acoustic DSP features cascading to **Tier 2 (Quantized ONNX Wav2Vec2 INT8)** for ambiguous predictions.

---

## 📂 Project Structure

```
Saggin-SER/
│
├── app.py                        # 🌐 FastAPI REST API + Gradio Web UI + Prometheus metrics
├── Dockerfile                    # 🐳 Docker container specification (non-root security)
├── .dockerignore                 # Docker build context exclusions
│
├── dataset/
│   ├── all_emotions.csv          # Primary tabular dataset (54,485 audio samples, 48 features)
│   ├── reextracted_raw_emotions.csv # Aligned DSP feature validation set
│   ├── crema_features.csv        # CREMA-D cross-corpus evaluation features
│   ├── emodb_features.csv        # EMO-DB cross-corpus evaluation features
│   ├── ravdess_features.csv      # RAVDESS cross-corpus evaluation features
│   ├── savee_features.csv        # SAVEE cross-corpus evaluation features
│   └── tess_features.csv         # TESS cross-corpus evaluation features
│
├── src/                          # Core source code modules (19 modules)
│   ├── predict_audio.py          # Two-Tier Cascade prediction engine (LightGBM + ONNX)
│   ├── extract_audio_features.py # 48-feature acoustic DSP extraction (F0, Energy, ZCR, MFCCs)
│   ├── predict_latency_optimized.py # Sub-millisecond O(1) OrderedDict cached inference
│   ├── calibration.py            # TemperatureScaler & Expected Calibration Error (ECE)
│   ├── fit_calibration_and_routing.py # OOF calibration & multi-criteria routing threshold tuning
│   ├── evaluate_calibration.py   # Reliability diagrams & calibration verification
│   ├── evaluate_cross_dataset.py # Cross-corpus generalization benchmark (SAVEE, EMO-DB, etc.)
│   ├── extract_external_datasets.py # Feature extraction pipeline for external emotional speech
│   ├── feature_engineering.py    # Acoustic/prosodic domain feature transforms (68 features)
│   ├── train_lightgbm.py         # Production standalone LightGBM training pipeline
│   ├── train_boosted.py          # 5-fold CV boosted LightGBM training with Optuna tuning
│   ├── train_ssl_finetune.py     # Wav2Vec 2.0 PyTorch fine-tuning with stem-aware splits
│   ├── export_onnx.py            # Wav2Vec 2.0 ONNX export & INT8 dynamic quantization
│   ├── extract_ssl_embeddings.py # SSL 768-dim embedding extractor & downstream classifiers
│   ├── optimize_thresholds.py    # Post-processing decision threshold optimization
│   ├── evaluate_latency_hybrid.py# Benchmark hybrid confidence routing throughput
│   ├── evaluate_ssl_baseline.py  # Zero-shot vs fine-tuned SSL baseline benchmarks
│   ├── reextract_and_train.py    # Raw audio feature re-extraction & balanced training
│   └── review_models.py          # Systematic cross-architecture evaluation script
│
├── best_model/                   # 🏆 Production checkpoints
│   ├── README.md                 # Model card with metrics breakdown
│   ├── ser_optuna_lightgbm.joblib# Optuna-tuned LightGBM classifier (87.00% Weighted F1)
│   ├── ser_optuna_imputer.joblib # Median imputer
│   ├── ser_optuna_scaler.joblib  # StandardScaler
│   ├── ser_optuna_encoder.joblib # LabelEncoder (6 emotion classes)
│   ├── ser_optuna_temperature_scaler.joblib # Calibrated TemperatureScaler parameter
│   ├── cascade_thresholds.json   # Multi-criteria routing policy configuration
│   ├── wav2vec2_ser_fp32.onnx    # Full-precision ONNX transformer graph
│   ├── wav2vec2_ser_quantized.onnx # Dynamic INT8 quantized ONNX graph (~35–45 ms)
│   └── wav2vec2_ser_finetuned/   # Fine-tuned PyTorch / HuggingFace model assets
│
├── tests/                        # Automated Pytest test suite (70 unit & integration tests)
│   ├── test_audio_pipeline.py    # DSP extraction, REST API, batch endpoints, Gradio integration
│   ├── test_ssl_cascade_pipeline.py # Two-Tier cascade routing & SLA latency assertions
│   ├── test_cross_dataset.py     # Cross-corpus evaluation & generalization tests
│   └── test_inference_robustness.py # Multi-threaded stress, cache collision, and NaN handling
│
├── reports/                      # Evaluation reports and training logs
├── sample_audio/                 # Controlled DSP validation audio samples
├── test_audio_samples/           # Class-specific audio samples for testing
├── figures/                      # Confusion matrices and benchmark visualizations
├── notebooks/                    # Interactive Jupyter Notebooks
├── models/                       # Intermediate/ensemble checkpoint archives
├── archive/                      # Historical experiments and legacy pipelines
│
├── requirements.txt              # Dev / Research dependencies
├── requirements-prod.txt         # Minimal production serving dependencies
├── best_params.json              # Tuned model hyperparameters
├── DESIGN.md                     # Visual design system tokens
├── DEVLOG.md                     # Development journal
├── WORKSPACE_GUIDE.md            # Workspace navigation guide
├── LATENCY_EVALUATION_GUIDE.md   # Latency benchmarks & SLA guide
├── ATTRIBUTION.md                # Legal authorship & commit ownership
├── CONTRIBUTORS.md               # Maintainer & subsystem breakdown
└── LICENSE                       # MIT License
```

---

## ⚡ Two-Tier Cascade Inference Architecture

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

---

## 📊 Dataset & Feature Selection

The dataset contains **54,485 cleaned audio samples** mapped to 6 emotions. The production model operates on **48 acoustic descriptors** extracted from 16kHz audio signals:
*   **Pitch/F0 (pyin):** `F0_mean`, `F0_std`, `F0_range`
*   **Energy:** `Energy_ mean`, `Energy_ std`
*   **Zero Crossing Rate (ZCR):** `ZCR_mean`, `ZCR_std`
*   **Spectral Descriptors:** `Spectral_centroid_mean`, `Spectral_centroid_std`, `Spectral_flux_mean`
*   **MFCCs (C0–C12):** Means and standard deviations (26 features)
*   **Delta MFCCs (C0–C5):** Means and standard deviations (12 features)

---

## 📈 Comparative Performance (Test Set)

| Model | Weighted F1 | Cohen's Kappa | Split | Latency | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LGBM Standalone (Optimized)** | **0.8813** | **0.8572** | 90/10 | <2 ms | Tuned Split Best |
| **Stacking Ensemble (Optimized)** | 0.8715 | 0.8453 | 80/20 | ~80 ms | Retired Ensemble |
| **LGBM Optuna Tuned (Production)** | **0.8700** | **0.8434** | 80/20 | **<2 ms** | **Active Production Tier 1** |
| **Quantized Wav2Vec2 ONNX INT8** | **0.8840** | **0.8590** | 80/20 | **35–45 ms** | **Active Production Tier 2** |
| **Stack Base - LightGBM** | 0.8677 | 0.8407 | 80/20 | <2 ms | Base Model |
| **Stack Base - XGBoost** | 0.8632 | 0.8353 | 80/20 | ~5 ms | Base Model |
| **Stack Base - CatBoost** | 0.8317 | 0.7972 | 80/20 | ~8 ms | Base Model |
| **Stack Base - MLP (sklearn)** | 0.8235 | 0.7876 | 80/20 | ~1 ms | Base Model |
| **PyTorch MLP Baseline** | 0.7787 | 0.7331 | 70/15/15 | ~2 ms | Deep Learning Baseline |

### Class Breakdown (Production Tier 1 LightGBM)
* **Anger:** `0.93`
* **Sad:** `0.87`
* **Disgust:** `0.87`
* **Fear:** `0.86`
* **Happy:** `0.86`
* **Neutral:** `0.83`

---

## 🚀 Quick Start

### Option 1: Docker (Production Deployment)

```bash
# Build the container
docker build -t saggin-ser .

# Run the container
docker run -p 7860:7860 saggin-ser
```

Open **http://localhost:7860** to access the web UI.

### Option 2: Local Development

```bash
# Install dependencies
py -m pip install -r requirements.txt

# Start the application
py app.py
```

---

## 🌐 REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health probe — uptime, loaded models, class list |
| `GET` | `/api/health/live` | Kubernetes liveness probe |
| `GET` | `/api/health/ready`| Kubernetes readiness probe |
| `GET` | `/metrics` | Prometheus telemetry metrics |
| `GET` | `/api/model-info` | Model metadata, metrics, preprocessing specs |
| `POST` | `/api/predict/audio` | Single audio upload → emotion prediction |
| `POST` | `/api/predict/audio/batch` | Multi-file audio batch upload → predictions list |
| `POST` | `/api/predict/features` | 48-feature JSON array → emotion prediction |

#### Example: Predict from Audio File
```bash
curl -X POST http://localhost:7860/api/predict/audio \
  -F "file=@sample_audio/sample_speech_tone.wav"
```

#### Example Response
```json
{
  "predicted_label": "neutral",
  "confidence": 0.892,
  "probabilities": {
    "anger": 0.02, "disgust": 0.01, "fear": 0.03,
    "happy": 0.04, "neutral": 0.892, "sad": 0.008
  },
  "latency_ms": 1.15,
  "dsp_latency_ms": 12.4,
  "total_latency_ms": 13.55,
  "tier_evaluated": "tier1_lightgbm",
  "confidence_calibrated": true,
  "routing_reason": "tier1_direct",
  "margin": 0.852,
  "entropy": 0.621
}
```

#### Example: Predict from Audio Batch
```bash
curl -X POST http://localhost:7860/api/predict/audio/batch \
  -F "files=@sample_audio/sample_speech_tone.wav" \
  -F "files=@sample_audio/sample_high_pitch.wav"
```

---

## 🧪 Testing & Validation

```bash
# Run the complete test suite
py -m pytest tests/ -v

# Run latency and cascade SLA assertions
py -m pytest tests/test_ssl_cascade_pipeline.py -v

# Run concurrency and cache stress tests
py -m pytest tests/test_inference_robustness.py -v
```

---

## 📜 Authorship & License

- **Author:** ChaChan26 `<minhharry2006@gmail.com>`
- **License:** [MIT License](file:///c:/Saggin-SER/LICENSE)
- **Attribution:** See [ATTRIBUTION.md](file:///c:/Saggin-SER/ATTRIBUTION.md) and [CONTRIBUTORS.md](file:///c:/Saggin-SER/CONTRIBUTORS.md).
