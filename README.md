# Speech Emotion Recognition (SER) Pipeline

This project builds a robust **Speech Emotion Recognition (SER)** machine learning pipeline to classify 6 distinct emotion classes (*anger, disgust, fear, happy, neutral, sad*) using pre-extracted tabular acoustic features.

---

## 📂 Project Structure

```
Speech-Emotion-Recognition/
│
├── app.py                        # 🌐 FastAPI + Gradio web application
├── Dockerfile                    # 🐳 Docker container build
├── .dockerignore                 # Docker build exclusions
│
├── dataset/
│   └── all_emotions.csv          # Feature dataset (54,485 audio samples)
│
├── src/                          # Core source code
│   ├── predict_audio.py          # End-to-end audio → emotion prediction engine
│   ├── extract_audio_features.py # 48-feature acoustic DSP extraction
│   ├── predict_latency_optimized.py # Sub-millisecond cached inference
│   ├── train_lightgbm.py         # Standalone LightGBM training script
│   └── review_models.py          # Systematic model evaluation script
│
├── best_model/                   # 🏆 Production model checkpoint (LGBM Optuna Tuned)
│   ├── README.md                 # Model card with metrics and usage
│   ├── ser_optuna_lightgbm.joblib
│   ├── ser_optuna_imputer.joblib
│   ├── ser_optuna_scaler.joblib
│   └── ser_optuna_encoder.joblib
│
├── tests/                        # Pytest test suite
│   └── test_audio_pipeline.py    # Feature extraction, prediction, and API tests
│
├── figures/                      # Generated performance plots
├── notebooks/                    # Interactive Jupyter Notebooks
├── models/                       # All serialized model checkpoints
├── archive/                      # Historical and legacy files
│
├── requirements.txt              # Full dev dependencies
├── requirements-prod.txt         # Minimal production dependencies
├── best_params.json              # Hyperparameter configurations
├── DESIGN.md                     # Visual design system tokens
├── DEVLOG.md                     # Development journal
└── .gitignore
```

---

## 📊 Dataset & Feature Selection

The dataset contains **54,485 cleaned audio samples** mapped to 6 emotions. The baseline features consist of **48 acoustic descriptors** extracted from raw audio signals, including pitch/fundamental frequency (F0), zero-crossing rate (ZCR), energy, spectral centroid, spectral flux, and MFCCs (Mel-Frequency Cepstral Coefficients).

### Feature Selection
To optimize training speed and prevent overfitting, we ran a feature importance analysis using the Random Forest classifier. All features with importance scores lower than `ZCR_mean` (`0.014965`) were pruned.

This reduced the feature count from **48** to **26 highly-informative features**:
*   **Pitch/F0:** `F0_mean`, `F0_std`, `F0_range`
*   **Energy:** `Energy_ mean`, `Energy_ std`
*   **Zero Crossing Rate (ZCR):** `ZCR_mean`, `ZCR_std`
*   **Spectral Descriptors:** `Spectral_centroid_mean`, `Spectral_centroid_std`, `Spectral_flux_mean`
*   **Mel-Frequency Cepstral Coefficients (MFCCs):** 
    *   *Means:* `MFCC_C0_mean`, `MFCC_C1_mean`, `MFCC_C2_mean`, `MFCC_C3_mean`, `MFCC_C5_mean`, `MFCC_C7_mean`, `MFCC_C10_mean`
    *   *Stds:* `MFCC_C0_std`, `MFCC_C1_std`, `MFCC_C2_std`, `MFCC_C3_std`, `MFCC_C5_std`, `MFCC_C7_std`
    *   *Deltas (Stds):* `Delta_MFCC_C0_std`, `Delta_MFCC_C2_std`, `Delta_MFCC_C3_std`

---

## 📈 Model Performance & Project Progress

The project progressed from single baseline models to a highly optimized **Stacking Ensemble** combining **XGBoost**, **LightGBM**, **CatBoost**, **MLP**, and **Random Forest** using an **Extra Trees meta-classifier** and **Powell-based decision threshold optimization**. Ultimately, a standalone **Optuna-tuned LightGBM** trained on all 48 features surpassed the ensemble by +6.3 F1 points:

### Stacking Ensemble Setup (Ultimate Configuration)
* **Base Models Stacked**: XGBoost, LightGBM, CatBoost, MLP Classifier, Random Forest Classifier.
* **CV Configuration**: 10-Fold Stratified Cross Validation.
* **Meta-Classifier**: Optimized Extra Trees.
* **Decision Optimization**: Scipy Powell optimizer to calibrate class-specific prediction boundaries.

### Comparative Performance (Test Set)
| Model | Weighted F1 | Cohen's Kappa | Split | Status |
| :--- | :---: | :---: | :---: | :--- |
| **LGBM Standalone (Optimized)** | **0.8813** | **0.8572** | 90/10 | **Best Performer** |
| **Stacking Ensemble (Optimized)** | 0.8715 | 0.8453 | 80/20 | Tuned Ensemble |
| **Stacking Ensemble (Standard)** | 0.8709 | 0.8444 | 80/20 | Ensemble Baseline |
| **LGBM Optuna Tuned** | 0.8700 | 0.8434 | 80/20 | Standalone Baseline (80/20) |
| **Stack Base - LightGBM** | 0.8677 | 0.8407 | 80/20 | Base Model |
| **Stack Base - XGBoost** | 0.8632 | 0.8353 | 80/20 | Base Model |
| **Stack Base - CatBoost** | 0.8317 | 0.7972 | 80/20 | Base Model |
| **Stack Base - MLP (sklearn)** | 0.8235 | 0.7876 | 80/20 | Base Model |
| **PyTorch MLP Baseline** | 0.7787 | 0.7331 | 70/15/15 | Deep Learning Baseline |
| **Stack Base - Random Forest** | 0.7620 | 0.7122 | 80/20 | Base Model |

### Class Breakdown (LGBM Optuna Tuned F1-Scores)
* **Anger:** `0.93` *(Easiest to classify)*
* **Sad:** `0.87`
* **Disgust:** `0.87`
* **Fear:** `0.86`
* **Happy:** `0.86`
* **Neutral:** `0.83` *(Significantly improved from deep learning baseline of 0.76)*

---

## 🚀 Quick Start

### Option 1: Docker (Recommended for Deployment)

```bash
# Build the container
docker build -t saggin-ser .

# Run the app
docker run -p 7860:7860 saggin-ser
```

Open **http://localhost:7860** to access the web UI.

### Option 2: Local Development

```bash
# Install all dependencies (training + serving)
pip install -r requirements.txt

# Start the web app
uvicorn app:app --host 0.0.0.0 --port 7860 --reload
```

### Option 3: Production Serving Only

```bash
# Install minimal serving dependencies
pip install -r requirements-prod.txt

# Start the web app
uvicorn app:app --host 0.0.0.0 --port 7860
```

---

## 🌐 Web Application & API

The app provides both a **Gradio web UI** and **REST API endpoints**:

### Web UI
- **URL:** `http://localhost:7860`
- Record from microphone or upload `.wav`, `.mp3`, `.flac` audio files
- Real-time emotion classification with probability breakdown
- Latency metrics (DSP, inference, total)

### REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check — model status, uptime, class list |
| `GET` | `/api/model-info` | Model metadata, metrics, preprocessing pipeline |
| `POST` | `/api/predict/audio` | Upload audio file → emotion prediction |
| `POST` | `/api/predict/features` | Submit 48-feature JSON array → emotion prediction |

#### Example: Predict from Audio File
```bash
curl -X POST http://localhost:7860/api/predict/audio \
  -F "file=@speech_sample.wav"
```

#### Example: Predict from Feature Vector
```bash
curl -X POST http://localhost:7860/api/predict/features \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, 0.2, 0.3, ...]}'  # 48 floats
```

#### Example Response
```json
{
  "predicted_label": "happy",
  "confidence": 0.873,
  "probabilities": {
    "anger": 0.02, "disgust": 0.01, "fear": 0.03,
    "happy": 0.873, "neutral": 0.04, "sad": 0.007
  },
  "latency_ms": 1.23,
  "dsp_latency_ms": 45.6,
  "total_latency_ms": 46.8
}
```

---

## 🧪 Training & Evaluation

1. **Train the Production Model via CLI:**
   ```bash
   py src/train_lightgbm.py
   ```

2. **Explore & Run Jupyter Notebooks:**
   ```bash
   jupyter notebook notebooks/train_lightgbm.ipynb
   ```

3. **Evaluate Saved Models:**
   ```bash
   py src/review_models.py
   ```

4. **Run Tests:**
   ```bash
   python -m pytest tests/ -v
   ```

