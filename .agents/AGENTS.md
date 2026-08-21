# Workspace Guidelines: Speech Emotion Recognition (SER) Pipeline

## Project Workflow Reference

### 1. Data Structure
* Raw Dataset: [dataset/all_emotions.csv](file:///c:/Saggin-SER/dataset/all_emotions.csv) (54,485 samples, 48 features).

### 2. Best Model Checkpoints & Preprocessing
* Folder: [best_model/](file:///c:/Saggin-SER/best_model)
* Primary Tier 1 Model: **LGBM Optuna Tuned** (`ser_optuna_lightgbm.joblib`, 87.00% Weighted F1, 84.34% Cohen Kappa, <2 ms latency).
* Secondary Tier 2 Model: **Quantized Wav2Vec2 ONNX INT8** (`wav2vec2_ser_quantized.onnx`, ~35–45 ms latency).
* Preprocessing: `SimpleImputer(strategy="median")` → **StandardScaler** → `LabelEncoder` (on 48 acoustic features).
* Split: Stratified **80/20 split** (`test_size=0.20`, `random_state=42`).

### 3. Hyperparameter Configuration
* Parameters for the model are configured in root [best_params.json](file:///c:/Saggin-SER/best_params.json) and archived in [archive/best_lightgbm_params.json](file:///c:/Saggin-SER/archive/best_lightgbm_params.json).

### 4. Active Scripts & Serving Components
* Web Application & Serving: [app.py](file:///c:/Saggin-SER/app.py) (FastAPI REST API + Gradio UI + Prometheus telemetry).
* Two-Tier Inference Engine: [src/predict_audio.py](file:///c:/Saggin-SER/src/predict_audio.py).
* DSP Feature Extraction: [src/extract_audio_features.py](file:///c:/Saggin-SER/src/extract_audio_features.py).
* Training Pipeline: [src/train_lightgbm.py](file:///c:/Saggin-SER/src/train_lightgbm.py) & [notebooks/train_lightgbm.ipynb](file:///c:/Saggin-SER/notebooks/train_lightgbm.ipynb).
* Evaluation script: [src/review_models.py](file:///c:/Saggin-SER/src/review_models.py).

### 5. Running and Testing the Pipeline
* To start the web server: `py app.py` (or Docker: `docker build -t saggin-ser . && docker run -p 7860:7860 saggin-ser`).
* To run automated tests: `py -m pytest tests/ -v`.
* To retrain the best model (87%): `py src/train_lightgbm.py`.
* To evaluate checkpoints: `py src/review_models.py`.

## Latency Optimization Guidelines
1. **Numerical Feature Caching:** The inference wrapper uses an $O(1)$ `OrderedDict`-based cache with rounded feature tuples. NaN values are mapped to a `'NaN'` string sentinel to prevent key collisions with valid `0.0` measurements.
2. **Two-Tier Cascade Routing:** Fast Tier 1 LightGBM serves high-confidence predictions (<2 ms). Predictions below confidence threshold (0.85) optionally cascade to Tier 2 Quantized ONNX Wav2Vec2.
3. **Single-Model Inference:** Standalone Optuna-tuned LightGBM has replaced legacy fallback ensembles. Do not re-introduce concurrent base model execution unless accuracy gain exceeds +1% F1.

## Development Log Rule
* **DEVLOG.md:** A persistent development journal exists at [DEVLOG.md](file:///c:/Saggin-SER/DEVLOG.md).
* **Rule:** At the end of every coding session that produces a Git commit, append a new entry to `DEVLOG.md` above the `<!-- NEXT ENTRY GOES HERE -->` marker. Use the format: `## [YYYY-MM-DD] — commit hash — One-line summary`, followed by a brief description of what changed and why.
