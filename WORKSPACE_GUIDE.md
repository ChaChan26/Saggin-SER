# Speech Emotion Recognition Workspace Guide

This guide documents the directory structure and the status of all files in this repository. All historical, legacy, or experimental files have been separated into the `archive/` folder to keep the workspace clean.

---

## 🟢 Active & Production-Ready Files

These files represent the current optimized machine learning pipeline, web application, and deployment infrastructure.

| File / Folder Path | Type | Status | Description |
| :--- | :---: | :---: | :--- |
| 📄 **`app.py`** | Python Script | **Active (Deploy)** | FastAPI REST API + Gradio web UI. Serves SER predictions via HTTP endpoints and an interactive audio recording/upload interface. |
| 📄 **`Dockerfile`** | Docker | **Active (Deploy)** | Multi-stage Docker container build using `python:3.11-slim` with `libsndfile1`, `ffmpeg`, `OMP_NUM_THREADS=1`. |
| 📄 **`.dockerignore`** | Config | **Active (Deploy)** | Excludes training, research, and documentation files from the Docker image. |
| 📄 **`DESIGN.md`** | Design Spec | **Active** | Visual design system tokens (dark mode palette, Inter/JetBrains Mono typography, emotion color codes). |
| 📁 **`src/`** | Directory | **Active** | Core source code directory. |
| ├── **`predict_audio.py`** | Python Script | **Active (Deploy)** | End-to-end audio → emotion prediction engine using `SERAudioPredictor` class. |
| ├── **`extract_audio_features.py`** | Python Script | **Active (Deploy)** | DSP feature extraction (48 acoustic descriptors) from audio files/arrays. |
| ├── **`predict_latency_optimized.py`** | Python Script | **Active** | Sub-millisecond cached inference with `FeatureCache` and `LatencyOptimizedInference`. |
| ├── **`train_lightgbm.py`** | Python Script | **Active (Trained)** | Optuna Tuned LightGBM training on 80/20 stratified split. |
| ├── **`review_models.py`** | Python Script | **Active** | Systematic evaluation of all serialized model checkpoints. |
| 📁 **`notebooks/`** | Directory | **Active** | Interactive Jupyter notebooks for model training. |
| ├── **`train_lightgbm.ipynb`** | Notebook | **Active (Trained)** | Interactive LightGBM pipeline with inline plots. |
| ├── **`train_stacking_ensemble.ipynb`** | Notebook | **Active (Trained)** | Stacking Ensemble training notebook. |
| 📁 **`best_model/`** | Directory | **Active (Deploy)** | Serialized production model assets (LGBM Optuna Tuned on 80/20 split). |
| ├── `ser_optuna_lightgbm.joblib` | Binary Asset | **Trained** | LightGBM classifier checkpoint. |
| ├── `ser_optuna_imputer.joblib` | Binary Asset | **Fitted** | Median feature imputer. |
| ├── `ser_optuna_scaler.joblib` | Binary Asset | **Fitted** | Standard scaler. |
| ├── `ser_optuna_encoder.joblib` | Binary Asset | **Fitted** | Target label encoder. |
| 📁 **`tests/`** | Directory | **Active** | Pytest test suite for feature extraction, prediction, and API endpoints. |
| ├── **`test_audio_pipeline.py`** | Python Script | **Active** | 20 unit/integration tests covering DSP, predictor, and FastAPI endpoints. |
| 📁 **`models/`** | Directory | **Active (Output)** | Serialized pipeline artifacts for other standalone and ensemble models. |
| 📁 **`figures/`** | Directory | **Active (Output)** | Output visualizations (confusion matrices, F1 bar charts, comparisons). |
| 📄 **`best_params.json`** | JSON File | **Active (Config)** | Optimal hyperparameters for LightGBM, XGBoost, and CatBoost. |
| 📁 `dataset/` | Directory | **Active (Data)** | Contains raw dataset `all_emotions.csv` with 48 acoustic features. |
| 📄 `requirements.txt` | Config File | **Active** | Full Python dependencies (training + serving). |
| 📄 `requirements-prod.txt` | Config File | **Active (Deploy)** | Minimal production dependencies for serving only. |

---

## 🔴 Obsolete & Legacy Files (Archived)
These files are kept for historical reference but are **no longer used** in production. They have been moved to the `archive/` folder.

| File / Folder Path | Type | Status | Original Purpose / Why it is Obsolete |
| :--- | :---: | :---: | :--- |
| 📁 **`archive/notebooks/`** | Directory | **Obsolete** | Old experiment notebooks. |
| ├── `train_stacking_ensemble.ipynb` | Notebook | **Obsolete** | Notebook version of the complex 10-fold Stacking Ensemble model. |
| ├── `train_final_ensemble.ipynb` | Notebook | **Obsolete** | Weighted voting ensemble model baseline. |
| ├── `production_ensemble_pipeline.ipynb` | Notebook | **Obsolete** | Older ensemble pipeline version. |
| ├── `production_ensemble_pipeline_fixed.ipynb` | Notebook | **Obsolete** | Older ensemble pipeline version with bugfixes. |
| ├── `production_optuna_pipeline.ipynb` | Notebook | **Obsolete** | Tuning hyperparameter search using Optuna. |
| ├── `advanced_ml_models.ipynb` | Notebook | **Obsolete** | Exploratory tests with advanced classifiers. |
| ├── `checking_csvfile.ipynb` | Notebook | **Obsolete** | Debug script to inspect the integrity of the raw CSV. |
| ├── `ensemble_advanced.ipynb` | Notebook | **Obsolete** | Earlier experimental advanced ensemble notebook. |
| ├── `random_forest.ipynb` | Notebook | **Obsolete** | Random Forest baseline model exploration. |
| ├── `visualize_data.ipynb` | Notebook | **Obsolete** | Exploratory data visualization. |
| 📁 **`archive/src/`** | Directory | **Obsolete** | Old CLI source scripts. |
| ├── `train_stacking_ensemble.py` | Python Script | **Obsolete** | Complex Stacking Ensemble script (slow, complex deployment). |
| ├── `train_final_ensemble.py` | Python Script | **Obsolete** | Old final weighted ensemble CLI. |
| ├── `tune_pipeline.py` | Python Script | **Obsolete** | CLI parameter tuning runner using Optuna. |
| ├── `mlp_baseline.py` | Python Script | **Obsolete** | Multilayer Perceptron PyTorch baseline script. |
| ├── `neutral_improve.py` | Python Script | **Obsolete** | Target class threshold optimization for neutral class baseline. |
| ├── `ensemble_advanced.py` | Python Script | **Obsolete** | Legacy advanced ensemble helper. |
| ├── `extracted_ensemble_pipeline.py` | Python Script | **Obsolete** | Intermediate state of the ensembling pipeline. |
| 📄 `archive/best_lightgbm_params.json` | JSON File | **Obsolete** | Legacy parameters (replaced by `best_params.json`). |
| 📄 `archive/ensemble_weights.json` | JSON File | **Obsolete** | Voting weights for the legacy ensemble. |
| 📄 `archive/stacking_report.txt` | Text File | **Obsolete** | Metrics report for the legacy Stacking Ensemble model. |
