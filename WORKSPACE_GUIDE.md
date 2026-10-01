# Speech Emotion Recognition Workspace Guide

This guide documents the directory structure and the status of all files in this repository. All historical, legacy, or experimental files have been organized into the `archive/` folder to maintain a clean workspace.

---

## 🟢 Active & Production-Ready Files

These files represent the current machine learning pipeline, two-tier cascade architecture, web application, and deployment infrastructure.

| File / Folder Path | Type | Status | Description |
| :--- | :---: | :---: | :--- |
| 📄 **`app.py`** | Python Script | **Active (Deploy)** | FastAPI REST API + Gradio web UI + Prometheus telemetry (`/metrics`). |
| 📄 **`Dockerfile`** | Docker | **Active (Deploy)** | Hardened multi-stage container specification with non-root user (`appuser`). |
| 📄 **`.dockerignore`** | Config | **Active (Deploy)** | Excludes training scripts, datasets, and research artifacts from Docker image. |
| 📄 **`DESIGN.md`** | Design Spec | **Active** | Visual design system tokens (dark mode palette, typography, emotion color codes). |
| 📁 **`src/`** | Directory | **Active** | Core source code directory (19 modules). |
| ├── **`predict_audio.py`** | Python Script | **Active (Deploy)** | Two-Tier Cascade prediction engine (`SERAudioPredictor`) with LightGBM + ONNX. |
| ├── **`extract_audio_features.py`** | Python Script | **Active (Deploy)** | DSP feature extraction (48 acoustic descriptors: F0, Energy, ZCR, MFCCs). |
| ├── **`predict_latency_optimized.py`** | Python Script | **Active** | Sub-millisecond cached inference with thread-safe `FeatureCache` ($O(1)$ OrderedDict). |
| ├── **`calibration.py`** | Python Script | **Active (Deploy)** | Temperature scaling calibrator and Expected Calibration Error (ECE) metric calculator. |
| ├── **`fit_calibration_and_routing.py`** | Python Script | **Active** | 5-Fold OOF calibration fitting and multi-criteria routing threshold optimization. |
| ├── **`evaluate_calibration.py`** | Python Script | **Active** | Reliability diagram generator and calibration verification suite. |
| ├── **`evaluate_cross_dataset.py`** | Python Script | **Active** | Cross-corpus generalization benchmark (SAVEE, EMO-DB, RAVDESS, CREMA-D, TESS). |
| ├── **`extract_external_datasets.py`** | Python Script | **Active** | Audio feature extraction pipeline for external emotional speech databases. |
| ├── **`feature_engineering.py`** | Python Script | **Active** | Acoustic and prosodic feature engineering transforms (68 features). |
| ├── **`train_lightgbm.py`** | Python Script | **Active (Trained)** | Production LightGBM training on 80/20 stratified split (87.00% Weighted F1). |
| ├── **`train_boosted.py`** | Python Script | **Active** | Boosted LightGBM training with 5-fold CV and Optuna hyperparameter optimization. |
| ├── **`train_ssl_finetune.py`** | Python Script | **Active** | PyTorch Wav2Vec 2.0 fine-tuning pipeline on 6-emotion speech corpus. |
| ├── **`export_onnx.py`** | Python Script | **Active** | Wav2Vec 2.0 ONNX export and dynamic INT8 quantization. |
| ├── **`extract_ssl_embeddings.py`** | Python Script | **Active** | Wav2Vec 2.0 768-dim latent representation extractor & downstream classifiers. |
| ├── **`optimize_thresholds.py`** | Python Script | **Active** | Post-processing decision threshold optimization using Powell minimization. |
| ├── **`evaluate_latency_hybrid.py`** | Python Script | **Active** | Throughput, cache hit, and confidence-routing latency evaluation harness. |
| ├── **`evaluate_ssl_baseline.py`** | Python Script | **Active** | Zero-shot vs fine-tuned Wav2Vec2 baseline benchmark script. |
| ├── **`reextract_and_train.py`** | Python Script | **Active** | Re-extracts 48 acoustic features from raw audio corpus and validates training. |
| ├── **`review_models.py`** | Python Script | **Active** | Systematic cross-architecture evaluation and comparative benchmarking. |
| 📁 **`best_model/`** | Directory | **Active (Deploy)** | Serialized production model checkpoints. |
| ├── `ser_optuna_lightgbm.joblib` | Binary Asset | **Production Tier 1** | Standalone LightGBM model (87.00% F1, <2 ms). |
| ├── `ser_optuna_imputer.joblib` | Binary Asset | **Fitted** | Median feature imputer (48 features). |
| ├── `ser_optuna_scaler.joblib` | Binary Asset | **Fitted** | StandardScaler (48 features). |
| ├── `ser_optuna_encoder.joblib` | Binary Asset | **Fitted** | Target LabelEncoder (6 classes). |
| ├── `ser_optuna_temperature_scaler.joblib` | Binary Asset | **Fitted** | Temperature scaling probability calibrator parameter. |
| ├── `cascade_thresholds.json` | Config Asset | **Active** | Multi-criteria routing policy configuration. |
| ├── `wav2vec2_ser_fp32.onnx` | Binary Asset | **Production** | Full-precision ONNX transformer graph. |
| ├── `wav2vec2_ser_quantized.onnx` | Binary Asset | **Production Tier 2** | Dynamic INT8 quantized ONNX graph (~35–45 ms). |
| ├── `wav2vec2_ser_finetuned/` | Directory | **Production** | Fine-tuned PyTorch / HuggingFace model checkpoint folder. |
| 📁 **`tests/`** | Directory | **Active** | Automated test suite (70 unit and integration tests). |
| ├── **`test_audio_pipeline.py`** | Python Script | **Active** | Tests covering DSP, predictor, REST API endpoints, and Gradio integration. |
| ├── **`test_ssl_cascade_pipeline.py`** | Python Script | **Active** | Tests covering cascade routing, calibration, and latency SLAs. |
| ├── **`test_cross_dataset.py`** | Python Script | **Active** | Tests covering external dataset evaluations and generalization. |
| ├── **`test_inference_robustness.py`** | Python Script | **Active** | Tests covering thread safety, cache collisions, and NaN handling. |
| 📁 **`reports/`** | Directory | **Active (Reports)** | Benchmarking reports, logs, and historical tuning records. |
| ├── `cross_dataset_benchmark_report.md` | Markdown Report | **Active** | Cross-corpus generalizability and LOCO evaluation report. |
| ├── `models_review_report.txt` | Text Report | **Active** | Comparative multi-model benchmark report. |
| ├── `lightgbm_standalone_report.txt` | Text Report | **Active** | Production LightGBM classification report. |
| ├── `stacking_report.txt` | Text Report | **Active** | Stacking ensemble baseline report. |
| ├── `ssl_benchmark_results.json` | JSON Metrics | **Active** | Wav2Vec2 vs LightGBM benchmark evaluation data. |
| └── `lightgbm_history.log` | Log File | **Active** | Append-only tuning run history. |
| 📁 **`notebooks/`** | Directory | **Active** | Interactive Jupyter notebooks (`train_lightgbm.ipynb`, `train_stacking_ensemble.ipynb`). |
| 📁 **`dataset/`** | Directory | **Active (Data)** | Contains primary `all_emotions.csv` (54,485 samples), `reextracted_raw_emotions.csv` + 5 cross-dataset CSVs (7 total). |
| 📁 **`figures/`** | Directory | **Active (Output)** | Confusion matrices, F1 comparison charts, and evaluation plots. |
| 📁 **`sample_audio/`** | Directory | **Active (Fixtures)** | Controlled DSP pitch/tone validation audio files. |
| 📁 **`test_audio_samples/`** | Directory | **Active (Fixtures)** | 6 class-specific audio samples for integration testing. |
| 📄 **`best_params.json`** | JSON File | **Active (Config)** | Tuned hyperparameters for LightGBM, XGBoost, and CatBoost. |
| 📄 **`requirements.txt`** | Config File | **Active** | Full Python dependencies (training + serving). |
| 📄 **`requirements-prod.txt`** | Config File | **Active (Deploy)** | Minimal production dependencies for container serving. |

---

## 🔴 Obsolete & Legacy Files (Archived)

These files are preserved for historical reference in `archive/`:

| File / Folder Path | Type | Status | Description / Reason for Archival |
| :--- | :---: | :---: | :--- |
| 📁 **`archive/Voice Emotion Dataset/`** | Directory | **Data Archive** | Thousands of raw `.wav` audio files from RAVDESS/SAVEE/CREMA-D. |
| 📁 **`archive/notebooks/`** | Directory | **Obsolete** | 10 experimental exploration & baseline notebooks. |
| 📁 **`archive/src/`** | Directory | **Obsolete** | 7 legacy scripts for voting ensembles and old MLPs. |
| 📄 **`archive/LATENCY_EVALUATION_GUIDE.md`** | Markdown | **Obsolete** | Historical walkthrough of deleted ExtraTrees meta-model ensemble. |
| 📄 **`archive/best_lightgbm_params.json`** | JSON File | **Obsolete** | Legacy parameters (superseded by root `best_params.json`). |
| 📄 **`archive/ensemble_weights.json`** | JSON File | **Obsolete** | Hardcoded voting weights for deleted ensemble. |
