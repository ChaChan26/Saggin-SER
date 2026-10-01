# Formal Authorship & Attribution Certificate

**Project:** Saggin-SER (Computational Architectures in Speech Emotion Recognition)  
**Author & Copyright Holder:** ChaChan26 `<minhharry2006@gmail.com>`  
**Copyright Year:** 2026  
**License:** MIT License / Copyright (c) 2026 ChaChan26. All rights reserved.

---

## 1. Legal Certificate of Authorship

This document serves as an explicit, binding record of original software authorship, intellectual property ownership, and algorithmic design attribution for the **Saggin-SER** repository and all derived checkpoints, libraries, tests, and API artifacts.

I, **ChaChan26** (`minhharry2006@gmail.com`), certify that:
1. The mathematical pipelines, acoustic signal processing routines, Optuna hyperparameter optimization strategies, caching primitives, ONNX quantization workflows, and web services within this codebase were designed, implemented, validated, and verified under my direct authorship.
2. All Git commits recorded in this repository history are certified to originate from `ChaChan26 <minhharry2006@gmail.com>`.
3. Any third-party dependencies (such as LightGBM, PyTorch, Librosa, Hugging Face Transformers, FastAPI, Gradio, Scikit-learn) are utilized strictly in compliance with their respective open-source licenses.

---

## 2. Git Commit Ownership Matrix

The following commit log certifies historical and continuous ownership of all codebase modifications:

| Commit Hash | Author | Timestamp | Commit Message / Milestone |
| :--- | :--- | :--- | :--- |
| `7f4be1a7` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-08-21 | `chore(governance): untrack agent skills, rules, and indexing metadata; harden .gitignore` |
| `f7a6c0f8` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-08-21 | `feat: probability calibration (temperature scaling), multi-criteria cascade routing, and cross-dataset benchmark suite` |
| `595b868d` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-08-21 | `docs(devlog): record full review remediation entry for commit 30fd7439` |
| `30fd7439` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-08-21 | `fix(review): remediate all 23 findings from full project audit` |
| `f0d399d0` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-08-15 | `feat: complete work protection, IP attribution scaffolding, and two-tier SSL cascade pipeline` |
| `a32ae75a` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-08-01 | `feat: production web app, DSP hardening, Docker, Prometheus, threshold & SSL pipeline prep` |
| `01ed52c7` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-07-26 | `feat: build core audio feature extractor, predictor pipeline, and test suite` |
| `b5c5a636` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-07-16 | `docs: document git history rewrite in DEVLOG.md` |
| `9523f0aa` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-07-16 | `feat: enhance inference pipeline with optimized caching, batch prediction, and thread safety; add robustness tests` |
| `d100f231` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-07-11 | `docs: add persistent DEVLOG.md and enforce dev log rule in workspace guidelines` |
| `d5f44a1b` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-07-11 | `feat: simplify inference pipeline to a single standalone LightGBM model, removing parallel predictors and fallback logic` |
| `9d958e6b` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-07-11 | `fix: resolve FeatureCache NaN collision, ThreadPool executor leak, and fallback prediction safety` |
| `0355c077` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-07-11 | `feat: optimize SER inference cache, prune ensemble models, and add speech SSL embeddings pipeline reference` |
| `2492e954` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-06-30 | `Refactor model review pipeline consistency and update workspace guide` |
| `db6d1e1d` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-06-30 | `Add boosted training pipeline with feature engineering, threshold optimization, and parallel Optuna tuning` |
| `265f2784` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-06-26 | `fix: resolve evaluation leakage in standalone LightGBM model and complete production checkpoint` |
| `77f72c56` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-06-21 | `docs: clarify preprocessing pipeline - StandardScaler not MinMax, include imputer step` |
| `1bfd1d7a` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-06-21 | `docs: update README - reflect renamed report, add best_model/README.md, consolidate performance section` |
| `2008fb37` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-06-21 | `fix: resolve all review issues - fix imputation leakage, clean imports, update gitignore` |
| `db0db1c4` | ChaChan26 `<minhharry2006@gmail.com>` | 2026-06-21 | `checkpoint: pre-review state - save all current work before cleanup` |

---

## 3. Module & Function Ownership Matrix

| File Path | Core Classes / Functions | Primary Responsibility | Ownership % |
| :--- | :--- | :--- | :---: |
| `app.py` | `predict_audio_file()`, `predict_tabular_features()`, `health_check()`, `metrics()`, Gradio UI | Production FastAPI & UI Service | 100% |
| `src/extract_audio_features.py` | `extract_48_acoustic_features()`, `extract_audio_features_from_array()`, `FEATURE_COLS_48` | DSP 48-Acoustic Feature Extraction | 100% |
| `src/predict_audio.py` | `SERAudioPredictor`, `_load_models()`, `predict_audio()`, `predict_features()` | Production Inference & Cascade Dispatcher | 100% |
| `src/train_lightgbm.py` | `train_lightgbm()`, `evaluate_model()`, `save_production_pipeline()` | Standalone LightGBM Production Pipeline (87.00% F1) | 100% |
| `src/train_boosted.py` | `objective()`, `train_optuna()`, `run_bayesian_optimization()` | Optuna Bayesian Hyperparameter Optimization | 100% |
| `src/export_onnx.py` | `export_to_onnx()`, `quantize_onnx_model()`, `benchmark_onnx()` | PyTorch to ONNX Graph & INT8 Dynamic Quantization | 100% |
| `src/train_ssl_finetune.py` | `Wav2Vec2ForSERDataset`, `train_ssl_model()`, `evaluate_ssl()` | Wav2Vec2 Stem-Aware Fine-Tuning | 100% |
| `src/feature_engineering.py` | `engineer_features()`, `FEATURE_COLS_48` | Acoustic & Prosodic Domain Feature Transforms (68 features) | 100% |
| `src/predict_latency_optimized.py` | `FeatureCache`, `LatencyOptimizedInference`, `predict_single()` | $O(1)$ Thread-Safe Sub-Millisecond Cache | 100% |
| `src/optimize_thresholds.py` | `ThresholdOptimizer`, `optimize_multiclass_thresholds()`, `Nelder-Mead` | Per-Class Decision Boundary Optimization | 100% |
| `src/review_models.py` | `evaluate_all_checkpoints()`, `benchmark_architectures()` | Cross-Model Evaluation & Metric Verification | 100% |
| `src/evaluate_latency_hybrid.py` | `evaluate_latency()`, `benchmark_throughput()` | Latency SLA & Throughput Verification | 100% |
| `tests/test_inference_robustness.py` | `test_thread_safety_stress()`, `test_cache_lru_eviction()`, `test_nan_and_inf_cache_keys()` | Multi-Threaded Concurrency & Chaos Stress Testing | 100% |
| `tests/test_audio_pipeline.py` | `test_feature_extraction_shape()`, `test_fastapi_endpoints()`, `test_nan_handling()` | End-to-End Test Suite | 100% |
| `src/extract_external_datasets.py` | `extract_savee_dataset()`, `extract_emodb_dataset()`, `extract_disaggregated_archive_corpora()` | External & Disaggregated Dataset Pipeline | 100% |
| `src/evaluate_cross_dataset.py` | `evaluate_dataset()`, `run_loco_cross_corpus_experiments()`, `write_benchmark_report()` | Cross-Dataset & LOCO Benchmark Suite | 100% |
| `src/calibration.py` | `TemperatureScaler`, `compute_ece()` | Expected Calibration Error & Temperature Scaling | 100% |
| `src/fit_calibration_and_routing.py` | `fit_temperature_and_thresholds()`, `optimize_cascade_router()` | OOF Probability Calibration & Multi-Criteria Router Fitting | 100% |
| `src/evaluate_calibration.py` | `main()`, `resolve_csv_path()` | Comprehensive Calibration & Multi-Criteria Cascade Benchmark | 100% |
| `tests/test_cross_dataset.py` | `test_dataset_files_structure()`, `test_production_model_evaluation()`, `test_benchmark_report()` | Cross-Dataset Regression Test Suite | 100% |
| `tests/test_ssl_cascade_pipeline.py` | `test_onnx_cascade_routing()`, `test_cpu_latency_sla()`, `test_temperature_scaler_math()` | Two-Tier Cascade & Calibration SLA Validation | 100% |
| `src/evaluate_ssl_baseline.py` | `evaluate_wav2vec2_zero_shot()`, `evaluate_lightgbm_pipeline()`, `print_comparison_table()` | Wav2Vec2 vs LightGBM Zero-Shot Audio Benchmark | 100% |
| `src/extract_ssl_embeddings.py` | `Wav2Vec2FeatureExtractor`, `extract_embeddings()`, `evaluate_embeddings_downstream()` | Wav2Vec2 768-Dim Latent Representation Extractor | 100% |
| `src/reextract_and_train.py` | `reextract_dataset()`, `train_balanced_lightgbm()`, `backup_production_assets()` | Parity Re-Extraction & Class-Balanced Retraining | 100% |
| `src/export_emotion2vec_onnx.py` | `export_emotion2vec_to_onnx()`, `quantize_onnx_int8()`, `benchmark_onnx_models()` | emotion2vec+ PyTorch to ONNX & INT8 Dynamic Quantization | 100% |

---

## 4. Citation and Academic Attribution

If you utilize this pipeline, its feature engineering methodology, or its checkpoints in academic or industrial research, please attribute as follows:

```bibtex
@software{chachan2026saggin_ser,
  author = {ChaChan26},
  title = {Saggin-SER: Computational Architectures and Latency-Optimized Inference in Speech Emotion Recognition},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/ChaChan26/Saggin-SER}}
}
```
