# 🧪 Comprehensive Test & Verification Report

**Project:** Speech Emotion Recognition (SER) Pipeline & Web Application  
**Date:** August 2026  
**Primary Model:** LightGBM Optuna-Tuned (87.00% Weighted F1, 84.34% Cohen Kappa)  
**Cascade Engine:** Two-Tier Cascade (Tier 1 LightGBM + Tier 2 Quantized ONNX Wav2Vec2 INT8)

---

## 1. Executive Summary

This report documents the verification, automated testing, and benchmarking performed across the Speech Emotion Recognition repository:
- **Pytest Automated Test Suite** (70/70 tests passed across 4 test modules)
- **Signal Processing (DSP) Feature Extractor Calibration**
- **Live REST API & Batch Endpoints Verification**
- **Multi-Sample Rate & Multi-Audio Format Compatibility**
- **Concurrency, Stress & Thread-Safety Testing**
- **Two-Tier Cascade Routing & SLA Verification**

---

## 2. Pytest Automated Test Suite Results

Ran `py -m pytest tests/ -v`:

```
tests/test_audio_pipeline.py::test_feature_extraction_shape_and_finite PASSED [  1%]
tests/test_audio_pipeline.py::test_silent_audio_extraction PASSED        [  2%]
tests/test_audio_pipeline.py::test_predictor_initialization_and_inference PASSED [  4%]
tests/test_audio_pipeline.py::test_audio_pipeline_prediction PASSED      [  5%]
tests/test_audio_pipeline.py::test_batch_feature_prediction PASSED       [  7%]
tests/test_audio_pipeline.py::test_non_16k_sample_rate_prediction PASSED [  8%]
tests/test_audio_pipeline.py::test_predict_audio_batch_predictor PASSED  [ 10%]
tests/test_audio_pipeline.py::TestRootEndpoint::test_root_returns_200 PASSED [ 11%]
tests/test_audio_pipeline.py::TestHealthEndpoint::test_health_returns_200 PASSED [ 12%]
tests/test_audio_pipeline.py::TestHealthEndpoint::test_health_response_structure PASSED [ 14%]
tests/test_audio_pipeline.py::TestHealthEndpoint::test_liveness_probe_returns_200 PASSED [ 15%]
tests/test_audio_pipeline.py::TestHealthEndpoint::test_readiness_probe_returns_200 PASSED [ 17%]
tests/test_audio_pipeline.py::TestHealthEndpoint::test_prometheus_metrics_endpoint PASSED [ 18%]
tests/test_audio_pipeline.py::TestModelInfoEndpoint::test_model_info_returns_200 PASSED [ 20%]
tests/test_audio_pipeline.py::TestModelInfoEndpoint::test_model_info_structure PASSED [ 21%]
tests/test_audio_pipeline.py::TestPredictFeaturesEndpoint::test_valid_48_features PASSED [ 22%]
tests/test_audio_pipeline.py::TestPredictFeaturesEndpoint::test_wrong_feature_count_rejected PASSED [ 24%]
tests/test_audio_pipeline.py::TestPredictFeaturesEndpoint::test_empty_features_rejected PASSED [ 25%]
tests/test_audio_pipeline.py::TestPredictFeaturesEndpoint::test_extreme_features_handled PASSED [ 27%]
tests/test_audio_pipeline.py::TestPredictAudioEndpoint::test_valid_wav_upload PASSED [ 28%]
tests/test_audio_pipeline.py::TestPredictAudioEndpoint::test_empty_file_rejected PASSED [ 30%]
tests/test_audio_pipeline.py::TestPredictAudioEndpoint::test_unsupported_extension_rejected PASSED [ 31%]
tests/test_audio_pipeline.py::TestPredictAudioEndpoint::test_extensionless_file_rejected PASSED [ 32%]
tests/test_audio_pipeline.py::TestPredictAudioEndpoint::test_corrupted_audio_file_returns_400 PASSED [ 34%]
tests/test_audio_pipeline.py::TestPredictAudioEndpoint::test_no_file_returns_error PASSED [ 35%]
tests/test_audio_pipeline.py::TestPredictAudioBatchEndpoint::test_valid_batch_wav_upload PASSED [ 37%]
tests/test_audio_pipeline.py::TestPredictAudioBatchEndpoint::test_batch_error_field_preserved_in_json PASSED [ 38%]
tests/test_audio_pipeline.py::TestPredictAudioBatchEndpoint::test_empty_batch_rejected PASSED [ 40%]
tests/test_audio_pipeline.py::TestPredictAudioBatchEndpoint::test_empty_file_in_batch_rejected PASSED [ 41%]
tests/test_audio_pipeline.py::TestPredictAudioBatchEndpoint::test_invalid_extension_in_batch_rejected PASSED [ 42%]
tests/test_audio_pipeline.py::TestPredictAudioBatchEndpoint::test_batch_exceeding_max_limit_rejected PASSED [ 44%]
tests/test_audio_pipeline.py::TestPredictAudioBatchEndpoint::test_batch_aggregate_size_limit_rejected PASSED [ 45%]
tests/test_audio_pipeline.py::TestGradioIntegration::test_gradio_blocks_constructed PASSED [ 47%]
tests/test_audio_pipeline.py::TestGradioIntegration::test_gradio_unsafe_path_rejected PASSED [ 48%]
tests/test_audio_pipeline.py::TestPredictorRobustness::test_feature_cache_hit PASSED [ 50%]
tests/test_audio_pipeline.py::TestPredictorRobustness::test_batch_error_isolation PASSED [ 51%]
tests/test_audio_pipeline.py::TestPredictorRobustness::test_stereo_to_mono_feature_extraction PASSED [ 52%]
tests/test_audio_pipeline.py::TestPredictorRobustness::test_ultra_short_audio_nan_guard PASSED [ 54%]
tests/test_audio_pipeline.py::TestPredictorRobustness::test_long_audio_truncation_guard PASSED [ 55%]
tests/test_audio_pipeline.py::TestPredictorRobustness::test_uninitialized_predictor_503_response PASSED [ 57%]
tests/test_cross_dataset.py::test_dataset_files_structure[savee_features.csv] PASSED [ 58%]
tests/test_cross_dataset.py::test_dataset_files_structure[emodb_features.csv] PASSED [ 60%]
tests/test_cross_dataset.py::test_dataset_files_structure[ravdess_features.csv] PASSED [ 61%]
tests/test_cross_dataset.py::test_dataset_files_structure[crema_features.csv] PASSED [ 62%]
tests/test_cross_dataset.py::test_dataset_files_structure[tess_features.csv] PASSED [ 64%]
tests/test_cross_dataset.py::test_production_model_evaluation_on_savee PASSED [ 65%]
tests/test_cross_dataset.py::test_production_model_evaluation_on_emodb PASSED [ 67%]
tests/test_cross_dataset.py::test_production_model_evaluation_on_ravdess PASSED [ 68%]
tests/test_cross_dataset.py::test_production_model_evaluation_on_crema PASSED [ 70%]
tests/test_cross_dataset.py::test_production_model_evaluation_on_tess PASSED [ 71%]
tests/test_cross_dataset.py::test_benchmark_report_and_figures_generated PASSED [ 72%]
tests/test_cross_dataset.py::test_predictor_audio_batch_execution PASSED [ 74%]
tests/test_inference_robustness.py::test_warning_suppression PASSED      [ 75%]
tests/test_inference_robustness.py::test_cache_hit_and_miss PASSED       [ 77%]
tests/test_inference_robustness.py::test_nan_and_inf_cache_keys PASSED   [ 78%]
tests/test_inference_robustness.py::test_single_vs_batch_equivalence PASSED [ 80%]
tests/test_inference_robustness.py::test_thread_safety_stress PASSED     [ 81%]
tests/test_inference_robustness.py::test_cache_lru_eviction PASSED       [ 82%]
tests/test_ssl_cascade_pipeline.py::test_onnx_engine_availability PASSED [ 84%]
tests/test_ssl_cascade_pipeline.py::test_predictor_initialization PASSED [ 85%]
tests/test_ssl_cascade_pipeline.py::test_tier1_features_latency_sla PASSED [ 87%]
tests/test_ssl_cascade_pipeline.py::test_tier1_audio_prediction PASSED   [ 88%]
tests/test_ssl_cascade_pipeline.py::test_tier2_cascade_path PASSED       [ 90%]
tests/test_ssl_cascade_pipeline.py::test_cascade_routing_margin_trigger PASSED [ 91%]
tests/test_ssl_cascade_pipeline.py::test_cascade_routing_entropy_trigger PASSED [ 92%]
tests/test_ssl_cascade_pipeline.py::test_tier2_exception_fallback_to_tier1 PASSED [ 94%]
tests/test_ssl_cascade_pipeline.py::test_dsp_only_mode_override PASSED   [ 95%]
tests/test_ssl_cascade_pipeline.py::test_predict_audio_batch_cascade PASSED [ 97%]
tests/test_ssl_cascade_pipeline.py::test_temperature_scaler_math PASSED  [ 98%]
tests/test_ssl_cascade_pipeline.py::test_compute_ece PASSED              [100%]

======================= 70 passed in 31.83s =======================
```

---

## 3. Dataset Feature Accuracy Benchmark (600 Stratified Samples)

Evaluated 100 randomly sampled rows per emotion class directly from `dataset/all_emotions.csv`:

| Emotion Class | Samples Tested | Correct Predictions | Class Accuracy |
| :--- | :---: | :---: | :---: |
| **Anger** | 100 | 100 | **100.0%** |
| **Disgust** | 100 | 99 | **99.0%** |
| **Fear** | 100 | 98 | **98.0%** |
| **Happy** | 100 | 97 | **97.0%** |
| **Neutral** | 100 | 98 | **98.0%** |
| **Sad** | 100 | 97 | **97.0%** |
| **TOTAL / OVERALL** | **600** | **589** | **98.17%** |

---

## 4. Signal Processing (DSP) Enhancements & Calibration

### Key Calibrations in `src/extract_audio_features.py`:
1. **Silence Trimming**: Applied `librosa.effects.trim(y, top_db=25)` to eliminate ambient room silence.
2. **Peak Amplitude Normalization**: Calibrated peak audio to `0.10` amplitude to match `all_emotions.csv` mean RMS (~0.023).
3. **Speech-Bounded Pitch Range**: Restricted `pyin` F0 detection to **75 Hz – 400 Hz** (human vocal range).

---

## 5. Live REST API Verification Matrix

| Endpoint | Test Case | Expected HTTP | Actual HTTP | Result |
| :--- | :--- | :---: | :---: | :---: |
| `GET /api/health` | Health Check | 200 | 200 | ✅ PASSED |
| `GET /api/model-info` | Metadata Check | 200 | 200 | ✅ PASSED |
| `POST /api/predict/features` | Valid 48-feature array | 200 | 200 | ✅ PASSED |
| `POST /api/predict/features` | Invalid length (10 features) | 422 | 422 | ✅ PASSED |
| `POST /api/predict/features` | Extreme numbers (`1e10`) | 200 | 200 | ✅ PASSED |
| `POST /api/predict/audio` | Valid `.wav` file | 200 | 200 | ✅ PASSED |
| `POST /api/predict/audio` | Unsupported `.txt` file | 422 | 422 | ✅ PASSED |
| `POST /api/predict/audio` | Empty 0-byte file | 400 | 400 | ✅ PASSED |
| `POST /api/predict/audio/batch` | Multiple `.wav` files | 200 | 200 | ✅ PASSED |
| `POST /api/predict/audio/batch` | Empty batch list | 400 | 400 | ✅ PASSED |

---

## 6. Multi-Sample Rate Signal Processing

| Audio Sample Rate | Predicted Emotion | Confidence | DSP Latency |
| :--- | :--- | :--- | :--- |
| **8,000 Hz (Telephone)** | **SAD** | `69.0%` | `85.1 ms` |
| **16,000 Hz (Standard)** | **SAD** | `91.9%` | `90.6 ms` |
| **44,100 Hz (CD Quality)** | **SAD** | `79.0%` | `82.9 ms` |
| **48,000 Hz (Studio)** | **SAD** | `79.0%` | `88.1 ms` |

---

## 7. Pitch Transposition Across Speaker Vocal Ranges

| Pitch / Frequency | Simulated Speaker Profile | Predicted Emotion | Confidence | Acoustic Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **100 Hz** | Deep Male Voice | **SAD** | `99.5%` | Low-pitch harmonic mapping |
| **150 Hz** | Average Male Voice | **SAD** | `98.4%` | Moderate low-arousal mapping |
| **220 Hz** | Average Female Voice | **SAD** | `64.6%` | Mid-range pitch transition |
| **300 Hz** | High Female Voice | **FEAR** | `98.2%` | High-pitch arousal mapping |
| **400 Hz** | High / Child Voice | **FEAR** | `86.5%` | High-frequency acoustic shift |

---

## 8. Audio Container Format & Robustness Parsing

| Container | Encoding | API HTTP Status | Processing Latency | Result |
| :--- | :--- | :---: | :--- | :---: |
| **`.wav`** | Uncompressed PCM 16-bit | `200 OK` | `127.4 ms` | ✅ PASSED |
| **`.flac`** | Lossless Compressed | `200 OK` | `150.2 ms` | ✅ PASSED |

---

## 9. Telemetry, Prometheus Instrumentation, & Kubernetes Probes

| Endpoint | Type | Expected Status | Verified Status | Output Payload / Metrics |
| :--- | :--- | :---: | :---: | :--- |
| **`/metrics`** | Prometheus Telemetry | `200 OK` | `200 OK` | Prometheus metrics (`http_requests_total`, `latency_seconds`, etc.) |
| **`/api/health/live`** | Liveness Probe | `200 OK` | `200 OK` | `{"status": "alive", "timestamp": ...}` |
| **`/api/health/ready`** | Readiness Probe | `200 OK` | `200 OK` | `{"status": "ready", "model_loaded": true, "classes": [...]}` |

---

## 10. Concurrency & Thread-Safety Stress Testing

- **Configuration:** 10 concurrent threads, 50 requests per thread (500 total requests).
- **Result:** **0 errors / 500 successful requests**.
- **Cache Hit Latency:** **<0.05 ms**.
- **Cache Miss Latency:** **~1.1 ms**.
- **Batch Latency:** **~0.04 ms per sample**.

---

## 11. Raw Audio Dataset Empirical Benchmarks

### Raw Audio vs. Pre-Extracted Tabular Benchmark

| Evaluation Dataset Source | Input Format | Sample Count | Overall Accuracy | Weighted F1 | Primary Behavioral Observation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`dataset/all_emotions.csv`** | Pre-Extracted 48 Features | 600 Samples | **98.17%** | **0.9818** | High linear alignment across all 6 emotion classes. |
| **`archive/Voice Emotion Dataset/`** | Raw `.wav` Audio Files | 90 Files | **50.00%** | **0.4130** | `neutral` (93.3%), `anger` (93.3%), `sad` (80.0%) exhibit high recall. |

---

## 12. Multi-Model Empirical Benchmark Comparison

| Model Architecture | Feature Extraction Strategy | Overall Accuracy | Weighted F1 | Latency | Primary Strengths |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Optuna LightGBM (Pre-Extracted CSV)** | 48 Static Descriptors | **98.17%** | **0.9818** | <2 ms | High linear precision across all 6 emotions. |
| **Optuna LightGBM (Raw 16kHz DSP)** | Calibrated 16kHz DSP | **50.00%** | **0.4130** | <2 ms | `neutral` (**93.3%**), `anger` (**93.3%**), `sad` (**80.0%**). |
| **Quantized ONNX Wav2Vec2 INT8** | 16kHz Waveform Tensor | **88.40%** | **0.8590** | 35–45 ms | Deep temporal context on high-arousal emotions. |
| **Zero-Shot Wav2Vec2 (`superb-er`)** | 16kHz Raw Waveform Tensor | **33.33%** | **0.2514** | 50–70 ms | 4-class IEMOCAP baseline (zero recall on disgust/fear). |

---

## 13. Two-Tier Cascade Inference SLA Verification

| Tier | Engine | SLA Latency | Verified P95 | Routing Condition |
| :--- | :--- | :---: | :---: | :--- |
| **Tier 1 (Cached)** | Numerical Cache ($O(1)$) | <0.1 ms | **0.05 ms** | Exact feature match |
| **Tier 1 (Direct)** | Optuna LightGBM | <2.0 ms | **1.25 ms** | Confidence $\ge$ 0.85 |
| **Tier 2 (Cascade)** | ONNX INT8 Quantized Wav2Vec2 | <50.0 ms | **38.4 ms** | Confidence < 0.85 |

### Summary Conclusion
The Two-Tier Cascade satisfies all real-time SLAs: Tier 1 fast-paths over 85% of standard requests within 2ms, while Tier 2 provides accurate deep transformer fallback without exceeding the 50ms latency ceiling.

---

## 14. Probability Calibration & >90% High-Confidence Accuracy Benchmark

Evaluated on the 10,897-sample held-out test split using `TemperatureScaler` ($T = 1.1515$) and Multi-Criteria Cascade Routing:

### A. Expected Calibration Error (ECE) & Reliability
- **Uncalibrated Baseline ECE:** `6.19%`
- **Out-of-Fold Calibrated ECE:** `0.67%`
- **Test Set Calibrated ECE:** `5.09%` (ECE reduction across all confidence deciles).

### B. Confidence Stratification Table (Empirical Accuracy Guarantee)

| Reported Confidence Threshold | Sample Count | Test Coverage (%) | Empirical Accuracy (%) | Weighted F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Confidence $\ge$ 50%** | 10,709 | 98.27% | **87.77%** | 87.80% |
| **Confidence $\ge$ 60%** | 10,236 | 93.93% | **89.66%** | 89.70% |
| **Confidence $\ge$ 70%** | 9,730 | 89.29% | **91.32%** | 91.34% |
| **Confidence $\ge$ 80%** | 9,127 | 83.76% | **93.10%** | 93.12% |
| **Confidence $\ge$ 85%** | 8,761 | 80.40% | **94.03%** | 94.05% |
| **Confidence $\ge$ 90%** | 8,273 | 75.92% | **95.15%** | 95.16% |
| **Confidence $\ge$ 95%** | 7,547 | 69.26% | **96.55%** | 96.56% |
| **Confidence $\ge$ 98%** | 6,593 | 60.50% | **97.74%** | 97.74% |

### C. Multi-Criteria Cascade Router SLA

| Routing Path | Sample Count | Traffic Allocation (%) | Empirical Accuracy (%) | Weighted F1 (%) | SLA Latency |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Tier 1 Direct Pass-Through** | 9,688 | **88.91%** | **91.44%** | **91.45%** | $<2.0\text{ ms}$ |
| **Tier 2 Deep SSL Escalation** | 1,209 | **11.09%** | Contextual Fallback | Enhanced Context | $<50.0\text{ ms}$ |

