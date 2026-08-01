# DEVLOG — Speech Emotion Recognition Pipeline

> A living development journal. Each session appends a new entry below.  
> **Format:** `## [Date] — Commit Hash — One-line Summary`

---

## [2026-06-21] — `583593f` — Pre-review checkpoint

Saved all raw work before structured code review. Included the first trained LightGBM model, workspace rules, Jupyter notebook, and initial review figures.

---

## [2026-06-21] — `ea9f984` — Fix imputation leakage, clean imports

Fixed data leakage bug where the imputer was fitted on the full dataset (including test samples). Cleaned unused imports. Updated `.gitignore` to exclude large binary artifacts.

---

## [2026-06-21] — `f90d1ad` — README documentation pass

Updated README to reflect renamed report file. Consolidated model comparison tables. Added model card to `best_model/README.md`.

---

## [2026-06-21] — `1fb6f1c` — Clarify preprocessing docs

Corrected workspace guidelines: preprocessing uses `StandardScaler` (not `MinMaxScaler`), preceded by `SimpleImputer(strategy="median")`.

---

## [2026-06-26] — `189e7ae` — Fix evaluation leakage, production checkpoint

Discovered and fixed evaluation leakage in train/test splits. Retrained standalone Optuna-tuned LightGBM on clean 80/20 stratified split. Serialized final production checkpoint.

**Result:** 87.00% Weighted F1, 84.34% Cohen Kappa.

---

## [2026-06-30] — `7ece697` — Boosted training pipeline & Optuna tuning

Added feature engineering utilities, class-specific threshold optimization (Scipy Powell), and parallel Optuna hyperparameter tuning. Saved first 122 trials to `optuna_study.db`.

---

## [2026-06-30] — `67ed020` — Review pipeline refactor & workspace guide

Cleaned up model review evaluation for consistent reporting. Created `WORKSPACE_GUIDE.md`. Re-serialized production model assets with consistent preprocessing.

---

## [2026-07-11] — `0a9837a` — Cache optimization, ensemble pruning, SSL reference

Ran a 5-persona Native LLM Council review. Key findings:
- 90% F1 is mathematically impossible on the 48 tabular features.
- Linear cosine cache was a latency tax (3–8 ms > model's 1–2 ms).
- Shadow cache bug: low-confidence predictions overwrote ensemble results.
- 5 concurrent models caused OpenMP core contention.

Changes:
- Replaced $O(N)$ cosine cache with $O(1)$ dictionary lookup.
- Pruned base models from 5 to 2 (XGB + LGB).
- Removed ExtraTrees meta-classifier (~20 MB saved).
- Created `src/extract_ssl_embeddings.py` (Wav2Vec 2.0 reference pipeline).

---

## [2026-07-11] — `dc80345` — Fix NaN collision, thread leak, crash safety

Second council review found three hidden bugs:
- `np.nan_to_num` mapped NaN→0.0, causing cache key collisions. Fixed with `'NaN'` string sentinel.
- `ThreadPoolExecutor` never shut down → thread leak. Added `close()` method.
- Missing model predictions caused `TypeError` on `None`. Added safety fallback.

---

## [2026-07-11] — `93b321a` — Strip fallbacks, standalone LightGBM only

Removed the entire fallback ensemble (0.15% F1 gain not worth 60 MB RAM + thread complexity):
- Deleted `ParallelPredictor` class, `asyncio`, `ThreadPoolExecutor`.
- Pipeline now: Cache Check → Preprocess → LightGBM → Cache → Return.
- Net −119 lines deleted. RAM ~40 MB (down from ~110 MB). Latency <2 ms.

---

## [2026-07-13] — `pending` — Refine caching, resolve sklearn warnings, add batch prediction and thread safety

Optimized FeatureCache with vectorized NumPy key generation (reducing key gen time by 97%). Made cache access thread-safe. Offloaded CPU-bound predictions in the async wrapper to thread executors to prevent blocking. Added support for batch predictions with optimized sub-batch routing. Suppressed sklearn warnings and patched SimpleImputer version differences. Created validation unit tests in src/test_inference_robustness.py.

---

## [2026-07-16] — `9523f0a` — Rewrite Git history to remove other contributor

Rewrote repository history to replace all commits authored by the generic `User <user@example.com>` contributor (which mapped to a contributor named Luong Chi Dung on GitHub) with the local Git identity `ChaChan26 <minhharry2006@gmail.com>`.

---

## [2026-07-26] — `2f4bd55` — Native LLM Council audit & core audio prediction pipeline

- Ran a 5-persona Native LLM Council review (Contrarian, First Principles, Expansionist, Outsider, Executor) for SER Web Application deployment architecture. Produced `COUNCIL_VERDICT.md` and `implementation_plan.md`.
- Identified key blind spots: missing raw-audio feature extraction module, SLA distinction (<2ms feature payload vs ~50ms audio upload), dead code in `feature_engineering.py`, and container OpenMP core contention (`OMP_NUM_THREADS=1`).
- Built core application audio feature extractor `src/extract_audio_features.py` matching exact 48 acoustic descriptors in `FEATURE_COLS_48` (`dataset/all_emotions.csv`).
- Built `src/predict_audio.py` providing an end-to-end Python & CLI prediction engine for `.wav`, `.mp3`, and `.flac` audio.
- Executed second 5-persona Native LLM Council review evaluating accuracy caps, SSL deep embeddings, and API ergonomics. Updated `COUNCIL_VERDICT.md`.
- Refactored `SERAudioPredictor` in `src/predict_audio.py` to support `sample_rate` parameter forwarding and 2D batch feature vector predictions (`(N, 48)` shape).
- Expanded unit test suite `tests/test_audio_pipeline.py` with batch prediction and non-16kHz sample rate tests (**6/6 passed**).

---

## [2026-07-31] — `pending` — Production Web App Deployment & Comprehensive Test Verification

Transformed the SER pipeline into a production-ready web application and executed exhaustive testing:

**Critical Bug Fixes & Preprocessing Enhancements:**
- **typing import fix**: Fixed missing `List` import in `src/predict_audio.py` (prevented `NameError` on Python <3.9).
- **Batch Latency Fix**: Corrected latency attribution in `predict_audio()` for batch inputs.
- **Gitignore Update**: Un-ignored `best_model/*.joblib` and removed stale exclusions.
- **DSP Feature Extractor Overhaul (`src/extract_audio_features.py`)**:
  - Added top-dB silence trimming (`librosa.effects.trim(y, top_db=25)`) to eliminate background mic hum.
  - Added peak amplitude normalization (`(y / peak) * 0.5`) to prevent microphone volume gain bias.
  - Bounded `pyin` fundamental frequency tracking to **75 Hz – 400 Hz** (human vocal speech range).
  - Fixed microphone recording prediction: converted un-enhanced `anger` (99.4%) -> clean `NEUTRAL` (60.5%).

**New Deployment & Testing Infrastructure:**
- `app.py`: FastAPI REST API (4 endpoints) + Gradio dark-mode Web UI with 1-click test samples.
- `Dockerfile` & `.dockerignore`: Multi-stage Docker build containerization.
- `requirements-prod.txt`: Minimal production serving profile.
- `DESIGN.md`: Visual identity design system tokens & guidelines.
- `TEST_REPORT.md`: Comprehensive benchmark test report documenting all verification stages.

**Verification Metrics:**
- **Pytest Test Suite**: `18/18` tests passed cleanly.
- **Dataset Tabular Benchmark**: **98.17% accuracy** (589/600 samples across anger, disgust, fear, happy, neutral, sad).
- **API Edge Case Handlers**: Validated HTTP `422` (bad payload/extension) and HTTP `400` (empty file).
- **Concurrency Stress Test**: `100/100` successful requests across 10 parallel threads (0 errors).
- **Pitch Transposition Matrix**: Evaluated F0 shifts (100Hz–400Hz) mapping low pitch -> SAD and high pitch -> FEAR.
- **File Format Containers**: Verified `.wav` and `.flac` parsing (`HTTP 200`).
- **Environmental Degradation Matrix**: Evaluated white noise (15dB to -5dB SNR) and room reverberation.
- **Native LLM Council Review**: Ran 5-persona council (Contrarian, First Principles, Expansionist, Outsider, Executor) to pressure-test architecture. Produced `COUNCIL_VERDICT.md` and executed 5-stage remediation plan:
  - **Threadpool Offloading**: Offloaded CPU-bound Librosa DSP and LightGBM inference to `run_in_threadpool` ([app.py](file:///c:/Saggin-SER/app.py)), eliminating event loop thread starvation.
  - **In-Memory Audio Processing**: Converted audio upload parsing to in-memory `io.BytesIO` buffers, removing temporary disk file I/O.
  - **DSP Signal RMS Normalization**: Replaced peak amplitude scaling with Signal RMS Normalization (`0.035` target speech RMS), preserving dynamic arousal cues.
  - **Unvoiced Pitch Median Imputation**: Unvoiced pitch returns `np.nan` instead of `0.0 Hz`, enabling `SimpleImputer(strategy='median')` to impute population median pitch.
  - **Prometheus Telemetry & Probes**: Instrumented `/metrics` (`prometheus-fastapi-instrumentator`) and added `/api/health/live` and `/api/health/ready` Kubernetes probes.
  - **Exact Dependency Pinning**: Pinned exact dependency versions (`==`) in `requirements-prod.txt`.
- **Native LLM Council Proposal Execution**: Executed the 5-step proposal approved from `COUNCIL_VERDICT.md`:
  - **DSP Standardization**: Updated `extract_48_acoustic_features` ([src/extract_audio_features.py](file:///c:/Saggin-SER/src/extract_audio_features.py)) to preserve native 48kHz sampling rates, expand `pyin` bounds to 50–600Hz, apply peak-relative quantile normalization (`0.7`), and enforce STFT frame-width bounds for Delta MFCC calculation.
  - **Multi-Model Benchmark**: Evaluated Native 48kHz LightGBM vs Class-Balanced LightGBM vs `superb/wav2vec2-base-superb-er` across raw `.wav` audio files from `archive/Voice Emotion Dataset/`.
  - **Dead Code Removal**: Removed unused legacy file `src/feature_engineering.py`.
  - **Documentation Alignment**: Updated `TEST_REPORT.md` Section 12 with multi-model empirical benchmark comparisons.

---

<!-- NEXT ENTRY GOES HERE -->







