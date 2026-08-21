"""
Speech Emotion Recognition (SER) — Production Web Application.

FastAPI REST API + Gradio Web UI for real-time emotion classification
from audio files or pre-extracted acoustic features.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.

Start locally:
    uvicorn app:app --host 0.0.0.0 --port 7860 --reload

Docker:
    docker build -t saggin-ser .
    docker run -p 7860:7860 saggin-ser
"""

# --- Environment Configuration (MUST be set before any ML imports) ---
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.path.dirname(__file__), ".numba_cache"))

import sys
import time
import io
import logging
import tempfile
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

# Ensure project root is in python path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.predict_audio import SERAudioPredictor

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("ser-app")

# --- Constants ---
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
STARTUP_TIME = None
PREDICTOR: Optional[SERAudioPredictor] = None

# --- Emotion Emoji & Color Map ---
EMOTION_COLORS = {
    "anger":   "#EF4444",
    "disgust": "#22C55E",
    "fear":    "#A855F7",
    "happy":   "#FBBF24",
    "neutral": "#94A3B8",
    "sad":     "#3B82F6",
}

EMOTION_EMOJI = {
    "anger":   "😡",
    "disgust": "🤢",
    "fear":    "😨",
    "happy":   "😊",
    "neutral": "😐",
    "sad":     "😢",
}


# ──────────────────────────────────────────────
# Pydantic Schemas
# ──────────────────────────────────────────────

class FeaturesRequest(BaseModel):
    """Request body for /api/predict/features endpoint."""
    features: List[float] = Field(
        ...,
        min_length=48,
        max_length=48,
        description="Array of exactly 48 acoustic features."
    )

class PredictionResult(BaseModel):
    """Structured emotion prediction response."""
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: float
    dsp_latency_ms: Optional[float] = None
    total_latency_ms: Optional[float] = None
    tier_evaluated: Optional[str] = None
    confidence_calibrated: Optional[bool] = None
    routing_reason: Optional[str] = None
    margin: Optional[float] = None
    entropy: Optional[float] = None

class BatchAudioResult(BaseModel):
    """Structured emotion prediction response for a single file in batch processing."""
    filename: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: float
    dsp_latency_ms: Optional[float] = None
    total_latency_ms: Optional[float] = None
    tier_evaluated: Optional[str] = None
    confidence_calibrated: Optional[bool] = None
    routing_reason: Optional[str] = None
    margin: Optional[float] = None
    entropy: Optional[float] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    uptime_seconds: float
    classes: List[str]
    feature_count: int

class ModelInfoResponse(BaseModel):
    """Model metadata response."""
    model_name: str
    classes: List[str]
    feature_count: int
    metrics: Dict[str, Any]
    preprocessing_pipeline: List[str]


# ──────────────────────────────────────────────
# FastAPI Application & Lifespan Management
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model assets at startup, cleanup at shutdown."""
    global PREDICTOR, STARTUP_TIME
    logger.info("Loading SER model assets from best_model/...")
    t0 = time.perf_counter()
    try:
        PREDICTOR = SERAudioPredictor()
        elapsed = (time.perf_counter() - t0) * 1000.0
        STARTUP_TIME = time.time()
        logger.info(
            f"Model loaded successfully in {elapsed:.0f}ms "
            f"({len(PREDICTOR.classes)} classes: {PREDICTOR.classes})"
        )
    except Exception as e:
        logger.exception(f"FATAL: Failed to load model assets: {e}")
        raise
    yield
    logger.info("Shutting down SER web application.")


app = FastAPI(
    title="Saggin SER — Speech Emotion Recognition",
    description="Real-time emotion classification from audio using Optuna-tuned LightGBM.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
cors_origins_env = os.environ.get("CORS_ORIGINS", "*")
cors_origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus Telemetry Instrumentation
try:
    from prometheus_fastapi_instrumentator import Instrumentator
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
    logger.info("Prometheus telemetry instrumented at /metrics")
except Exception as e:
    logger.warning(f"Prometheus instrumentation unavailable: {e}")


# ──────────────────────────────────────────────
# REST Endpoints
# ──────────────────────────────────────────────

@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health probe — returns model status, uptime, and class definitions."""
    return HealthResponse(
        status="healthy" if PREDICTOR else "unhealthy",
        model_loaded=PREDICTOR is not None,
        uptime_seconds=round(time.time() - STARTUP_TIME, 2) if STARTUP_TIME else 0.0,
        classes=list(PREDICTOR.classes) if PREDICTOR else [],
        feature_count=48,
    )


@app.get("/api/health/live", tags=["System"])
async def liveness_probe():
    """Kubernetes liveness probe — returns HTTP 200 if container process is responsive."""
    return {"status": "alive", "timestamp": time.time()}


@app.get("/api/health/ready", tags=["System"])
async def readiness_probe():
    """Kubernetes readiness probe — returns HTTP 200 if ML model is ready to serve traffic."""
    if not PREDICTOR:
        raise HTTPException(status_code=503, detail="Model assets initializing.")
    return {"status": "ready", "model_loaded": True, "classes": list(PREDICTOR.classes)}


@app.get("/api/model-info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Model metadata endpoint — returns metrics and pipeline details."""
    if not PREDICTOR:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return ModelInfoResponse(
        model_name="LGBM Optuna Tuned (Standalone)",
        classes=list(PREDICTOR.classes),
        feature_count=48,
        metrics={
            "weighted_f1": 0.8700,
            "cohen_kappa": 0.8434,
            "accuracy": 0.8696,
            "test_split": "80/20 stratified",
            "random_state": 42,
        },
        preprocessing_pipeline=[
            "Silence Trimming (top_db=25)",
            "Peak Volume Normalization (0.5 max)",
            "SimpleImputer(strategy='median')",
            "StandardScaler",
            "LabelEncoder (6 classes)",
        ],
    )


@app.post("/api/predict/features", response_model=PredictionResult, tags=["Prediction"])
async def predict_features(request: FeaturesRequest):
    """
    Predict emotion from a 48-element acoustic feature vector.
    Offloaded to worker threadpool to prevent blocking the event loop.
    """
    if not PREDICTOR:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    try:
        X = np.array(request.features, dtype=np.float64).reshape(1, -1)
        result = await run_in_threadpool(PREDICTOR.predict_features, X)
        return PredictionResult(**result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Feature prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@app.post("/api/predict/audio", response_model=PredictionResult, tags=["Prediction"])
async def predict_audio(file: UploadFile = File(..., description="Audio file (.wav, .mp3, .flac, .ogg, .m4a)")):
    """
    Predict emotion from an uploaded audio file.
    Processes audio completely in-memory (BytesIO) off the event loop without disk I/O.
    """
    if not PREDICTOR:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    if file.filename:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported file format '{ext}'. Accepted: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )

    if file.size and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({file.size / (1024*1024):.1f} MB). Maximum: {MAX_UPLOAD_BYTES / (1024*1024):.0f} MB."
        )

    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded audio stream: {e}")

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File body exceeded size limit ({len(content) / (1024*1024):.1f} MB)."
        )

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty audio file provided.")

    try:
        result = await run_in_threadpool(PREDICTOR.predict_audio, content)
        return PredictionResult(**result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Audio prediction failed")
        raise HTTPException(status_code=500, detail=f"Audio processing error: {e}")


@app.post("/api/predict/audio/batch", response_model=List[BatchAudioResult], tags=["Prediction"])
async def predict_audio_batch(files: List[UploadFile] = File(..., description="List of audio files (.wav, .mp3, .flac, .ogg, .m4a)")):
    """
    Predict emotion from a batch of uploaded audio files.
    Processes audio completely in-memory via threadpool execution.
    """
    if not PREDICTOR:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    if not files or len(files) == 0:
        raise HTTPException(status_code=400, detail="No audio files provided in batch upload.")

    if len(files) > 50:
        raise HTTPException(status_code=413, detail=f"Batch size too large ({len(files)} files). Maximum allowed is 50 files per request.")

    filenames = []
    contents = []

    for file in files:
        fname = file.filename or "audio_file"
        filenames.append(fname)

        ext = os.path.splitext(fname)[1].lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported file format '{ext}' in file '{fname}'. Accepted: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )

        if file.size and file.size > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{fname}' too large ({file.size / (1024*1024):.1f} MB). Maximum: {MAX_UPLOAD_BYTES / (1024*1024):.0f} MB."
            )

        try:
            content = await file.read()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read uploaded audio stream for '{fname}': {e}")

        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{fname}' body exceeded size limit ({len(content) / (1024*1024):.1f} MB)."
            )

        if len(content) == 0:
            raise HTTPException(status_code=400, detail=f"Empty audio file provided: '{fname}'.")

        contents.append(content)

    try:
        raw_results = await run_in_threadpool(PREDICTOR.predict_audio_batch, contents)
        batch_results = []
        for fname, res in zip(filenames, raw_results):
            item_dict = dict(res)
            item_dict["filename"] = fname
            batch_results.append(BatchAudioResult(**item_dict))
        return batch_results
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Batch audio prediction failed")
        raise HTTPException(status_code=500, detail=f"Batch audio processing error: {e}")


# ──────────────────────────────────────────────
# Gradio Web Interface
# ──────────────────────────────────────────────


def _build_gradio_app():
    """Constructs the Gradio web interface for SER."""
    import gradio as gr

    CUSTOM_CSS = """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
    :root {
        --color-surface: #0F0F14;
        --color-surface-dim: #1A1A24;
        --color-surface-card: #1E1E2E;
        --color-on-surface: #E8E6F0;
        --color-on-surface-dim: #9896A8;
        --color-primary: #8B5CF6;
        --color-accent: #06B6D4;
        --gradient-primary: linear-gradient(135deg, #8B5CF6 0%, #06B6D4 100%);
    }
    .gradio-container {
        background: linear-gradient(180deg, #0F0F14 0%, #1A1A24 100%) !important;
        font-family: 'Inter', sans-serif !important;
        max-width: 900px !important;
        margin: 0 auto !important;
    }
    .app-header { text-align: center; padding: 32px 16px 16px; }
    .app-header h1 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 800 !important;
        font-size: clamp(1.75rem, 4vw, 2.5rem) !important;
        background: var(--gradient-primary);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -0.03em;
        margin-bottom: 8px !important;
    }
    .app-header p { color: #9896A8 !important; font-size: 1rem; margin: 0 !important; }
    footer { display: none !important; }
    """

    def predict_from_audio(audio_input):
        """Gradio callback for audio prediction."""
        if audio_input is None:
            return {}, "🎤 *Please record audio or upload an audio file to analyze.*"

        try:
            if isinstance(audio_input, tuple):
                sr, audio_data = audio_input
                if audio_data.dtype == np.int16:
                    audio_data = audio_data.astype(np.float32) / 32768.0
                else:
                    audio_data = audio_data.astype(np.float32)
                result = PREDICTOR.predict_audio(audio_data, sample_rate=sr)
            elif isinstance(audio_input, str):
                result = PREDICTOR.predict_audio(audio_input)
            else:
                return {}, "⚠️ *Unsupported audio format.*"

            label = result["predicted_label"]
            conf = result["confidence"]
            probs = result["probabilities"]

            dsp_ms = result.get("dsp_latency_ms", 0)
            inf_ms = result.get("latency_ms", 0)
            total_ms = result.get("total_latency_ms", 0)

            emoji = EMOTION_EMOJI.get(label, "🎵")

            latency_md = f"""### {emoji} Predicted Emotion: **{label.upper()}** ({conf * 100:.1f}% Confidence)

| Metric | Value |
| :--- | :--- |
| **DSP Feature Extraction** | `{dsp_ms:.1f} ms` |
| **Model Inference (LGBM)** | `{inf_ms:.2f} ms` |
| **Total Pipeline Latency** | `{total_ms:.1f} ms` |
"""
            return probs, latency_md

        except Exception as e:
            logger.exception("Gradio prediction error")
            return {}, f"❌ **Error processing audio:** `{str(e)}`"

    def predict_from_audio_batch(file_list):
        """Gradio callback for batch audio prediction."""
        if not file_list:
            return None, "📁 *Please upload one or more audio files to run batch analysis.*"

        try:
            audio_paths = []
            filenames = []
            for file_obj in file_list:
                if isinstance(file_obj, str):
                    audio_paths.append(file_obj)
                    filenames.append(os.path.basename(file_obj))
                elif hasattr(file_obj, "name"):
                    audio_paths.append(file_obj.name)
                    filenames.append(os.path.basename(file_obj.name))

            if not audio_paths:
                return None, "⚠️ *No valid audio files provided.*"

            raw_results = PREDICTOR.predict_audio_batch(audio_paths)

            rows = []
            for fname, res in zip(filenames, raw_results):
                label = res["predicted_label"]
                emoji = EMOTION_EMOJI.get(label, "🎵")
                conf_str = f"{res['confidence'] * 100:.1f}%"
                dsp_ms = round(res.get("dsp_latency_ms", 0), 2)
                inf_ms = round(res.get("latency_ms", 0), 2)
                total_ms = round(res.get("total_latency_ms", 0), 2)
                rows.append([fname, f"{emoji} {label.upper()}", conf_str, dsp_ms, inf_ms, total_ms])

            avg_latency = np.mean([r[5] for r in rows]) if rows else 0.0

            summary_md = f"""### 📊 Batch Evaluation Summary
- **Total Files Analyzed**: `{len(rows)}`
- **Average Pipeline Latency**: `{avg_latency:.2f} ms` per file
"""
            return rows, summary_md

        except Exception as e:
            logger.exception("Gradio batch prediction error")
            return None, f"❌ **Error processing batch audio:** `{str(e)}`"

    _theme = gr.themes.Base(
        primary_hue=gr.themes.colors.violet,
        secondary_hue=gr.themes.colors.cyan,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Inter"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
    ).set(
        body_background_fill="#0F0F14",
        body_background_fill_dark="#0F0F14",
        block_background_fill="#1E1E2E",
        block_background_fill_dark="#1E1E2E",
        block_label_text_color="#E8E6F0",
        block_title_text_color="#E8E6F0",
        body_text_color="#E8E6F0",
        body_text_color_subdued="#9896A8",
        button_primary_background_fill="linear-gradient(135deg, #8B5CF6 0%, #06B6D4 100%)",
        button_primary_text_color="white",
        input_background_fill="#1A1A24",
    )

    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*moved from the Blocks constructor.*")
        demo_ctx = gr.Blocks(
            title="Saggin SER — Speech Emotion Recognition",
            css=CUSTOM_CSS,
            theme=_theme,
        )

    with demo_ctx as demo:
        gr.HTML("""
        <div class="app-header">
            <h1>🎙️ Speech Emotion Recognition (SER)</h1>
            <p>Optuna-Tuned LightGBM Classifier · 87% F1-Score · 48 Acoustic Descriptors</p>
        </div>
        """)

        with gr.Tabs():
            with gr.Tab("🎙️ Single Audio Prediction"):
                with gr.Row():
                    with gr.Column(scale=1):
                        audio_input = gr.Audio(
                            label="🎤 Record Audio or Upload (.wav, .mp3, .flac)",
                            type="filepath",
                            sources=["upload", "microphone"],
                        )
                        predict_btn = gr.Button(
                            "🔍 Detect Emotion",
                            variant="primary",
                            size="lg",
                        )

                        sample_files = [
                            os.path.join("sample_audio", "sample_speech_tone.wav"),
                            os.path.join("sample_audio", "sample_high_pitch.wav"),
                            os.path.join("sample_audio", "sample_low_pitch.wav"),
                        ]
                        existing_samples = [f for f in sample_files if os.path.exists(f)]
                        if existing_samples:
                            gr.Examples(
                                examples=existing_samples,
                                inputs=audio_input,
                                label="⚡ Quick Test Samples (Click one to load)",
                            )

                    with gr.Column(scale=1):
                        label_output = gr.Label(
                            label="🏆 Detected Emotion Probabilities",
                            num_top_classes=6,
                        )
                        latency_output = gr.Markdown(
                            value="*Click 'Detect Emotion' or choose a sample to see performance metrics.*"
                        )

                predict_btn.click(
                    fn=predict_from_audio,
                    inputs=[audio_input],
                    outputs=[label_output, latency_output],
                )

            with gr.Tab("📁 Batch Audio Evaluation"):
                with gr.Row():
                    with gr.Column(scale=1):
                        batch_audio_input = gr.File(
                            label="📁 Upload Multiple Audio Files (.wav, .mp3, .flac)",
                            file_count="multiple",
                            file_types=["audio"],
                        )
                        batch_predict_btn = gr.Button(
                            "📊 Run Batch Analysis",
                            variant="primary",
                            size="lg",
                        )

                    with gr.Column(scale=1):
                        batch_summary_output = gr.Markdown(
                            value="*Upload multiple audio files and click 'Run Batch Analysis' to view predictions.*"
                        )

                batch_df_output = gr.Dataframe(
                    headers=["Filename", "Emotion", "Confidence", "DSP Latency (ms)", "Inference Latency (ms)", "Total Latency (ms)"],
                    datatype=["str", "str", "str", "number", "number", "number"],
                    label="📋 Batch Audio Prediction Results",
                    wrap=True,
                )

                batch_predict_btn.click(
                    fn=predict_from_audio_batch,
                    inputs=[batch_audio_input],
                    outputs=[batch_df_output, batch_summary_output],
                )


        gr.HTML("""
        <div style="text-align: center; padding: 24px 16px 8px; border-top: 1px solid rgba(148, 163, 184, 0.12); margin-top: 24px;">
            <p style="font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: #9896A8;">
                Model: Standalone LightGBM · 48 Features · 6 Classes (anger, disgust, fear, happy, neutral, sad)
            </p>
            <p style="font-family: 'Inter', sans-serif; font-size: 0.7rem; color: #6B6980; margin-top: 4px;">
                API Endpoints: <code style="color: #06B6D4;">/api/predict/audio</code> | <code style="color: #06B6D4;">/api/predict/features</code> | <code style="color: #06B6D4;">/api/health</code>
            </p>
        </div>
        """)

    return demo


# ──────────────────────────────────────────────
# Mount Gradio inside FastAPI
# ──────────────────────────────────────────────

try:
    import gradio as gr
    gradio_app = _build_gradio_app()
    app = gr.mount_gradio_app(app, gradio_app, path="/")
    logger.info("Gradio UI mounted at /")
except ImportError:
    logger.warning("Gradio not installed — running API-only mode.")
except Exception as e:
    logger.warning(f"Failed to mount Gradio UI: {e}. Running API-only mode.")


# ──────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=7860,
        reload=os.environ.get("DEV_MODE", "0") == "1",
        log_level="info",
    )
