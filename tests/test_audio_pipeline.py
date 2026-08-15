"""
Unit tests for Speech Emotion Recognition (SER) core audio feature extractor,
prediction pipeline, and FastAPI REST API endpoints.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import io
import struct
import wave
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_audio_features import extract_48_acoustic_features, FEATURE_COLS_48
from src.predict_audio import SERAudioPredictor


# ──────────────────────────────────────────────
# Feature Extraction Tests
# ──────────────────────────────────────────────

def test_feature_extraction_shape_and_finite():
    # 2 seconds of 16kHz synthetic audio
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2)
    audio_signal = (np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)

    features = extract_48_acoustic_features(audio_signal, sample_rate=sr)

    assert features.shape == (1, 48), f"Expected shape (1, 48), got {features.shape}"
    assert not np.isnan(features).any(), "Extracted features contain NaN values!"
    assert not np.isinf(features).any(), "Extracted features contain Inf values!"
    assert len(FEATURE_COLS_48) == 48

def test_silent_audio_extraction():
    silence = np.zeros(16000, dtype=np.float32)
    features = extract_48_acoustic_features(silence)

    assert features.shape == (1, 48)
    assert not np.isnan(features).any()


# ──────────────────────────────────────────────
# Predictor Tests
# ──────────────────────────────────────────────

def test_predictor_initialization_and_inference():
    predictor = SERAudioPredictor()
    assert len(predictor.classes) == 6
    expected_emotions = {'anger', 'disgust', 'fear', 'happy', 'neutral', 'sad'}
    assert set(predictor.classes) == expected_emotions

    # Test direct feature prediction
    dummy_features = np.random.randn(1, 48)
    res = predictor.predict_features(dummy_features)

    assert "predicted_label" in res
    assert res["predicted_label"] in expected_emotions
    assert "confidence" in res
    assert 0.0 <= res["confidence"] <= 1.0
    assert "probabilities" in res
    assert len(res["probabilities"]) == 6
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-4

def test_audio_pipeline_prediction():
    predictor = SERAudioPredictor()
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5))
    audio_signal = np.sin(2 * np.pi * 300 * t).astype(np.float32)

    res = predictor.predict_audio(audio_signal)

    assert "predicted_label" in res
    assert "dsp_latency_ms" in res
    assert "total_latency_ms" in res
    assert res["total_latency_ms"] > 0.0

def test_batch_feature_prediction():
    predictor = SERAudioPredictor()
    batch_features = np.random.randn(5, 48)
    results = predictor.predict_features(batch_features)

    assert isinstance(results, list)
    assert len(results) == 5
    for item in results:
        assert "predicted_label" in item
        assert "confidence" in item
        assert "probabilities" in item

def test_non_16k_sample_rate_prediction():
    predictor = SERAudioPredictor()
    sr = 44100 # 44.1kHz audio stream
    t = np.linspace(0, 1.0, sr)
    audio_signal = np.sin(2 * np.pi * 440 * t).astype(np.float32)

    res = predictor.predict_audio(audio_signal, sample_rate=44100)
    assert "predicted_label" in res

def test_predict_audio_batch_predictor():
    predictor = SERAudioPredictor()
    sr = 16000
    t1 = np.linspace(0, 1.0, sr)
    audio1 = np.sin(2 * np.pi * 440 * t1).astype(np.float32)
    t2 = np.linspace(0, 1.0, sr)
    audio2 = np.sin(2 * np.pi * 880 * t2).astype(np.float32)

    results = predictor.predict_audio_batch([audio1, audio2])
    assert isinstance(results, list)
    assert len(results) == 2
    for res in results:
        assert "predicted_label" in res
        assert "confidence" in res
        assert "dsp_latency_ms" in res
        assert "total_latency_ms" in res



# ──────────────────────────────────────────────
# FastAPI Endpoint Tests
# ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def api_client():
    """Create a TestClient for the FastAPI app."""
    from fastapi.testclient import TestClient
    from app import app
    with TestClient(app) as client:
        yield client

def _make_wav_bytes(duration_s: float = 1.0, sr: int = 16000, freq: float = 440.0) -> bytes:
    """Generate in-memory WAV file bytes from a sine wave."""
    n_samples = int(sr * duration_s)
    t = np.linspace(0, duration_s, n_samples, endpoint=False)
    audio = (np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio.tobytes())
    buf.seek(0)
    return buf.read()


class TestRootEndpoint:
    def test_root_returns_200(self, api_client):
        resp = api_client.get("/")
        assert resp.status_code == 200

class TestHealthEndpoint:
    def test_health_returns_200(self, api_client):
        resp = api_client.get("/api/health")
        assert resp.status_code == 200

    def test_health_response_structure(self, api_client):
        resp = api_client.get("/api/health")
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["feature_count"] == 48
        assert len(data["classes"]) == 6
        assert data["uptime_seconds"] >= 0

    def test_liveness_probe_returns_200(self, api_client):
        resp = api_client.get("/api/health/live")
        assert resp.status_code == 200
        assert resp.json()["status"] == "alive"

    def test_readiness_probe_returns_200(self, api_client):
        resp = api_client.get("/api/health/ready")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ready"
        assert resp.json()["model_loaded"] is True

    def test_prometheus_metrics_endpoint(self, api_client):
        resp = api_client.get("/metrics")
        assert resp.status_code == 200
        assert "http_requests" in resp.text or "python_gc" in resp.text or "process_cpu_seconds_total" in resp.text


class TestModelInfoEndpoint:
    def test_model_info_returns_200(self, api_client):
        resp = api_client.get("/api/model-info")
        assert resp.status_code == 200

    def test_model_info_structure(self, api_client):
        data = api_client.get("/api/model-info").json()
        assert data["model_name"] == "LGBM Optuna Tuned (Standalone)"
        assert len(data["classes"]) == 6
        assert data["feature_count"] == 48
        assert "weighted_f1" in data["metrics"]
        assert data["metrics"]["weighted_f1"] == 0.87


class TestPredictFeaturesEndpoint:
    def test_valid_48_features(self, api_client):
        features = np.random.randn(48).tolist()
        resp = api_client.post("/api/predict/features", json={"features": features})
        assert resp.status_code == 200
        data = resp.json()
        assert "predicted_label" in data
        assert data["predicted_label"] in {"anger", "disgust", "fear", "happy", "neutral", "sad"}
        assert 0.0 <= data["confidence"] <= 1.0
        assert len(data["probabilities"]) == 6

    def test_wrong_feature_count_rejected(self, api_client):
        features = [0.1] * 10  # Only 10 features
        resp = api_client.post("/api/predict/features", json={"features": features})
        assert resp.status_code == 422  # Validation error

    def test_empty_features_rejected(self, api_client):
        resp = api_client.post("/api/predict/features", json={"features": []})
        assert resp.status_code == 422

    def test_extreme_features_handled(self, api_client):
        """Test that extreme/outlier feature values are handled gracefully by the imputer."""
        features = [1e10] * 48  # Extreme but JSON-valid values
        resp = api_client.post("/api/predict/features", json={"features": features})
        # Extreme values should be handled by scaler — should still return 200
        assert resp.status_code == 200


class TestPredictAudioEndpoint:
    def test_valid_wav_upload(self, api_client):
        wav_data = _make_wav_bytes(duration_s=1.0)
        resp = api_client.post(
            "/api/predict/audio",
            files={"file": ("test.wav", wav_data, "audio/wav")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "predicted_label" in data
        assert data["predicted_label"] in {"anger", "disgust", "fear", "happy", "neutral", "sad"}
        assert data["dsp_latency_ms"] is not None
        assert data["total_latency_ms"] is not None

    def test_empty_file_rejected(self, api_client):
        resp = api_client.post(
            "/api/predict/audio",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert resp.status_code == 400

    def test_unsupported_extension_rejected(self, api_client):
        resp = api_client.post(
            "/api/predict/audio",
            files={"file": ("test.txt", b"not audio data", "text/plain")},
        )
        assert resp.status_code == 422

    def test_no_file_returns_error(self, api_client):
        resp = api_client.post("/api/predict/audio")
        assert resp.status_code == 422


class TestPredictAudioBatchEndpoint:
    def test_valid_batch_wav_upload(self, api_client):
        wav_data_1 = _make_wav_bytes(duration_s=1.0, freq=440.0)
        wav_data_2 = _make_wav_bytes(duration_s=0.8, freq=880.0)
        wav_data_3 = _make_wav_bytes(duration_s=1.2, freq=220.0)

        files = [
            ("files", ("audio1.wav", wav_data_1, "audio/wav")),
            ("files", ("audio2.wav", wav_data_2, "audio/wav")),
            ("files", ("audio3.wav", wav_data_3, "audio/wav")),
        ]

        resp = api_client.post("/api/predict/audio/batch", files=files)
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) == 3

        for i, item in enumerate(data):
            assert "filename" in item
            assert item["filename"] == f"audio{i+1}.wav"
            assert "predicted_label" in item
            assert item["predicted_label"] in {"anger", "disgust", "fear", "happy", "neutral", "sad"}
            assert 0.0 <= item["confidence"] <= 1.0
            assert "probabilities" in item
            assert len(item["probabilities"]) == 6
            assert "latency_ms" in item
            assert "dsp_latency_ms" in item
            assert "total_latency_ms" in item

    def test_empty_batch_rejected(self, api_client):
        resp = api_client.post("/api/predict/audio/batch")
        assert resp.status_code == 422

    def test_empty_file_in_batch_rejected(self, api_client):
        wav_data = _make_wav_bytes(duration_s=1.0)
        files = [
            ("files", ("valid.wav", wav_data, "audio/wav")),
            ("files", ("empty.wav", b"", "audio/wav")),
        ]
        resp = api_client.post("/api/predict/audio/batch", files=files)
        assert resp.status_code == 400

    def test_invalid_extension_in_batch_rejected(self, api_client):
        wav_data = _make_wav_bytes(duration_s=1.0)
        files = [
            ("files", ("valid.wav", wav_data, "audio/wav")),
            ("files", ("invalid.txt", b"invalid data", "text/plain")),
        ]
        resp = api_client.post("/api/predict/audio/batch", files=files)
        assert resp.status_code == 422

