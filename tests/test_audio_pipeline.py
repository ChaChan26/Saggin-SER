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
    assert np.isnan(features).all()

    # Verify predictor handles silence gracefully via SimpleImputer median imputation
    predictor = SERAudioPredictor()
    res = predictor.predict_audio(silence)
    assert res["predicted_label"] in predictor.classes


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
        assert data["model_name"] == "LGBM Optuna Tuned + Two-Tier Cascade"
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

    def test_extensionless_file_rejected(self, api_client):
        wav_data = _make_wav_bytes(duration_s=0.5)
        resp = api_client.post(
            "/api/predict/audio",
            files={"file": ("audio_no_ext", wav_data, "application/octet-stream")},
        )
        assert resp.status_code == 422

    def test_corrupted_audio_file_returns_400(self, api_client):
        corrupt_data = b"NOT_A_VALID_RIFF_WAVE_HEADER_JUST_RANDOM_GARBAGE_BYTES"
        files = {"file": ("corrupt.wav", corrupt_data, "audio/wav")}
        resp = api_client.post("/api/predict/audio", files=files)
        assert resp.status_code == 400
        assert "Unable to decode audio payload" in resp.json()["detail"]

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

    def test_batch_error_field_preserved_in_json(self, api_client):
        valid_wav = _make_wav_bytes(duration_s=0.5)
        corrupt_wav = b"GARBAGE_HEADER_CORRUPTED"
        files = [
            ("files", ("good.wav", valid_wav, "audio/wav")),
            ("files", ("bad.wav", corrupt_wav, "audio/wav")),
        ]
        resp = api_client.post("/api/predict/audio/batch", files=files)
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert data[0]["predicted_label"] in {"anger", "disgust", "fear", "happy", "neutral", "sad"}
        assert data[1]["predicted_label"] == "error"
        assert "error" in data[1]
        assert data[1]["error"] is not None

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

    def test_batch_exceeding_max_limit_rejected(self, api_client):
        wav_data = _make_wav_bytes(duration_s=0.1)
        files = [("files", (f"audio_{i}.wav", wav_data, "audio/wav")) for i in range(51)]
        resp = api_client.post("/api/predict/audio/batch", files=files)
        assert resp.status_code == 413

    def test_batch_aggregate_size_limit_rejected(self, api_client):
        # 6 files of 9MB = 54MB (exceeds 50MB aggregate limit)
        dummy_chunk = b"RIFF" + b"\x00" * (9 * 1024 * 1024)
        files = [("files", (f"audio_{i}.wav", dummy_chunk, "audio/wav")) for i in range(6)]
        resp = api_client.post("/api/predict/audio/batch", files=files)
        assert resp.status_code == 413
        assert "maximum aggregate size" in resp.json()["detail"]


class TestGradioIntegration:
    def test_gradio_blocks_constructed(self):
        from app import _build_gradio_app
        demo = _build_gradio_app()
        assert demo is not None

    def test_gradio_unsafe_path_rejected(self):
        import tempfile
        from app import _is_safe_audio_path
        assert not _is_safe_audio_path("/etc/passwd")
        assert not _is_safe_audio_path("C:\\Windows\\System32\\config\\SAM")
        assert not _is_safe_audio_path(f"{tempfile.gettempdir()}_malicious/sample.wav")
        assert not _is_safe_audio_path(os.path.join(PROJECT_ROOT, "app.py"))
        assert _is_safe_audio_path(os.path.join(PROJECT_ROOT, "sample_audio", "sample_speech_tone.wav"))


class TestPredictorRobustness:
    def test_feature_cache_hit(self):
        predictor = SERAudioPredictor()
        features = np.random.randn(1, 48)
        
        # First call: populates cache
        res1 = predictor.predict_features(features)
        assert res1["predicted_label"] in predictor.classes

        # Second call: hits cache
        res2 = predictor.predict_features(features)
        assert res2["predicted_label"] == res1["predicted_label"]
        assert res2["confidence"] == res1["confidence"]

    def test_batch_error_isolation(self):
        predictor = SERAudioPredictor()
        valid_wav = _make_wav_bytes(duration_s=0.5)
        corrupt_wav = b"corrupted audio data header"

        results = predictor.predict_audio_batch([valid_wav, corrupt_wav])
        assert len(results) == 2
        # First item should succeed
        assert results[0]["predicted_label"] in predictor.classes
        # Second item should return isolated error dict without crashing the batch
        assert results[1]["predicted_label"] == "error"
        assert "error" in results[1]

    def test_stereo_to_mono_feature_extraction(self):
        sr = 16000
        t = np.linspace(0, 1.0, sr, dtype=np.float32)
        stereo_signal = np.stack([
            np.sin(2 * np.pi * 440 * t, dtype=np.float32),
            np.sin(2 * np.pi * 880 * t, dtype=np.float32)
        ], axis=1)  # shape (16000, 2)
        feats = extract_48_acoustic_features(stereo_signal, sample_rate=sr)
        assert feats.shape == (1, 48)
        assert not np.isnan(feats).any()

    def test_ultra_short_audio_nan_guard(self):
        # 100 samples (< 512 samples)
        short_signal = np.random.randn(100).astype(np.float32)
        feats = extract_48_acoustic_features(short_signal, sample_rate=16000)
        assert feats.shape == (1, 48)
        assert np.isnan(feats).all()

    def test_long_audio_truncation_guard(self):
        # 35 seconds of audio (> 30s max duration)
        sr = 16000
        long_signal = np.random.randn(sr * 35).astype(np.float32)
        feats = extract_48_acoustic_features(long_signal, sample_rate=sr)
        assert feats.shape == (1, 48)
        assert not np.isnan(feats).any()

    def test_uninitialized_predictor_503_response(self, api_client, monkeypatch):
        import app
        monkeypatch.setattr(app, "PREDICTOR", None)

        resp_ready = api_client.get("/api/health/ready")
        assert resp_ready.status_code == 503

        resp_feat = api_client.post("/api/predict/features", json={"features": [0.0] * 48})
        assert resp_feat.status_code == 503

        wav_bytes = _make_wav_bytes(duration_s=0.2)
        resp_audio = api_client.post("/api/predict/audio", files={"file": ("test.wav", wav_bytes, "audio/wav")})
        assert resp_audio.status_code == 503

        resp_batch = api_client.post("/api/predict/audio/batch", files=[("files", ("test.wav", wav_bytes, "audio/wav"))])
        assert resp_batch.status_code == 503

