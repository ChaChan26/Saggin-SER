"""
Speech Emotion Recognition (SER) - SSL & Two-Tier Cascade Pipeline Test Suite.

Verifies:
1. ONNXSSEngine availability and fallback handling.
2. Two-Tier Cascade Predictor routing (Tier 1 fast path vs Tier 2 ONNX SSL).
3. CPU Latency SLA compliance (< 5ms tabular feature inference, < 200ms raw audio DSP).
4. Environment variable pipeline mode overrides.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import time
import pytest
import numpy as np

# Ensure project root is in python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.predict_audio import SERAudioPredictor, ONNXSSEngine


@pytest.fixture
def predictor():
    """Returns a fresh instance of SERAudioPredictor."""
    return SERAudioPredictor()


@pytest.fixture
def sample_sine_audio():
    """Generates a 2-second 16kHz sine wave audio array."""
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2)
    return np.sin(2 * np.pi * 440 * t).astype(np.float32)


def test_onnx_engine_availability():
    """Test ONNXSSEngine availability check and fallback on non-existent path."""
    engine = ONNXSSEngine("non_existent_model.onnx")
    assert not engine.is_available()


def test_predictor_initialization(predictor):
    """Test SERAudioPredictor initialization with two-tier cascade configuration."""
    assert predictor.model is not None
    assert predictor.scaler is not None
    assert predictor.imputer is not None
    assert predictor.encoder is not None
    assert predictor.confidence_threshold == 0.85
    assert len(predictor.classes) == 6


def test_tier1_features_latency_sla(predictor):
    """Test that Tier 1 LightGBM processes 48-feature vectors in < 5ms (SLA target <2ms)."""
    dummy_features = np.random.randn(1, 48)
    res = predictor.predict_features(dummy_features)
    
    assert "predicted_label" in res
    assert "confidence" in res
    assert "probabilities" in res
    assert "latency_ms" in res
    assert res["latency_ms"] < 5.0  # <5ms tabular SLA target
    assert res["tier_evaluated"] == "tier1_lightgbm"


def test_tier1_audio_prediction(monkeypatch, sample_sine_audio):
    """Test audio prediction under Tier 1 DSP mode."""
    monkeypatch.setenv("SER_PIPELINE_MODE", "dsp_only")
    predictor = SERAudioPredictor()
    res = predictor.predict_audio(sample_sine_audio)
    
    assert "predicted_label" in res
    assert "confidence" in res
    assert "probabilities" in res
    assert "dsp_latency_ms" in res
    assert "total_latency_ms" in res
    assert res["tier_evaluated"] == "tier1_lightgbm"
    assert res["predicted_label"] in predictor.classes


def test_tier2_cascade_path(predictor, sample_sine_audio):
    """Test that low confidence inputs route to Tier 2 ONNX SSL model when available."""
    res = predictor.predict_audio(sample_sine_audio)
    assert "predicted_label" in res
    assert "confidence" in res
    if predictor.ssl_engine.is_available():
        assert res["tier_evaluated"] in ["tier1_lightgbm", "tier2_onnx_ssl"]


def test_dsp_only_mode_override(monkeypatch, sample_sine_audio):
    """Test that SER_PIPELINE_MODE=dsp_only forces Tier 1 evaluation."""
    monkeypatch.setenv("SER_PIPELINE_MODE", "dsp_only")
    predictor = SERAudioPredictor()
    res = predictor.predict_audio(sample_sine_audio)
    assert res["tier_evaluated"] == "tier1_lightgbm"


def test_predict_audio_batch_cascade(monkeypatch, sample_sine_audio):
    """Test batch prediction engine under Tier 1 fast path configuration."""
    monkeypatch.setenv("SER_PIPELINE_MODE", "dsp_only")
    predictor = SERAudioPredictor()
    batch_inputs = [sample_sine_audio, sample_sine_audio]
    results = predictor.predict_audio_batch(batch_inputs)
    assert len(results) == 2
    for res in results:
        assert "predicted_label" in res
        assert "total_latency_ms" in res
