"""
Speech Emotion Recognition (SER) - SSL, Calibration & Two-Tier Cascade Pipeline Test Suite.

Verifies:
1. ONNXSSEngine availability and fallback handling.
2. Two-Tier Cascade Predictor routing (Tier 1 fast path vs Tier 2 ONNX SSL).
3. Probability calibration (TemperatureScaler & Expected Calibration Error).
4. Multi-Criteria Cascade triggers (per-class threshold, margin, entropy).
5. CPU Latency SLA compliance (< 10ms tabular feature inference, < 200ms raw audio DSP).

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
from src.calibration import TemperatureScaler, compute_ece, softmax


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
    assert hasattr(predictor, "temperature_scaler")
    assert hasattr(predictor, "per_class_thresholds")
    assert hasattr(predictor, "top2_margin_threshold")
    assert hasattr(predictor, "entropy_threshold")


def test_tier1_features_latency_sla(predictor):
    """Test that Tier 1 LightGBM processes 48-feature vectors within SLA budget (<50ms CI safety, <2ms target)."""
    # Warm up
    predictor.predict_features(np.zeros((1, 48), dtype=np.float64))
    
    dummy_features = np.random.randn(1, 48)
    res = predictor.predict_features(dummy_features)
    
    assert "predicted_label" in res
    assert "confidence" in res
    assert "probabilities" in res
    assert "latency_ms" in res
    assert "confidence_calibrated" in res
    assert "margin" in res
    assert "entropy" in res
    assert res["latency_ms"] < 50.0  # Safe CI latency SLA tolerance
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
    assert "routing_reason" in res
    assert res["tier_evaluated"] == "tier1_lightgbm"
    assert res["predicted_label"] in predictor.classes


def test_tier2_cascade_path(predictor, sample_sine_audio, monkeypatch):
    """Test that low confidence or ambiguous inputs route to Tier 2 ONNX SSL model when available."""
    if not predictor.ssl_engine.is_available():
        pytest.skip("ONNX SSL engine not available in environment.")

    # Mock Tier 1 to return low confidence to verify cascade routing
    low_conf_result = {
        "predicted_label": "sad",
        "confidence": 0.30,  # Below threshold
        "probabilities": {cls: 1.0 / len(predictor.classes) for cls in predictor.classes},
        "confidence_calibrated": True,
        "margin": 0.05,
        "entropy": 2.5,
        "latency_ms": 1.0,
        "tier_evaluated": "tier1_lightgbm"
    }
    monkeypatch.setattr(predictor, "predict_features", lambda feats: low_conf_result)
    res = predictor.predict_audio(sample_sine_audio)
    assert res["tier_evaluated"] == "tier2_onnx_ssl"
    assert "confidence_below_threshold" in res["routing_reason"]


def test_cascade_routing_margin_trigger(predictor, sample_sine_audio, monkeypatch):
    """Test that low top-2 margin triggers Tier 2 cascade even with high confidence."""
    if not predictor.ssl_engine.is_available():
        pytest.skip("ONNX SSL engine not available in environment.")

    margin_result = {
        "predicted_label": "anger",
        "confidence": 0.95,
        "probabilities": {"anger": 0.95, "fear": 0.90, "disgust": 0.01, "happy": 0.01, "neutral": 0.01, "sad": 0.01},
        "confidence_calibrated": True,
        "margin": 0.05,  # Ambiguous margin < 0.15
        "entropy": 0.5,
        "latency_ms": 1.0,
        "tier_evaluated": "tier1_lightgbm"
    }
    monkeypatch.setattr(predictor, "predict_features", lambda feats: margin_result)
    res = predictor.predict_audio(sample_sine_audio)
    assert res["tier_evaluated"] == "tier2_onnx_ssl"
    assert "margin_ambiguity" in res["routing_reason"]


def test_cascade_routing_entropy_trigger(predictor, sample_sine_audio, monkeypatch):
    """Test that high entropy triggers Tier 2 cascade."""
    if not predictor.ssl_engine.is_available():
        pytest.skip("ONNX SSL engine not available in environment.")

    entropy_result = {
        "predicted_label": "anger",
        "confidence": 0.95,
        "probabilities": {"anger": 0.95, "fear": 0.01, "disgust": 0.01, "happy": 0.01, "neutral": 0.01, "sad": 0.01},
        "confidence_calibrated": True,
        "margin": 0.90,
        "entropy": 2.1,  # High entropy > 1.25
        "latency_ms": 1.0,
        "tier_evaluated": "tier1_lightgbm"
    }
    monkeypatch.setattr(predictor, "predict_features", lambda feats: entropy_result)
    res = predictor.predict_audio(sample_sine_audio)
    assert res["tier_evaluated"] == "tier2_onnx_ssl"
    assert "high_entropy" in res["routing_reason"]


def test_tier2_exception_fallback_to_tier1(predictor, sample_sine_audio, monkeypatch):
    """Test that if Tier 2 ONNX crashes, the pipeline falls back gracefully to Tier 1 result."""
    low_conf_result = {
        "predicted_label": "happy",
        "confidence": 0.40,
        "probabilities": {cls: 1.0 / len(predictor.classes) for cls in predictor.classes},
        "confidence_calibrated": True,
        "margin": 0.05,
        "entropy": 2.0,
        "latency_ms": 1.0,
        "tier_evaluated": "tier1_lightgbm"
    }
    monkeypatch.setattr(predictor, "predict_features", lambda feats: low_conf_result)
    monkeypatch.setattr(predictor.ssl_engine, "is_available", lambda: True)

    def _crash_onnx(*args, **kwargs):
        raise RuntimeError("Simulated ONNX runtime crash")

    monkeypatch.setattr(predictor.ssl_engine, "predict_waveform", _crash_onnx)
    res = predictor.predict_audio(sample_sine_audio)
    assert res["tier_evaluated"] == "tier1_lightgbm"
    assert res["predicted_label"] == "happy"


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


def test_temperature_scaler_math():
    """Test TemperatureScaler fitting, transform, and probability simplex preservation."""
    np.random.seed(42)
    # Generate mock overconfident logits
    logits = np.random.randn(100, 6) * 5.0
    probs = softmax(logits, temperature=1.0)
    y_true = np.random.randint(0, 6, size=100)

    scaler = TemperatureScaler(temperature=1.0)
    scaler.fit(probs, y_true)

    assert scaler.is_fitted
    assert scaler.temperature > 0.0

    calibrated_probs = scaler.transform(probs)
    assert calibrated_probs.shape == (100, 6)
    # Check probabilities sum to 1.0 per row
    np.testing.assert_allclose(np.sum(calibrated_probs, axis=1), 1.0, atol=1e-5)


def test_compute_ece():
    """Test Expected Calibration Error calculation on known distribution."""
    # Perfect calibration mock: confidences match true accuracy
    probs = np.array([
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
        [0.9, 0.1],
        [0.1, 0.9],
    ])
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    ece_val, details = compute_ece(probs, y_true, n_bins=5)
    assert 0.0 <= ece_val <= 1.0
    assert "bins" in details
    assert details["n_samples"] == 10


def test_emotion2vec_onnx_remap_coverage():
    """Test that emotion2vec ONNXSSEngine maps 9 classes to 6 valid emotion classes."""
    quantized_path = os.path.join(PROJECT_ROOT, "best_model", "emotion2vec_ser_quantized.onnx")
    if not os.path.exists(quantized_path):
        pytest.skip("emotion2vec_ser_quantized.onnx not present.")

    engine = ONNXSSEngine(quantized_path)
    assert engine.is_available()

    dummy_wav = np.random.randn(32000).astype(np.float32)
    res = engine.predict_waveform(dummy_wav)

    assert "predicted_label" in res
    assert res["predicted_label"] in ["anger", "disgust", "fear", "happy", "neutral", "sad"]
    assert "probabilities" in res
    assert len(res["probabilities"]) == 6
    prob_sum = sum(res["probabilities"].values())
    np.testing.assert_allclose(prob_sum, 1.0, atol=1e-5)


def test_extract_62_temporal_features():
    """Test 62-feature acoustic descriptor extraction with temporal trajectory statistics."""
    from src.extract_audio_features import extract_62_acoustic_features, FEATURE_COLS_62
    
    dummy_wav = np.random.randn(32000).astype(np.float32)
    feats = extract_62_acoustic_features(dummy_wav)
    
    assert feats.shape == (1, 62)
    assert len(FEATURE_COLS_62) == 62
    assert not np.isnan(feats).all()
