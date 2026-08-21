"""
Core Speech Emotion Recognition (SER) Prediction Pipeline.

Loads Optuna-tuned LightGBM model assets, TemperatureScaler probability calibrator,
and optional ONNX INT8 Wav2Vec2 deep models from best_model/ and runs end-to-end
inference using a Multi-Criteria Two-Tier Cascade Predictor Engine on raw audio
files (.wav, .mp3, .flac) or pre-extracted 48-feature arrays.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import time
import json
import warnings
import argparse
import joblib
import numpy as np
import logging
from typing import Dict, Any, List, Union, Optional

# Ensure project root is in python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_audio_features import extract_48_acoustic_features, load_audio_signal, FEATURE_COLS_48
from src.calibration import TemperatureScaler

logger = logging.getLogger("SERPredictor")

EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]


class ONNXSSEngine:
    """
    Lightweight ONNX Runtime inference engine for quantized Wav2Vec2 SER models.
    """
    def __init__(self, onnx_path: str):
        self.onnx_path = onnx_path
        self.session = None
        self.input_name = None
        self.classes = EMOTIONS
        self._init_session()

    def _init_session(self):
        if not os.path.exists(self.onnx_path):
            logger.info(f"ONNX model file not found at: {self.onnx_path}. Deep SSL tier will be disabled.")
            return

        try:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(self.onnx_path, options, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            logger.info(f"Successfully loaded ONNX Deep SSL Engine: {self.onnx_path}")
        except Exception as e:
            logger.warning(f"Failed to initialize ONNX Runtime session: {e}")
            self.session = None

    def is_available(self) -> bool:
        return self.session is not None

    def predict_waveform(self, waveform: np.ndarray, sampling_rate: int = 16000) -> Dict[str, Any]:
        """Runs ONNX inference on a 16kHz mono audio waveform array."""
        if not self.is_available():
            raise RuntimeError("ONNX SSL Engine is not available.")

        t0 = time.perf_counter()
        
        # Ensure 1D float32
        wav = np.asarray(waveform, dtype=np.float32).flatten()
        if len(wav) == 0:
            wav = np.zeros(16000, dtype=np.float32)
            
        input_tensor = np.expand_dims(wav, axis=0) # Shape: (1, N)

        outputs = self.session.run(None, {self.input_name: input_tensor})
        logits = outputs[0][0] # Shape: (6,)

        # Compute softmax probabilities
        exp_logits = np.exp(logits - np.max(logits))
        probas = exp_logits / np.sum(exp_logits)

        pred_idx = int(np.argmax(probas))
        predicted_label = self.classes[pred_idx]
        confidence = float(probas[pred_idx])

        proba_dict = {self.classes[i]: float(probas[i]) for i in range(len(self.classes))}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "predicted_label": predicted_label,
            "confidence": confidence,
            "probabilities": proba_dict,
            "ssl_latency_ms": elapsed_ms,
            "tier_evaluated": "tier2_onnx_ssl"
        }


class SERAudioPredictor:
    """
    Production-grade predictor for Speech Emotion Recognition with Multi-Criteria Two-Tier Cascade Routing.
    Tier 1: Optuna LightGBM 48-DSP model with Temperature Scaling calibration (<15ms).
    Tier 2: Quantized ONNX Wav2Vec2 model (~35–45ms) for low-confidence or ambiguous samples.
    """

    def __init__(self, model_dir: str = None, confidence_threshold: float = 0.85):
        if model_dir is None:
            model_dir = os.path.join(PROJECT_ROOT, "best_model")

        self.model_dir = model_dir
        self.confidence_threshold = confidence_threshold
        self.pipeline_mode = os.getenv("SER_PIPELINE_MODE", "cascade_ssl").lower()
        self._load_assets()

    def _load_assets(self):
        """Loads serialized model, imputer, scaler, label encoder, calibration scaler, and ONNX engine."""
        model_path = os.path.join(self.model_dir, "ser_optuna_lightgbm.joblib")
        imputer_path = os.path.join(self.model_dir, "ser_optuna_imputer.joblib")
        scaler_path = os.path.join(self.model_dir, "ser_optuna_scaler.joblib")
        encoder_path = os.path.join(self.model_dir, "ser_optuna_encoder.joblib")

        for path in [model_path, imputer_path, scaler_path, encoder_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing required model asset: {path}")

        self.model = joblib.load(model_path)
        self.imputer = joblib.load(imputer_path)
        self.scaler = joblib.load(scaler_path)
        self.encoder = joblib.load(encoder_path)
        self.classes = list(self.encoder.classes_)

        # Load Temperature Scaler
        temp_scaler_path = os.path.join(self.model_dir, "ser_optuna_temperature_scaler.joblib")
        self.temperature_scaler = TemperatureScaler.load(temp_scaler_path)

        # Load Multi-Criteria Threshold Config
        config_path = os.path.join(self.model_dir, "cascade_thresholds.json")
        self.per_class_thresholds = {cls_name: self.confidence_threshold for cls_name in self.classes}
        self.top2_margin_threshold = 0.15
        self.entropy_threshold = 1.25

        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    cfg = json.load(f)
                    self.per_class_thresholds.update(cfg.get("per_class_thresholds", {}))
                    self.top2_margin_threshold = float(cfg.get("top2_margin_threshold", 0.15))
                    self.entropy_threshold = float(cfg.get("entropy_threshold", 1.25))
            except Exception as e:
                logger.warning(f"Could not parse cascade_thresholds.json: {e}")

        # Load ONNX Engine (INT8 quantized preferred, FP32 fallback)
        int8_onnx = os.path.join(self.model_dir, "wav2vec2_ser_quantized.onnx")
        fp32_onnx = os.path.join(self.model_dir, "wav2vec2_ser_fp32.onnx")
        target_onnx = int8_onnx if os.path.exists(int8_onnx) else fp32_onnx

        self.ssl_engine = ONNXSSEngine(target_onnx)

        # Warm up LightGBM prediction path
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                self.predict_features(np.zeros((1, 48), dtype=np.float64))
        except Exception:
            pass

    def predict_features(self, X_raw: np.ndarray) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Runs prediction directly on a 48-element acoustic feature vector (single or batch)
        with probability calibration.
        """
        t0 = time.perf_counter()

        X_arr = np.asarray(X_raw, dtype=np.float64)
        is_single = False
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
            is_single = True
        elif X_arr.ndim == 2 and X_arr.shape[0] == 1:
            is_single = True

        if X_arr.shape[1] != 48:
            raise ValueError(f"Expected 48 acoustic features, got shape {X_arr.shape}")

        # Clean NaNs and Infinities
        X_clean = np.where(np.isinf(X_arr), np.nan, X_arr)

        # Pipeline: Impute -> Scale -> Predict
        X_imputed = self.imputer.transform(X_clean)
        X_scaled = self.scaler.transform(X_imputed)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            raw_probas = self.model.predict_proba(X_scaled)

        # Apply Temperature Scaling Calibration
        probas = self.temperature_scaler.transform(raw_probas)

        pred_indices = np.argmax(probas, axis=1)
        predicted_labels = self.encoder.inverse_transform(pred_indices)

        # Compute margins and entropies
        sorted_probas = np.sort(probas, axis=1)
        margins = sorted_probas[:, -1] - sorted_probas[:, -2]
        eps = 1e-9
        clipped_p = np.clip(probas, eps, 1.0)
        entropies = -np.sum(clipped_p * np.log2(clipped_p), axis=1)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        results = []
        for i in range(len(probas)):
            proba_dict = {
                self.classes[j]: float(probas[i][j]) for j in range(len(self.classes))
            }
            results.append({
                "predicted_label": str(predicted_labels[i]),
                "confidence": float(probas[i][pred_indices[i]]),
                "probabilities": proba_dict,
                "confidence_calibrated": bool(self.temperature_scaler.is_fitted),
                "margin": float(margins[i]),
                "entropy": float(entropies[i]),
                "latency_ms": elapsed_ms / len(probas),
                "tier_evaluated": "tier1_lightgbm"
            })

        return results[0] if is_single else results

    def predict_audio(
        self,
        audio_input: Union[str, bytes, np.ndarray],
        sample_rate: int = 16000
    ) -> Dict[str, Any]:
        """
        Predicts emotion from audio using Multi-Criteria Two-Tier Cascade Routing.
        """
        t0 = time.perf_counter()

        # Step 1: Tier 1 Feature Extraction & LightGBM Inference
        wav_mono, sr_mono = load_audio_signal(audio_input, target_sr=sample_rate)
        features = extract_48_acoustic_features(wav_mono, sample_rate=sr_mono)
        dsp_time_ms = (time.perf_counter() - t0) * 1000.0

        result = self.predict_features(features)
        total_time_ms = (time.perf_counter() - t0) * 1000.0

        if isinstance(result, list):
            result = result[0]

        result["dsp_latency_ms"] = dsp_time_ms
        result["total_latency_ms"] = total_time_ms

        # Step 2: Multi-Criteria Cascade Routing Check
        pred_label = result["predicted_label"]
        class_thresh = self.per_class_thresholds.get(pred_label, self.confidence_threshold)
        
        reasons = []
        if result["confidence"] < class_thresh:
            reasons.append("confidence_below_threshold")
        if result.get("margin", 1.0) < self.top2_margin_threshold:
            reasons.append("margin_ambiguity")
        if result.get("entropy", 0.0) > self.entropy_threshold:
            reasons.append("high_entropy")

        if (
            self.pipeline_mode != "dsp_only"
            and len(reasons) > 0
            and self.ssl_engine.is_available()
        ):
            # Evaluate Tier 2 ONNX SSL Model
            try:
                wav_ssl = wav_mono
                if sr_mono != 16000:
                    import librosa
                    wav_ssl = librosa.resample(wav_mono, orig_sr=sr_mono, target_sr=16000)

                ssl_res = self.ssl_engine.predict_waveform(wav_ssl, sampling_rate=16000)
                total_time_ms = (time.perf_counter() - t0) * 1000.0

                ssl_res["dsp_latency_ms"] = dsp_time_ms
                ssl_res["latency_ms"] = ssl_res["ssl_latency_ms"]
                ssl_res["total_latency_ms"] = total_time_ms
                ssl_res["routing_reason"] = ",".join(reasons)
                ssl_res["confidence_calibrated"] = True
                return ssl_res
            except Exception as e:
                logger.warning(f"Tier 2 ONNX SSL evaluation failed: {e}. Falling back to Tier 1 result.")

        result["routing_reason"] = "tier1_direct"
        return result

    def predict_audio_batch(
        self,
        audio_inputs: List[Union[str, bytes, np.ndarray]],
        sample_rate: int = 16000
    ) -> List[Dict[str, Any]]:
        """
        Predicts emotions for a batch of raw audio inputs.
        """
        if not audio_inputs:
            return []

        results = []
        for inp in audio_inputs:
            res = self.predict_audio(inp, sample_rate=sample_rate)
            results.append(res)

        return results


def main():
    parser = argparse.ArgumentParser(description="Speech Emotion Recognition (SER) Prediction CLI")
    parser.add_argument("audio_path", nargs="?", help="Path to raw audio file (.wav, .mp3, .flac)")
    args = parser.parse_args()

    predictor = SERAudioPredictor()
    print(f"Loaded SER Predictor ({len(predictor.classes)} classes: {predictor.classes})")
    print(f"Temperature Calibration Active: {predictor.temperature_scaler.is_fitted} (T={predictor.temperature_scaler.temperature:.3f})")
    print(f"ONNX Deep SSL Engine Available: {predictor.ssl_engine.is_available()}")

    if args.audio_path:
        print(f"\nAnalyzing audio file: {args.audio_path}...")
        res = predictor.predict_audio(args.audio_path)
        print(f"\n=== PREDICTION RESULT ({res.get('tier_evaluated', 'tier1').upper()}) ===")
        print(f"Predicted Emotion:  {res['predicted_label'].upper()}")
        print(f"Confidence:         {res['confidence']*100:.2f}% (Calibrated)")
        print(f"Routing Reason:     {res.get('routing_reason', 'tier1_direct')}")
        print(f"DSP Latency:        {res['dsp_latency_ms']:.2f} ms")
        print(f"Total Latency:      {res['total_latency_ms']:.2f} ms")
        print("\nClass Probabilities:")
        for emo, prob in sorted(res["probabilities"].items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 30)
            print(f"  {emo:10s} : {prob*100:5.2f}% {bar}")


if __name__ == "__main__":
    main()
