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
import librosa
import logging
from typing import Dict, Any, List, Union, Optional

# Ensure project root is in python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_audio_features import extract_48_acoustic_features, load_audio_signal, FEATURE_COLS_48
from src.calibration import TemperatureScaler
from src.predict_latency_optimized import FeatureCache

logger = logging.getLogger("SERPredictor")

EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
EMOTION2VEC_9_CLASSES = ["anger", "disgust", "fear", "happy", "neutral", "other", "sad", "surprised", "unk"]


class ONNXSSEngine:
    """
    Lightweight ONNX Runtime inference engine for quantized emotion2vec+ / Wav2Vec2 SER models.
    Supports 9-class foundation models with calibrated remapping to the 6-class taxonomy.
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
        logits = outputs[0][0]

        n_out = len(logits)
        if n_out == 9:
            # 9-class emotion2vec foundation model -> Remap to 6 classes
            exp_logits = np.exp(logits - np.max(logits))
            p9 = exp_logits / np.sum(exp_logits)
            proba_dict = {
                "anger": float(p9[0]),
                "disgust": float(p9[1]),
                "fear": float(p9[2] + 0.5 * p9[7]),
                "happy": float(p9[3] + 0.5 * p9[7]),
                "neutral": float(p9[4] + p9[5] + p9[8]),
                "sad": float(p9[6]),
            }
            # Re-normalize to exact probability distribution
            total = sum(proba_dict.values())
            proba_dict = {k: v / total for k, v in proba_dict.items()}
            predicted_label = max(proba_dict, key=proba_dict.get)
            confidence = float(proba_dict[predicted_label])
        elif n_out == len(self.classes):
            # Native 6-class model
            exp_logits = np.exp(logits - np.max(logits))
            probas = exp_logits / np.sum(exp_logits)
            pred_idx = int(np.argmax(probas))
            predicted_label = self.classes[pred_idx]
            confidence = float(probas[pred_idx])
            proba_dict = {self.classes[i]: float(probas[i]) for i in range(n_out)}
        else:
            # Fallback for other dimension models
            exp_logits = np.exp(logits - np.max(logits))
            probas = exp_logits / np.sum(exp_logits)
            pred_idx = int(np.argmax(probas))
            classes_used = self.classes[:n_out]
            predicted_label = classes_used[pred_idx]
            confidence = float(probas[pred_idx])
            proba_dict = {classes_used[i]: float(probas[i]) for i in range(len(classes_used))}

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
    Tier 2: Quantized ONNX emotion2vec+ / Wav2Vec2 model (~35–110ms) for low-confidence or ambiguous samples.
    """

    def __init__(self, model_dir: str = None, confidence_threshold: float = 0.85):
        if model_dir is None:
            model_dir = os.path.join(PROJECT_ROOT, "best_model")

        self.model_dir = model_dir
        self.confidence_threshold = confidence_threshold
        self.pipeline_mode = os.getenv("SER_PIPELINE_MODE", "cascade_ssl").lower()
        self.cache = FeatureCache(decimals=4, max_size=2000)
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

        # Load ONNX Engine (Prefer emotion2vec INT8 > emotion2vec FP32 > wav2vec2 INT8 > wav2vec2 FP32)
        candidate_onnx_paths = [
            os.path.join(self.model_dir, "emotion2vec_ser_quantized.onnx"),
            os.path.join(self.model_dir, "emotion2vec_ser_fp32.onnx"),
            os.path.join(self.model_dir, "wav2vec2_ser_quantized.onnx"),
            os.path.join(self.model_dir, "wav2vec2_ser_fp32.onnx")
        ]
        target_onnx = candidate_onnx_paths[-1]
        for p in candidate_onnx_paths:
            if os.path.exists(p):
                target_onnx = p
                break

        self.ssl_engine = ONNXSSEngine(target_onnx)

        # Warm up LightGBM prediction path
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                self.predict_features(np.zeros((1, 48), dtype=np.float64))
        except Exception as e:
            logger.warning(f"LightGBM warmup prediction failed: {e}. Model may have dimension mismatch.")

    def predict_features(self, X_raw: np.ndarray) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Runs prediction directly on a 48-element acoustic feature vector (single or batch)
        with probability calibration and O(1) LRU caching.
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

        # Check Cache for single sample fast path
        if is_single:
            cached = self.cache.get(X_arr[0:1])
            if cached is not None:
                cached_label, cached_probas, _ = cached
                pred_idx = self.classes.index(cached_label) if cached_label in self.classes else int(np.argmax(cached_probas))
                sorted_p = np.sort(cached_probas)
                margin = float(sorted_p[-1] - sorted_p[-2]) if len(sorted_p) > 1 else 1.0
                eps = 1e-9
                clipped_p = np.clip(cached_probas, eps, 1.0)
                entropy = float(-np.sum(clipped_p * np.log2(clipped_p)))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "predicted_label": cached_label,
                    "confidence": float(cached_probas[pred_idx]),
                    "probabilities": {self.classes[j]: float(cached_probas[j]) for j in range(len(self.classes))},
                    "confidence_calibrated": bool(self.temperature_scaler.is_fitted),
                    "margin": margin,
                    "entropy": entropy,
                    "latency_ms": elapsed_ms,
                    "tier_evaluated": "tier1_lightgbm"
                }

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
            # Cache calibrated prediction
            self.cache.set(X_arr[i:i+1], str(predicted_labels[i]), probas[i])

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
                    wav_ssl = librosa.resample(wav_mono, orig_sr=sr_mono, target_sr=16000)

                ssl_res = self.ssl_engine.predict_waveform(wav_ssl, sampling_rate=16000)
                total_time_ms = (time.perf_counter() - t0) * 1000.0

                ssl_res["dsp_latency_ms"] = dsp_time_ms
                ssl_res["latency_ms"] = ssl_res["ssl_latency_ms"]
                ssl_res["total_latency_ms"] = total_time_ms
                ssl_res["routing_reason"] = ",".join(reasons)
                ssl_res["confidence_calibrated"] = False  # Tier 2 uses raw transformer softmax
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
        Predicts emotions for a batch of raw audio inputs with threadpool concurrency and per-item error isolation.
        """
        if not audio_inputs:
            return []

        if len(audio_inputs) == 1:
            try:
                return [self.predict_audio(audio_inputs[0], sample_rate=sample_rate)]
            except Exception as exc:
                logger.warning(f"Single audio item processing failed: {exc}")
                return [{
                    "predicted_label": "error",
                    "confidence": 0.0,
                    "probabilities": {cls: 0.0 for cls in self.classes},
                    "latency_ms": 0.0,
                    "total_latency_ms": 0.0,
                    "error": str(exc),
                    "routing_reason": "error_fallback"
                }]

        from concurrent.futures import ThreadPoolExecutor, as_completed

        results = [None] * len(audio_inputs)

        def _process_single(idx, inp):
            try:
                return idx, self.predict_audio(inp, sample_rate=sample_rate)
            except Exception as exc:
                logger.warning(f"Batch item {idx} processing failed: {exc}")
                return idx, {
                    "predicted_label": "error",
                    "confidence": 0.0,
                    "probabilities": {cls: 0.0 for cls in self.classes},
                    "latency_ms": 0.0,
                    "total_latency_ms": 0.0,
                    "error": str(exc),
                    "routing_reason": "error_fallback"
                }

        max_workers = min(len(audio_inputs), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_process_single, i, inp): i
                for i, inp in enumerate(audio_inputs)
            }
            for future in as_completed(futures):
                idx, res = future.result()
                results[idx] = res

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
