"""
Core Speech Emotion Recognition (SER) Prediction Pipeline.

Loads Optuna-tuned LightGBM model assets and optional ONNX INT8 Wav2Vec2 deep models
from best_model/ and runs end-to-end inference using a Two-Tier Cascade Predictor Engine
on raw audio files (.wav, .mp3, .flac) or pre-extracted 48-feature arrays.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import time
import argparse
import joblib
import numpy as np
import logging
from typing import Dict, Any, List, Union, Optional

# Ensure project root is in python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_audio_features import extract_48_acoustic_features, FEATURE_COLS_48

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
    Production-grade predictor for Speech Emotion Recognition with Two-Tier Cascade Routing.
    Tier 1: Optuna LightGBM 48-DSP model (<15ms).
    Tier 2: Quantized ONNX Wav2Vec2 model (~35–45ms) for low-confidence samples.
    """

    def __init__(self, model_dir: str = None, confidence_threshold: float = 0.85):
        if model_dir is None:
            model_dir = os.path.join(PROJECT_ROOT, "best_model")

        self.model_dir = model_dir
        self.confidence_threshold = confidence_threshold
        self.pipeline_mode = os.getenv("SER_PIPELINE_MODE", "cascade_ssl").lower()
        self._load_assets()

    def _load_assets(self):
        """Loads serialized model, imputer, scaler, label encoder, and ONNX engine."""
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

        # Load ONNX Engine (INT8 quantized preferred, FP32 fallback)
        int8_onnx = os.path.join(self.model_dir, "wav2vec2_ser_quantized.onnx")
        fp32_onnx = os.path.join(self.model_dir, "wav2vec2_ser_fp32.onnx")
        target_onnx = int8_onnx if os.path.exists(int8_onnx) else fp32_onnx

        self.ssl_engine = ONNXSSEngine(target_onnx)

    def predict_features(self, X_raw: np.ndarray) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Runs prediction directly on a 48-element acoustic feature vector (single or batch).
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

        probas = self.model.predict_proba(X_scaled)
        pred_indices = np.argmax(probas, axis=1)
        predicted_labels = self.encoder.inverse_transform(pred_indices)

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
        Predicts emotion from audio using Two-Tier Cascade Routing.
        """
        t0 = time.perf_counter()

        # Step 1: Tier 1 Feature Extraction & LightGBM Inference
        features = extract_48_acoustic_features(audio_input, sample_rate=sample_rate)
        dsp_time_ms = (time.perf_counter() - t0) * 1000.0

        result = self.predict_features(features)
        total_time_ms = (time.perf_counter() - t0) * 1000.0

        if isinstance(result, list):
            result = result[0]

        result["dsp_latency_ms"] = dsp_time_ms
        result["total_latency_ms"] = total_time_ms

        # Step 2: Cascade Routing check
        if (
            self.pipeline_mode != "dsp_only"
            and result["confidence"] < self.confidence_threshold
            and self.ssl_engine.is_available()
        ):
            # Evaluate Tier 2 ONNX SSL Model
            try:
                import librosa
                if isinstance(audio_input, (str, bytes)):
                    wav, sr = librosa.load(audio_input, sr=16000, mono=True)
                else:
                    wav = np.asarray(audio_input, dtype=np.float32)
                    if sample_rate != 16000:
                        wav = librosa.resample(wav, orig_sr=sample_rate, target_sr=16000)

                ssl_res = self.ssl_engine.predict_waveform(wav, sampling_rate=16000)
                total_time_ms = (time.perf_counter() - t0) * 1000.0

                ssl_res["dsp_latency_ms"] = dsp_time_ms
                ssl_res["latency_ms"] = ssl_res["ssl_latency_ms"]
                ssl_res["total_latency_ms"] = total_time_ms
                return ssl_res
            except Exception as e:
                logger.warning(f"Tier 2 ONNX SSL evaluation failed: {e}. Falling back to Tier 1 result.")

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
    print(f"ONNX Deep SSL Engine Available: {predictor.ssl_engine.is_available()}")

    if args.audio_path:
        print(f"\nAnalyzing audio file: {args.audio_path}...")
        res = predictor.predict_audio(args.audio_path)
        print(f"\n=== PREDICTION RESULT ({res.get('tier_evaluated', 'tier1').upper()}) ===")
        print(f"Predicted Emotion:  {res['predicted_label'].upper()}")
        print(f"Confidence:         {res['confidence']*100:.2f}%")
        print(f"DSP Latency:        {res['dsp_latency_ms']:.2f} ms")
        print(f"Inference Latency:  {res['latency_ms']:.2f} ms")
        print(f"Total Latency:      {res['total_latency_ms']:.2f} ms")
        print("\nProbability Breakdown:")
        for emotion, prob in res['probabilities'].items():
            bar = '█' * int(prob * 30)
            print(f"  {emotion:<10}: {prob*100:6.2f}% {bar}")
    else:
        print("\nCLI Usage: python src/predict_audio.py <path_to_audio_file>")
        print("Running quick self-test on synthetic sine wave audio signal...")
        sr = 16000
        t = np.linspace(0, 2.0, sr * 2) # 2s 440Hz sine wave
        synth_audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)

        res = predictor.predict_audio(synth_audio)
        print(f"Self-test prediction: {res['predicted_label'].upper()} ({res['confidence']*100:.2f}% confidence) in {res['total_latency_ms']:.2f} ms via {res.get('tier_evaluated')}")

if __name__ == "__main__":
    main()
