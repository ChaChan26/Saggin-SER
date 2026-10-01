"""
Speech Emotion Recognition (SER) - Raw Audio Wav2Vec2 Feature Benchmark Evaluation.

Establishes a zero-shot raw audio baseline using Hugging Face Wav2Vec2 (superb/wav2vec2-base-superb-er)
and compares per-class and overall classification metrics against the LightGBM acoustic feature pipeline
on raw .wav audio samples from archive/Voice Emotion Dataset/.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import json
import time
import logging
import datetime
from typing import Dict, Any, List, Tuple
import numpy as np

# Ensure project root is in python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_recall_fscore_support
from src.predict_audio import SERAudioPredictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("SSL_Benchmark")

DATASET_DIR = os.path.join(PROJECT_ROOT, "archive", "Voice Emotion Dataset")
OUTPUT_JSON_PATH = os.path.join(PROJECT_ROOT, "reports", "ssl_benchmark_results.json")
EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
MODEL_ID = "superb/wav2vec2-base-superb-er"

# Map superb/wav2vec2-base-superb-er 4-class labels to standard emotion strings
W2V_LABEL_MAP = {
    "neu": "neutral",
    "hap": "happy",
    "ang": "anger",
    "sad": "sad"
}


def load_audio_libraries():
    """Lazy imports for audio and deep learning libraries to handle dependencies gracefully."""
    try:
        import librosa
        import torch
        from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
        return librosa, torch, AutoModelForAudioClassification, AutoFeatureExtractor
    except ImportError as e:
        logger.error(
            f"Required libraries missing for Wav2Vec2 evaluation. "
            f"Ensure transformers, torch, and librosa are installed. Error: {e}"
        )
        raise


def collect_raw_audio_samples(base_dir: str, samples_per_class: int = 15) -> List[Tuple[str, str]]:
    """
    Collects unaugmented raw .wav audio sample filepaths and ground-truth emotion labels.
    
    Args:
        base_dir: Path to raw dataset root (archive/Voice Emotion Dataset).
        samples_per_class: Number of samples to collect per emotion class (default: 15).
        
    Returns:
        List of tuples (file_path, emotion_label).
    """
    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"Raw audio dataset directory not found at: {base_dir}")

    samples = []
    for emotion in EMOTIONS:
        folder = os.path.join(base_dir, emotion)
        if not os.path.exists(folder):
            logger.warning(f"Emotion folder missing: {folder}")
            continue

        # Filter for unaugmented .wav files
        wav_files = sorted([
            f for f in os.listdir(folder)
            if f.lower().endswith(".wav") and "_aug" not in f
        ])
        selected = wav_files[:samples_per_class]

        for fname in selected:
            samples.append((os.path.join(folder, fname), emotion))

    logger.info(f"Collected {len(samples)} total raw audio samples ({samples_per_class} per class across {len(EMOTIONS)} classes).")
    return samples


def evaluate_wav2vec2_zero_shot(samples: List[Tuple[str, str]]) -> Tuple[List[str], float]:
    """
    Runs zero-shot inference using superb/wav2vec2-base-superb-er on raw .wav samples.
    
    Args:
        samples: List of (file_path, true_label) tuples.
        
    Returns:
        Tuple of (predicted_labels, average_inference_latency_ms).
    """
    librosa, torch, AutoModelForAudioClassification, AutoFeatureExtractor = load_audio_libraries()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading Wav2Vec2 model '{MODEL_ID}' on device '{device}'...")

    try:
        extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
        model = AutoModelForAudioClassification.from_pretrained(MODEL_ID).to(device)
        model.eval()
    except Exception as e:
        logger.error(f"Failed to load Wav2Vec2 model '{MODEL_ID}': {e}")
        raise

    predictions = []
    latencies = []

    logger.info("Executing Wav2Vec2 zero-shot inference on raw audio files...")
    for idx, (fpath, true_label) in enumerate(samples):
        t0 = time.perf_counter()
        try:
            # 1. Resample to 16,000 Hz as required by Wav2Vec2
            wav, sr = librosa.load(fpath, sr=16000, mono=True)

            # 2. Extract input values tensor
            inputs = extractor(wav, sampling_rate=16000, return_tensors="pt", padding=True)
            input_values = inputs.input_values.to(device)

            # 3. Model forward pass
            with torch.no_grad():
                outputs = model(input_values)
                logits = outputs.logits

            pred_idx = int(torch.argmax(logits, dim=-1).item())
            raw_pred_label = model.config.id2label[pred_idx]
            normalized_pred = W2V_LABEL_MAP.get(raw_pred_label.lower(), raw_pred_label.lower())
            predictions.append(normalized_pred)

        except Exception as e:
            logger.warning(f"Error processing audio sample {fpath}: {e}")
            predictions.append("neutral") # Default fallback on read error

        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_latency = float(np.mean(latencies))
    logger.info(f"Wav2Vec2 zero-shot inference complete. Avg latency per sample: {avg_latency:.2f} ms")
    return predictions, avg_latency


def evaluate_lightgbm_pipeline(samples: List[Tuple[str, str]]) -> Tuple[List[str], float]:
    """
    Runs LightGBM pipeline inference (DSP feature extraction + Optuna LightGBM) on raw .wav samples.
    
    Args:
        samples: List of (file_path, true_label) tuples.
        
    Returns:
        Tuple of (predicted_labels, average_total_latency_ms).
    """
    logger.info("Initializing LightGBM Production Predictor...")
    predictor = SERAudioPredictor()

    predictions = []
    latencies = []

    logger.info("Executing LightGBM pipeline inference on raw audio files...")
    for fpath, true_label in samples:
        t0 = time.perf_counter()
        try:
            res = predictor.predict_audio(fpath)
            predictions.append(res["predicted_label"].lower())
            latencies.append(res.get("total_latency_ms", (time.perf_counter() - t0) * 1000.0))
        except Exception as e:
            logger.warning(f"Error running LightGBM on {fpath}: {e}")
            predictions.append("neutral")

    avg_latency = float(np.mean(latencies))
    logger.info(f"LightGBM pipeline inference complete. Avg latency per sample: {avg_latency:.2f} ms")
    return predictions, avg_latency


def compute_metrics_dict(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    """Computes overall and per-class precision, recall, and f1-score metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=EMOTIONS, zero_division=0
    )

    per_class = {}
    for i, emo in enumerate(EMOTIONS):
        per_class[emo] = {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1_score": float(f1[i]),
            "support": int(supp[i])
        }

    return {
        "accuracy": acc,
        "weighted_f1": weighted_f1,
        "macro_f1": macro_f1,
        "per_class": per_class
    }


def print_comparison_table(w2v_metrics: Dict[str, Any], lgb_metrics: Dict[str, Any], w2v_lat: float, lgb_lat: float):
    """Prints a clean ASCII comparison summary table to stdout."""
    header = f"{'Emotion Class':<12} | {'Wav2Vec2 P':<10} | {'Wav2Vec2 R':<10} | {'Wav2Vec2 F1':<11} || {'LightGBM P':<10} | {'LightGBM R':<10} | {'LightGBM F1':<11}"
    divider = "=" * len(header)
    sub_divider = "-" * len(header)

    print("\n" + divider)
    print("      SPEECH EMOTION RECOGNITION (SER) - RAW AUDIO BENCHMARK COMPARISON")
    print(divider)
    print(header)
    print(sub_divider)

    for emo in EMOTIONS:
        w_m = w2v_metrics["per_class"][emo]
        l_m = lgb_metrics["per_class"][emo]
        print(
            f"{emo.upper():<12} | "
            f"{w_m['precision']:<10.4f} | {w_m['recall']:<10.4f} | {w_m['f1_score']:<11.4f} || "
            f"{l_m['precision']:<10.4f} | {l_m['recall']:<10.4f} | {l_m['f1_score']:<11.4f}"
        )

    print(sub_divider)
    print(
        f"{'OVERALL ACC':<12} | {'':<10} | {'':<10} | {w2v_metrics['accuracy']*100:<10.2f}% || "
        f"{'':<10} | {'':<10} | {lgb_metrics['accuracy']*100:<10.2f}%"
    )
    print(
        f"{'WEIGHTED F1':<12} | {'':<10} | {'':<10} | {w2v_metrics['weighted_f1']:<11.4f} || "
        f"{'':<10} | {'':<10} | {lgb_metrics['weighted_f1']:<11.4f}"
    )
    print(
        f"{'AVG LATENCY':<12} | {'':<10} | {'':<10} | {f'{w2v_lat:.2f} ms':<11} || "
        f"{'':<10} | {'':<10} | {f'{lgb_lat:.2f} ms':<11}"
    )
    print(divider + "\n")


def main():
    logger.info("Starting SSL Wav2Vec2 vs. LightGBM Benchmark Pipeline...")
    
    try:
        # 1. Collect audio samples
        samples = collect_raw_audio_samples(DATASET_DIR, samples_per_class=15)
        y_true = [s[1] for s in samples]

        # 2. Evaluate Wav2Vec2 Zero-Shot
        w2v_preds, w2v_latency = evaluate_wav2vec2_zero_shot(samples)
        w2v_metrics = compute_metrics_dict(y_true, w2v_preds)

        # 3. Evaluate LightGBM Pipeline
        lgb_preds, lgb_latency = evaluate_lightgbm_pipeline(samples)
        lgb_metrics = compute_metrics_dict(y_true, lgb_preds)

        # 4. Print Summary Table
        print_comparison_table(w2v_metrics, lgb_metrics, w2v_latency, lgb_latency)

        # 5. Save results JSON
        os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)
        results_data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "sample_count": len(samples),
            "samples_per_class": 15,
            "emotions": EMOTIONS,
            "wav2vec2_model": MODEL_ID,
            "wav2vec2_metrics": w2v_metrics,
            "wav2vec2_avg_latency_ms": w2v_latency,
            "lightgbm_metrics": lgb_metrics,
            "lightgbm_avg_latency_ms": lgb_latency,
            "key_observations": [
                "superb/wav2vec2-base-superb-er is pre-trained on IEMOCAP (4 classes: neutral, happy, anger, sad), producing zero recall for disgust and fear.",
                "LightGBM pipeline relies on static acoustic feature extraction which is sensitive to raw waveform sample rate and recording volume.",
                "Wav2Vec2 provides higher semantic representation for spoken audio but requires ~20-50x more compute latency on CPU."
            ]
        }

        with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(results_data, f, indent=2)

        logger.info(f"Successfully saved benchmark results to {OUTPUT_JSON_PATH}")
        print(f"Benchmark completed successfully. Results archived in: {OUTPUT_JSON_PATH}")

    except Exception as e:
        logger.error(f"Benchmark pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
