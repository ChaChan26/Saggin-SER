"""
External Dataset Feature Extraction Pipeline for Speech Emotion Recognition.

Downloads, standardizes, and extracts 48 DSP acoustic features from SAVEE, EMO-DB,
and internal disaggregated corpora (RAVDESS, CREMA-D, TESS) for cross-dataset benchmarking.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import io
import re
import random
import logging
import concurrent.futures
from typing import Dict, List, Tuple, Optional, Any

import soundfile as sf
import pandas as pd
import numpy as np
import datasets

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_audio_features import extract_48_acoustic_features, FEATURE_COLS_48

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("extract-external")

DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
ARCHIVE_DIR = os.path.join(PROJECT_ROOT, "archive", "Voice Emotion Dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

TARGET_EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]

SAVEE_LABEL_MAP = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happiness": "happy",
    "happy": "happy",
    "neutral": "neutral",
    "sadness": "sad",
    "sad": "sad"
}

EMODB_LABEL_MAP = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happiness": "happy",
    "happy": "happy",
    "neutral": "neutral",
    "sadness": "sad",
    "sad": "sad",
    0: "anger",
    2: "disgust",
    3: "fear",
    4: "happy",
    5: "neutral",
    6: "sad"
}


def _process_audio_bytes(args: Tuple[bytes, str]) -> Optional[Dict[str, Any]]:
    """Helper worker function to extract features from audio bytes."""
    audio_bytes, label = args
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes))
        feats = extract_48_acoustic_features(data, sample_rate=sr).flatten()
        row = {col: float(val) for col, val in zip(FEATURE_COLS_48, feats)}
        row["label"] = label
        return row
    except Exception as e:
        logger.debug(f"Failed to extract features: {e}")
        return None


def _process_audio_file(args: Tuple[str, str]) -> Optional[Dict[str, Any]]:
    """Helper worker function to extract features from a local audio file."""
    file_path, label = args
    try:
        feats = extract_48_acoustic_features(file_path).flatten()
        row = {col: float(val) for col, val in zip(FEATURE_COLS_48, feats)}
        row["label"] = label
        return row
    except Exception as e:
        logger.debug(f"Failed to extract from file {file_path}: {e}")
        return None


def extract_savee_dataset(output_csv: Optional[str] = None, max_workers: int = 8) -> pd.DataFrame:
    """
    Downloads SAVEE dataset from Hugging Face, extracts 48 DSP features, and saves CSV.
    """
    if output_csv is None:
        output_csv = os.path.join(DATASET_DIR, "savee_features.csv")

    if os.path.exists(output_csv):
        logger.info(f"Loading existing SAVEE features from: {output_csv}")
        return pd.read_csv(output_csv)

    logger.info("Downloading and processing SAVEE dataset...")
    ds = datasets.load_dataset("AbstractTTS/SAVEE", split="train")
    ds = ds.cast_column("audio", datasets.Audio(decode=False))

    tasks = []
    for item in ds:
        raw_label = str(item.get("emotion", "")).lower()
        if raw_label in SAVEE_LABEL_MAP:
            target_label = SAVEE_LABEL_MAP[raw_label]
            tasks.append((item["audio"]["bytes"], target_label))

    logger.info(f"Extracting 48 acoustic features for {len(tasks)} SAVEE samples using {max_workers} workers...")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for result in executor.map(_process_audio_bytes, tasks, chunksize=10):
            if result is not None:
                rows.append(result)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    logger.info(f"Saved SAVEE dataset with {len(df)} samples to {output_csv}")
    return df


def extract_emodb_dataset(output_csv: Optional[str] = None, max_workers: int = 8) -> pd.DataFrame:
    """
    Downloads EMO-DB dataset from Hugging Face, extracts 48 DSP features, and saves CSV.
    """
    if output_csv is None:
        output_csv = os.path.join(DATASET_DIR, "emodb_features.csv")

    if os.path.exists(output_csv):
        logger.info(f"Loading existing EMO-DB features from: {output_csv}")
        return pd.read_csv(output_csv)

    logger.info("Downloading and processing EMO-DB dataset...")
    ds = datasets.load_dataset("renumics/emodb", split="train")
    ds = ds.cast_column("audio", datasets.Audio(decode=False))

    tasks = []
    for item in ds:
        raw_label = item.get("emotion")
        if raw_label in EMODB_LABEL_MAP:
            target_label = EMODB_LABEL_MAP[raw_label]
            tasks.append((item["audio"]["bytes"], target_label))

    logger.info(f"Extracting 48 acoustic features for {len(tasks)} EMO-DB samples using {max_workers} workers...")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for result in executor.map(_process_audio_bytes, tasks, chunksize=10):
            if result is not None:
                rows.append(result)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    logger.info(f"Saved EMO-DB dataset with {len(df)} samples to {output_csv}")
    return df


def extract_disaggregated_archive_corpora(
    samples_per_class: int = 200,
    max_workers: int = 8
) -> Dict[str, pd.DataFrame]:
    """
    Extracts balanced subsets from archive/Voice Emotion Dataset for RAVDESS, CREMA-D, and TESS.
    """
    results = {}
    corpora = ["ravdess", "crema", "tess"]

    for corpus in corpora:
        out_csv = os.path.join(DATASET_DIR, f"{corpus}_features.csv")
        if os.path.exists(out_csv):
            logger.info(f"Loading existing {corpus.upper()} features from {out_csv}")
            results[corpus] = pd.read_csv(out_csv)
            continue

        logger.info(f"Extracting {samples_per_class} samples per class for {corpus.upper()}...")
        tasks = []
        random.seed(42)

        for emo in TARGET_EMOTIONS:
            emo_dir = os.path.join(ARCHIVE_DIR, emo)
            if not os.path.exists(emo_dir):
                continue

            matching_files = []
            for f in os.listdir(emo_dir):
                if not f.endswith(".wav"):
                    continue

                if corpus == "ravdess" and re.match(r"^\d{2}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}", f):
                    matching_files.append(os.path.join(emo_dir, f))
                elif corpus == "crema" and re.match(r"^\d{4}_[A-Z]{3}_", f):
                    matching_files.append(os.path.join(emo_dir, f))
                elif corpus == "tess" and ("OAF_" in f or "YAF_" in f or re.match(r"^(OA|YA)_", f)):
                    matching_files.append(os.path.join(emo_dir, f))

            selected = random.sample(matching_files, min(samples_per_class, len(matching_files)))
            for fpath in selected:
                tasks.append((fpath, emo))

        logger.info(f"Running extraction for {len(tasks)} {corpus.upper()} audio files...")
        rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            for result in executor.map(_process_audio_file, tasks, chunksize=10):
                if result is not None:
                    rows.append(result)

        df = pd.DataFrame(rows)
        df.to_csv(out_csv, index=False)
        logger.info(f"Saved {corpus.upper()} dataset with {len(df)} samples to {out_csv}")
        results[corpus] = df

    return results


def main():
    logger.info("Starting external dataset extraction pipeline...")
    extract_savee_dataset(max_workers=8)
    extract_emodb_dataset(max_workers=8)
    extract_disaggregated_archive_corpora(samples_per_class=200, max_workers=8)
    logger.info("All external and disaggregated datasets successfully extracted!")


if __name__ == "__main__":
    main()
