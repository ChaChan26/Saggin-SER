"""
Re-extract tabular features from raw audio corpus and train a class-balanced LightGBM model.

Guarantees 100% DSP feature extraction parity between offline training and live inference.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import time
import random
import logging
import datetime
import shutil
import joblib
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score, accuracy_score
import lightgbm as lgb

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_audio_features import extract_48_acoustic_features, FEATURE_COLS_48

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("reextract-train")

ARCHIVE_DIR = os.path.join(PROJECT_ROOT, "archive", "Voice Emotion Dataset")
BEST_MODEL_DIR = os.path.join(PROJECT_ROOT, "best_model")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "dataset", "reextracted_raw_emotions.csv")
EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]


def backup_production_assets(best_model_dir: str):
    """
    Backs up existing serialized model assets from best_model/ into best_model/backup/backup_<timestamp>/
    before overwriting them.
    """
    if not os.path.exists(best_model_dir):
        return None

    joblib_files = [
        f for f in os.listdir(best_model_dir)
        if f.endswith(".joblib") and os.path.isfile(os.path.join(best_model_dir, f))
    ]
    if not joblib_files:
        return None

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = os.path.join(best_model_dir, "backup", f"backup_{timestamp}")
    os.makedirs(backup_dir, exist_ok=True)

    backed_up = []
    for fname in joblib_files:
        src = os.path.join(best_model_dir, fname)
        dst = os.path.join(backup_dir, fname)
        shutil.copy2(src, dst)
        backed_up.append(fname)

    logger.info(f"Backed up {len(backed_up)} model asset(s) to {backup_dir}")
    return backup_dir


def cleanup_orphan_assets(best_model_dir: str):
    """Remove legacy/orphan joblib files without ser_optuna_ prefix."""
    legacy_files = [
        "ser_imputer.joblib",
        "ser_scaler.joblib",
        "ser_label_encoder.joblib"
    ]
    for fname in legacy_files:
        fpath = os.path.join(best_model_dir, fname)
        if os.path.exists(fpath):
            try:
                os.remove(fpath)
                logger.info(f"Removed legacy orphan asset: {fpath}")
            except Exception as e:
                logger.warning(f"Failed to remove orphan asset {fpath}: {e}")


def collect_raw_audio_files(max_per_class: Optional[int] = None) -> List[Tuple[str, str]]:
    """Collect un-augmented raw .wav audio file paths and their emotion labels."""
    samples = []
    
    for emotion in EMOTIONS:
        folder = os.path.join(ARCHIVE_DIR, emotion)
        if not os.path.exists(folder):
            logger.warning(f"Folder not found: {folder}")
            continue
        
        all_files = [f for f in os.listdir(folder) if f.endswith(".wav") and "_aug" not in f]
        selected = all_files[:max_per_class] if max_per_class is not None else all_files
            
        for f in selected:
            samples.append((os.path.join(folder, f), emotion))
            
    logger.info(f"Collected total {len(samples)} audio samples across {len(EMOTIONS)} classes.")
    return samples


def extract_dataset_features(samples: List[Tuple[str, str]]) -> pd.DataFrame:
    """Extract 48 acoustic descriptors sequentially."""
    logger.info(f"Extracting 48 acoustic features for {len(samples)} audio files...")
    t0 = time.perf_counter()
    
    rows = []
    failed = 0
    
    for idx, (fpath, emotion) in enumerate(samples):
        if (idx + 1) % 30 == 0 or (idx + 1) == len(samples):
            logger.info(f"Processed {idx+1}/{len(samples)} files...")
            
        try:
            feats = extract_48_acoustic_features(fpath)[0]
            row = dict(zip(FEATURE_COLS_48, feats))
            row["label"] = emotion
            rows.append(row)
        except Exception as e:
            failed += 1
            logger.warning(f"Failed to process {fpath}: {e}")
            
    df = pd.DataFrame(rows)
    elapsed = time.perf_counter() - t0
    logger.info(f"Extracted features in {elapsed:.1f}s ({len(df)/elapsed:.1f} samples/s). Valid: {len(df)}, Failed: {failed}")
    
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    logger.info(f"Saved re-extracted dataset to {OUTPUT_CSV}")
    return df


def train_balanced_lightgbm(df: pd.DataFrame):
    """Train class-balanced LightGBM model on re-extracted raw features."""
    logger.info("Training Class-Balanced LightGBM Model...")
    
    X = df[FEATURE_COLS_48].values
    y_str = df["label"].values
    
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_str)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros((len(df), len(label_encoder.classes_)))
    
    params = {
        "objective": "multiclass",
        "num_class": 6,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "class_weight": "balanced",
        "n_estimators": 300,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "max_depth": 5,
        "colsample_bytree": 0.6,
        "subsample": 0.7,
        "min_child_samples": 5,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1,
    }
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]
        
        imputer = SimpleImputer(strategy="median")
        X_tr_imp = imputer.fit_transform(np.where(np.isinf(X_tr), np.nan, X_tr))
        X_va_imp = imputer.transform(np.where(np.isinf(X_va), np.nan, X_va))
        
        scaler = StandardScaler()
        X_tr_scl = scaler.fit_transform(X_tr_imp)
        X_va_scl = scaler.transform(X_va_imp)
        
        clf = lgb.LGBMClassifier(**params)
        clf.fit(
            X_tr_scl, y_tr,
            eval_set=[(X_va_scl, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
        )
        
        oof_preds[val_idx] = clf.predict_proba(X_va_scl)
        
    oof_labels = np.argmax(oof_preds, axis=1)
    acc = accuracy_score(y, oof_labels)
    f1 = f1_score(y, oof_labels, average="weighted")
    
    logger.info(f"=== 5-FOLD CV RESULT ===")
    logger.info(f"OOF Accuracy: {acc * 100:.2f}% | OOF Weighted F1: {f1:.4f}")
    print(classification_report(y_str, label_encoder.inverse_transform(oof_labels), digits=4))
    
    # Train final model on 100% of data
    logger.info("Training final model on 100% of re-extracted raw data...")
    final_imputer = SimpleImputer(strategy="median")
    X_clean = np.where(np.isinf(X), np.nan, X)
    X_imp = final_imputer.fit_transform(X_clean)
    
    final_scaler = StandardScaler()
    X_scl = final_scaler.fit_transform(X_imp)
    
    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X_scl, y)
    
    os.makedirs(BEST_MODEL_DIR, exist_ok=True)
    backup_production_assets(BEST_MODEL_DIR)
    cleanup_orphan_assets(BEST_MODEL_DIR)

    joblib.dump(final_model, os.path.join(BEST_MODEL_DIR, "ser_reextracted_lightgbm.joblib"))
    joblib.dump(final_scaler, os.path.join(BEST_MODEL_DIR, "ser_reextracted_scaler.joblib"))
    joblib.dump(final_imputer, os.path.join(BEST_MODEL_DIR, "ser_reextracted_imputer.joblib"))
    joblib.dump(label_encoder, os.path.join(BEST_MODEL_DIR, "ser_reextracted_encoder.joblib"))
    
    logger.info(f"Saved retrained experimental model and assets to {BEST_MODEL_DIR}")


if __name__ == "__main__":
    if os.path.exists(OUTPUT_CSV):
        logger.info(f"Loading pre-extracted CSV from {OUTPUT_CSV}...")
        df = pd.read_csv(OUTPUT_CSV)
    else:
        samples = collect_raw_audio_files(max_per_class=None)
        df = extract_dataset_features(samples)
    train_balanced_lightgbm(df)
