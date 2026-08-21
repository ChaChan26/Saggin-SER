"""
Comprehensive Calibration and Multi-Criteria Cascade Benchmark.

Generates Expected Calibration Error (ECE) reliability metrics, confidence-stratified
accuracy tables, and cascade resolution stats across held-out test splits.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, cohen_kappa_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.predict_audio import SERAudioPredictor
from src.calibration import compute_ece

RANDOM_STATE = 42


def resolve_csv_path(base_dir: str) -> str:
    search_paths = [
        os.path.normpath(os.path.join(base_dir, "dataset", "all_emotions.csv")),
        os.path.normpath(os.path.join(base_dir, "all_emotions.csv")),
        os.path.normpath(os.path.join(os.path.dirname(base_dir), "dataset", "all_emotions.csv")),
    ]
    for path in search_paths:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Could not find all_emotions.csv in {search_paths}")


def main():
    print("=" * 80)
    print("       SER PIPELINE - CALIBRATION & HIGH-CONFIDENCE ACCURACY BENCHMARK")
    print("=" * 80)

    predictor = SERAudioPredictor()
    csv_path = resolve_csv_path(PROJECT_ROOT)
    df = pd.read_csv(csv_path)
    target_col = "label" if "label" in df.columns else "Label"
    df_clean = df.dropna(subset=[target_col]).copy()
    df_clean = df_clean[df_clean[target_col].astype(str).str.strip().str.lower() != "nan"]

    feature_cols = [c for c in df_clean.columns if c not in [target_col]]
    X_raw = df_clean[feature_cols].values
    y_raw = df_clean[target_col].astype(str).str.strip().values
    y_encoded = predictor.encoder.transform(y_raw)

    # 80/20 train/test split
    _, X_test_raw, _, y_test = train_test_split(
        X_raw, y_encoded, test_size=0.20, random_state=RANDOM_STATE, stratify=y_encoded
    )

    print(f"Loaded Test Split: {len(X_test_raw)} samples across {len(predictor.classes)} classes.")

    # Run batch feature prediction through predictor engine
    print("Running batch inference with Temperature Scaling...")
    results = predictor.predict_features(X_test_raw)

    confidences = np.array([r["confidence"] for r in results])
    pred_labels = [r["predicted_label"] for r in results]
    pred_encoded = predictor.encoder.transform(pred_labels)
    margins = np.array([r.get("margin", 0.0) for r in results])
    entropies = np.array([r.get("entropy", 0.0) for r in results])

    probas_matrix = np.array([
        [r["probabilities"][cls] for cls in predictor.classes] for r in results
    ])

    # 1. Expected Calibration Error (ECE)
    ece_val, ece_details = compute_ece(probas_matrix, y_test, n_bins=10)
    print(f"\n[Calibration Performance]")
    print(f"  Test Expected Calibration Error (ECE): {ece_val * 100:.2f}%")
    print(f"  Temperature (T): {predictor.temperature_scaler.temperature:.4f}")
    print(f"  Calibrated Active: {predictor.temperature_scaler.is_fitted}")

    # 2. Confidence Stratification Table
    print("\n[Confidence Stratification & Empirical Accuracy Guarantee]")
    print("-" * 80)
    print(f"{'Confidence Threshold':<22} | {'Samples':<9} | {'Coverage (%)':<12} | {'Accuracy (%)':<12} | {'Weighted F1 (%)':<15}")
    print("-" * 80)

    slice_thresholds = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98]
    for thresh in slice_thresholds:
        mask = confidences >= thresh
        n_samples = np.sum(mask)
        if n_samples > 0:
            acc = accuracy_score(y_test[mask], pred_encoded[mask])
            f1 = f1_score(y_test[mask], pred_encoded[mask], average="weighted")
            cov = (n_samples / len(y_test)) * 100
            print(f"Confidence >= {thresh * 100:>4.0f}%     | {n_samples:<9} | {cov:>10.2f}%  | {acc * 100:>10.2f}%  | {f1 * 100:>13.2f}%")

    print("-" * 80)

    # 3. Multi-Criteria Cascade Routing Verification
    cascade_decisions = []
    for i, res in enumerate(results):
        lbl = res["predicted_label"]
        c_val = confidences[i]
        m_val = margins[i]
        e_val = entropies[i]

        t_class = predictor.per_class_thresholds.get(lbl, predictor.confidence_threshold)
        reasons = []
        if c_val < t_class:
            reasons.append("conf_low")
        if m_val < predictor.top2_margin_threshold:
            reasons.append("margin_ambiguity")
        if e_val > predictor.entropy_threshold:
            reasons.append("high_entropy")

        if reasons:
            cascade_decisions.append(False) # Needs Tier 2
        else:
            cascade_decisions.append(True)  # Tier 1 direct

    pass_mask = np.array(cascade_decisions)
    tier1_pass_count = np.sum(pass_mask)
    tier1_pass_acc = accuracy_score(y_test[pass_mask], pred_encoded[pass_mask])
    tier1_pass_f1 = f1_score(y_test[pass_mask], pred_encoded[pass_mask], average="weighted")

    print(f"\n[Multi-Criteria Cascade Router SLA]")
    print(f"  Tier 1 Direct Pass-Through: {tier1_pass_count}/{len(y_test)} ({tier1_pass_count*100/len(y_test):.2f}% coverage)")
    print(f"  Tier 1 Direct True Accuracy: {tier1_pass_acc*100:.2f}% (Target: >90%)")
    print(f"  Tier 1 Direct Weighted F1:   {tier1_pass_f1*100:.2f}%")
    print(f"  Tier 2 Cascade Triggered:    {len(y_test) - tier1_pass_count} ({(1 - tier1_pass_count/len(y_test))*100:.2f}% of traffic)")
    print("=" * 80)


if __name__ == "__main__":
    main()
