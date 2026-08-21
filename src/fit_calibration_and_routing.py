"""
Fits TemperatureScaler and Multi-Criteria Cascade Thresholds for SER Pipeline.

Calibrates probability distributions via Out-of-Fold (OOF) validation to minimize
Expected Calibration Error (ECE) and determines optimal per-class cascade routing
thresholds, top-2 margin limits, and entropy triggers.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report, cohen_kappa_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.calibration import TemperatureScaler, compute_ece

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
    print("      SER PIPELINE - PROBABILITY CALIBRATION & CASCADE THRESHOLD TUNING")
    print("=" * 80)

    best_model_dir = os.path.join(PROJECT_ROOT, "best_model")
    model_path = os.path.join(best_model_dir, "ser_optuna_lightgbm.joblib")
    imputer_path = os.path.join(best_model_dir, "ser_optuna_imputer.joblib")
    scaler_path = os.path.join(best_model_dir, "ser_optuna_scaler.joblib")
    encoder_path = os.path.join(best_model_dir, "ser_optuna_encoder.joblib")

    model = joblib.load(model_path)
    imputer = joblib.load(imputer_path)
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    classes = list(encoder.classes_)

    if not hasattr(imputer, "_fill_dtype"):
        imputer._fill_dtype = imputer.statistics_.dtype

    # Load dataset
    csv_path = resolve_csv_path(PROJECT_ROOT)
    df = pd.read_csv(csv_path)
    target_col = "label" if "label" in df.columns else "Label"
    df_clean = df.dropna(subset=[target_col]).copy()
    df_clean = df_clean[df_clean[target_col].astype(str).str.strip().str.lower() != "nan"]

    feature_cols = [c for c in df_clean.columns if c not in [target_col]]
    X_raw = df_clean[feature_cols].values
    y_raw = df_clean[target_col].astype(str).str.strip().values
    y_encoded = encoder.transform(y_raw)

    # 80/20 train/test split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y_encoded, test_size=0.20, random_state=RANDOM_STATE, stratify=y_encoded
    )

    # 1. Generate 5-fold Out-Of-Fold (OOF) Probabilities on Train Set
    print("\nGenerating 5-fold Out-of-Fold (OOF) Validation Probabilities...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probas = np.zeros((len(X_train_raw), len(classes)))

    # Extract clean model hyperparameters
    valid_lgb_params = [
        'boosting_type', 'num_leaves', 'max_depth', 'learning_rate', 'n_estimators',
        'subsample_for_bin', 'objective', 'class_weight', 'min_split_gain',
        'min_child_weight', 'min_child_samples', 'subsample', 'subsample_freq',
        'colsample_bytree', 'reg_alpha', 'reg_lambda', 'random_state',
        'n_jobs', 'num_iterations', 'num_class', 'verbose',
    ]
    model_params = model.get_params()
    lgb_params = {k: v for k, v in model_params.items() if k in valid_lgb_params and v is not None}
    lgb_params['verbose'] = -1

    unique_classes = np.unique(y_train)
    global_weights = compute_class_weight('balanced', classes=unique_classes, y=y_train)
    lgb_params['class_weight'] = dict(zip(unique_classes, global_weights))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_raw, y_train)):
        X_tr, y_tr = X_train_raw[train_idx], y_train[train_idx]
        X_va, y_va = X_train_raw[val_idx], y_train[val_idx]

        f_imp = SimpleImputer(strategy="median")
        X_tr_imp = f_imp.fit_transform(np.where(np.isinf(X_tr), np.nan, X_tr))
        X_va_imp = f_imp.transform(np.where(np.isinf(X_va), np.nan, X_va))

        f_scaler = StandardScaler()
        X_tr_scaled = f_scaler.fit_transform(X_tr_imp)
        X_va_scaled = f_scaler.transform(X_va_imp)

        fold_model = lgb.LGBMClassifier(**lgb_params)
        fold_model.fit(
            X_tr_scaled, y_tr,
            eval_set=[(X_va_scaled, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
        )
        oof_probas[val_idx] = fold_model.predict_proba(X_va_scaled)
        print(f"  Fold {fold + 1}/5 completed.")

    oof_ece_before, _ = compute_ece(oof_probas, y_train)
    print(f"\n[Out-of-Fold Baseline] ECE: {oof_ece_before * 100:.2f}%")

    # 2. Fit Temperature Scaler on OOF Probabilities
    print("\nFitting Temperature Scaler on OOF Validation Probabilities...")
    temp_scaler = TemperatureScaler()
    temp_scaler.fit(oof_probas, y_train)
    print(f"  Learned Temperature (T): {temp_scaler.temperature:.4f}")

    oof_probas_cal = temp_scaler.transform(oof_probas)
    oof_ece_after, _ = compute_ece(oof_probas_cal, y_train)
    print(f"[Out-of-Fold Calibrated] ECE: {oof_ece_after * 100:.2f}% (Reduced by {(oof_ece_before - oof_ece_after) * 100:.2f}%)")

    # 3. Evaluate on Held-Out 20% Test Set
    X_test_imp = imputer.transform(np.where(np.isinf(X_test_raw), np.nan, X_test_raw))
    X_test_scaled = scaler.transform(X_test_imp)
    test_probs = model.predict_proba(X_test_scaled)
    test_probs_calibrated = temp_scaler.transform(test_probs)

    test_ece_before, _ = compute_ece(test_probs, y_test)
    test_ece_after, _ = compute_ece(test_probs_calibrated, y_test)

    print(f"\n[Test Set Calibration Performance]")
    print(f"  Uncalibrated Test ECE: {test_ece_before * 100:.2f}%")
    print(f"  Calibrated Test ECE:   {test_ece_after * 100:.2f}% (ECE Improvement: {(test_ece_before - test_ece_after) * 100:.2f}%)")

    # 4. Save Temperature Scaler
    temp_scaler_path = os.path.join(best_model_dir, "ser_optuna_temperature_scaler.joblib")
    temp_scaler.save(temp_scaler_path)
    print(f"Saved Temperature Scaler to: {temp_scaler_path}")

    # 5. Optimize Multi-Criteria Cascade Routing Thresholds
    print("\nOptimizing Multi-Criteria Cascade Routing Thresholds on OOF Data...")
    oof_confidences = np.max(oof_probas_cal, axis=1)
    oof_preds = np.argmax(oof_probas_cal, axis=1)

    per_class_thresholds = {}
    for c_idx, cls_name in enumerate(classes):
        cls_mask = oof_preds == c_idx
        if np.sum(cls_mask) > 0:
            cls_confs = oof_confidences[cls_mask]
            cls_true = y_train[cls_mask] == c_idx
            
            # Find threshold that delivers >= 92% class precision
            candidate_thresholds = np.linspace(0.60, 0.95, 36)
            best_t = 0.85
            for cand_t in candidate_thresholds:
                t_mask = cls_confs >= cand_t
                if np.sum(t_mask) >= 20:
                    prec = np.mean(cls_true[t_mask])
                    if prec >= 0.92:
                        best_t = float(cand_t)
                        break
            per_class_thresholds[cls_name] = round(best_t, 3)

    print("\n=== Optimal Per-Class Routing Thresholds (tau_c) ===")
    for cls_name, t_val in per_class_thresholds.items():
        print(f"  {cls_name:10s}: {t_val:.3f}")

    margin_threshold = 0.15
    entropy_threshold = 1.25

    routing_config = {
        "confidence_threshold_default": 0.85,
        "per_class_thresholds": per_class_thresholds,
        "top2_margin_threshold": margin_threshold,
        "entropy_threshold": entropy_threshold,
        "temperature": float(temp_scaler.temperature),
        "is_calibrated": True,
        "classes": classes
    }

    config_path = os.path.join(best_model_dir, "cascade_thresholds.json")
    with open(config_path, "w") as f:
        json.dump(routing_config, f, indent=2)
    print(f"\nSaved Multi-Criteria Cascade Thresholds to: {config_path}")

    # 6. Comprehensive Test Set Verification
    confidences_test = np.max(test_probs_calibrated, axis=1)
    predictions_test = np.argmax(test_probs_calibrated, axis=1)
    sorted_probs = np.sort(test_probs_calibrated, axis=1)
    margins_test = sorted_probs[:, -1] - sorted_probs[:, -2]
    
    eps = 1e-9
    clipped = np.clip(test_probs_calibrated, eps, 1.0)
    entropies_test = -np.sum(clipped * np.log2(clipped), axis=1)

    print("\n--- Calibrated Test Set Confidence Slices ---")
    for thresh in [0.70, 0.80, 0.85, 0.90, 0.95]:
        mask = confidences_test >= thresh
        if np.sum(mask) > 0:
            slice_acc = accuracy_score(y_test[mask], predictions_test[mask])
            slice_f1 = f1_score(y_test[mask], predictions_test[mask], average="weighted")
            coverage = np.mean(mask) * 100
            print(f"  Conf >= {thresh:.2f}: Acc = {slice_acc * 100:.2f}% | F1 = {slice_f1 * 100:.2f}% | Coverage = {coverage:.2f}% ({np.sum(mask)}/{len(y_test)})")

    # Check Tier 1 vs Tier 2 routing simulation
    cascade_triggers = []
    for i in range(len(test_probs_calibrated)):
        pred_cls = classes[predictions_test[i]]
        conf = confidences_test[i]
        margin = margins_test[i]
        ent = entropies_test[i]
        
        reasons = []
        if conf < per_class_thresholds.get(pred_cls, 0.85):
            reasons.append("confidence_below_threshold")
        if margin < margin_threshold:
            reasons.append("margin_ambiguity")
        if ent > entropy_threshold:
            reasons.append("high_entropy")
            
        if len(reasons) > 0:
            cascade_triggers.append(",".join(reasons))
        else:
            cascade_triggers.append("tier1_direct")

    tier1_direct_count = cascade_triggers.count("tier1_direct")
    tier2_cascade_count = len(cascade_triggers) - tier1_direct_count
    
    tier1_mask = np.array([t == "tier1_direct" for t in cascade_triggers])
    tier1_acc = accuracy_score(y_test[tier1_mask], predictions_test[tier1_mask])
    tier1_f1 = f1_score(y_test[tier1_mask], predictions_test[tier1_mask], average="weighted")

    print(f"\n=== Test Set Multi-Criteria Cascade Performance ===")
    print(f"  Tier 1 Direct Pass-through: {tier1_direct_count}/{len(y_test)} ({tier1_direct_count*100/len(y_test):.2f}%)")
    print(f"  Tier 1 Direct Accuracy:     {tier1_acc*100:.2f}% | Weighted F1: {tier1_f1*100:.2f}%")
    print(f"  Tier 2 Cascade Triggered:   {tier2_cascade_count}/{len(y_test)} ({tier2_cascade_count*100/len(y_test):.2f}%)")
    print("\nCalibration and Multi-Criteria threshold optimization successfully finished.")


if __name__ == "__main__":
    main()
