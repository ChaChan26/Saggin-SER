"""
Probability Calibration and Temperature Scaling for Speech Emotion Recognition.

Calibrates multiclass output probabilities from LightGBM and Deep SSL models
to minimize Expected Calibration Error (ECE) and ensure reported confidence
strictly aligns with true empirical accuracy.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import numpy as np
from scipy.optimize import minimize
from typing import Tuple, Dict, Any, Optional, Union
import joblib
import os


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10, y_pred: Optional[np.ndarray] = None) -> Tuple[float, Dict[str, Any]]:
    """
    Computes Expected Calibration Error (ECE) and binned reliability stats.
    
    Args:
        probs: Array of predicted probabilities of shape (N, C) or confidences (N,).
        y_true: True class indices (N,).
        n_bins: Number of equal-width confidence bins.
        y_pred: Optional predicted class indices (N,) if probs is 1D confidences.
        
    Returns:
        Tuple of (ece_value, bin_details_dict).
    """
    probs_arr = np.asarray(probs)
    y_true_arr = np.asarray(y_true)

    if probs_arr.ndim == 2:
        confidences = np.max(probs_arr, axis=1)
        predictions = np.argmax(probs_arr, axis=1)
    else:
        confidences = probs_arr
        if y_pred is not None:
            predictions = np.asarray(y_pred)
        else:
            predictions = (confidences >= 0.5).astype(int)

    accuracies = (predictions == y_true_arr).astype(float)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    
    ece = 0.0
    bin_stats = []
    n_samples = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        # Include upper boundary on the last bin
        if i == n_bins - 1:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)
            
        bin_size = np.sum(in_bin)
        
        if bin_size > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            bin_error = abs(bin_acc - bin_conf)
            ece += (bin_size / n_samples) * bin_error
            
            bin_stats.append({
                "bin_lower": float(bin_lower),
                "bin_upper": float(bin_upper),
                "count": int(bin_size),
                "accuracy": bin_acc,
                "confidence": bin_conf,
                "error": float(bin_error)
            })
        else:
            bin_stats.append({
                "bin_lower": float(bin_lower),
                "bin_upper": float(bin_upper),
                "count": 0,
                "accuracy": 0.0,
                "confidence": 0.0,
                "error": 0.0
            })

    return float(ece), {"ece": float(ece), "bins": bin_stats, "n_samples": n_samples}


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Computes temperature-scaled softmax over 2D logits array."""
    scaled = logits / max(temperature, 1e-4)
    exp_scaled = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    return exp_scaled / np.sum(exp_scaled, axis=1, keepdims=True)


class TemperatureScaler:
    """
    Learns a single temperature parameter T > 0 on validation set logits
    to minimize cross-entropy loss (NLL) and calibrate multiclass probabilities.
    """
    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)
        self.is_fitted = False

    def fit(self, probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-7) -> "TemperatureScaler":
        """
        Fits optimal temperature T on predicted probabilities and true class labels.
        Converts probabilities to proxy logits via log(probs + eps).
        """
        clipped_probs = np.clip(probs, eps, 1.0 - eps)
        logits = np.log(clipped_probs)
        logits = logits - np.mean(logits, axis=1, keepdims=True)

        n_classes = probs.shape[1]
        y_one_hot = np.zeros_like(probs)
        y_one_hot[np.arange(len(y_true)), y_true] = 1.0

        def nll_loss(t_val):
            t = max(t_val[0], 1e-3)
            scaled_logits = logits / t
            exp_scaled = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
            p_scaled = exp_scaled / np.sum(exp_scaled, axis=1, keepdims=True)
            p_scaled = np.clip(p_scaled, eps, 1.0)
            loss = -np.mean(np.sum(y_one_hot * np.log(p_scaled), axis=1))
            return loss

        res = minimize(
            nll_loss,
            x0=[self.temperature],
            bounds=[(0.05, 10.0)],
            method="L-BFGS-B"
        )

        if res.success or res.fun < nll_loss([self.temperature]):
            self.temperature = float(res.x[0])
            self.is_fitted = True

        return self

    def transform(self, probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
        """
        Applies temperature scaling to input probabilities.
        """
        if not self.is_fitted or abs(self.temperature - 1.0) < 1e-4:
            return probs

        clipped = np.clip(probs, eps, 1.0 - eps)
        logits = np.log(clipped)
        logits = logits - np.mean(logits, axis=1, keepdims=True)
        return softmax(logits, temperature=self.temperature)

    def save(self, file_path: str):
        """Saves the fitted TemperatureScaler to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        joblib.dump({"temperature": self.temperature, "is_fitted": self.is_fitted}, file_path)

    @classmethod
    def load(cls, file_path: str) -> "TemperatureScaler":
        """Loads a TemperatureScaler from disk."""
        if not os.path.exists(file_path):
            return cls(temperature=1.0)
        data = joblib.load(file_path)
        scaler = cls(temperature=data.get("temperature", 1.0))
        scaler.is_fitted = data.get("is_fitted", True)
        return scaler
