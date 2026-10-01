"""
Unit and Integration Tests for Cross-Dataset Evaluation Suite.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.extract_audio_features import FEATURE_COLS_48
from src.predict_audio import SERAudioPredictor
from src.evaluate_cross_dataset import load_production_pipeline, evaluate_dataset

DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")


@pytest.fixture(scope="module")
def production_assets():
    model, imputer, scaler, encoder = load_production_pipeline()
    return model, imputer, scaler, encoder


@pytest.mark.parametrize("dataset_filename", [
    "savee_features.csv",
    "emodb_features.csv",
    "ravdess_features.csv",
    "crema_features.csv",
    "tess_features.csv"
])
def test_dataset_files_structure(dataset_filename):
    path = os.path.join(DATASET_DIR, dataset_filename)
    assert os.path.exists(path), f"Dataset file {dataset_filename} does not exist"
    
    df = pd.read_csv(path)
    assert len(df) > 0, f"Dataset {dataset_filename} is empty"
    assert "label" in df.columns, f"Dataset {dataset_filename} is missing 'label' column"
    assert set(FEATURE_COLS_48).issubset(set(df.columns)), f"Dataset {dataset_filename} missing required 48 features"


def test_production_model_evaluation_on_savee(production_assets):
    model, imputer, scaler, encoder = production_assets
    df = pd.read_csv(os.path.join(DATASET_DIR, "savee_features.csv"))
    
    res = evaluate_dataset("SAVEE_Test", df, model, imputer, scaler, encoder, save_fig=False)
    assert res["samples"] == len(df)
    assert res["accuracy"] >= 0.20, f"SAVEE accuracy too low: {res['accuracy']:.3f}"
    assert res["weighted_f1"] >= 0.15, f"SAVEE F1 too low: {res['weighted_f1']:.3f}"
    assert "report" in res


def test_production_model_evaluation_on_emodb(production_assets):
    model, imputer, scaler, encoder = production_assets
    df = pd.read_csv(os.path.join(DATASET_DIR, "emodb_features.csv"))
    
    res = evaluate_dataset("EMODB_Test", df, model, imputer, scaler, encoder, save_fig=False)
    assert res["samples"] == len(df)
    assert res["accuracy"] >= 0.20, f"EMODB accuracy too low: {res['accuracy']:.3f}"
    assert res["weighted_f1"] >= 0.15, f"EMODB F1 too low: {res['weighted_f1']:.3f}"


def test_production_model_evaluation_on_ravdess(production_assets):
    model, imputer, scaler, encoder = production_assets
    df = pd.read_csv(os.path.join(DATASET_DIR, "ravdess_features.csv"))
    
    res = evaluate_dataset("RAVDESS_Test", df, model, imputer, scaler, encoder, save_fig=False)
    assert res["samples"] == len(df)
    assert res["accuracy"] >= 0.15, f"RAVDESS accuracy too low: {res['accuracy']:.3f}"
    assert res["weighted_f1"] >= 0.10, f"RAVDESS F1 too low: {res['weighted_f1']:.3f}"


def test_production_model_evaluation_on_crema(production_assets):
    model, imputer, scaler, encoder = production_assets
    df = pd.read_csv(os.path.join(DATASET_DIR, "crema_features.csv"))
    
    res = evaluate_dataset("CREMA_Test", df, model, imputer, scaler, encoder, save_fig=False)
    assert res["samples"] == len(df)
    assert res["accuracy"] >= 0.35, f"CREMA accuracy too low: {res['accuracy']:.3f}"
    assert res["weighted_f1"] >= 0.30, f"CREMA F1 too low: {res['weighted_f1']:.3f}"


def test_production_model_evaluation_on_tess(production_assets):
    model, imputer, scaler, encoder = production_assets
    df = pd.read_csv(os.path.join(DATASET_DIR, "tess_features.csv"))
    
    res = evaluate_dataset("TESS_Test", df, model, imputer, scaler, encoder, save_fig=False)
    assert res["samples"] == len(df)
    assert res["accuracy"] >= 0.50, f"TESS accuracy too low: {res['accuracy']:.3f}"
    assert res["weighted_f1"] >= 0.45, f"TESS F1 too low: {res['weighted_f1']:.3f}"


def test_benchmark_report_and_figures_generated():
    report_path = os.path.join(REPORTS_DIR, "cross_dataset_benchmark_report.md")
    if not os.path.exists(report_path):
        pytest.skip("Benchmark report not yet generated.")
    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "SAVEE" in content
    assert "EMO-DB" in content
    assert "LOCO" in content


def test_predictor_audio_batch_execution():
    predictor = SERAudioPredictor()
    sr = 16000
    t = np.linspace(0, 1.0, sr, dtype=np.float32)
    synthetic_wav = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    results = predictor.predict_audio_batch([synthetic_wav, synthetic_wav], sample_rate=sr)
    assert isinstance(results, list)
    assert len(results) == 2
    for res in results:
        assert "predicted_label" in res
        assert res["predicted_label"] in ["anger", "disgust", "fear", "happy", "neutral", "sad"]
        assert 0.0 <= res["confidence"] <= 1.0
