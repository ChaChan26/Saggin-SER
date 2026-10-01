"""
Speech Emotion Recognition (SER) — Concurrency, Stress & Robustness Tests.

Validates multi-threaded safety, corrupted input handling, and cache collision prevention.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys
import threading
import warnings
import time
import pytest
import numpy as np
import pandas as pd

# Add project root to python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.predict_latency_optimized import LatencyOptimizedInference, FeatureCache


@pytest.fixture(scope="module")
def pipeline():
    return LatencyOptimizedInference(project_root)


@pytest.fixture(scope="module")
def sample_feature_vector():
    csv_path = os.path.join(project_root, "dataset", "all_emotions.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        target_col = "label" if "label" in df.columns else "Label"
        feature_cols = [c for c in df.columns if c not in [target_col]]
        row = df.dropna(subset=[target_col]).iloc[0]
        sample_vec = pd.to_numeric(row[feature_cols], errors="coerce").values.reshape(1, -1)
        return np.nan_to_num(sample_vec, nan=0.0)
    # Synthetic fallback 48 features
    return np.random.randn(1, 48).astype(np.float64)


def test_warning_suppression(pipeline, sample_feature_vector):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pipeline.predict(sample_feature_vector)
        lgb_warnings = [
            warning for warning in w
            if "lightgbm" in str(warning.message).lower() or "feature names" in str(warning.message).lower()
        ]
        assert len(lgb_warnings) == 0, f"Unexpected LightGBM warnings: {[str(x.message) for x in lgb_warnings]}"


def test_cache_hit_and_miss(pipeline, sample_feature_vector):
    pipeline.cache.clear()

    res1 = pipeline.predict(sample_feature_vector)
    assert not res1["cache_hit"], "First run should be a cache miss"
    assert res1["method"] == "standalone_lightgbm"

    res2 = pipeline.predict(sample_feature_vector)
    assert res2["cache_hit"], "Second run should be a cache hit"
    assert res2["method"] == "cached_match"
    assert res1["label"] == res2["label"]
    assert np.allclose(res1["probability"], res2["probability"])


def test_nan_and_inf_cache_keys(pipeline, sample_feature_vector):
    pipeline.cache.clear()

    vec_nan = sample_feature_vector.copy()
    vec_nan[0, 0] = np.nan

    res_nan1 = pipeline.predict(vec_nan)
    res_nan2 = pipeline.predict(vec_nan)
    assert res_nan2["cache_hit"], "NaN vector should hit cache on second prediction"

    vec_inf = sample_feature_vector.copy()
    vec_inf[0, 0] = np.inf
    res_inf1 = pipeline.predict(vec_inf)
    res_inf2 = pipeline.predict(vec_inf)
    assert res_inf2["cache_hit"], "Inf vector should hit cache on second prediction"

    vec_neginf = sample_feature_vector.copy()
    vec_neginf[0, 0] = -np.inf
    res_neginf1 = pipeline.predict(vec_neginf)
    res_neginf2 = pipeline.predict(vec_neginf)
    assert res_neginf2["cache_hit"], "-Inf vector should hit cache on second prediction"


def test_single_vs_batch_equivalence(pipeline):
    pipeline.cache.clear()
    batch_vec = np.random.randn(5, 48).astype(np.float64)

    single_results = [pipeline.predict(batch_vec[i:i+1]) for i in range(5)]

    pipeline.cache.clear()
    batch_results = pipeline.predict(batch_vec)

    assert len(batch_results) == 5
    for i in range(5):
        assert batch_results[i]["label"] == single_results[i]["label"]
        assert np.allclose(batch_results[i]["probability"], single_results[i]["probability"])


def test_thread_safety_stress(pipeline):
    pipeline.cache.clear()
    batch_vec = np.random.randn(20, 48).astype(np.float64)
    errors = []

    def worker():
        try:
            for _ in range(50):
                idx = np.random.randint(0, len(batch_vec))
                vec = batch_vec[idx:idx+1]
                res = pipeline.predict(vec)
                assert "label" in res
                assert "probability" in res
        except Exception as ex:
            errors.append(ex)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0, f"Thread safety stress test failed with errors: {errors}"


def test_cache_lru_eviction():
    cache = FeatureCache(max_size=3)
    feats = [np.array([[float(i)] * 48]) for i in range(5)]

    for i in range(3):
        cache.set(feats[i], f"label_{i}", np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))

    assert len(cache.cache) == 3
    # Access feats[0] -> promotes feats[0] to MRU position
    assert cache.get(feats[0]) is not None

    # Add 4th item -> should evict LRU item (feats[1], since feats[0] was accessed)
    cache.set(feats[3], "label_3", np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert len(cache.cache) == 3
    assert cache.get(feats[1]) is None  # evicted as LRU
    assert cache.get(feats[0]) is not None  # preserved due to recent access
    assert cache.get(feats[3]) is not None
