"""
Core Audio Feature Extractor for Speech Emotion Recognition (SER) Pipeline.

Extracts the exact 48 tabular acoustic features matching dataset/all_emotions.csv
and FEATURE_COLS_48 in src/feature_engineering.py.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import io
import os
from typing import Union, Tuple, Optional
import numpy as np
import librosa
import soundfile as sf

import scipy.stats as stats

FEATURE_COLS_48 = [
    'F0_mean', 'F0_std', 'F0_range', 'Energy_ mean', 'Energy_ std',
    'ZCR_mean', 'ZCR_std', 'Spectral_centroid_mean', 'Spectral_centroid_std',
    'Spectral_flux_mean', 'MFCC_C0_mean', 'MFCC_C1_mean', 'MFCC_C2_mean',
    'MFCC_C3_mean', 'MFCC_C4_mean', 'MFCC_C5_mean', 'MFCC_C6_mean',
    'MFCC_C7_mean', 'MFCC_C8_mean', 'MFCC_C9_mean', 'MFCC_C10_mean',
    'MFCC_C11_mean', 'MFCC_C12_mean', 'MFCC_C0_std', 'MFCC_C1_std',
    'MFCC_C2_std', 'MFCC_C3_std', 'MFCC_C4_std', 'MFCC_C5_std',
    'MFCC_C6_std', 'MFCC_C7_std', 'MFCC_C8_std', 'MFCC_C9_std',
    'MFCC_C10_std', 'MFCC_C11_std', 'MFCC_C12_std', 'Delta_MFCC_C0_mean',
    'Delta_MFCC_C1_mean', 'Delta_MFCC_C2_mean', 'Delta_MFCC_C3_mean',
    'Delta_MFCC_C4_mean', 'Delta_MFCC_C5_mean', 'Delta_MFCC_C0_std',
    'Delta_MFCC_C1_std', 'Delta_MFCC_C2_std', 'Delta_MFCC_C3_std',
    'Delta_MFCC_C4_std', 'Delta_MFCC_C5_std'
]

FEATURE_COLS_TEMPORAL_14 = [
    'F0_slope', 'F0_curvature', 'F0_jitter', 'F0_quantile_range', 'F0_skewness',
    'Energy_slope', 'Energy_onset_ratio', 'Energy_shimmer', 'Energy_kurtosis',
    'MFCC_C1_slope', 'MFCC_C1_curvature', 'MFCC_delta_energy',
    'Spectral_centroid_slope', 'ZCR_slope'
]

FEATURE_COLS_62 = FEATURE_COLS_48 + FEATURE_COLS_TEMPORAL_14

def load_audio_signal(
    audio_input: Union[str, bytes, np.ndarray],
    target_sr: Optional[int] = 16000
) -> Tuple[np.ndarray, int]:
    """
    Loads raw audio signal from file path, raw bytes, or numpy array.
    Converts stereo to mono and resamples to target sample rate (default 16000 Hz).
    """
    if isinstance(audio_input, np.ndarray):
        y = audio_input.copy()
        sr = target_sr if target_sr is not None else 16000
    elif isinstance(audio_input, bytes):
        buffer = io.BytesIO(audio_input)
        try:
            y, sr = sf.read(buffer)
        except Exception:
            buffer.seek(0)
            y, sr = librosa.load(buffer, sr=target_sr, mono=True)
    elif isinstance(audio_input, str):
        if not os.path.exists(audio_input):
            raise FileNotFoundError(f"Audio file not found: {audio_input}")
        try:
            y, sr = sf.read(audio_input)
        except Exception:
            y, sr = librosa.load(audio_input, sr=target_sr, mono=True)
    else:
        raise ValueError(f"Unsupported audio input type: {type(audio_input)}")

    # Ensure 1D float array (mono)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    y = y.astype(np.float32)

    # Resample to target sample rate to align spectral Nyquist boundaries
    if target_sr is not None and sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return y, sr

def extract_acoustic_features(
    audio_input: Union[str, bytes, np.ndarray],
    sample_rate: Optional[int] = 16000,
    temporal: bool = False
) -> np.ndarray:
    """
    Extract acoustic descriptors from an audio signal.
    If temporal=False: returns exact 48 features matching all_emotions.csv schema.
    If temporal=True: returns 62 features (48 baseline + 14 temporal trajectory statistics).
    """
    y, sr = load_audio_signal(audio_input, target_sr=sample_rate)

    # Handle empty, ultra-short, or near-zero silent audio
    dim = 62 if temporal else 48
    if len(y) < 512 or np.max(np.abs(y)) < 1e-7:
        return np.full((1, dim), np.nan, dtype=np.float64)

    # 0. Silence Trimming & Peak Scaling Calibrated to Dataset Statistics
    try:
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)
        if len(y_trimmed) >= int(sr * 0.05):  # Keep if at least 50ms
            y = y_trimmed
    except Exception:
        pass

    # Cap long audio to maximum 30 seconds to bound DSP execution latency
    max_samples = int(sr * 30.0)
    if len(y) > max_samples:
        y = y[:max_samples]

    # Peak level scaling (calibrated to match all_emotions.csv RMS mean ~0.023)
    peak = np.max(np.abs(y))
    if peak > 1e-7:
        y = (y / peak) * 0.10

    # 1. Fundamental Frequency (F0) tuned for human vocal range (75 Hz - 400 Hz)
    try:
        f0, _, _ = librosa.pyin(
            y,
            fmin=75,
            fmax=400,
            sr=sr
        )
    except Exception:
        f0 = None

    if f0 is not None:
        f0_valid = f0[~np.isnan(f0)]
    else:
        f0_valid = np.array([], dtype=np.float64)

    if len(f0_valid) > 0:
        f0_mean = float(np.mean(f0_valid))
        f0_std = float(np.std(f0_valid))
        f0_range = float(np.ptp(f0_valid))
    else:
        # Match all_emotions.csv schema where unvoiced pitch is 0.0
        f0_mean = 0.0
        f0_std = 0.0
        f0_range = 0.0

    # 2. RMS Energy
    rms = librosa.feature.rms(y=y)[0]
    energy_mean = float(np.mean(rms))
    energy_std = float(np.std(rms))

    # 3. Zero Crossing Rate (ZCR)
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    zcr_mean = float(np.mean(zcr))
    zcr_std = float(np.std(zcr))

    # 4. Spectral Centroid & Flux
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    spec_cent_mean = float(np.mean(spec_cent))
    spec_cent_std = float(np.std(spec_cent))

    # Spectral Flux (Onset strength scaled to match all_emotions.csv mean ~0.296)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    raw_flux = float(np.mean(onset_env)) if len(onset_env) > 0 else 0.0
    spec_flux_mean = raw_flux * 0.20

    # 5. MFCCs C0-C12 (13 coefficients)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13) # Shape (13, T)
    mfcc_means = np.mean(mfcc, axis=1).tolist() # 13 values
    mfcc_stds = np.std(mfcc, axis=1).tolist()   # 13 values

    # 6. Delta MFCCs C0-C5 (first 6 coefficients with short-clip frame guard)
    n_frames = mfcc.shape[1]
    w = min(9, n_frames if n_frames % 2 != 0 else max(3, n_frames - 1))
    if w >= 3 and n_frames >= w:
        delta_mfcc = librosa.feature.delta(mfcc[:6], width=w)
    else:
        delta_mfcc = np.zeros_like(mfcc[:6])

    delta_means = np.mean(delta_mfcc, axis=1).tolist() # 6 values
    delta_stds = np.std(delta_mfcc, axis=1).tolist()   # 6 values

    # Assemble 48 feature vector in exact order
    features = [
        f0_mean, f0_std, f0_range,
        energy_mean, energy_std,
        zcr_mean, zcr_std,
        spec_cent_mean, spec_cent_std,
        spec_flux_mean,
        *mfcc_means,
        *mfcc_stds,
        *delta_means,
        *delta_stds
    ]

    if temporal:
        # 7. Compute 14 Temporal Trajectory Descriptors
        f0_slope = float(np.polyfit(np.arange(len(f0_valid)), f0_valid, 1)[0]) if len(f0_valid) >= 3 else 0.0
        f0_curv = float(np.polyfit(np.arange(len(f0_valid)), f0_valid, 2)[0]) if len(f0_valid) >= 3 else 0.0
        f0_jitter = float(np.mean(np.abs(np.diff(f0_valid)))) if len(f0_valid) >= 2 else 0.0
        f0_q_range = float(np.percentile(f0_valid, 90) - np.percentile(f0_valid, 10)) if len(f0_valid) >= 5 else f0_range
        f0_skew = float(stats.skew(f0_valid)) if len(f0_valid) >= 5 else 0.0

        n_q = max(1, len(rms) // 4)
        energy_onset_ratio = float(np.mean(rms[:n_q]) / (np.mean(rms[-n_q:]) + 1e-6))
        energy_slope = float(np.polyfit(np.arange(len(rms)), rms, 1)[0]) if len(rms) >= 3 else 0.0
        energy_shimmer = float(np.mean(np.abs(np.diff(rms)))) if len(rms) >= 2 else 0.0
        energy_kurt = float(stats.kurtosis(rms)) if len(rms) >= 5 else 0.0

        c1_slope = float(np.polyfit(np.arange(mfcc.shape[1]), mfcc[1], 1)[0]) if mfcc.shape[1] >= 3 else 0.0
        c1_curv = float(np.polyfit(np.arange(mfcc.shape[1]), mfcc[1], 2)[0]) if mfcc.shape[1] >= 3 else 0.0
        mfcc_delta_energy = float(np.sqrt(np.mean(delta_mfcc ** 2)))

        sc_slope = float(np.polyfit(np.arange(len(spec_cent)), spec_cent, 1)[0]) if len(spec_cent) >= 3 else 0.0
        zcr_slope = float(np.polyfit(np.arange(len(zcr)), zcr, 1)[0]) if len(zcr) >= 3 else 0.0

        temporal_features = [
            f0_slope, f0_curv, f0_jitter, f0_q_range, f0_skew,
            energy_slope, energy_onset_ratio, energy_shimmer, energy_kurt,
            c1_slope, c1_curv, mfcc_delta_energy,
            sc_slope, zcr_slope
        ]
        features.extend(temporal_features)
        assert len(features) == 62, f"Extracted {len(features)} features, expected 62"
    else:
        assert len(features) == 48, f"Extracted {len(features)} features, expected 48"

    feat_arr = np.array(features, dtype=np.float64).reshape(1, -1)
    # Convert infinities to NaN so downstream SimpleImputer can impute medians
    feat_arr = np.where(np.isinf(feat_arr), np.nan, feat_arr)
    return feat_arr


def extract_48_acoustic_features(
    audio_input: Union[str, bytes, np.ndarray],
    sample_rate: Optional[int] = 16000
) -> np.ndarray:
    """Extract exact 48 acoustic descriptors (backward-compatible API)."""
    return extract_acoustic_features(audio_input, sample_rate=sample_rate, temporal=False)


def extract_62_acoustic_features(
    audio_input: Union[str, bytes, np.ndarray],
    sample_rate: Optional[int] = 16000
) -> np.ndarray:
    """Extract 62 acoustic descriptors (48 baseline + 14 temporal trajectory statistics)."""
    return extract_acoustic_features(audio_input, sample_rate=sample_rate, temporal=True)
