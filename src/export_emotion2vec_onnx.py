"""
Export emotion2vec+ foundation model to ONNX FP32 and Dynamic INT8 quantized format.

Enables ultra-fast, cross-corpus robust Tier 2 inference for Speech Emotion Recognition.

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys

# Force UTF-8 encoding on standard I/O streams on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import time
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
import soundfile as sf
import librosa
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("ExportEmotion2Vec")

DEFAULT_MODEL_ID = "iic/emotion2vec_plus_seed"
ONNX_FP32_PATH = os.path.join(PROJECT_ROOT, "best_model", "emotion2vec_ser_fp32.onnx")
ONNX_INT8_PATH = os.path.join(PROJECT_ROOT, "best_model", "emotion2vec_ser_quantized.onnx")

EMOTION2VEC_CLASSES = [
    "anger",      # 生气/angry
    "disgust",    # 厌恶/disgusted
    "fear",       # 恐惧/fearful
    "happy",      # 开心/happy
    "neutral",    # 中立/neutral
    "other",      # 其他/other
    "sad",        # 难过/sad
    "surprised",  # 吃惊/surprised
    "unk"         # <unk>
]


class Emotion2VecClassifier(nn.Module):
    """
    End-to-end wrapper mapping raw audio waveforms to 9-class emotion logits.
    """
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, speech: torch.Tensor) -> torch.Tensor:
        # speech shape: (batch_size, time_samples)
        res = self.base_model.extract_features(speech)
        feats = res["x"] # (batch_size, frames, 768)
        pooled = torch.mean(feats, dim=1) # (batch_size, 768)
        logits = self.base_model.proj(pooled) # (batch_size, 9)
        return logits


def export_emotion2vec_to_onnx(model_id: str = DEFAULT_MODEL_ID, fp32_path: str = ONNX_FP32_PATH) -> str:
    """Exports emotion2vec PyTorch model to ONNX FP32 format."""
    try:
        from funasr import AutoModel
    except ImportError:
        logger.error("funasr library required for emotion2vec export.")
        raise

    logger.info(f"Loading emotion2vec model from: {model_id}...")
    funasr_model = AutoModel(model=model_id, hub="ms", device="cpu", disable_update=True)
    base_model = funasr_model.model
    base_model.eval()

    classifier_wrapper = Emotion2VecClassifier(base_model)
    classifier_wrapper.eval()

    os.makedirs(os.path.dirname(fp32_path), exist_ok=True)
    dummy_input = torch.randn(1, 32000) # 2 seconds at 16,000 Hz

    logger.info(f"Exporting emotion2vec model to ONNX FP32 format at: {fp32_path}...")
    t0 = time.perf_counter()
    torch.onnx.export(
        classifier_wrapper,
        dummy_input,
        fp32_path,
        input_names=["speech"],
        output_names=["logits"],
        dynamic_axes={
            "speech": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"}
        },
        opset_version=18,
        do_constant_folding=True
    )
    elapsed = time.perf_counter() - t0
    size_mb = os.path.getsize(fp32_path) / (1024 * 1024)
    logger.info(f"FP32 ONNX Export completed in {elapsed:.2f}s | Size: {size_mb:.2f} MB")
    return fp32_path


def quantize_onnx_int8(fp32_path: str = ONNX_FP32_PATH, int8_path: str = ONNX_INT8_PATH) -> str:
    """Applies ONNX Runtime Dynamic INT8 Quantization."""
    import onnx
    logger.info(f"Sanitizing value_info and applying Dynamic INT8 Quantization: {fp32_path} -> {int8_path}...")
    t0 = time.perf_counter()
    
    # Sanitize graph value_info to ensure clean shape inference
    model_proto = onnx.load(fp32_path)
    while len(model_proto.graph.value_info) > 0:
        model_proto.graph.value_info.pop()
    
    clean_fp32_path = fp32_path.replace(".onnx", "_clean.onnx")
    onnx.save(model_proto, clean_fp32_path)

    try:
        quantize_dynamic(
            model_input=clean_fp32_path,
            model_output=int8_path,
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"]
        )
    finally:
        if os.path.exists(clean_fp32_path):
            os.remove(clean_fp32_path)

    elapsed = time.perf_counter() - t0
    orig_size_mb = os.path.getsize(fp32_path) / (1024 * 1024)
    quant_size_mb = os.path.getsize(int8_path) / (1024 * 1024)
    logger.info(
        f"Dynamic INT8 Quantization complete in {elapsed:.2f}s | "
        f"Size: {quant_size_mb:.2f} MB"
    )
    return int8_path


def benchmark_onnx_models(
    fp32_path: str = ONNX_FP32_PATH,
    int8_path: str = ONNX_INT8_PATH,
    test_audio: str = "sample_audio/sample_speech_tone.wav",
    n_warmup: int = 3,
    n_runs: int = 10
):
    """Benchmarks FP32 vs INT8 ONNX inference latency."""
    if not os.path.exists(test_audio):
        logger.warning(f"Benchmark audio not found: {test_audio}. Using synthetic 3s audio.")
        wav = np.random.randn(48000).astype(np.float32)
    else:
        wav, sr = librosa.load(test_audio, sr=16000, mono=True)
        wav = wav.astype(np.float32)

    input_tensor = np.expand_dims(wav, axis=0) # (1, N)

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1

    for label, path in [("FP32", fp32_path), ("INT8 Quantized", int8_path)]:
        if not os.path.exists(path):
            continue
        session = ort.InferenceSession(path, sess_options, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name

        # Warmup
        for _ in range(n_warmup):
            session.run(None, {input_name: input_tensor})

        # Benchmark runs
        latencies = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            outputs = session.run(None, {input_name: input_tensor})
            latencies.append((time.perf_counter() - t0) * 1000.0)

        mean_lat = np.mean(latencies)
        p95_lat = np.percentile(latencies, 95)
        logits = outputs[0][0]
        exp_l = np.exp(logits - np.max(logits))
        probas = exp_l / np.sum(exp_l)
        top_idx = int(np.argmax(probas))
        top_class = EMOTION2VEC_CLASSES[top_idx]
        top_conf = probas[top_idx]

        logger.info(
            f"[{label}] Mean Latency: {mean_lat:.2f}ms | P95: {p95_lat:.2f}ms | "
            f"Top Pred: {top_class} ({top_conf*100:.1f}%)"
        )


def main():
    parser = argparse.ArgumentParser(description="Export emotion2vec+ to ONNX FP32 and INT8 format.")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID, help="FunASR model ID")
    parser.add_argument("--fp32_path", type=str, default=ONNX_FP32_PATH, help="Output FP32 ONNX path")
    parser.add_argument("--int8_path", type=str, default=ONNX_INT8_PATH, help="Output INT8 ONNX path")
    parser.add_argument("--benchmark", action="store_true", default=True, help="Run latency benchmark")
    args = parser.parse_args()

    export_emotion2vec_to_onnx(model_id=args.model_id, fp32_path=args.fp32_path)
    quantize_onnx_int8(fp32_path=args.fp32_path, int8_path=args.int8_path)

    if args.benchmark:
        benchmark_onnx_models(fp32_path=args.fp32_path, int8_path=args.int8_path)


if __name__ == "__main__":
    main()
