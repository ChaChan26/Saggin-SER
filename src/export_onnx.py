"""
Speech Emotion Recognition (SER) - ONNX Export & INT8 Dynamic Quantization Script.

Exports PyTorch Wav2Vec2 audio classification models to ONNX graph format and applies
ONNX Runtime Dynamic INT8 Quantization to reduce memory footprint (~95MB) and
enable ultra-fast CPU inference (<40ms per audio sample).

Author: ChaChan26 <minhharry2006@gmail.com>
Copyright (c) 2026 ChaChan26. All rights reserved.
"""

import os
import sys

# Force UTF-8 encoding on standard I/O streams to handle PyTorch ONNX exporter unicode prints on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import time
import argparse
import logging
import numpy as np
import torch

# Ensure project root is in python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("ONNX_Export")

FINE_TUNED_MODEL_DIR = os.path.join(PROJECT_ROOT, "best_model", "wav2vec2_ser_finetuned")
FALLBACK_MODEL_ID = "superb/wav2vec2-base-superb-er"
ONNX_FP32_PATH = os.path.join(PROJECT_ROOT, "best_model", "wav2vec2_ser_fp32.onnx")
ONNX_INT8_PATH = os.path.join(PROJECT_ROOT, "best_model", "wav2vec2_ser_quantized.onnx")


def export_model_to_onnx(model_dir_or_id: str, fp32_path: str) -> str:
    """Exports a PyTorch audio classification model to ONNX format."""
    try:
        from transformers import AutoModelForAudioClassification
    except ImportError:
        logger.error("transformers library required for ONNX export.")
        raise

    logger.info(f"Loading PyTorch model from: {model_dir_or_id}...")
    model = AutoModelForAudioClassification.from_pretrained(model_dir_or_id)
    model.eval()

    os.makedirs(os.path.dirname(fp32_path), exist_ok=True)
    dummy_input = torch.randn(1, 48000) # 3 seconds at 16,000 Hz

    logger.info(f"Exporting PyTorch model to ONNX FP32 format at: {fp32_path}...")
    try:
        torch.onnx.export(
            model,
            dummy_input,
            fp32_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input_values"],
            output_names=["logits"],
            dynamic_axes={
                "input_values": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"}
            },
            dynamo=False
        )
    except TypeError:
        # Fallback for PyTorch versions without dynamo argument
        torch.onnx.export(
            model,
            dummy_input,
            fp32_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input_values"],
            output_names=["logits"],
            dynamic_axes={
                "input_values": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"}
            }
        )

    logger.info("ONNX FP32 export successful.")
    return fp32_path


def quantize_onnx_int8(fp32_path: str, int8_path: str) -> str:
    """Applies ONNX Runtime Dynamic INT8 Quantization."""
    try:
        import onnxruntime.quantization as ort_quant
    except ImportError as e:
        logger.error(f"onnxruntime.quantization not available: {e}")
        raise

    logger.info(f"Applying ONNX Dynamic INT8 Quantization to: {int8_path}...")
    ort_quant.quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_path,
        weight_type=ort_quant.QuantType.QInt8
    )
    
    fp32_size = os.path.getsize(fp32_path) / (1024 * 1024)
    int8_size = os.path.getsize(int8_path) / (1024 * 1024)
    logger.info(f"Quantization complete! Size reduced from {fp32_size:.2f} MB (FP32) -> {int8_size:.2f} MB (INT8).")
    return int8_path


def verify_onnx_inference(onnx_path: str) -> float:
    """Runs a test inference on the ONNX model and measures execution latency."""
    try:
        import onnxruntime as ort
    except ImportError:
        logger.error("onnxruntime required for verification.")
        raise

    logger.info(f"Verifying ONNX model inference using onnxruntime: {onnx_path}...")
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    session = ort.InferenceSession(onnx_path, sess_options, providers=["CPUExecutionProvider"])
    
    dummy_audio = np.random.randn(1, 48000).astype(np.float32)
    input_name = session.get_inputs()[0].name
    
    # Warmup
    session.run(None, {input_name: dummy_audio})
    
    # Benchmark CPU latency
    latencies = []
    for _ in range(5):
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: dummy_audio})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_latency = float(np.mean(latencies))
    logits = outputs[0]
    pred_class = int(np.argmax(logits, axis=-1)[0])
    logger.info(f"Verification successful! Predicted Class Index: {pred_class}, Avg CPU Latency: {avg_latency:.2f} ms per sample.")
    return avg_latency


def main():
    parser = argparse.ArgumentParser(description="Export Wav2Vec2 SER model to ONNX INT8 format.")
    parser.add_argument("--verify", action="store_true", help="Verify existing ONNX INT8 model latency.")
    args = parser.parse_args()

    if args.verify:
        if os.path.exists(ONNX_INT8_PATH):
            verify_onnx_inference(ONNX_INT8_PATH)
        elif os.path.exists(ONNX_FP32_PATH):
            verify_onnx_inference(ONNX_FP32_PATH)
        else:
            logger.error("No ONNX model found to verify.")
        return

    source_path = FINE_TUNED_MODEL_DIR if os.path.exists(FINE_TUNED_MODEL_DIR) else FALLBACK_MODEL_ID
    fp32_path = export_model_to_onnx(source_path, ONNX_FP32_PATH)
    int8_path = quantize_onnx_int8(fp32_path, ONNX_INT8_PATH)
    verify_onnx_inference(int8_path)


if __name__ == "__main__":
    main()
