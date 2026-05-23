"""
Step 5 - minimal standalone inference: WAV file -> emotion label, using only
the exported ONNX backbone + extracted head JSON. No FunASR, no PyTorch at
runtime - just onnxruntime + numpy.

This is what you'd ship to production. The whole "classifier" portion is
literally ~6 lines of numpy (pooling, matmul, softmax).

The waveform-normalization step is folded into the exported ONNX graph by
FunASR's export_forward, so feeding raw 16 kHz Float32 samples is correct -
no preprocessing required.

Usage:
    python 5_inference_example.py --onnx emotion2vec.onnx \\
                                  --head emotion2vec_head.json \\
                                  --wav  some_clip_16k_mono.wav
"""

import argparse
import json
import sys
import wave

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import onnxruntime as ort


def load_wav_16k_mono(path: str) -> np.ndarray:
    """Load a 16-bit PCM mono 16 kHz WAV as Float32 in [-1, 1]."""
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        if sr != 16000:
            sys.exit(f"Expected 16 kHz WAV, got {sr} Hz")
        if w.getnchannels() != 1:
            sys.exit("Expected mono WAV")
        if w.getsampwidth() != 2:
            sys.exit("Expected 16-bit PCM WAV")
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True, help="path to emotion2vec ONNX")
    ap.add_argument("--head", required=True, help="path to emotion2vec_head.json")
    ap.add_argument("--wav", required=True, help="16 kHz mono 16-bit PCM WAV")
    args = ap.parse_args()

    head = json.load(open(args.head))
    W = np.array(head["weight"], dtype=np.float32)   # [num_classes, embed_dim]
    B = np.array(head["bias"], dtype=np.float32)     # [num_classes]
    labels = head["labels"]

    audio = load_wav_16k_mono(args.wav)
    print(f"Loaded {len(audio) / 16000:.2f} s of audio")

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # --- the entire hybrid runtime ---
    feats = sess.run(None, {in_name: audio.reshape(1, -1)})[0]   # [1, T, embed_dim]
    pooled = feats[0].mean(axis=0)                                # [embed_dim]
    probs = softmax(W @ pooled + B)                               # [num_classes]
    # ---------------------------------

    order = np.argsort(-probs)
    print()
    print(f"  {'label':<12}{'score':>10}")
    for i in order:
        print(f"  {labels[i]:<12}{probs[i]:>10.4f}")
    print(f"\nTop emotion: {labels[order[0]]}  (score {probs[order[0]]:.4f})")


if __name__ == "__main__":
    main()
