"""
Step 4 - validate the ONNX + extracted head against FunASR ground truth.

Runs the same audio through two paths and reports per-emotion drift:

    A) FunASR  AutoModel.generate()                  <- ground truth
    B) ONNX backbone + mean-pool + proj + softmax    <- hybrid recipe

For the fp32 ONNX the worst-case drift should be at the fp rounding floor
(~3e-05 on emotion2vec_plus_large). For an int8 build (step 3) expect ~1e-04
on confident inputs, climbing on intentionally ambiguous (random-noise)
inputs - that's a property of dynamic quantization, not a recipe bug.

Usage:
    python 4_validate.py --model iic/emotion2vec_plus_large \\
                         --onnx  emotion2vec.onnx \\
                         --head  emotion2vec_head.json
"""

import argparse
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import onnxruntime as ort
from funasr import AutoModel


def normalize_label(raw: str) -> str:
    if not raw or raw.strip() == "<unk>":
        return "unknown"
    if "/" in raw:
        return raw.split("/")[-1].strip().lower()
    return raw.strip().lower()


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="iic/emotion2vec_plus_large")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--seconds", nargs="+", type=float, default=[2.0, 4.0, 6.5],
                    help="test clip lengths in seconds (default: 2.0 4.0 6.5)")
    args = ap.parse_args()

    head = json.load(open(args.head))
    W = np.array(head["weight"], dtype=np.float32)
    B = np.array(head["bias"], dtype=np.float32)
    labels = head["labels"]

    print(f"Loading ONNX: {args.onnx}")
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    print(f"Loading FunASR {args.model} (ground truth) ...")
    fa = AutoModel(model=args.model, disable_update=True)

    def path_onnx(audio: np.ndarray) -> np.ndarray:
        feats = sess.run(None, {in_name: audio.reshape(1, -1).astype(np.float32)})[0]
        pooled = feats[0].mean(axis=0)
        return softmax(W @ pooled + B)

    def path_funasr(audio: np.ndarray) -> np.ndarray:
        res = fa.generate(audio, granularity="utterance", extract_embedding=False)[0]
        d = {
            normalize_label(l): float(s)
            for l, s in zip(res["labels"], res["scores"])
        }
        return np.array([d.get(lab, 0.0) for lab in labels], dtype=np.float32)

    rng = np.random.default_rng(0)
    worst = 0.0
    for secs in args.seconds:
        audio = rng.standard_normal(int(secs * 16000)).astype(np.float32)
        fa_s = path_funasr(audio)
        on_s = path_onnx(audio)
        diff = np.abs(fa_s - on_s)
        worst = max(worst, float(diff.max()))

        print(f"\n=== {secs}s clip ===")
        print(f"  {'label':<11}{'funasr':>10}{'onnx':>10}{'diff':>12}")
        for i, lab in enumerate(labels):
            print(f"  {lab:<11}{fa_s[i]:>10.5f}{on_s[i]:>10.5f}{diff[i]:>12.2e}")

    print(f"\n{'=' * 40}")
    print(f"WORST absolute score difference: {worst:.2e}")
    if worst < 1e-3:
        print("PASS  - recipe is exact within fp32 noise")
    elif worst < 1e-2:
        print("CLOSE - minor drift, typical of well-tuned int8")
    else:
        print("NOTABLE drift - inspect the per-label table above")


if __name__ == "__main__":
    main()
