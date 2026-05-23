"""
Step 2 - extract the classification head (proj layer + labels) from a
fine-tuned emotion2vec_plus_* checkpoint into a JSON file.

FunASR's model.export() exports the SSL backbone only. For the fine-tuned
classifier variants the model architecture is:

    backbone(waveform) -> features [T, embed_dim]
    pooled = features.mean(time)                    # mean-pool over frames
    logits = proj(pooled)                           # Linear(embed_dim, num_classes)
    probs  = softmax(logits)

The proj layer (`Linear(embed_dim, num_classes)`) lives in the checkpoint
under the keys `proj.weight` and `proj.bias`. We dump those plus the label
names (read from tokens.txt) into a small JSON, so the classifier can be
applied at inference time in any language - it's just a matmul and a softmax.

Usage:
    python 2_extract_head.py \\
        --checkpoint ~/.cache/modelscope/hub/models/iic/emotion2vec_plus_large/model.pt \\
        --tokens     ~/.cache/modelscope/hub/models/iic/emotion2vec_plus_large/tokens.txt \\
        --output     emotion2vec_head.json

For the SSL representation models (e.g. emotion2vec_base) there is no proj
head; the script exits with a clear error in that case.
"""

import argparse
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import torch


def normalize_label(raw: str) -> str:
    """Map a raw token to a clean english label.

    FunASR's tokens.txt entries look like "<chinese>/english" (e.g. "生气/angry"),
    plus a special "<unk>" token which we surface as "unknown".
    """
    if not raw or raw.strip() == "<unk>":
        return "unknown"
    if "/" in raw:
        return raw.split("/")[-1].strip().lower()
    return raw.strip().lower()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="path to model.pt")
    ap.add_argument("--tokens", required=True, help="path to tokens.txt")
    ap.add_argument("--output", default="emotion2vec_head.json",
                    help="output JSON path (default: emotion2vec_head.json)")
    args = ap.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    ck = torch.load(args.checkpoint, map_location="cpu")
    # FunASR / fairseq checkpoints are dicts with a 'model' sub-dict; some are
    # plain state_dicts. Handle both.
    if isinstance(ck, dict) and "model" in ck:
        sd = ck["model"]
    else:
        sd = ck

    if "proj.weight" not in sd or "proj.bias" not in sd:
        sys.exit(
            "ERROR: proj.weight / proj.bias not found in checkpoint.\n"
            "       This is likely an SSL/representation model (e.g. emotion2vec_base)\n"
            "       with no classification head. The ONNX backbone alone is the\n"
            "       complete inference graph for that variant - use its features\n"
            "       directly. This script is for fine-tuned classifier variants\n"
            "       (emotion2vec_plus_seed / _base / _large)."
        )

    W = sd["proj.weight"]
    B = sd["proj.bias"]
    print(f"  proj.weight {tuple(W.shape)}   proj.bias {tuple(B.shape)}")

    with open(args.tokens, encoding="utf-8") as f:
        raw_labels = [line.strip() for line in f if line.strip()]
    labels = [normalize_label(lab) for lab in raw_labels]

    if len(labels) != W.shape[0]:
        sys.exit(f"ERROR: label count ({len(labels)}) != proj output dim ({W.shape[0]})")

    print(f"  labels: {labels}")

    out = {
        "labels": labels,
        "weight": W.tolist(),  # shape [num_classes, embed_dim]
        "bias": B.tolist(),    # shape [num_classes]
    }
    with open(args.output, "w") as f:
        json.dump(out, f)
    print(f"Wrote {args.output} ({os.path.getsize(args.output)} bytes)")


if __name__ == "__main__":
    main()
