"""
Step 1 - export the emotion2vec backbone to ONNX via FunASR's built-in exporter.

This uses the model.export() path added in FunASR PR #2359 ("Make Emotion2vec
support onnx", merged January 2025, shipped in funasr >= 1.2.3).

The exported ONNX represents the SSL backbone only:
    input   float32  [batch, num_samples]    (raw 16 kHz waveform)
    output  float32  [batch, T, embed_dim]   (frame-level features)

For fine-tuned classifier variants (emotion2vec_plus_*), the proj head is NOT
in the exported graph - extract it separately with 2_extract_head.py.

Usage:
    python 1_export_backbone.py --model iic/emotion2vec_plus_large

The file is written to the ModelScope cache directory and is named
"emotion2vec" with no extension - rename to *.onnx for clarity.
"""

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from funasr import AutoModel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="iic/emotion2vec_plus_large",
                    help="ModelScope model id (default: iic/emotion2vec_plus_large)")
    ap.add_argument("--opset", type=int, default=13,
                    help="ONNX opset version (default: 13, matches PR #2359)")
    ap.add_argument("--quantize", action="store_true",
                    help="Apply FunASR's built-in quantization during export. "
                         "Not recommended - use 3_quantize.py for a tuned int8 build.")
    args = ap.parse_args()

    print(f"Loading {args.model} ...")
    model = AutoModel(model=args.model, disable_update=True)

    print(f"Exporting to ONNX  (opset={args.opset}, quantize={args.quantize}) ...")
    result = model.export(type="onnx", quantize=args.quantize, opset_version=args.opset)
    print(f"export() returned: {result}")

    paths = [result] if isinstance(result, (str, os.PathLike)) else list(result or [])
    for p in paths:
        p = str(p)
        if os.path.isdir(p):
            print(f"\nDIR  {p}")
            for f in sorted(os.listdir(p)):
                fp = os.path.join(p, f)
                if os.path.isfile(fp):
                    size = os.path.getsize(fp) / 1e6
                    print(f"     {f}  ({size:.1f} MB)")
        elif os.path.isfile(p):
            print(f"\nFILE {p}  ({os.path.getsize(p) / 1e6:.1f} MB)")

    print("\nNote: the exported ONNX is named 'emotion2vec' with no extension.")
    print("      Rename it to 'emotion2vec.onnx' before passing to step 3 / 4 / 5.")


if __name__ == "__main__":
    main()
