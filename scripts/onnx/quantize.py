"""
Step 3 (optional) - quantize the ONNX backbone to int8 (dynamic), with two
refinements that keep drift small.

Two important refinements vs. a naive `op_types_to_quantize=['MatMul']`:

  1. Skip activation x activation MatMul nodes - the attention's Q.K^T and
     softmax.V. They have NO constant weight on either input. Quantizing them
     to int8 is brutal: softmax outputs are mostly near-zero with a few sharp
     peaks and don't survive 256 levels. torch.quantize_dynamic(model,
     {nn.Linear}) naturally avoids them (those ops aren't nn.Linear modules);
     the ONNX equivalent is excluding them by node name. We detect them by
     "neither input is a graph initializer".

  2. per_channel=True - one scale per output channel rather than one per
     tensor. Standard practice for transformer weights, lower drift.

Usage:
    python 3_quantize.py --input emotion2vec.onnx --output emotion2vec.int8.onnx

Typical result: ~3x size reduction (e.g. 649 MB -> 195 MB).
"""

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType


def find_activation_matmuls(model_path: str):
    """Return (exclude_names, weight_count, act_act_count, source_path_to_use).

    Scans the graph for MatMul nodes. A "weight matmul" has at least one input
    that is a graph initializer (i.e. a constant weight tensor). An "activation
    x activation matmul" has both inputs dynamic - we want to exclude those
    from quantization.

    If any such node lacks a name (some exporters skip them), assigns synthetic
    names and writes a side-loaded copy of the model since quantize_dynamic
    expects nodes_to_exclude to identify nodes by name.
    """
    m = onnx.load(model_path)
    inits = {init.name for init in m.graph.initializer}
    exclude = []
    weight_mm = 0
    act_act_mm = 0
    modified = False
    for i, node in enumerate(m.graph.node):
        if node.op_type != "MatMul":
            continue
        if any(inp in inits for inp in node.input):
            weight_mm += 1
        else:
            act_act_mm += 1
            if not node.name:
                node.name = f"matmul_{i}"
                modified = True
            exclude.append(node.name)

    src_to_use = model_path
    if modified:
        src_to_use = model_path + ".named.tmp.onnx"
        onnx.save(m, src_to_use)
    return exclude, weight_mm, act_act_mm, src_to_use


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="fp32 ONNX produced by step 1")
    ap.add_argument("--output", required=True, help="output int8 ONNX path")
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"input model not found: {args.input}")

    exclude, weight_mm, act_act_mm, src = find_activation_matmuls(args.input)
    print(f"MatMul nodes - weight: {weight_mm}  |  activation x activation: {act_act_mm} (excluded)")

    print(f"Quantizing (dynamic int8, MatMul-weight only, per-channel)")
    print(f"  in : {args.input}")
    print(f"  out: {args.output}")
    quantize_dynamic(
        src,
        args.output,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
        nodes_to_exclude=exclude,
        per_channel=True,
    )
    if src != args.input and os.path.exists(src):
        os.remove(src)

    si = os.path.getsize(args.input) / 1e6
    so = os.path.getsize(args.output) / 1e6
    print(f"Done.  {si:.0f} MB  ->  {so:.0f} MB  ({so / si * 100:.0f}%)")


if __name__ == "__main__":
    main()
