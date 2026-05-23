# ONNX export workflow for emotion2vec

End-to-end recipe for converting emotion2vec models (including the fine-tuned
`emotion2vec_plus_*` classifiers) to **ONNX**, running them with
`onnxruntime`, and validating the output against FunASR's `generate()`.

## Background

FunASR [PR #2359](https://github.com/modelscope/FunASR/pull/2359) (merged
January 2025, shipped in `funasr >= 1.2.3`) added a `model.export()` path
that traces the SSL backbone to ONNX. However:

- The exported `forward` returns the **backbone output only** — shape
  `[batch, sequence_length, embed_dim]` — i.e. the *features*, not the
  9-class emotion probabilities.
- For the fine-tuned classifier variants (`emotion2vec_plus_seed`,
  `emotion2vec_plus_base`, `emotion2vec_plus_large`), the classification
  head — a single `Linear(embed_dim, num_classes)` named `proj` — must be
  **extracted separately from `model.pt`** and applied at inference time.
- The exported file is named `emotion2vec` (no extension) — rename to
  `*.onnx` for clarity.

This directory provides the missing scripts plus a corrected int8
quantization workflow.

## The hybrid inference recipe

```
raw 16 kHz Float32 waveform   shape: [1, num_samples]
            │
            ▼  ONNX backbone (in onnxruntime)
features                       shape: [1, T, embed_dim]
            │
            ▼  mean-pool over the time axis
pooled                         shape: [embed_dim]
            │
            ▼  proj head (extracted from model.pt):  logits = W · pooled + b
logits                         shape: [num_classes]
            │
            ▼  softmax
probabilities                  shape: [num_classes]
```

The waveform-normalization step (`(x - mean) / sqrt(var + 1e-5)`) is
**folded into the exported ONNX graph** by FunASR's `export_forward`, so
no JS/Python preprocessing of the audio is required — feed the raw
waveform straight in.

## Files

| File | Purpose |
|------|---------|
| `export_backbone.py`   | Wraps `AutoModel(...).export(type='onnx', ...)`. |
| `extract_head.py`      | Pulls `proj.weight`, `proj.bias`, and label names from `model.pt` + `tokens.txt` into a small JSON. |
| `quantize.py`          | Dynamic int8 quantization, **with two refinements**: per-channel weight scales, and skipping activation×activation MatMul nodes (the attention's Q·Kᵀ and softmax·V, which quantize poorly). |
| `validate.py`          | Runs FunASR `generate()` and the ONNX-hybrid path on the same audio and reports per-emotion drift. |
| `inference_example.py` | Minimal standalone runtime — WAV in, emotion out, **no FunASR or PyTorch at runtime**. |
| `requirements.txt`     | Python dependencies. |

## Usage

Install dependencies (a fresh venv is recommended):

```bash
pip install -r requirements.txt
```

### Step 1 — export the backbone

```bash
python export_backbone.py --model iic/emotion2vec_plus_large
```

The exported file lands in the ModelScope cache directory, typically
`~/.cache/modelscope/hub/models/<model_id>/`. It is named `emotion2vec`
(no extension). Rename it:

```bash
# Linux / macOS
mv ~/.cache/modelscope/hub/models/iic/emotion2vec_plus_large/emotion2vec \
   emotion2vec.onnx
```

### Step 2 — extract the classifier head

```bash
python extract_head.py \
  --checkpoint ~/.cache/modelscope/hub/models/iic/emotion2vec_plus_large/model.pt \
  --tokens     ~/.cache/modelscope/hub/models/iic/emotion2vec_plus_large/tokens.txt \
  --output     emotion2vec_head.json
```

Produces a ~160 KB JSON: `{labels: [...], weight: [[...]], bias: [...]}`.

### Step 3 (optional) — int8-quantize the ONNX

```bash
python quantize.py --input emotion2vec.onnx --output emotion2vec.int8.onnx
```

Typical size reduction: ~3× (e.g. 649 MB → 195 MB).

### Step 4 — validate numerically against FunASR

```bash
python validate.py --model iic/emotion2vec_plus_large \
                   --onnx  emotion2vec.onnx \
                   --head  emotion2vec_head.json
```

On `emotion2vec_plus_large`, the fp32 ONNX matches FunASR `generate()`
within ~3e-05 (numerical fp32 noise). The int8 build (step 3) drifts on
the order of 1e-04 on confident inputs.

### Step 5 — minimal runtime example

```bash
python inference_example.py --onnx emotion2vec.onnx \
                            --head emotion2vec_head.json \
                            --wav  some_clip_16k_mono.wav
```

This runs the entire hybrid pipeline using only `onnxruntime` + `numpy` +
the head JSON — no `funasr` or `torch` at runtime. Useful for porting
inference to other languages: the recipe (`session.run` → mean-pool →
linear → softmax) is a handful of lines.

## Notes

- **`extract_features` vs full forward** — FunASR's `export_meta.py` wires
  the export's `forward` to call `_original_forward(features_only=True)`,
  which is equivalent to `extract_features`. The classifier `proj` is
  applied *outside* this forward in `inference()`, which is why it's
  absent from the ONNX.
- **`emotion2vec_base` (representation model)** — has no `proj` head. The
  ONNX backbone is the whole story; use the features directly.
  `extract_head.py` will exit with a clear error if `proj.weight` isn't
  found in the checkpoint.
- **int8 quantization drift** — naive `quantize_dynamic` with
  `op_types_to_quantize=['MatMul']` quantizes *every* MatMul including
  the attention's activation×activation matmuls (Q·Kᵀ, softmax·V), which
  drifts heavily (worst-case ~0.17 of probability mass on uncertain
  inputs). `quantize.py` excludes those nodes by inspecting which MatMul
  inputs are graph initializers (i.e. weights). This mirrors what
  `torch.quantize_dynamic(model, {nn.Linear})` does naturally — those
  matmuls aren't `nn.Linear` modules, so torch leaves them alone.
- **Per-channel weights** — `per_channel=True` in `quantize_dynamic`
  gives one scale per output channel rather than one per tensor;
  standard practice for transformer weights and a meaningful drift
  reduction.
