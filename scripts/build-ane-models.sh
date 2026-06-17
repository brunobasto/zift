#!/usr/bin/env bash
# Build the MiniLM-L6 CoreML models for zift's Apple Neural Engine backend and
# install them into ~/Library/Caches/zift/models/.
#
# One-time (~2 min on a warm toolchain; longer if it has to build the venv).
# Needs: macOS + Xcode (coremlcompiler), and Python 3.11 (system or via pyenv).
#
# Env overrides:
#   ZIFT_ANE_SEQS="64 128 256"   # buckets to build (default: 128 = cap@128, <60s)
#   ZIFT_BUILD_VENV=/path         # where to keep the conversion venv
set -euo pipefail

MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
CACHE="${HOME}/Library/Caches/zift/models"
VENV="${ZIFT_BUILD_VENV:-${HOME}/.cache/zift/build-venv}"
SEQS="${ZIFT_ANE_SEQS:-128}"
mkdir -p "$CACHE"

# 1. Python 3.11 venv with the coremltools-tested stack (torch 2.7 / transformers 4.49;
#    transformers 5.x emits ops coremltools can't lower, and coremltools has no 3.14 wheels).
if [ ! -x "$VENV/bin/python" ]; then
  PY311="$(command -v python3.11 || true)"
  if [ -z "$PY311" ] && command -v pyenv >/dev/null 2>&1; then
    pyenv install -s 3.11.9
    PY311="$(pyenv root)/versions/3.11.9/bin/python"
  fi
  [ -n "$PY311" ] || { echo "error: need Python 3.11 (install it, or install pyenv)"; exit 1; }
  echo "Creating conversion venv at $VENV ..."
  "$PY311" -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q "torch==2.7.0" "transformers==4.49.0" "coremltools==9.0" "numpy<2"
fi
PY="$VENV/bin/python"

# 2. Tokenizer.
if [ ! -f "$CACHE/minilm-l6-tokenizer.json" ]; then
  echo "Downloading tokenizer ..."
  curl -fsSL "https://huggingface.co/${MODEL_ID}/resolve/main/tokenizer.json" \
    -o "$CACHE/minilm-l6-tokenizer.json"
fi

# 3. Convert + compile each bucket. Mean-pooling + L2 normalize are baked in, so
#    the model emits the final 384-d embedding for a fixed [64, seq] int32 input.
for SEQ in $SEQS; do
  echo "Converting MiniLM seq=$SEQ ..."
  "$PY" - "$MODEL_ID" "/tmp/zift_minilm_s${SEQ}.mlpackage" 64 "$SEQ" <<'PYEOF'
import sys, numpy as np, torch, coremltools as ct
from transformers import AutoModel
mid, out, batch, seq = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
base = AutoModel.from_pretrained(mid).eval()
class E(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask):
        o = s.m(input_ids=input_ids, attention_mask=attention_mask, return_dict=False)[0]
        m = attention_mask.unsqueeze(-1).to(o.dtype)
        v = (o * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return v / v.norm(p=2, dim=1, keepdim=True).clamp(min=1e-9)
w = E(base).eval()
ids = torch.randint(0, base.config.vocab_size, (batch, seq), dtype=torch.int64)
mask = torch.ones((batch, seq), dtype=torch.int64)
tr = torch.jit.trace(w, (ids, mask))
ml = ct.convert(
    tr,
    inputs=[ct.TensorType(name="input_ids", shape=(batch, seq), dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=(batch, seq), dtype=np.int32)],
    outputs=[ct.TensorType(name="embedding", dtype=np.float32)],
    compute_precision=ct.precision.FLOAT16,
    compute_units=ct.ComputeUnit.CPU_AND_NE,
    minimum_deployment_target=ct.target.macOS13,
)
ml.save(out)
print("saved", out)
PYEOF
  TMPD="$(mktemp -d)"
  xcrun coremlcompiler compile "/tmp/zift_minilm_s${SEQ}.mlpackage" "$TMPD" >/dev/null
  rm -rf "$CACHE/minilm_s${SEQ}.mlmodelc"
  mv "$TMPD"/*.mlmodelc "$CACHE/minilm_s${SEQ}.mlmodelc"
  rm -rf "/tmp/zift_minilm_s${SEQ}.mlpackage" "$TMPD"
  echo "installed $CACHE/minilm_s${SEQ}.mlmodelc"
done

echo
echo "Done. Pre-warm with:  zift setup --model minilm"
