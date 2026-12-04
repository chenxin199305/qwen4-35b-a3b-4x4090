#!/bin/bash
# Verify the official Qwen4-35B-A3B-FP8 checkpoint without loading the GPU.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/scripts/lib/common.sh"

MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-FP8}"
need_file "$MODEL_DIR/config.json"
need_file "$MODEL_DIR/model.safetensors.index.json"

log "checkpoint: $MODEL_DIR"
python3 - "$MODEL_DIR" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
cfg = json.loads((root / "config.json").read_text())
idx = json.loads((root / "model.safetensors.index.json").read_text())
wm = idx["weight_map"]
shards = sorted(set(wm.values()))
missing = [s for s in shards if not (root / s).is_file()]
short = []
for s in shards:
    p = root / s
    if p.is_file() and p.stat().st_size < 1_000_000:
        short.append((s, p.stat().st_size))
print(f"architecture: {cfg.get('architectures')}")
print(f"model_type:   {cfg.get('model_type')}")
q = cfg.get("quantization_config") or {}
print(f"quantization: {q.get('quant_method')} {q.get('weight_block_size')}")
print(f"tensors:      {len(wm)}")
print(f"shards:       {len(shards)}, missing={len(missing)}, truncated={len(short)}")
if missing:
    raise SystemExit(f"missing shards: {missing[:5]}")
if short:
    raise SystemExit(f"truncated shards: {short[:5]}")
total = sum((root / s).stat().st_size for s in shards)
print(f"weights:      {total/1e9:.1f} GB")
assert cfg.get("model_type") == "qwen4_moe", cfg.get("model_type")
assert q.get("quant_method") == "fp8", q
print("weights OK")
PY
