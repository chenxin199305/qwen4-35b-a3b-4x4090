# Troubleshooting

## `Model architecture Qwen4MoeForConditionalGeneration is not supported`

The installed vLLM predates the Qwen4 MoE PR. Check:

```bash
"$VENV/bin/python" - <<'PY'
from vllm.model_executor.models.registry import ModelRegistry
print("Qwen4MoeForConditionalGeneration" in ModelRegistry.get_supported_archs())
PY
```

If false, build PR #71659 as described in [build.md](build.md). vLLM 0.34.0
from PyPI only contains `qwen4_exp`, not `qwen4_moe`.

## OOM during startup / profile run

Order of checks:

1. Confirm the PLE table is off the cards: `VLLM_PLE_CPU_OFFLOAD=1`.
2. Lower `MAX_MODEL_LEN` to `262144` to see whether the KV/indexer buffers are
   the problem.
3. Lower `GPU_MEM_UTIL` from `0.90` to `0.86`.
4. Keep `MAX_NUM_SEQS=32`; 128 slots plus 1M context can exhaust the cache.

The 20.5 GB PLE table is pinned host RAM. If the host is short on memory, the
model load will fail before the GPU OOM. Free at least 32 GiB.

## `Unrecognized video processor` at startup

The FP8 repository currently ships `preprocessor_config.json` but no
`video_preprocessor_config.json`. vLLM resolves a Qwen3VL video processor and
fails before the engine starts. Copy the file from the BF16 sibling:

```bash
curl -L -o "$MODEL_PATH/video_preprocessor_config.json" \
  https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/video_preprocessor_config.json
```

It sets `"video_processor_type": "Qwen3VLVideoProcessor"`. The file is small
and safe to mirror next to the checkpoint.

## `nvfp4` KV cache fails

RTX 4090 is SM89 and has no native FP4. Use:

```bash
KV_CACHE_DTYPE=fp8_e4m3
INDEXER_KV_DTYPE=fp8
```

The official recipe's `--kv-cache-dtype nvfp4` target is Blackwell/Hopper.

## QSA prefill is slow

The FlashInfer PrimTS fast path is gated to SM100. On SM89 the model uses the
fallback QSA path. This is expected. Do not disable QSA; it is part of the
checkpoint's attention mask.

## Tool calls arrive as plain text

Use the Qwen4 parser and auto tool choice:

```bash
--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
```

The parser exists in both Python and Rust in the PR. This recipe keeps the
Python frontend (`VLLM_USE_RUST_FRONTEND=0`). If you build the Rust binary,
`VLLM_USE_RUST_FRONTEND=1` is also valid.

## `--attention-config.indexer_kv_dtype` is rejected

Some vLLM builds use the JSON form instead of dot notation:

```bash
--attention-config '{"indexer_kv_dtype":"fp8"}'
```

Both are accepted by the 0.34 flexible argument parser; the profile files use
the dot form because that is what the official recipe prints.

## `torch` install times out on pypi.nvidia.com

The PyTorch index's NVIDIA dependencies live on `pypi.nvidia.com`, which may be
unreachable. Install the NVIDIA wheels from a mirror first, then install torch
with `--no-deps`, or use the Aliyun PyTorch wheel mirror:

```bash
https://mirrors.aliyun.com/pytorch-wheels/cu126/
```

## Build cannot download cutlass / flash-attention

GitHub is slow or blocked. Pre-fetch them and set:

```bash
VLLM_CUTLASS_SRC_DIR=$HOME/src/cutlass-4.7.1
VLLM_FLASH_ATTN_SRC_DIR=$HOME/src/vllm-flash-attn
TRITON_KERNELS_SRC_DIR=$HOME/src/triton-3.5.1/python/triton_kernels/triton_kernels
```

See [build.md](build.md).
