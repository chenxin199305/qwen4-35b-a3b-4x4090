# Qwen4-35B-A3B on 4x RTX 4090 48GB

**Official checkpoint, TP4, native 1M context, MTP k=3, FP8 KV.**

> **Status: deployed 2026-12-04.** The official Qwen4-35B-A3B-FP8 weights are
> public, but the `qwen4_moe` architecture is not in any pip-installable vLLM
> release yet. This recipe builds the vLLM `qwen4-moe` branch from
> [PR #71659](https://github.com/vllm-project/vllm/pull/71659) and runs it on
> four Ada cards. Measured: **209 tok/s single-stream decode, 1,641 tok/s
> aggregate at 32 streams, 13.8K tok/s prefill, 98 s cold 1M prefill**.

> **AI-generated content.** The scripts and notes in this repository were
> assembled by an AI assistant from a real deployment process. They may contain
> errors or omit environment-specific details. Issues and corrections are
> welcome. The repository does not distribute model weights.

## Why this recipe

Qwen4-35B-A3B is a 35B-total / 3B-active hybrid MoE with a 1M-token native
window. The official FP8 checkpoint is 39.7 GB of block-FP8 weights plus a
20.5 GB N-gram table, which fits comfortably on four 48GB cards and leaves
room for a long KV cache.

| Property | How | Result |
|---|---|---|
| **Official checkpoint** | `Qwen/Qwen4-35B-A3B-FP8` | 39.7 GB weights + 20.5 GB PLE |
| **All four cards used** | TP4 over attention, dense layers and experts | One 1M-context server |
| **Long context** | Hybrid GDN + QSA, FP8 KV, FP8 indexer cache | Native 1,048,576 tokens |
| **Fast decode** | Native MTP, 3 draft tokens, index sharing | Recipe default |
| **Cheap N-gram table** | `VLLM_PLE_CPU_OFFLOAD=1` pinned host RAM | 20.5 GB off the cards |
| **Agent/tool use** | Qwen4 reasoning + tool parsers | `--tool-call-parser qwen4` |
| **Vision** | 27-layer ViT tower in the checkpoint | Image/video input |
| **Reproducible** | vLLM PR pinned, patch `--check`, benchmark JSON | Every claim has a command |

## Requirements

| Item | Requirement |
|---|---|
| GPU | **4x RTX 4090 48GB** (reports 46,068 MiB) |
| CPU / RAM | x86_64, **128 GiB minimum**; PLE is ~20.5 GiB pinned host RAM |
| Disk | ~120 GiB free (60 GiB checkpoint + build tree/wheel) |
| Driver | **570.153.02** (CUDA 12.8) |
| CUDA toolkit | **12.8** with `nvcc`, `cicc`, `ptxas` |
| Python | 3.11 |
| torch | **2.14.0+cu126** |
| vLLM | **0.34.0 + Qwen4 MoE PR #71659** (not a pip release) |
| Model | `Qwen/Qwen4-35B-A3B-FP8`, 40 layers, 256 experts top-8, 1M context |

> **Checkpoint license.** Apache-2.0. This repository does not redistribute
> weights. Obtain the checkpoint from its publisher and comply with its terms.

## Quick start

```bash
git clone https://github.com/chenxin199305/qwen4-35b-a3b-4x4090.git
cd qwen4-35b-a3b-4x4090

cp .env.sample .env
# Edit MODEL_DIR / VENV / GPU_IDS / PORT.
# Keep BIND_HOST=127.0.0.1 unless you also configure an API key.

./scripts/download.sh          # ModelScope by default; DOWNLOAD_SOURCE=hf for HF
./install.sh --skip-service   # verifies GPUs, vLLM build and weights
./start.sh --wait
./scripts/healthcheck.sh
./scripts/smoke.sh
```

Already have the vLLM 0.34 + Qwen4 build and the checkpoint?

```bash
./install.sh --skip-service
./start.sh --wait
```

Minimal API call:

```bash
curl http://127.0.0.1:12345/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

## Architecture

```text
OpenAI-compatible client
          |
          v
  vLLM 0.34 + Qwen4 MoE PR  (TP4, GPU 0/1/2/3)
          |
          |-- 40 layers: 30 Gated DeltaNet + 10 Qwen Sparse Attention
          |-- 256 routed experts, top-8 + 1 shared expert
          |-- 4-stream hyper-connections (rank 256)
          |-- PLE: 10M N-gram rows, layer 2, 20.5 GB pinned host RAM
          |-- MTP: 1 layer, 3 draft tokens, index sharing
          |-- FP8 block weights + FP8 KV + FP8 indexer cache
          '-- 27-layer ViT vision tower
```

- **TP4** splits attention, dense layers, experts and the vision tower.
- **FP8 block weights** keep the model at 39.7 GB; routed experts are FP8,
  shared experts and hyper-connections stay higher precision as published.
- **FP8 KV + FP8 indexer cache** make 1M tokens practical on 48GB cards.
- **PLE** is an n-gram lookup, not a matmul. Pinned host memory is the cheapest
  place for its 20.5 GB table.
- **MTP** is a native 1-layer draft head. The recipe uses 3 draft tokens and
  `index_share_for_mtp_iteration`.

More detail: [docs/architecture.md](docs/architecture.md).

## Deployment details that matter

| Problem | What you see | Root cause | Fix |
|---|---|---|---|
| No pip vLLM | `Model architecture Qwen4MoeForConditionalGeneration is not supported` | `qwen4_moe` is only in PR #71659 / the vendor image | Build the PR branch; see [docs/build.md](docs/build.md) |
| NVFP4 KV on Ada | `nvfp4` KV fails or is ignored | RTX 4090 is SM89, no native FP4 | Use `--kv-cache-dtype fp8_e4m3` |
| PLE exhausts VRAM | OOM during profile run | 20.5 GB N-gram table loaded on device | `VLLM_PLE_CPU_OFFLOAD=1` |
| FlashInfer QSA | QSA falls back or errors | FlashInfer PrimTS is SM100-only | The Python path falls back on SM89; see [docs/troubleshooting.md](docs/troubleshooting.md) |
| Parser missing | Tool calls arrive as text | Qwen4 parsers are new | Use vLLM 0.34 + PR #71659, `--tool-call-parser qwen4` |
| Video processor missing | `Unrecognized video processor` at startup | FP8 repo omits `video_preprocessor_config.json` | Copy it from the BF16 repo; see [docs/troubleshooting.md](docs/troubleshooting.md) |

## Measured performance

Full JSON: [benchmarks/results/2026-12-04-4x4090.json](benchmarks/results/2026-12-04-4x4090.json).

| Test | Result |
|---|---|
| Single-stream decode | **209.1 tok/s** (205.3–210.3, 3 runs) |
| Aggregate decode c1/c4/c8/c16/c32 | **194.9 / 568.4 / 947.4 / 1,020.7 / 1,640.6 tok/s** |
| Prefill 4K/16K/64K/131K/262K | **13,778 / 13,218 / 13,268 / 13,022 / 12,387 tok/s** |
| Prefill 524K / 998K | **11,450 / 10,178 tok/s** |
| Cold 1M prefill | **98.05 s** (998,001-token prompt) |
| Decode after 262K / 1M context | **184.8 / 189.2 tok/s** |
| KV pool | **4,255,797 tokens** = **4.06x** a 1M request |
| MTP k=3 | **2.29 tokens/step**; position acceptance **78.1 / 38.6 / 12.3%** |
| Tool call | `get_weather` → `{"city":"北京"}` |
| Image input | red square with white "4" → `红色，4` |
| Preemptions | 0 |

Decode/concurrency prompts are short and hit prefix cache; prefill prompts are
unique and cold. Per-card memory: 11.28 GiB weights + 24.34 GiB KV, 39.9 GiB
used at `gpu_memory_utilization=0.90`.

## Repository layout

```text
.env.sample                 paths, port, tuning knobs
install.sh                  preflight + download + service
start.sh / stop.sh          background launcher
check-weights.sh            index/shard verification
scripts/serve.sh            the actual vLLM command
scripts/download.sh         ModelScope/HF downloader
scripts/install-service.sh  supervisor unit renderer
services/                   supervisor template
config/profiles/            native 1M, balanced 256K, throughput
benchmarks/                 decode, concurrency, prefill harness
docs/                       build, architecture, provenance, troubleshooting
```

## Known limitations

- **Not a pip install.** The Qwen4 MoE path is a draft PR; pin the commit and
  re-verify after upstream changes.
- **No NVFP4 KV.** Ada cannot use the checkpoint's native NVFP4 KV cache; this
  recipe uses FP8 KV and FP8 indexer cache instead.
- **QSA on SM89.** The fast FlashInfer PrimTS path is Blackwell-only. Ada uses
  the fallback path; expect lower prefill throughput than B300/H200 numbers.
- **20.5 GB host PLE.** Leave at least 32 GiB free RAM for the pinned table.
- **GCC 11 host.** vLLM 0.34's default CMake requires GCC >= 13 for
  DeepGEMM/DeepSelect. This recipe patches those optional SM90+/SM100 projects
  out; see [docs/build.md](docs/build.md#4b-sm89--gcc-11-adjustment).
- **Quality.** FP8 KV is a deployment trade-off; validate long-context recall
  against the model card before production.
