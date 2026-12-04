# Provenance

## Checkpoint

- Repository: `Qwen/Qwen4-35B-A3B-FP8`
- Publisher: Qwen (Alibaba)
- Released: 2026-12-04
- License: Apache-2.0
- Architecture: `Qwen4MoeForConditionalGeneration` (`model_type=qwen4_moe`)
- Size: 39.7 GB block-FP8 weights + 20.5 GB N-gram table
- Parameters: 35B total, 3B active, plus 20B n-gram embedding and 2B MTP
- Context: 1,048,576 tokens natively

The Hugging Face collection is `Qwen/qwen4`:
<https://huggingface.co/collections/Qwen/qwen4>

ModelScope mirror used by `scripts/download.sh`:
<https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8>

The repository does not redistribute weights.

## Serving stack

- vLLM 0.34.0 source tree
- PR #71659, `[Model] Add Qwen4 MoE`
  <https://github.com/vllm-project/vllm/pull/71659>
- torch 2.14.0+cu126
- CUDA 12.8 toolkit
- Driver 570.153.02

The PR is a draft. Pin the branch or commit; a later force-push will change the
code under this recipe.

## What was verified locally

- The official FP8 config and index expose 33 shards and the expected
  `qwen4_moe` / `qwen4_moe_text` / `qwen4_moe_vision` model types.
- The PR maps `Qwen4MoeForConditionalGeneration` to the existing
  `Qwen4ExpForConditionalGeneration` implementation and adds a config adapter
  for `qwen4_moe`.
- The PR contains Python `qwen4` reasoning and tool parsers.
- The PR's QSA code has an SM89 fallback; the FlashInfer PrimTS fast path is
  SM100-only.
- The official recipe uses NVFP4 KV; this host uses FP8 KV because RTX 4090 is
  SM89 and has no native FP4.

## What was verified locally on 2026-12-04

- End-to-end generation with the official checkpoint on SM89: chat, reasoning,
  tool calls and image input.
- Cold prefill from 4K to 998K tokens; 1M prefill in 98.05 s.
- 4,255,797-token KV pool, 4.06x concurrency at 1M, zero preemptions.
- MTP k=3 acceptance and decode throughput.
- See `benchmarks/results/2026-12-04-4x4090.json`.

Long-context needle recall and image/video stress tests beyond the smoke
checks are still open.
