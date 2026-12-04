# Architecture

Qwen4-35B-A3B is a hybrid linear-attention / sparse-attention MoE with a native
1M-token window. The deployment uses plain tensor parallelism; no expert
parallelism or CPU weight offload is required.

```text
input tokens
   |
   +-- token embedding (248,320)
   +-- PLE n-gram lookup at layer 2 (10,000,000 rows, 2,048 dim)
   |
   +-- 10 x [3 x (Gated DeltaNet -> MoE) -> 1 x (Qwen Sparse Attention -> MoE)]
   |       |                  |                    |
   |       |                  |                    +-- 16 Q heads, 2 KV heads, dim 256
   |       |                  |                    +-- QSA indexer: 4 Q heads, 1 KV head, dim 128
   |       |                  +-- 256 routed experts, top-8 + 1 shared
   |       +-- 32 V heads / 16 QK heads, dim 128
   |
   +-- 4-stream hyper-connections, rank 256
   +-- MTP head (1 layer, 3 draft tokens)
   '-- 27-layer ViT tower (images/video)
```

## Parallel layout

| Component | Placement |
|---|---|
| Attention / GDN | TP4 |
| Dense layers | TP4 |
| Routed experts | sharded across TP4 |
| Shared expert | TP4 |
| Vision tower | TP4 |
| PLE table | pinned host RAM (`VLLM_PLE_CPU_OFFLOAD=1`) |
| KV cache | FP8, sharded across TP4 |

## Cache budget

Only the 10 QSA layers hold a KV cache. With 2 KV heads, head dim 256, K+V and
FP8 storage:

```
10 layers x 2 heads x 256 dim x 2 (K,V) x 1 byte = 10 KiB / token
1,048,576 tokens                                = ~10 GiB total
```

The QSA indexer adds a smaller FP8 cache. Both fit in the ~130 GiB left after
the 39.7 GB weights and the 20.5 GB host PLE.

## Why 4090 can run it

The model is 3B active per token. Decode is compute-light; the 48GB cards
mainly need to hold the 39.7 GB FP8 weights and the KV cache. The missing
Blackwell features (NVFP4 KV, FlashInfer PrimTS) are replaced by FP8 KV and the
SM89 fallback path. Prefill is slower than B300/H200, but the model still fits
without quantization beyond the official FP8 checkpoint.
