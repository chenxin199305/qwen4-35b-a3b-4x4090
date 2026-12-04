# Benchmarks

All numbers use `usage.completion_tokens`, not SSE chunk counts. With MTP a
single stream chunk can carry several tokens, so chunk counting underreports
decode throughput.

## Harnesses

```bash
# Single stream, 3 runs, median
python benchmarks/bench.py --runs 3 --max-tokens 256

# Concurrent streams; aggregate tokens / wall time
python benchmarks/bench-concurrency.py --levels 1,4,8,16 --max-tokens 256

# Prefill + decode; unique random prompts at each size
python benchmarks/bench_perf.py --prefill-sizes 4096,16384,65536,131072,262144 \
  --decode-runs 3 --max-tokens 256 --output benchmarks/results/YYYY-MM-DD-4x4090.json
```

`bench_perf.py` tokenizes each prompt through `/tokenize` and warms a separate
prompt before measuring, so prefix caching cannot turn a cold prefill into a
cache hit.

## Environment

Record with every result:

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$VENV/bin/python" -c "import vllm,torch; print(vllm.__version__, torch.__version__, torch.version.cuda)"
```

## Results (2026-12-04, 4x RTX 4090 48GB)

See `benchmarks/results/2026-12-04-4x4090.json` for the raw record.

| Test | c1 | c4 | c8 | c16 | c32 |
|---|---|---|---|---|---|
| Aggregate decode tok/s | 194.9 | 568.4 | 947.4 | 1,020.7 | 1,640.6 |
| Per-stream tok/s | 200.4 | 145.4–157.2 | 124.0–135.4 | 64.6–98.8 | 53.3–58.3 |
| TTFT (cached prompt) | 0.036 s | 0.04–0.09 s | 0.04–0.10 s | 0.05–1.10 s | 0.07–0.36 s |

| Prefill tokens | 4K | 16K | 64K | 131K | 262K | 524K | 998K |
|---|---|---|---|---|---|---|---|
| tok/s | 13,778 | 13,218 | 13,268 | 13,022 | 12,387 | 11,450 | 10,178 |
| TTFT | 0.29 s | 1.24 s | 4.94 s | 10.05 s | 21.15 s | 45.84 s | 98.05 s |

- Single-stream decode: **209.1 tok/s** median (3 runs).
- Decode after 262K / 1M context: **184.8 / 189.2 tok/s**.
- KV pool: **4,255,797 tokens**, 4.06x a 1M request; zero preemptions.
- MTP k=3: **2.29 accepted tokens/step**; position acceptance
  **78.1 / 38.6 / 12.3%**; overall draft acceptance **43.0%**.
- Per-card memory: 11.28 GiB weights, 24.34 GiB KV, 39.9 GiB used at
  `gpu_memory_utilization=0.90`.

The 1M decode TTFT above is a prefix-cache hit from the preceding prefill run;
the cold 1M prefill is 98.05 s. Decode/concurrency prompts are short and also
benefit from prefix caching; prefill prompts are unique and cold.
