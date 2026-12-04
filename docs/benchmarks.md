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

## Results

No results yet. The first run will record:

| Test | c1 | c4 | c8 | c16 | c32 |
|---|---|---|---|---|---|
| Decode tok/s | TBD | TBD | TBD | TBD | TBD |
| TTFT p50 | TBD | TBD | TBD | TBD | TBD |

| Prefill tokens | 4K | 16K | 64K | 131K | 262K | 1M |
|---|---|---|---|---|---|---|
| tok/s | TBD | TBD | TBD | TBD | TBD | TBD |

Also record: KV pool tokens, model load GiB/card, MTP accepted tokens/step,
prefix-cache hit rate, preemptions, and peak host RAM.
