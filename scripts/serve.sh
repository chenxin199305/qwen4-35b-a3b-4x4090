#!/bin/bash
# Foreground launcher. Supervisor/systemd and start.sh call this.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

VENV="${VENV:-$HOME/vllm-034-venv}"
MODEL_PATH="${MODEL_PATH:-${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-FP8}}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
TP_SIZE="${TP_SIZE:-4}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-12345}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_e4m3}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
MTP_K="${MTP_K:-3}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"

need_file "$VENV/bin/vllm"
need_dir "$MODEL_PATH"
[[ -f "$MODEL_PATH/config.json" ]] || die "missing $MODEL_PATH/config.json"

IFS=',' read -r -a GPU_ARR <<<"$GPU_IDS"
[[ "${#GPU_ARR[@]}" == "$TP_SIZE" ]] || die "GPU_IDS has ${#GPU_ARR[@]} entries, TP_SIZE=$TP_SIZE"
[[ "$TP_SIZE" == "4" ]] || die "this recipe is TP4-only (TP_SIZE=4)"

for gpu in "${GPU_ARR[@]}"; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu")" || die "GPU $gpu not found"
    # A small keepalive process is harmless. Refuse only when a real workload
    # already owns the card.
    if [[ "${DRY_RUN:-0}" != "1" ]] && (( used > 4096 )); then
        die "GPU $gpu is busy (${used} MiB used); stop the other process or change GPU_IDS"
    fi
done

API_KEY=""
if [[ -n "${API_KEY_FILE:-}" ]]; then
    [[ -r "$API_KEY_FILE" ]] || die "API_KEY_FILE is not readable: $API_KEY_FILE"
    API_KEY="$(head -n1 "$API_KEY_FILE")"
elif [[ -n "${VLLM_API_KEY:-}" ]]; then
    API_KEY="$VLLM_API_KEY"
fi
if [[ "$BIND_HOST" != "127.0.0.1" && "$BIND_HOST" != "localhost" && -z "$API_KEY" && "${ALLOW_INSECURE:-0}" != "1" ]]; then
    die "refusing to bind $BIND_HOST without an API key; set API_KEY_FILE or ALLOW_INSECURE=1"
fi

case "$MTP_K" in
    0) SPEC_ARGS=() ;;
    1 | 2 | 3 | 4) SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_K,\"index_share_for_mtp_iteration\":true}") ;;
    *) die "MTP_K must be 0, 1, 2, 3, or 4" ;;
esac

# Official checkpoint is native 1M. Longer requires YaRN and is intentionally
# left to the operator; this recipe keeps the model card's native window.
if (( MAX_MODEL_LEN > 1048576 )); then
    die "MAX_MODEL_LEN=$MAX_MODEL_LEN exceeds the checkpoint's native 1,048,576 tokens"
fi

API_ARGS=()
[[ -n "$API_KEY" ]] && API_ARGS=(--api-key "$API_KEY")
BATCH_ARGS=()
[[ -n "$MAX_NUM_BATCHED_TOKENS" ]] && BATCH_ARGS=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")

log "vLLM TP$TP_SIZE on GPUs $GPU_IDS, port $PORT, MTP=$MTP_K, context=$MAX_MODEL_LEN"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
# The 20.5 GB N-gram table is a lookup, not a matmul. Keep it in pinned host RAM.
export VLLM_PLE_CPU_OFFLOAD="${VLLM_PLE_CPU_OFFLOAD:-1}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-0}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"

CMD=(
    "$VENV/bin/vllm" serve "$MODEL_PATH"
    --served-model-name "$SERVED_MODEL_NAME"
    --host "$BIND_HOST" --port "$PORT"
    --trust-remote-code
    --tensor-parallel-size "$TP_SIZE"
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL"
    --max-num-seqs "$MAX_NUM_SEQS" --watermark 0.05 --async-scheduling
    --long-prefill-token-threshold 4096 --enable-prefix-caching
    --kv-cache-dtype "$KV_CACHE_DTYPE"
    --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE"
    --disable-flashinfer-autotune
    --enable-auto-tool-choice --reasoning-parser qwen4 --tool-call-parser qwen4
    "${BATCH_ARGS[@]}" "${SPEC_ARGS[@]}" "${API_ARGS[@]}"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${CMD[@]}" | sed -E 's/(--api-key )[^ ]+/\1<redacted>/'
    printf '\n'
    exit 0
fi
exec "${CMD[@]}"
