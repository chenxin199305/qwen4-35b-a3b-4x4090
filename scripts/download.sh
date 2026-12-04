#!/bin/bash
# Download the official Qwen4-35B-A3B-FP8 checkpoint.
# ModelScope is preferred on hosts where huggingface.co is slow; set
# DOWNLOAD_SOURCE=hf to force the Hugging Face mirror.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-FP8}"
SOURCE="${DOWNLOAD_SOURCE:-modelscope}"
mkdir -p "$MODEL_DIR"

log "download Qwen/Qwen4-35B-A3B-FP8 from $SOURCE"
case "$SOURCE" in
    modelscope)
        require_cmd modelscope
        modelscope download --model Qwen/Qwen4-35B-A3B-FP8 --local_dir "$MODEL_DIR"
        ;;
    hf)
        require_cmd hf
        HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
            hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir "$MODEL_DIR"
        ;;
    *)
        die "DOWNLOAD_SOURCE must be modelscope or hf"
        ;;
esac

MODEL_DIR="$MODEL_DIR" "$SCRIPT_DIR/../check-weights.sh"
