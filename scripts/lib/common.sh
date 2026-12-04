#!/bin/bash
# Shared helpers. Source from scripts; do not execute directly.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${ENV_FILE:-$REPO_DIR/.env}"

if [[ -f "$ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

log()  { printf '\n==> %s\n' "$*"; }
warn() { printf '!! %s\n' "$*" >&2; }
die()  { printf '!! %s\n' "$*" >&2; exit 1; }

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "missing command: $1"
}

need_file() { [[ -e "$1" ]] || die "missing file: $1"; }
need_dir()  { [[ -d "$1" ]] || die "missing directory: $1"; }

vllm_python() {
    local py="${VENV:-$HOME/vllm-034-venv}/bin/python"
    [[ -x "$py" ]] || die "vLLM Python not found: $py (set VENV or run ./install.sh)"
    printf '%s\n' "$py"
}

check_vllm_version() {
    local expected actual
    expected="${VLLM_VERSION:-0.34.0}"
    actual="$("$(vllm_python)" -c 'import vllm; print(vllm.__version__)')"
    [[ "$actual" == "$expected" || "$actual" == "$expected"+* ]] || \
        die "vLLM $actual found, expected $expected. The Qwen4 MoE path is version-specific."
}

gpu_count() {
    nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l
}

port_in_use() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -ltn "sport = :$port" 2>/dev/null | grep -q LISTEN
    elif command -v netstat >/dev/null 2>&1; then
        netstat -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$port$"
    else
        (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null
    fi
}

cuda_arch_list() {
    printf '%s\n' "${TORCH_CUDA_ARCH_LIST:-8.9}"
}
