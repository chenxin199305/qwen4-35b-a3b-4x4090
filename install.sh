#!/bin/bash
# One-shot installer:
#   preflight -> optional weight download -> service unit.
# The vLLM 0.34 + Qwen4 MoE build is described in docs/build.md; this script
# verifies it is present but does not rebuild it.
#
# Usage:
#   ./install.sh [--download] [--skip-service]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/scripts/lib/common.sh"

DOWNLOAD=0 SKIP_SERVICE=0
for arg in "$@"; do
    case "$arg" in
        --download) DOWNLOAD=1 ;;
        --skip-service) SKIP_SERVICE=1 ;;
        *) die "unknown flag: $arg" ;;
    esac
done

log "preflight"
[[ "$(gpu_count)" -ge 4 ]] || die "need 4 GPUs, found $(gpu_count)"
for i in 0 1 2 3; do
    mem="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$i")"
    (( mem >= 44000 )) || die "GPU $i has ${mem} MiB; this recipe needs 48GB cards"
done
check_vllm_version
"$(vllm_python)" - <<'PY'
import vllm, torch
print(f"vllm {vllm.__version__} | torch {torch.__version__} | cuda {torch.version.cuda}")
PY

if [[ "$DOWNLOAD" == "1" ]]; then
    "$SCRIPT_DIR/scripts/download.sh"
fi

"$SCRIPT_DIR/check-weights.sh"

if [[ "$SKIP_SERVICE" == "0" ]]; then
    "$SCRIPT_DIR/scripts/install-service.sh"
fi

cat <<EOF

==> install complete

Start:
  ./start.sh --wait
  ./scripts/healthcheck.sh
  ./scripts/smoke.sh

Logs:
  ${LOG_DIR:-$HOME/.local/state/qwen4-35b-a3b}/vllm.log

If neither supervisor nor systemd is available, ./start.sh and ./stop.sh are
the supported path.
EOF
