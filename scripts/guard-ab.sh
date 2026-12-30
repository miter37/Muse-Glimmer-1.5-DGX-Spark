#!/usr/bin/env bash
# One Spark, one isolated Docker service at a time. Never stop a user's server.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
export RUNTIME=docker HOST=127.0.0.1 PORT="${GUARD_PORT:-18987}" API_KEY=0
export DRAFTS=1 TF_MG_DF2_GPU_SELECT=1 VISION=0 THINKING=1 TF_SSE_PACE=0
export CONTEXT=8192 PARALLEL=1 MAX_TOKENS=4096 TF_MEMPOOL_WARM_MIB=0
export TF_MG_GUARD_FLAGS="${GUARD_AB_FLAGS:-3}" TF_MG_GUARD_TRACE=0
export TF_MG_GUARD_P TF_MG_GUARD_ODDS TF_MG_GUARD_GAP
export SERVED_NAME MODEL_DIR DRAFTER_DIR
export CONTAINER_NAME="mg-guard-ab-$$" SYSTEMD_UNIT="mg-guard-ab-$$"
export PID_FILE="$PWD/run/guard-ab-$$.pid"
[[ "${TENSORFOLD_API_KEY:-}" == "" ]] || export TENSORFOLD_API_KEY
command -v docker >/dev/null || die "Docker required"
if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then die "Experiment container already exists"; fi
if curl -s --max-time 2 "http://$HOST:$PORT/health" >/dev/null; then die "Select a free GUARD_PORT"; fi
out="$PWD/runs/ab-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$out"
export PREPARED_MARKER="$out/prepared.state"
printf 'image=%s flags=%s p=%s odds=%s gap=%s\n' "$IMAGE" "$TF_MG_GUARD_FLAGS" "$TF_MG_GUARD_P" "$TF_MG_GUARD_ODDS" "$TF_MG_GUARD_GAP" > "$out/config"
cleanup() {
  if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    docker stop -t 30 "$CONTAINER_NAME" >/dev/null
    docker rm "$CONTAINER_NAME" >/dev/null
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for mode in off shadow apply; do
  export TF_MG_GUARD="$mode"
  ./start.sh
  if [[ "$mode" == off ]]; then docker exec "$CONTAINER_NAME" /opt/tensorfold/bin/guard-cuda-test; fi
  python3 scripts/guard_bench.py "$mode" "$out" --url "http://$HOST:$PORT" --model "$SERVED_NAME" "$@"
  cleanup
done
echo "Results in $out"
python3 scripts/guard_bench.py report "$out" | tee "$out/summary.json"
