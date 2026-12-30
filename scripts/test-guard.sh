#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
rustc --edition=2021 --test zig/guard.rs -o "$tmp/policy"
"$tmp/policy"
tf=${1:-TensorFold}
if [[ -f "$tf/zig/src/families/muse_glimmer_nvfp4/cross.zig" ]]; then
  rustc --edition=2021 -O -Cpanic=abort --crate-type=staticlib zig/guard.rs -o "$tmp/libmg_guard.a"
  TF_MG_GUARD=shadow zig test -lc "$tmp/libmg_guard.a" \
    --dep cross --dep accept -Mroot=tests/accept.zig \
    --dep cuda -Mcross="$tf/zig/src/families/muse_glimmer_nvfp4/cross.zig" \
    -Mcuda=tests/cuda_fixture.zig -Maccept="$tf/zig/src/core/lanes/accept.zig"
elif [[ $# -gt 0 ]]; then
  echo "Pass the patched TensorFold directory" >&2
  exit 2
else
  echo "Optional integration test needs a patched TensorFold checkout."
fi
