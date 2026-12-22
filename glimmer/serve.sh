#!/usr/bin/env bash
# Glimmer-3090: the settings used for the published benchmarks.
# usage: glimmer/serve.sh MODEL.gguf DFLASH2.gguf [extra llama-server options]
set -euo pipefail
[[ $# -ge 2 ]] || { echo "usage: $0 MODEL.gguf DFLASH2.gguf [extra llama-server options]" >&2; exit 2; }
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
model=$1; draft=$2; shift 2
# images: set MMPROJ to the vision projector GGUF
vision=(--no-mmproj)
[[ -z "${MMPROJ:-}" ]] || vision=(--mmproj "$MMPROJ" --image-max-tokens 4096)
# the decode optimizations are opt-in, the prefill ones are on by default
export LLAMA_P11_L1=1 LLAMA_P11_L2=2 LLAMA_P11_L3=0 LLAMA_P11_L5=1 LLAMA_P11_FAST_TOPP=1 LLAMA_P12_R=0
exec "${LLAMA_SERVER:-$root/build/bin/llama-server}" -m "$model" --model-draft "$draft" \
    --spec-type draft-dflash2 --spec-draft-n-max 15 -ngl 999 -ngld 999 --device CUDA0 --fit off -fa on \
    -c "${CTX:-131072}" -b 2048 -ub 2048 -t 8 --parallel 1 --no-context-shift --cache-ram 0 "${vision[@]}" --load-mode none --lazy-mode off \
    -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16 \
    --jinja --temp 1 --top-p 0.95 --top-k 64 --min-p 0 \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"
