#!/usr/bin/env bash
# GPU smoke test: a few optimisation steps per tiling, to catch what the CPU unit tests cannot
# (nvdiffrast rendering, Stable Diffusion guidance, CUDA solver failures, NaN losses).
#
# Run it by hand on a free GPU machine of the cluster, from the repository root, in the conda env `escher`:
#     bash tools/smoke_gpu.sh                      # default tilings
#     bash tools/smoke_gpu.sh Torus MobiusStrip    # chosen tilings
# School rule: never on working days (Mon-Fri) between 08:00 and 18:00 Paris time; the script refuses to run then.
# Outputs go to a temporary folder (not the home: 30 GB quota), deleted at the end unless KEEP=1.
set -uo pipefail

dow=$(TZ=Europe/Paris date +%u)   # 1 = Monday ... 7 = Sunday
hour=$(TZ=Europe/Paris date +%H)
if [ "$dow" -le 5 ] && [ "$((10#$hour))" -ge 8 ] && [ "$((10#$hour))" -lt 18 ]; then
    echo "Refused: working day between 08:00 and 18:00 (Paris). Run it at night or on the week-end." >&2
    exit 2
fi
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
    echo "No NVIDIA GPU visible here." >&2
    exit 2
fi

TILINGS=("$@")
[ ${#TILINGS[@]} -eq 0 ] && TILINGS=(Torus OrbifoldIII MobiusStrip KleinBottle Reflect632 TorusHexagon)
STEPS=${STEPS:-20}
ROOT=$(mktemp -d "${TMPDIR:-/tmp}/escher-smoke-XXXXXX")
failed=()

for t in "${TILINGS[@]}"; do
    out="$ROOT/$t"
    mkdir -p "$out"
    res=10  # even (assertion); for the hexagon tilings it becomes 9 vertices per side
    start=$(date +%s)
    python -m escher.main OUTPUT_DIR="$out" TILING_TYPE="$t" MESH_RESOLUTION=$res N_STEPS=$STEPS \
        ONLY_TEXTURE_FROM_THIS_POINT=$STEPS IMAGE_BATCH_SIZE=1 TEXTURE_RES=256 CHECKPOINT_FREQ=0 \
        VISUALIZATION_FREQ=$STEPS TILING_RENDER_FREQ=$STEPS \
        PROMPT="A beautiful illustration of a cat, a masterpiece" > "$out/log.log" 2>&1
    rc=$?
    problems=""
    [ $rc -ne 0 ] && problems+=" exit=$rc"
    [ -f "$out/DONE" ] || problems+=" no-DONE"
    grep -q "linear system not solved" "$out/log.log" && problems+=" solver"
    grep -qiE "(^|[^a-z])nan([^a-z]|$)" "$out/log.log" && problems+=" NaN"
    if [ -n "$problems" ]; then
        echo "FAIL $t ($(( $(date +%s) - start )) s):$problems  -> $out/log.log"
        tail -n 15 "$out/log.log"
        failed+=("$t")
    else
        echo "ok   $t ($(( $(date +%s) - start )) s)"
    fi
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "${#failed[@]} tiling(s) failed: ${failed[*]}  (logs kept in $ROOT)"
    exit 1
fi
[ "${KEEP:-0}" = 1 ] && echo "outputs kept in $ROOT" || rm -rf "$ROOT"
echo "all ${#TILINGS[@]} tilings ok"
