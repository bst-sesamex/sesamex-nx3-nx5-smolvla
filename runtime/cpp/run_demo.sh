#!/bin/sh
# Usage: sh run_demo.sh [a1000|c1200|-A1000|-C1200]
# One SmolVLA action chunk (10 NPU parts, 10 denoising steps) on ../../test_data/sample_0_{top,wrist}.png +
# sample_0_state.txt + prompt_ids.txt with the fixed initial noise sample_0_noise.txt; prints per-part run+wait
# medians and the end-to-end chunk latency (2 warm-up + 10 timed chunks), writes
# ../../test_data/smolvla_inferresult.jpg (or smolvla-a1000_inferresult.jpg on a1000).
set -e
cd "$(dirname "$0")"
CHIP=$(echo "${1:-c1200}" | tr '[:upper:]' '[:lower:]' | sed 's/^-//')
if [ -n "${BSNN_ROOT:-}" ]; then
  export LD_LIBRARY_PATH="$BSNN_ROOT/lib:$LD_LIBRARY_PATH"
fi
TD=../../test_data
SUFFIX=""
[ "$CHIP" = "a1000" ] && SUFFIX="-a1000"
"./build-$CHIP/smolvla_policy" --model-root "../../model/$CHIP" --cpu ../../model/cpu \
  --top $TD/sample_0_top.png --wrist $TD/sample_0_wrist.png --state $TD/sample_0_state.txt \
  --ids $TD/prompt_ids.txt --norm $TD/norm_stats.txt --noise $TD/sample_0_noise.txt \
  --steps 10 -w 2 -l 10 -o "$TD/smolvla${SUFFIX}_inferresult.jpg" --dump "$TD/sample_0_cpp_actions${SUFFIX}.txt"
