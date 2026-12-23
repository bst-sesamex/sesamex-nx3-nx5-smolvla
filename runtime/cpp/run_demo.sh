#!/bin/sh
# sh run_demo.sh [a1000|c1200] [smolvla_policy options]   (default chip: detected from /proc/device-tree/model)
set -eu
cd "$(dirname "$0")"
case "${1:-}" in a1000|c1200) chip=$1; shift ;; -*|"") chip=$(sh ../../tools/chip.sh) ;; *) echo "Expected a1000 or c1200" >&2; exit 2 ;; esac
sh build.sh "$chip"
python3 prepare_prompt.py
cpu=../../.cache/cpp-prompt
td=../../test_data
mkdir -p ../../output
exec "./build-$chip/smolvla_policy" --model-root "../../model/$chip" --cpu "$cpu" \
  --top "$td/sample_0_top.png" --wrist "$td/sample_0_wrist.png" --state "$td/sample_0_state.txt" \
  --ids "$cpu/prompt_ids.txt" --norm "$td/norm_stats.txt" --noise "$td/sample_0_noise.txt" \
  --steps 10 -w 0 -l 1 -o ../../output/smolvla_cpp.jpg --dump ../../output/actions_cpp.txt "$@"
