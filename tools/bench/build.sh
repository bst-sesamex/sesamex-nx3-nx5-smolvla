#!/bin/sh
# Build tools/bench/bsnn_bench natively on the board (needs g++ and libbsnnrt 1.6.x in /usr/lib).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
g++ -O2 -std=c++17 -I"$ROOT/runtime/common" -I/userdata/new_bsnn/include -I/usr/include/bsnn \
    "$HERE/bsnn_bench.cpp" -o "$HERE/bsnn_bench" -L/usr/lib -l:libbsnnrt.so.1 -lpthread -ldl
echo "built $HERE/bsnn_bench"
