#!/bin/sh
# sh build.sh [a1000|c1200]   (default: detected from /proc/device-tree/model)
set -eu
cd "$(dirname "$0")"
chip=${1:-$(sh ../../tools/chip.sh)}
cmake -S . -B "build-$chip" -DCMAKE_BUILD_TYPE=Release
cmake --build "build-$chip" -j2
