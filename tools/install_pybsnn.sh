#!/bin/sh
# Offline, CPython 3.10. Picks the wheel that matches the board's libbsnnrt:
#   NX-3000-D008-M (a1000): pybsnn 0.2.0+1.6.1    NX-5000-D016-M (c1200): pybsnn 0.2.0+1.6.0
#   sh tools/install_pybsnn.sh              install for the current Python
#   sh tools/install_pybsnn.sh --target DIR install into DIR, then export PYTHONPATH=DIR
set -eu
chip=$(sh "$(dirname "$0")/chip.sh")
case "$chip" in a1000) v=0.2.0+1.6.1 ;; c1200) v=0.2.0+1.6.0 ;; esac
cd "$(dirname "$0")/../deps"
wheel=pybsnn-$v-cp310-cp310-linux_aarch64.whl
grep " $wheel\$" SHA256SUMS | sha256sum -c -
python3 -c 'import ctypes, numpy; ctypes.CDLL("libbsnnrt.so.1")'
if [ "${1:-}" = "--target" ]; then
  [ -n "${2:-}" ] || { echo "Usage: $0 [--target DIR]" >&2; exit 2; }
  python3 -m pip install --no-index --no-deps --upgrade --target "$2" "./$wheel"
  export PYTHONPATH="$2${PYTHONPATH:+:$PYTHONPATH}"
else
  python3 -m pip install --ignore-installed --no-index --no-deps "./$wheel"
fi
cd /
V=$v python3 -c 'import importlib.metadata as m, os, pybsnn; v = m.version("pybsnn"); print(v, pybsnn.__file__); assert v == os.environ["V"]'
