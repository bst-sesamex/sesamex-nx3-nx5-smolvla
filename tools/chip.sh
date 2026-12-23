#!/bin/sh
# Print the chip of this board: a1000 (NX-3000-D008-M) or c1200 (NX-5000-D016-M).
m=$(tr -d '\0' </proc/device-tree/model 2>/dev/null | tr 'A-Z' 'a-z')
case "$m" in *a1000*) echo a1000 ;; *c1200*) echo c1200 ;; *) echo "Unknown board: $m" >&2; exit 1 ;; esac
