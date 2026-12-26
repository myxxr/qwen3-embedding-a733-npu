#!/usr/bin/env bash
# Build the hybrid C runtime shared library on the Orange Pi 4 Pro (Allwinner A733).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ -c /dev/vipcore ]] || echo "warning: /dev/vipcore not found" >&2
[[ -f /usr/include/vip_lite.h ]] || { echo "missing /usr/include/vip_lite.h (board NPU headers)" >&2; exit 1; }
gcc -O3 -ffast-math -shared -fPIC -fopenmp -Wall -o "$here/libqwen_hybrid_rt.so" "$here/qwen_hybrid_rt.c" -lVIPhal -lNBGlinker -lm
echo "built $here/libqwen_hybrid_rt.so"
