#!/usr/bin/env bash
# build.sh — biên dịch các lab (Linux / WSL)
#
#   ./build.sh                  # build exercises/
#   ./build.sh solutions        # build lời giải
#   ./build.sh exercises lab2   # chỉ build một lab
#
# .cu -> nvcc, .cpp -> g++ -O3 -mavx2 -mfma -fopenmp
# Cờ riêng ghi trong file nguồn:  // nvcc-flags: -lcublas
# File này được đồng bộ từ tools/labkit/.
set -euo pipefail

SRC="${1:-exercises}"
LAB="${2:-}"
ARCH="${ARCH:-native}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/bin/$SRC"

for f in "$HERE/$SRC"/${LAB}*.cu "$HERE/$SRC"/${LAB}*.cpp; do
  [[ -f "$f" ]] || continue
  base="$(basename "$f")"
  [[ "$base" == lab* ]] || continue
  name="${base%.*}"
  echo "build $base -> bin/$SRC/$name"
  if [[ "$f" == *.cu ]]; then
    flags="$(sed -n 's#^[[:space:]]*//[[:space:]]*nvcc-flags:[[:space:]]*##p' "$f" | head -1)"
    # shellcheck disable=SC2086
    nvcc -O3 -arch="$ARCH" -std=c++17 -lineinfo -Xcompiler -fopenmp -I "$HERE/$SRC" \
         -o "$HERE/bin/$SRC/$name" "$f" $flags
  else
    g++ -O3 -mavx2 -mfma -fopenmp -std=c++17 -I "$HERE/$SRC" -o "$HERE/bin/$SRC/$name" "$f"
  fi
done
