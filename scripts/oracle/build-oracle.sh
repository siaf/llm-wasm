#!/bin/bash
# Builds the vision oracle in WSL: bash scripts/oracle/build-oracle.sh [llama.cpp source] [release dir] [out dir]
set -e
SRC=${1:-/root/llama.cpp-src}
REL=${2:-/root/llama.cpp/llama-b13041}
OUT=${3:-/root/oracle}
mkdir -p "$OUT"
g++ -O2 -std=c++17 "$(dirname "$0")/mtmd-oracle.cpp" -I"$SRC/include" -I"$SRC/ggml/include" -I"$SRC/tools/mtmd" \
  -L"$REL" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$REL" -Wno-deprecated-declarations -DBACKEND_DIR="\"$REL\"" -o "$OUT/mtmd-oracle"
echo "built $OUT/mtmd-oracle"