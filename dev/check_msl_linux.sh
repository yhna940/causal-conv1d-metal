#!/usr/bin/env bash
# C++ syntax/type check of causal_conv1d.metal against dev/msl_shim (no Metal
# toolchain needed). Catches typos, wrong types and bad template instantiations;
# the real check is compiling on a Mac (dev/build_local.py or kernel-builder).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$here/../causal-conv1d-metal/causal_conv1d.metal"
tmp="$(mktemp -d)"
# Explicit instantiations carry [[host_name]], which plain C++ rejects there.
sed -E 's/\[\[host_name\([^]]*\)\]\]//' "$src" > "$tmp/causal_conv1d.cpp"
clang++ -std=c++17 -fsyntax-only -Wall -Wno-unknown-attributes -Wno-unused-variable \
  -I "$here/msl_shim" "$tmp/causal_conv1d.cpp"
echo "MSL shim check passed"
