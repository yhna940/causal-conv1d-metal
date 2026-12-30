"""Pick which build of the kernel the tests (and benchmarks) run against.

CAUSAL_CONV1D_BACKEND:
  dev      (default) JIT-build the Metal op from this checkout (dev/build_local.py); needs a Mac.
  local    the kernel-builder output in ./build, via kernels.get_local_kernel; needs a Mac.
  hub      kernels.get_kernel($CAUSAL_CONV1D_REPO, version=$CAUSAL_CONV1D_VERSION or 1).
  emulate  CPU emulation of the kernel math (dev/emulate.py); runs anywhere, no Metal involved.
"""

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def load():
    mode = os.environ.get("CAUSAL_CONV1D_BACKEND", "dev")
    if mode == "emulate":
        sys.path.insert(0, str(ROOT / "dev"))
        import emulate

        return emulate.load(), torch.device("cpu")
    if mode == "dev":
        sys.path.insert(0, str(ROOT / "dev"))
        import build_local

        return build_local.load(), torch.device("mps")
    import kernels

    if mode == "local":
        return kernels.get_local_kernel(ROOT, trust_remote_code=True), torch.device("mps")
    if mode == "hub":
        repo = os.environ["CAUSAL_CONV1D_REPO"]
        version = int(os.environ.get("CAUSAL_CONV1D_VERSION", "1"))
        return kernels.get_kernel(repo, version=version, trust_remote_code=True), torch.device("mps")
    raise ValueError(f"unknown CAUSAL_CONV1D_BACKEND={mode!r}")
