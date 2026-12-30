---
license: bsd-3-clause
tags:
  - kernel
  - metal
---

## causal-conv1d (Metal)

Apple Metal (MPS) port of [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d/) by Tri Dao,
the depthwise causal conv used by Mamba / Mamba2 and other SSM models. There is no Metal build of
this op on the Hub yet; on a Mac, models fall back to a padded `F.conv1d` and a roll-and-sum decode
update.

Same Python API and op schemas as
[kernels-community/causal-conv1d](https://huggingface.co/kernels-community/causal-conv1d), so it is a
drop-in for code that already calls that kernel:

- `causal_conv1d_fn(x, weight, bias=None, seq_idx=None, initial_states=None, return_final_states=False, final_states_out=None, activation=None, dilation=1)` with autograd (forward and backward kernels)
- `causal_conv1d_update(x, conv_state, weight, bias=None, activation=None, cache_seqlens=None, conv_state_indices=None)` for decode, including the circular-buffer and continuous-batching modes
- `causal_conv1d_varlen_states(x, cu_seqlens, state_len)` (torch implementation on MPS)

Supported: width 2 to 8, input and weight each in fp32 / fp16 / bf16, channel-first and
channel-last layouts (any strides), bias, SiLU, `seq_idx` (packed varlen), initial / final states.
All math is fp32. The dweight / dbias reduction is deterministic.

## Usage

```python
import torch
from kernels import get_kernel

causal_conv1d = get_kernel("yhna/causal-conv1d-metal", version=1, trust_remote_code=True)

x = torch.randn(2, 64, 128, device="mps", dtype=torch.float16)   # (batch, dim, seqlen)
weight = torch.randn(64, 4, device="mps")                          # (dim, width)
bias = torch.randn(64, device="mps")

out = causal_conv1d.causal_conv1d_fn(x, weight, bias, activation="silu")
```

## Development

Local build from a checkout, without Nix or the Metal toolchain (macOS on Apple silicon, PyTorch with
MPS, Xcode command line tools):

```bash
pip install torch pytest einops numpy
python dev/build_local.py                     # JIT build + smoke test
python -m pytest -q tests                     # full upstream test grid on MPS
python dev/bench_mps.py --json bench.json     # kernel vs PyTorch MPS fallback
```

Without a Mac, `CAUSAL_CONV1D_BACKEND=emulate CC1D_QUICK=1 python -m pytest -q tests` runs the same
tests against a CPU emulation of the kernel math (`dev/emulate.py`), and
`dev/check_msl_linux.sh` type-checks the shader as C++. Neither runs Metal code.

Hub build: `kernel-builder build` (needs Nix, Xcode 26 and the Metal toolchain, see the
[kernels docs](https://huggingface.co/docs/kernels)); then
`CAUSAL_CONV1D_BACKEND=local python -m pytest -q tests`.

## License

BSD-3-Clause, same as upstream causal-conv1d. The Python interface and tests are adapted from
`Dao-AILab/causal-conv1d` and `kernels-community/causal-conv1d`.
