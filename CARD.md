---
library_name: kernels
license: bsd-3-clause
tags:
  - kernel
  - metal
  - mamba
---

# causal-conv1d-metal

[causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) (Tri Dao) for Apple silicon (PyTorch MPS): the
depthwise causal convolution of Mamba and other state-space models, with forward, backward and decode kernels and
the same API and operator schemas as
[kernels-community/causal-conv1d](https://huggingface.co/kernels-community/causal-conv1d). Pair it with
[yhna/selective-scan-metal](https://huggingface.co/kernels/yhna/selective-scan-metal).

## How to use

```python
# pip install -U kernels
import torch
from kernels import get_kernel

# trust_remote_code: yhna is not a trusted kernel publisher on the Hub.
cc = get_kernel("yhna/causal-conv1d-metal", version=0, trust_remote_code=True)

x = torch.randn(2, 64, 128, device="mps", dtype=torch.float16)  # (batch, dim, seqlen)
weight = torch.randn(64, 4, device="mps")                         # (dim, width)
bias = torch.randn(64, device="mps")
out = cc.causal_conv1d_fn(x, weight, bias, activation="silu")
```

Builds are available for torch 2.10, 2.15 and 2.16, and need macOS 26 or later.

Against the PyTorch fallback (M4, width 4): forward 2.3 to 3.3 times faster, forward and backward 4.6 to 6.1
times, decode update 2.7 to 4.2 times.

## Available functions

- `causal_conv1d_fn`
- `causal_conv1d_update`
- `causal_conv1d_varlen_states`

## Available layers

- `causal_conv1d_fn`, `causal_conv1d_update`

## Links

- [Documentation and benchmarks](https://yhna940.github.io/causal-conv1d-metal/)
- [Source](https://github.com/yhna940/causal-conv1d-metal)

BSD-3-Clause, adapted from Dao-AILab/causal-conv1d.
