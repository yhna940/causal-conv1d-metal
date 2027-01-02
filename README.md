# causal-conv1d-metal

[causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) (Tri Dao) for Apple silicon (PyTorch MPS): the
depthwise causal convolution of Mamba and other state-space models, with forward, backward and decode kernels and
the API of [kernels-community/causal-conv1d](https://huggingface.co/kernels-community/causal-conv1d). Together
with [selective-scan-metal](https://github.com/yhna940/selective-scan-metal) it makes Mamba training and inference
practical on a Mac.

## Install and use

```bash
pip install torch kernels
```

```python
import torch
from kernels import get_kernel

# trust_remote_code: yhna is not a trusted kernel publisher on the Hub.
cc = get_kernel("yhna/causal-conv1d-metal", version=0, trust_remote_code=True)

x = torch.randn(2, 64, 128, device="mps", dtype=torch.float16)  # (batch, dim, seqlen)
weight = torch.randn(64, 4, device="mps")                         # (dim, width)
bias = torch.randn(64, device="mps")
out = cc.causal_conv1d_fn(x, weight, bias, activation="silu")
```

Needs macOS 26 or later. Use in a transformers Mamba model, and building from source:
**[yhna940.github.io/causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/)**

## Numbers

M4 16 GB, torch 2.16, width 4, against transformers' PyTorch fallback:

| | Speedup |
|---|---|
| Forward | 2.3 to 3.3x |
| Forward and backward | 4.6 to 6.1x |
| Decode update | 2.7 to 4.2x |

In mamba-130m with selective-scan-metal it saves another 6% of a training step, which is about 1 s for 2048
tokens where the PyTorch path runs out of memory.
[All benchmarks](https://yhna940.github.io/causal-conv1d-metal/benchmarks/).

Part of a set of Mac kernels for models that transformers runs with CUDA-only kernels:
[gated-delta-metal](https://github.com/yhna940/gated-delta-metal),
[rmsnormgated-metal](https://github.com/yhna940/rmsnormgated-metal),
[mamba2-scan-metal](https://github.com/yhna940/mamba2-scan-metal),
[selective-scan-metal](https://github.com/yhna940/selective-scan-metal),
[rmsnorm-metal](https://github.com/yhna940/rmsnorm-metal),
[rotary-metal](https://github.com/yhna940/rotary-metal),
[flash-attn-metal](https://github.com/yhna940/flash-attn-metal).

## License

BSD-3-Clause, same as upstream causal-conv1d (see `LICENSE` and `AUTHORS`). The Python interface and tests are
adapted from `Dao-AILab/causal-conv1d` and `kernels-community/causal-conv1d`.
