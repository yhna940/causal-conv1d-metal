# causal-conv1d-metal

[causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) by Tri Dao, ported to Apple silicon. It is the
depthwise causal convolution in front of the state-space scan in Mamba and similar models, with forward,
backward and decode kernels on PyTorch's MPS stream. The Python API and the operator schemas are those of
[kernels-community/causal-conv1d](https://huggingface.co/kernels-community/causal-conv1d), so code that already
calls that kernel works unchanged.

On a Mac without it, transformers falls back to a padded `F.conv1d` and a roll-and-sum decode step.

- Widths 2 to 8, input and weight each in fp32, fp16 or bf16, all math in fp32
- Channel-first and channel-last layouts with any strides, bias, SiLU
- `seq_idx` for packed variable-length batches, initial and final states
- Decode update with circular-buffer `conv_state` and `conv_state_indices` for continuous batching
- Deterministic weight and bias gradients

Against the PyTorch fallback it is 2.3 to 3.3 times faster in the forward pass, 4.6 to 6.1 times faster for
forward and backward, and 2.7 to 4.2 times faster per decode step.

## Mamba on a Mac

The convolution is a small part of a Mamba block. Most of the time goes to the selective scan, which has its own
kernel. The two are published as a pair:

| | Replaces in transformers | Docs |
|---|---|---|
| `yhna/causal-conv1d-metal` | `causal_conv1d_fn`, `causal_conv1d_update` | this site |
| `yhna/selective-scan-metal` | `mamba_inner_fn`, `selective_scan_fn`, `selective_state_update` | [selective-scan-metal](https://yhna940.github.io/selective-scan-metal/) |

With both, a 2048-token training step of mamba-130m takes about 1 s on an M4, where the PyTorch path runs out of
memory. Adding this kernel to the scan kernel saves another 6% of the training step.

## The Mac kernel set

Each of these replaces one CUDA-only kernel that transformers loads from the Hub, or a layer it runs as PyTorch ops:

| Kernel | Replaces | Models |
|---|---|---|
| [causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/) | `causal_conv1d_fn`, `causal_conv1d_update` | Mamba, Mamba2, Qwen3.5 |
| [gated-delta-metal](https://yhna940.github.io/gated-delta-metal/) | fla `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule` | Qwen3.5, Qwen3-Next |
| [rmsnormgated-metal](https://yhna940.github.io/rmsnormgated-metal/) | fla `FusedRMSNormGated`, Mamba2's gated norm | Qwen3.5, Qwen3-Next, Mamba2 |
| [mamba2-scan-metal](https://yhna940.github.io/mamba2-scan-metal/) | mamba_ssm `mamba_chunk_scan_combined`, `selective_state_update` | Mamba2 |
| [selective-scan-metal](https://yhna940.github.io/selective-scan-metal/) | mamba_ssm `selective_scan_fn`, `mamba_inner_fn` | Mamba |
| [rmsnorm-metal](https://yhna940.github.io/rmsnorm-metal/) | RMSNorm layers | Llama, Qwen3, ... |
| [rotary-metal](https://yhna940.github.io/rotary-metal/) | rotary embedding | Llama, Qwen3, ... |
| [flash-attn-metal](https://yhna940.github.io/flash-attn-metal/) | flash-attn `flash_attn_func`, `flash_attn_varlen_func` (training) | Llama, Qwen3, Mistral, ... |

## Install

```bash
pip install torch kernels
```

See the [support matrix](support.md) for the macOS and torch versions.

## Call the functions

```python
import torch
from kernels import get_kernel

cc = get_kernel("yhna/causal-conv1d-metal", version=0, trust_remote_code=True)

x = torch.randn(2, 64, 128, device="mps", dtype=torch.float16)  # (batch, dim, seqlen)
weight = torch.randn(64, 4, device="mps")                         # (dim, width)
bias = torch.randn(64, device="mps")

out = cc.causal_conv1d_fn(x, weight, bias, activation="silu")

conv_state = torch.zeros(2, 64, 3, device="mps", dtype=torch.float16)  # (batch, dim, width - 1)
y = cc.causal_conv1d_update(x[:, :, -1], conv_state, weight, bias, activation="silu")
```

`trust_remote_code=True` is needed because `yhna` is not a trusted kernel publisher on the Hub.

## Use it in a transformers Mamba model

transformers' Mamba code calls module-level `causal_conv1d_fn` and `causal_conv1d_update` functions:

```python
import transformers.models.mamba.modeling_mamba as mm

def conv(x, weight, bias=None, activation=None, **kwargs):
    return cc.causal_conv1d_fn(x, weight, bias, activation=activation)

def conv_update(x, conv_state, weight, bias=None, activation=None, **kwargs):
    return cc.causal_conv1d_update(x, conv_state, weight, bias, activation=activation)

mm.causal_conv1d_fn = conv
mm.causal_conv1d_update = conv_update
```

For training, the convolution runs inside the scan kernel's fused `mamba_inner_fn`; see
[selective-scan-metal](https://yhna940.github.io/selective-scan-metal/#use-it-in-a-transformers-mamba-model) for the
setup with both kernels.

## API

| Name | Description |
|---|---|
| `causal_conv1d_fn(x, weight, bias=None, seq_idx=None, initial_states=None, return_final_states=False, final_states_out=None, activation=None, dilation=1)` | The convolution over `(batch, dim, seqlen)`, differentiable in `x`, `weight`, `bias` and `initial_states`. `activation` is `None`, `"silu"` or `"swish"`. `dilation > 1` runs the undilated kernel on each phase (without initial or final states). |
| `causal_conv1d_update(x, conv_state, weight, bias=None, activation=None, cache_seqlens=None, conv_state_indices=None)` | One or more decode steps; updates `conv_state` in place. With `cache_seqlens` the state is a circular buffer. |
| `causal_conv1d_varlen_states(x, cu_seqlens, state_len)` | The final states of packed sequences (PyTorch implementation on MPS). |
| `layers.causal_conv1d_fn`, `layers.causal_conv1d_update` | Layers for `kernelize`, as in kernels-community/causal-conv1d. |

## Build from source

```bash
pip install torch pytest einops numpy
python dev/build_local.py                  # JIT build + smoke test
python -m pytest -q tests                  # the upstream test grid on MPS
python dev/bench_mps.py --json bench.json  # kernel vs the PyTorch fallback
python dev/e2e_mamba.py --json e2e.json    # mamba-130m, convolution only
```

Release builds come from `kernel-builder build --variant torch216-metal-aarch64-darwin .`, and
`CAUSAL_CONV1D_BACKEND=local python -m pytest -q tests` tests an existing `./build`.

Without a Mac, `CAUSAL_CONV1D_BACKEND=emulate CC1D_QUICK=1 python -m pytest -q tests` runs the tests against a
CPU emulation of the kernel math (`dev/emulate.py`), and `dev/check_msl_linux.sh` type-checks the shader as C++.
Neither runs Metal code.
