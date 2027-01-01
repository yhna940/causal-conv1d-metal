# Benchmarks

Measured on an M4 with 16 GB, macOS 27.2, torch 2.16. The raw data is in
[`bench/`](https://github.com/yhna940/causal-conv1d-metal/tree/main/bench).

## End to end: mamba-130m with both kernels

From [selective-scan-metal's benchmarks](https://yhna940.github.io/selective-scan-metal/benchmarks/):
transformers' `MambaForCausalLM` with the `state-spaces/mamba-130m-hf` weights, fp32. "scan" uses the selective
scan kernel with PyTorch's convolution; "scan + conv" adds this kernel.

| | 4x512 | 2x1024 | 1x2048 |
|---|---|---|---|
| Training step, PyTorch | out of memory | out of memory | out of memory |
| Training step, scan | 1.053 s | 1.069 s | 1.045 s |
| Training step, scan + conv | 0.989 s (-6.1%) | 1.002 s (-6.3%) | 0.978 s (-6.4%) |
| Prefill, scan | 0.284 s | 0.289 s | 0.291 s |
| Prefill, scan + conv | 0.272 s (-4.3%) | 0.278 s (-3.8%) | 0.282 s (-3.2%) |

Greedy decoding: 152.5 tokens/s with the scan kernel, 157.5 with both (3.3% faster), the same tokens as PyTorch.

## End to end: this kernel alone

The same model with only the convolution replaced, and transformers' PyTorch scan loop left in place
(`dev/e2e_mamba.py`, fp32 unless noted). Medians of 5 runs.

### Training step

Short sequences, since the PyTorch scan's backward grows with the square of the sequence length.

| Shape | PyTorch conv | This kernel | Time saved | Conv alone, PyTorch → kernel |
|---|---|---|---|---|
| 1x32 | 255 ms | 249 ms | 2.3% | 7.5 → 1.9 ms |
| 1x64 | 934 ms | 928 ms | 0.7% | 7.7 → 1.3 ms |
| 2x32 | 516 ms | 509 ms | 1.5% | 8.2 → 1.4 ms |
| 1x128 | 3378 ms | 3372 ms | 0.2% | 8.7 → 1.5 ms |
| 2x64 | 1774 ms | 1765 ms | 0.5% | 9.5 → 1.5 ms |
| 4x32 | 980 ms | 972 ms | 0.8% | 9.3 → 1.5 ms |

### Decoding

| dtype, batch | PyTorch conv | This kernel | Time saved | Same tokens |
|---|---|---|---|---|
| float32, 1 | 7.08 ms/token | 6.85 ms/token | 3.3% | yes |
| float32, 8 | 11.21 ms/token | 10.95 ms/token | 2.3% | yes |
| float16, 1 | 6.43 ms/token | 5.96 ms/token | 7.3% | yes |
| float16, 8 | 8.78 ms/token | 8.47 ms/token | 3.6% | yes |

Prefill of 1x256: 227.4 → 224.4 ms in fp32 and 242.9 → 242.3 ms in fp16. Losses match PyTorch to 2e-6 and
gradients to a relative 8e-6.

The PyTorch scan takes almost all of the time here, so the convolution can save little. Its own time drops 2 to 6
times.

## Micro benchmarks

Width 4, with bias and SiLU, and the input as a channel-last view (the layout transformers passes). The baseline
is transformers' fallback: a padded `F.conv1d` followed by SiLU, and for decoding the roll-and-sum update. Mean
of 30 runs (300 for the update) after 5 warm-up runs. Speedups for the three input dtypes; the weight is fp32.

### Forward

| Shape (batch, dim, seqlen) | fp32 kernel | fp32 PyTorch | fp32 | fp16 | bf16 |
|---|---|---|---|---|---|
| 1x1536x2048 | 0.27 ms | 0.85 ms | 3.15x | 2.25x | 2.34x |
| 4x1536x1024 | 0.53 ms | 1.69 ms | 3.19x | 2.43x | 2.65x |
| 1x5376x2048 | 0.92 ms | 2.96 ms | 3.20x | 2.63x | 2.62x |
| 8x2560x512 | 0.87 ms | 2.62 ms | 3.00x | 2.78x | 2.72x |
| 1x5120x8192 | 3.50 ms | 11.38 ms | 3.25x | 2.56x | 2.62x |

### Forward and backward

| Shape (batch, dim, seqlen) | fp32 kernel | fp32 PyTorch | fp32 | fp16 | bf16 |
|---|---|---|---|---|---|
| 1x1536x2048 | 0.70 ms | 3.46 ms | 4.95x | 4.60x | 5.82x |
| 4x1536x1024 | 1.37 ms | 6.56 ms | 4.81x | 5.01x | 5.24x |
| 1x5376x2048 | 2.40 ms | 12.05 ms | 5.02x | 5.46x | 6.09x |
| 8x2560x512 | 2.26 ms | 10.34 ms | 4.58x | 5.04x | 5.22x |
| 1x5120x8192 | 9.18 ms | 42.20 ms | 4.60x | 4.76x | 5.39x |

### Decode update

One token.

| Shape (batch, dim) | fp32 kernel | fp32 PyTorch | fp32 | fp16 | bf16 |
|---|---|---|---|---|---|
| 1x1536 | 6.6 µs | 17.6 µs | 2.65x | 3.25x | 3.22x |
| 8x1536 | 8.6 µs | 34.3 µs | 4.01x | 4.03x | 3.89x |
| 1x5376 | 7.0 µs | 20.0 µs | 2.86x | 3.14x | 3.04x |
| 32x5376 | 43.5 µs | 181.0 µs | 4.16x | 3.26x | 3.26x |
