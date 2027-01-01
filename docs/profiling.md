# Profiling and bottlenecks

## From slower than PyTorch to 2.5 times faster

The first working version was correct but slower than the PyTorch fallback. For fp16 with a channel-last input
(width 4), against a padded `F.conv1d` plus SiLU:

| Shape | First version | 32-bit offsets, 3D grid | Sliding-window backward |
|---|---|---|---|
| Forward, 1x1536x2048 | 1.85 ms (0.27x) | 0.25 ms (2.2x) | 0.25 ms |
| Forward, 4x1536x1024 | 4.21 ms (0.22x) | 0.35 ms (2.7x) | 0.35 ms |
| Forward + backward, 1x1536x2048 | 5.66 ms (0.45x) | 1.43 ms (1.8x) | 0.49 ms (5.2x) |
| Forward + backward, 4x1536x1024 | 12.69 ms (0.38x) | 2.77 ms (1.8x) | 0.97 ms (5.0x) |

**Forward: 64-bit division.** Each thread turned its flat index into (batch, channel, position) with 64-bit
division and modulo. A profile showed that this took about 90% of the forward time: 64-bit integer division is
very slow on the GPU. Dispatching on a 3D grid removes the division, and
computing offsets within a batch entry in 32 bits keeps the rest of the address arithmetic cheap.

**Backward: repeated work.** `dx` evaluated the convolution and the SiLU gradient again for every tap, `W^2` loads
per element, and the weight gradient did it once more. The sliding-window kernel evaluates each position once and
computes `dx`, `dweight` and `dbias` in the same pass.

## Where the time goes now

The forward pass reads `x` and writes the output once; at 1x5120x8192 fp32 it moves 336 MB in 3.5 ms, close to
100 GB/s. The backward reads `x` and the output gradient and writes `dx`, and takes 1.2 to 1.6 times as long as the forward.
The decode update is launch-bound: 7 µs for one token, against 18 to 22 µs for the roll-and-sum fallback.

## In a model

In transformers' Mamba, the convolution is a small part of the time. With the PyTorch scan, replacing only the
convolution saves 0.2 to 2.3% of a training step and 2 to 7% of a decode step on mamba-130m, because the scan loop takes
almost all of it. With [selective-scan-metal](https://yhna940.github.io/selective-scan-metal/) for the scan, this
kernel saves about 6% of the training step and 3% of decoding.

## A bug that the emulator could not see

The kernels were written and tested first without a Mac, against a CPU emulation of the kernel math. On a real
M4, the first build compiled and ran but gave wrong results whenever bias, `seq_idx`, initial states or the
other optional inputs were used.

The host code bound every optional input with

```cpp
bind(enc, bias_, weight, 2);   // bias_ is a std::optional<at::Tensor>
```

Because one argument is a `std::optional`, argument-dependent lookup also finds `std::bind`. It is a template, so it
matches all arguments exactly, while our overload needs a conversion from `int` to `NSUInteger` for the index.
`std::bind` wins, the call builds a bind object and throws it away, and the buffer is never bound. The emulator
does not run the Objective-C++ host code, so it never saw this. Renaming the function to `bind_tensor` fixed it. `bias`, `seq_idx`, `initial_states`,
`dfinal_states`, `dbias`, `cache_seqlens` and `conv_state_indices` had all been affected.
[selective-scan-metal](https://yhna940.github.io/selective-scan-metal/profiling/#a-bug-the-cpu-backend-could-not-see)
had the same bug.
