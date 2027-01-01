# Limits

## 32-bit offsets within a batch entry

The kernels compute offsets within one batch entry in 32 bits, which made the forward pass 7 to 12 times
faster (see [Profiling](profiling.md)). One batch entry of every tensor must therefore span fewer than 2^32
elements, and dim and seqlen must each fit in a signed 32-bit integer. For a contiguous input that is
`dim * seqlen < 2^32`, for example dim 8192 with up to 524,288 positions. Larger inputs raise an error instead of
giving wrong results. The batch offset itself uses 64 bits, so the batch size is not limited.

## Small gains in a model on their own

The convolution is a small part of a Mamba block. With transformers' PyTorch scan, replacing only the convolution
saves 0.2 to 2.3% of a training step; the scan needs
[selective-scan-metal](https://yhna940.github.io/selective-scan-metal/) first. With both kernels this one saves
about 6% of the training step.

## Not supported

- Width 1 or above 8
- Initial or final states with `dilation > 1`
- Gradients through `causal_conv1d_update` and `causal_conv1d_varlen_states`, which are inference functions
  (as upstream)
- Devices other than `mps`

`causal_conv1d_varlen_states` is implemented with PyTorch operations, not a Metal kernel.

## Needs trust_remote_code

`kernels` loads without extra flags only from publishers that the Hub marks as trusted, such as
`kernels-community`. This repository is not one, so pass `trust_remote_code=True`, or a list with its name.

## Only one machine measured

All tests and benchmarks ran on a single M4 with 16 GB, and the benchmarks only with torch 2.16.
