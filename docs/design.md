# Design

## The operation

For each batch row `b`, channel `c` and position `l`, with filter width `W`:

```
out[b, c, l] = act(bias[c] + sum over k < W of weight[c, k] * x[b, c, l - (W - 1) + k])
```

Positions before the start read `initial_states` (or zero), and with `seq_idx` a position only sees earlier
positions of the same packed sequence. All math is in fp32; the output has the input dtype.

## Forward

One thread per output element, on a 3D grid over (channel, position, batch). The fastest-moving grid axis
follows the memory layout: positions for channel-first input, channels for channel-last input (the transposed
view transformers passes). Neighbouring threads then read neighbouring bytes.

Offsets within one batch entry are computed in 32 bits, which the host checks before launching; only the batch
offset uses 64 bits. An earlier version computed each thread's (batch, channel, position) from a flat index with
64-bit division, which took most of the runtime (see [Profiling](profiling.md)).

## Backward

One thread per (batch, channel, chunk of 64 positions). It slides along the chunk with the last `W` inputs and
output gradients in registers, so the convolution and the SiLU gradient are evaluated once per position, not once
per tap. The thread writes `dx` and its chunk's partial sums of `dweight` and `dbias`, and runs `W - 1` positions
past its chunk because `x[l]` feeds the outputs `l` to `l + W - 1`.

The host then adds the partial sums in a fixed order. There are no atomics, so gradients are the same on every
run. `initial_states` gets its gradient from the same pass.

## Decode update

`causal_conv1d_update` shifts the new inputs into `conv_state`, computes the outputs and writes the state back in
place. With `cache_seqlens` the state is a circular buffer and nothing is shifted; with `conv_state_indices` each
batch row reads and writes its own slot of a larger state pool, and a negative index marks padding.

## Specialization

The width, the activation, the layout and whether bias, `seq_idx`, initial and final states are present are Metal
function constants. Each combination compiles to its own pipeline with the tap loops unrolled, built on first use
and cached.

## PyTorch integration

The operators are registered with the same schemas as kernels-community/causal-conv1d and write into
caller-allocated outputs, so `torch.compile` traces them. `causal_conv1d_fn` is a `torch.autograd.Function` on top
of them. Kernels are encoded on torch's current MPS stream and run in order with the rest of the model.
