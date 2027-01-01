# Version history

## v0

First version.

- Forward, backward and decode-update Metal kernels, widths 2 to 8, fp32 / fp16 / bf16
- `causal_conv1d_fn` with autograd, `causal_conv1d_update` (including circular buffers and continuous batching),
  `causal_conv1d_varlen_states`
- `seq_idx`, initial and final states, channel-first and channel-last layouts, deterministic weight gradients
