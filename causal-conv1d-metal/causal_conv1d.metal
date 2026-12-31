// Metal port of causal-conv1d (Dao-AILab/causal-conv1d, BSD-3-Clause).
//
// Depthwise causal conv1d over (batch, dim, seqlen) with width 2..8, optional
// bias, SiLU, seq_idx (packed varlen), initial/final states, and the decode
// update with an optional circular conv_state and conv_state_indices.
//
// Every kernel takes arbitrary element strides, so both the channel-first
// (stride(2) == 1) and channel-last (stride(1) == 1) layouts work. Per-call
// choices (width, activation, optional inputs, layout) are function constants,
// so each combination is its own specialised pipeline with the tap loops
// unrolled. All math is in fp32; inputs and weights may each be fp32, fp16 or
// bf16.
//
// This file is self-contained (no #include of project headers) so that it can
// also be compiled at runtime from source for local development builds.

#include <metal_stdlib>
using namespace metal;

constant int kWidth [[function_constant(0)]];
constant bool kSilu [[function_constant(1)]];
constant bool kHasBias [[function_constant(2)]];
constant bool kHasSeqIdx [[function_constant(3)]];
constant bool kHasInitialStates [[function_constant(4)]];
constant bool kChannelLast [[function_constant(5)]];
constant bool kCircular [[function_constant(6)]];
constant bool kHasStateIndices [[function_constant(7)]];
constant bool kHasDFinalStates [[function_constant(8)]];

#define CC1D_MAX_WIDTH 8

// Must match CausalConv1dParams in causal_conv1d_metal.mm field for field.
// Every field is 64-bit so the host and shader layouts agree trivially.
struct CausalConv1dParams {
  long batch;
  long dim;
  long seqlen;
  long width;

  long x_batch_stride, x_c_stride, x_l_stride;
  long w_c_stride, w_width_stride;
  long out_batch_stride, out_c_stride, out_l_stride;

  long init_batch_stride, init_c_stride, init_l_stride;
  long final_batch_stride, final_c_stride, final_l_stride;

  // Backward.
  long dout_batch_stride, dout_c_stride, dout_l_stride;
  long dx_batch_stride, dx_c_stride, dx_l_stride;
  long dw_c_stride, dw_width_stride;
  long dfinal_batch_stride, dfinal_c_stride, dfinal_l_stride;
  long dinit_batch_stride, dinit_c_stride, dinit_l_stride;

  // Update (decode).
  long state_batch_stride, state_c_stride, state_l_stride;
  long state_len;

  long num_chunks;  // backward: ceil(seqlen / CC1D_BWD_CHUNK)
};

inline float silu_f(float v) { return v / (1.0f + exp(-v)); }

// Kernels over (batch, dim, seqlen) are dispatched on a 3D grid, so no thread
// has to divide a flat index: 64-bit division dominated the runtime otherwise.
// The fastest-moving grid axis follows the memory layout so neighbouring
// threads touch neighbouring bytes.
inline void grid_bcl(uint3 g, thread int &b, thread int &c, thread int &l) {
  c = int(kChannelLast ? g.x : g.y);
  l = int(kChannelLast ? g.y : g.x);
  b = int(g.z);
}

// Element offset of (c, l) within one batch entry, in 32 bits (the host checks
// that it fits). Only the batch offset needs 64 bits, see `batch_ptr`.
inline uint at_cl(int c, int l, long c_stride, long l_stride) {
  return uint(c) * uint(c_stride) + uint(l) * uint(l_stride);
}

template <typename T>
inline device T *batch_ptr(device T *t, int b, long b_stride) {
  return t + long(b) * b_stride;
}

// seq_idx of the virtual padded position `pos` (pos < 0 lies in the initial
// state, which belongs to the first token's sequence, or to no sequence).
inline int seq_at(device const int *seq_idx, constant CausalConv1dParams &p,
                  int b, int pos) {
  device const int *s = batch_ptr(seq_idx, b, p.seqlen);
  if (pos >= 0) return s[pos];
  return kHasInitialStates ? s[0] : -1;
}

// x at padded position `pos` of channel (b, c): pos < 0 reads the initial
// state (or zero padding).
template <typename T>
inline float x_at(device const T *x, device const T *init,
                  constant CausalConv1dParams &p, int b, int c, int pos) {
  if (pos >= 0) {
    return float(batch_ptr(x, b, p.x_batch_stride)[at_cl(c, pos, p.x_c_stride, p.x_l_stride)]);
  }
  if (kHasInitialStates) {
    int k = pos + (kWidth - 1);
    return float(batch_ptr(init, b, p.init_batch_stride)[at_cl(c, k, p.init_c_stride, p.init_l_stride)]);
  }
  return 0.0f;
}

// Pre-activation output at (b, c, l). Assumes seq_idx[l] >= 0 if seq_idx is
// given (the caller handles padding tokens).
template <typename T, typename W>
inline float conv_at(device const T *x, device const W *weight, device const W *bias,
                     device const int *seq_idx, device const T *init,
                     constant CausalConv1dParams &p, int b, int c, int l) {
  float acc = kHasBias ? float(bias[c]) : 0.0f;
  int sid = kHasSeqIdx ? seq_at(seq_idx, p, b, l) : 0;
  for (int j = 0; j < kWidth; ++j) {
    int pos = l - (kWidth - 1) + j;
    if (kHasSeqIdx && seq_at(seq_idx, p, b, pos) != sid) continue;
    float wv = float(weight[at_cl(c, j, p.w_c_stride, p.w_width_stride)]);
    acc += wv * x_at(x, init, p, b, c, pos);
  }
  return acc;
}

// Gradient w.r.t. the pre-activation output at (b, c, l).
template <typename T, typename W>
inline float grad_pre_at(device const T *x, device const W *weight, device const W *bias,
                         device const int *seq_idx, device const T *init,
                         device const T *dout, constant CausalConv1dParams &p,
                         int b, int c, int l) {
  if (kHasSeqIdx && seq_at(seq_idx, p, b, l) < 0) return 0.0f;
  float g = float(batch_ptr(dout, b, p.dout_batch_stride)[at_cl(c, l, p.dout_c_stride, p.dout_l_stride)]);
  if (kSilu) {
    float pre = conv_at(x, weight, bias, seq_idx, init, p, b, c, l);
    float s = 1.0f / (1.0f + exp(-pre));
    g *= s * (1.0f + pre * (1.0f - s));
  }
  return g;
}

// ---------------------------------------------------------------------------
// Forward: one thread per output element.
// ---------------------------------------------------------------------------
template <typename T, typename W>
kernel void causal_conv1d_fwd(device const T *x [[buffer(0)]],
                              device const W *weight [[buffer(1)]],
                              device const W *bias [[buffer(2)]],
                              device const int *seq_idx [[buffer(3)]],
                              device const T *init [[buffer(4)]],
                              device T *out [[buffer(5)]],
                              constant CausalConv1dParams &p [[buffer(6)]],
                              uint3 g [[thread_position_in_grid]]) {
  int b, c, l;
  grid_bcl(g, b, c, l);
  device T *o = batch_ptr(out, b, p.out_batch_stride) + at_cl(c, l, p.out_c_stride, p.out_l_stride);
  if (kHasSeqIdx && seq_at(seq_idx, p, b, l) < 0) {
    *o = T(0.0f);
    return;
  }
  float acc = conv_at(x, weight, bias, seq_idx, init, p, b, c, l);
  if (kSilu) acc = silu_f(acc);
  *o = T(acc);
}

// final_states[b, c, k] = last (width - 1) entries of cat(initial_states, x).
template <typename T>
kernel void causal_conv1d_final_states(device const T *x [[buffer(0)]],
                                       device const T *init [[buffer(4)]],
                                       device T *final_states [[buffer(5)]],
                                       constant CausalConv1dParams &p [[buffer(6)]],
                                       uint3 g [[thread_position_in_grid]]) {
  int k = int(g.x), c = int(g.y), b = int(g.z);
  int pos = int(p.seqlen) - (kWidth - 1) + k;
  final_states[b * p.final_batch_stride + c * p.final_c_stride + k * p.final_l_stride] =
      T(x_at(x, init, p, b, c, pos));
}

// ---------------------------------------------------------------------------
// Backward.
// ---------------------------------------------------------------------------

// dx plus per-chunk partial sums of dweight / dbias. One thread per (batch,
// channel, chunk of CC1D_BWD_CHUNK positions), sliding along seqlen with the
// last `kWidth` inputs and output gradients in registers, so the conv and the
// activation gradient are evaluated once per position instead of once per tap.
// The thread runs width-1 positions past its chunk: x[l] feeds outputs
// l .. l+width-1.
#define CC1D_BWD_CHUNK 64
template <typename T, typename W>
kernel void causal_conv1d_bwd_dx(device const T *x [[buffer(0)]],
                                 device const W *weight [[buffer(1)]],
                                 device const W *bias [[buffer(2)]],
                                 device const int *seq_idx [[buffer(3)]],
                                 device const T *init [[buffer(4)]],
                                 device const T *dout [[buffer(5)]],
                                 device const T *dfinal [[buffer(6)]],
                                 device T *dx [[buffer(7)]],
                                 constant CausalConv1dParams &p [[buffer(8)]],
                                 device float *partial [[buffer(9)]],
                                 uint3 g [[thread_position_in_grid]]) {
  const int c = int(kChannelLast ? g.x : g.y);
  const int chunk = int(kChannelLast ? g.y : g.x);
  const int b = int(g.z);
  const int seqlen = int(p.seqlen);
  const int start = chunk * CC1D_BWD_CHUNK;
  const int end = min(start + CC1D_BWD_CHUNK, seqlen);

  device const T *dout_b = batch_ptr(dout, b, p.dout_batch_stride);
  device const T *dfinal_b = batch_ptr(dfinal, b, p.dfinal_batch_stride);
  device T *dx_b = batch_ptr(dx, b, p.dx_batch_stride);

  float wv[CC1D_MAX_WIDTH];
  float xw[CC1D_MAX_WIDTH];  // x at positions i-(kWidth-1) .. i
  float gw[CC1D_MAX_WIDTH];  // pre-activation gradient at the same positions
  int sw[CC1D_MAX_WIDTH];    // seq_idx at the same positions
  float dw[CC1D_MAX_WIDTH];
  for (int j = 0; j < kWidth; ++j) {
    wv[j] = float(weight[at_cl(c, j, p.w_c_stride, p.w_width_stride)]);
    gw[j] = 0.0f;
    dw[j] = 0.0f;
  }
  for (int j = 1; j < kWidth; ++j) {  // slot 0 is shifted out below
    int pos = start - kWidth + j;
    xw[j] = x_at(x, init, p, b, c, pos);
    sw[j] = kHasSeqIdx ? seq_at(seq_idx, p, b, pos) : 0;
  }
  xw[0] = 0.0f;
  sw[0] = 0;
  const float bias_v = kHasBias ? float(bias[c]) : 0.0f;
  float db = 0.0f;

  for (int i = start; i < end + kWidth - 1; ++i) {
    for (int j = 0; j < kWidth - 1; ++j) {
      xw[j] = xw[j + 1];
      gw[j] = gw[j + 1];
      if (kHasSeqIdx) sw[j] = sw[j + 1];
    }
    float gi = 0.0f;
    if (i < seqlen) {
      xw[kWidth - 1] = x_at(x, init, p, b, c, i);
      const int sid = kHasSeqIdx ? seq_at(seq_idx, p, b, i) : 0;
      if (kHasSeqIdx) sw[kWidth - 1] = sid;
      gi = float(dout_b[at_cl(c, i, p.dout_c_stride, p.dout_l_stride)]);
      if (kSilu) {
        float pre = bias_v;
        for (int j = 0; j < kWidth; ++j) {
          if (!kHasSeqIdx || sw[j] == sid) pre += wv[j] * xw[j];
        }
        float s = 1.0f / (1.0f + exp(-pre));
        gi *= s * (1.0f + pre * (1.0f - s));
      }
      if (kHasSeqIdx && sid < 0) gi = 0.0f;
      if (i < end) {
        db += gi;
        for (int j = 0; j < kWidth; ++j) {
          if (!kHasSeqIdx || sw[j] == sid) dw[j] += gi * xw[j];
        }
      }
    }
    gw[kWidth - 1] = gi;  // zero past the end, so stale xw/sw slots are harmless

    const int l = i - (kWidth - 1);
    if (l < start) continue;
    float acc = 0.0f;
    for (int j = 0; j < kWidth; ++j) {
      if (!kHasSeqIdx || sw[j] == sw[0]) acc += wv[kWidth - 1 - j] * gw[j];
    }
    if (kHasDFinalStates) {
      const int k = l - (seqlen - (kWidth - 1));
      if (k >= 0) acc += float(dfinal_b[at_cl(c, k, p.dfinal_c_stride, p.dfinal_l_stride)]);
    }
    dx_b[at_cl(c, l, p.dx_c_stride, p.dx_l_stride)] = T(acc);
  }

  // partial: (batch * num_chunks, width + 1, dim), the last row holds dbias.
  device float *out = partial + (long(b) * p.num_chunks + chunk) * (p.width + 1) * p.dim + c;
  for (int j = 0; j < kWidth; ++j) out[uint(j) * uint(p.dim)] = dw[j];
  out[uint(kWidth) * uint(p.dim)] = db;
}

// dinitial_states: one thread per (b, c, k), k in [0, width-1). Padded
// position k - (width-1) feeds output lo = k - j through tap j.
template <typename T, typename W>
kernel void causal_conv1d_bwd_dinit(device const T *x [[buffer(0)]],
                                    device const W *weight [[buffer(1)]],
                                    device const W *bias [[buffer(2)]],
                                    device const int *seq_idx [[buffer(3)]],
                                    device const T *init [[buffer(4)]],
                                    device const T *dout [[buffer(5)]],
                                    device const T *dfinal [[buffer(6)]],
                                    device T *dinit [[buffer(7)]],
                                    constant CausalConv1dParams &p [[buffer(8)]],
                                    uint3 g [[thread_position_in_grid]]) {
  int k = int(g.x), c = int(g.y), b = int(g.z);
  int sid = kHasSeqIdx ? seq_idx[b * p.seqlen] : 0;  // the state's sequence
  float acc = 0.0f;
  for (int j = 0; j < kWidth; ++j) {
    long lo = k - j;
    if (lo < 0 || lo >= p.seqlen) continue;
    if (kHasSeqIdx && seq_idx[b * p.seqlen + lo] != sid) continue;
    float wv = float(weight[at_cl(c, j, p.w_c_stride, p.w_width_stride)]);
    acc += wv * grad_pre_at(x, weight, bias, seq_idx, init, dout, p, b, c, lo);
  }
  if (kHasDFinalStates) {
    // When seqlen < width-1 part of final_states is a copy of initial_states.
    long kf = k - p.seqlen;
    if (kf >= 0) {
      acc += float(dfinal[b * p.dfinal_batch_stride + c * p.dfinal_c_stride + kf * p.dfinal_l_stride]);
    }
  }
  dinit[b * p.dinit_batch_stride + c * p.dinit_c_stride + k * p.dinit_l_stride] = T(acc);
}

// dweight / dbias: one thread per (channel, tap) sums the partials of
// causal_conv1d_bwd_dx over all chunks in a fixed order, so the result is
// deterministic. Adds into dweight/dbias (fp32), like the CUDA kernel.
kernel void causal_conv1d_bwd_reduce(device const float *partial [[buffer(0)]],
                                     device float *dweight [[buffer(1)]],
                                     device float *dbias [[buffer(2)]],
                                     constant CausalConv1dParams &p [[buffer(3)]],
                                     uint2 g [[thread_position_in_grid]]) {
  const int c = int(g.x);
  const int j = int(g.y);
  const long step = (p.width + 1) * p.dim;
  device const float *in = partial + long(j) * p.dim + c;
  const int n = int(p.batch * p.num_chunks);
  float acc = 0.0f;
  for (int i = 0; i < n; ++i) acc += in[long(i) * step];
  if (j < int(p.width)) {
    dweight[at_cl(c, j, p.dw_c_stride, p.dw_width_stride)] += acc;
  } else {
    dbias[c] += acc;
  }
}

// ---------------------------------------------------------------------------
// Update (decode): one thread per (batch, channel), walking the new tokens
// in order. Mirrors causal_conv1d_update.cu.
// ---------------------------------------------------------------------------
template <typename T, typename W>
kernel void causal_conv1d_update(device const T *x [[buffer(0)]],
                                 device const W *weight [[buffer(1)]],
                                 device const W *bias [[buffer(2)]],
                                 device T *conv_state [[buffer(3)]],
                                 device const int *cache_seqlens [[buffer(4)]],
                                 device const int *state_indices [[buffer(5)]],
                                 device T *out [[buffer(6)]],
                                 constant CausalConv1dParams &p [[buffer(7)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  long c = long(gid.x);
  long b = long(gid.y);
  if (c >= p.dim || b >= p.batch) return;
  device const T *xr = x + b * p.x_batch_stride + c * p.x_c_stride;
  device T *o = out + b * p.out_batch_stride + c * p.out_c_stride;

  long sb = kHasStateIndices ? long(state_indices[b]) : b;
  if (sb < 0) {  // padding entry in a continuous batch
    for (long i = 0; i < p.seqlen; ++i) o[i * p.out_l_stride] = T(0.0f);
    return;
  }
  device T *st = conv_state + sb * p.state_batch_stride + c * p.state_c_stride;
  const long sl = p.state_len;
  const long ls = p.state_l_stride;
  const long adv = p.seqlen;

  float wv[CC1D_MAX_WIDTH];
  for (int j = 0; j < kWidth; ++j) wv[j] = float(weight[c * p.w_c_stride + j * p.w_width_stride]);
  float bias_v = kHasBias ? float(bias[c]) : 0.0f;

  float xv[CC1D_MAX_WIDTH];
  for (int j = 0; j < CC1D_MAX_WIDTH; ++j) xv[j] = 0.0f;

  long upd = 0;
  if (!kCircular) {
    for (long i = 0; i < sl - adv - (kWidth - 1); ++i) st[i * ls] = st[(i + adv) * ls];
    for (int i = 0; i < kWidth - 1; ++i) {
      T sv = st[(sl - (kWidth - 1) + i) * ls];
      long dst = sl - adv - (kWidth - 1) + i;
      if (dst >= 0) st[dst * ls] = sv;
      xv[i] = float(sv);
    }
  } else {
    long cs = long(cache_seqlens[b]) % sl;
    upd = cs - (kWidth - 1);
    if (upd < 0) upd += sl;
    for (int i = 0; i < kWidth - 1; ++i) {
      xv[i] = float(st[upd * ls]);
      upd = upd + 1 >= sl ? upd + 1 - sl : upd + 1;
    }
  }

  for (long i = 0; i < adv; ++i) {
    T xi = xr[i * p.x_l_stride];
    if (!kCircular) {
      long dst = sl - adv + i;
      if (dst >= 0) st[dst * ls] = xi;
    } else {
      st[upd * ls] = xi;
      upd = upd + 1 >= sl ? upd + 1 - sl : upd + 1;
    }
    xv[kWidth - 1] = float(xi);
    float acc = bias_v;
    for (int j = 0; j < kWidth; ++j) acc += wv[j] * xv[j];
    if (kSilu) acc = silu_f(acc);
    o[i * p.out_l_stride] = T(acc);
    for (int j = 0; j < kWidth - 1; ++j) xv[j] = xv[j + 1];
  }
}

// ---------------------------------------------------------------------------
// Instantiations: names are <kernel>_<input dtype>_<weight dtype>.
// ---------------------------------------------------------------------------
#define CC1D_INST_TW(T, TN, W, WN)                                                         \
  template [[host_name("causal_conv1d_fwd_" #TN "_" #WN)]] kernel void                     \
  causal_conv1d_fwd<T, W>(device const T *, device const W *, device const W *,             \
                          device const int *, device const T *, device T *,                 \
                          constant CausalConv1dParams &, uint3);                            \
  template [[host_name("causal_conv1d_bwd_dx_" #TN "_" #WN)]] kernel void                  \
  causal_conv1d_bwd_dx<T, W>(device const T *, device const W *, device const W *,          \
                             device const int *, device const T *, device const T *,        \
                             device const T *, device T *, constant CausalConv1dParams &,   \
                             device float *, uint3);                                                        \
  template [[host_name("causal_conv1d_bwd_dinit_" #TN "_" #WN)]] kernel void               \
  causal_conv1d_bwd_dinit<T, W>(device const T *, device const W *, device const W *,       \
                                device const int *, device const T *, device const T *,     \
                                device const T *, device T *,                               \
                                constant CausalConv1dParams &, uint3);                      \
  template [[host_name("causal_conv1d_update_" #TN "_" #WN)]] kernel void                  \
  causal_conv1d_update<T, W>(device const T *, device const W *, device const W *,          \
                             device T *, device const int *, device const int *,            \
                             device T *, constant CausalConv1dParams &, uint2);

#define CC1D_INST_T(T, TN)                                                                 \
  template [[host_name("causal_conv1d_final_states_" #TN)]] kernel void                    \
  causal_conv1d_final_states<T>(device const T *, device const T *, device T *,             \
                                constant CausalConv1dParams &, uint3);                      \
  CC1D_INST_TW(T, TN, float, f32)                                                          \
  CC1D_INST_TW(T, TN, half, f16)                                                           \
  CC1D_INST_TW(T, TN, bfloat, bf16)

CC1D_INST_T(float, f32)
CC1D_INST_T(half, f16)
CC1D_INST_T(bfloat, bf16)
