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

// dx: one thread per input element. Output position lo = l + (width-1) - j
// reads x[l] through tap j.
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
                                 uint3 g [[thread_position_in_grid]]) {
  int b, c, l;
  grid_bcl(g, b, c, l);
  int sid = kHasSeqIdx ? seq_idx[b * p.seqlen + l] : 0;
  float acc = 0.0f;
  for (int j = 0; j < kWidth; ++j) {
    long lo = l + (kWidth - 1) - j;
    if (lo >= p.seqlen) continue;
    if (kHasSeqIdx && seq_idx[b * p.seqlen + lo] != sid) continue;
    float wv = float(weight[at_cl(c, j, p.w_c_stride, p.w_width_stride)]);
    acc += wv * grad_pre_at(x, weight, bias, seq_idx, init, dout, p, b, c, lo);
  }
  if (kHasDFinalStates) {
    long k = l - (p.seqlen - (kWidth - 1));
    if (k >= 0) {
      acc += float(dfinal[b * p.dfinal_batch_stride + c * p.dfinal_c_stride + k * p.dfinal_l_stride]);
    }
  }
  dx[b * p.dx_batch_stride + c * p.dx_c_stride + l * p.dx_l_stride] = T(acc);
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

// dweight / dbias: one threadgroup per channel reduces over (batch, seqlen).
// Deterministic: fixed per-thread order, then a fixed tree reduction. Adds
// into dweight/dbias (fp32), like the CUDA kernel.
#define CC1D_DW_THREADS 256
template <typename T, typename W>
kernel void causal_conv1d_bwd_dweight(device const T *x [[buffer(0)]],
                                      device const W *weight [[buffer(1)]],
                                      device const W *bias [[buffer(2)]],
                                      device const int *seq_idx [[buffer(3)]],
                                      device const T *init [[buffer(4)]],
                                      device const T *dout [[buffer(5)]],
                                      device float *dweight [[buffer(6)]],
                                      device float *dbias [[buffer(7)]],
                                      constant CausalConv1dParams &p [[buffer(8)]],
                                      uint c_u [[threadgroup_position_in_grid]],
                                      uint tid [[thread_position_in_threadgroup]],
                                      uint ntg [[threads_per_threadgroup]],
                                      uint simd_lane [[thread_index_in_simdgroup]],
                                      uint simd_id [[simdgroup_index_in_threadgroup]],
                                      uint nsimd [[simdgroups_per_threadgroup]]) {
  threadgroup float partial[CC1D_MAX_WIDTH + 1][32];
  long c = long(c_u);
  float dw[CC1D_MAX_WIDTH];
  for (int j = 0; j < CC1D_MAX_WIDTH; ++j) dw[j] = 0.0f;
  float db = 0.0f;
  long total = p.batch * p.seqlen;
  for (long i = long(tid); i < total; i += long(ntg)) {
    long b = i / p.seqlen;
    long l = i % p.seqlen;
    float g = grad_pre_at(x, weight, bias, seq_idx, init, dout, p, b, c, l);
    db += g;
    int sid = kHasSeqIdx ? seq_idx[b * p.seqlen + l] : 0;
    for (int j = 0; j < kWidth; ++j) {
      long pos = l - (kWidth - 1) + j;
      if (kHasSeqIdx && seq_at(seq_idx, p, b, pos) != sid) continue;
      dw[j] += g * x_at(x, init, p, b, c, pos);
    }
  }
  // simdgroup reduce, then across simdgroups through threadgroup memory.
  for (int j = 0; j < kWidth; ++j) {
    float v = simd_sum(dw[j]);
    if (simd_lane == 0) partial[j][simd_id] = v;
  }
  float vb = simd_sum(db);
  if (simd_lane == 0) partial[CC1D_MAX_WIDTH][simd_id] = vb;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    for (int j = 0; j < kWidth; ++j) {
      float s = 0.0f;
      for (uint k = 0; k < nsimd; ++k) s += partial[j][k];
      dweight[c * p.dw_c_stride + j * p.dw_width_stride] += s;
    }
    if (kHasBias) {
      float s = 0.0f;
      for (uint k = 0; k < nsimd; ++k) s += partial[CC1D_MAX_WIDTH][k];
      dbias[c] += s;
    }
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
                             uint3);                                                        \
  template [[host_name("causal_conv1d_bwd_dinit_" #TN "_" #WN)]] kernel void               \
  causal_conv1d_bwd_dinit<T, W>(device const T *, device const W *, device const W *,       \
                                device const int *, device const T *, device const T *,     \
                                device const T *, device T *,                               \
                                constant CausalConv1dParams &, uint3);                      \
  template [[host_name("causal_conv1d_bwd_dweight_" #TN "_" #WN)]] kernel void             \
  causal_conv1d_bwd_dweight<T, W>(device const T *, device const W *, device const W *,     \
                                  device const int *, device const T *, device const T *,   \
                                  device float *, device float *,                           \
                                  constant CausalConv1dParams &, uint, uint, uint, uint,    \
                                  uint, uint);                                              \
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
