// Metal (MPS) host side of causal-conv1d.
//
// Implements the same three ops as the CUDA extension (causal_conv1d_fwd,
// causal_conv1d_bwd, causal_conv1d_update) with the same argument
// conventions, so the upstream Python interface runs unchanged on MPS tensors.
// Kernels are encoded on torch's current MPS stream, so they are ordered with
// the rest of the model's work and need no extra synchronisation.
//
// Compiled with manual reference counting (no ARC), like the other Hub Metal
// kernels.

#include <torch/torch.h>

#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSStream.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include "torch_binding.h"

#if defined(EMBEDDED_METALLIB_HEADER)
// kernel-builder: the compiled metallib is embedded in the shared library.
#include EMBEDDED_METALLIB_HEADER
#elif defined(CC1D_DEV_SOURCE)
// Local development build (dev/build_local.py): the shader source is embedded
// as a string and compiled at runtime, which needs no Metal toolchain.
#include "cc1d_metal_source.h"
#endif

namespace {

// Must match CausalConv1dParams in causal_conv1d.metal field for field.
struct CausalConv1dParams {
  int64_t batch;
  int64_t dim;
  int64_t seqlen;
  int64_t width;

  int64_t x_batch_stride, x_c_stride, x_l_stride;
  int64_t w_c_stride, w_width_stride;
  int64_t out_batch_stride, out_c_stride, out_l_stride;

  int64_t init_batch_stride, init_c_stride, init_l_stride;
  int64_t final_batch_stride, final_c_stride, final_l_stride;

  int64_t dout_batch_stride, dout_c_stride, dout_l_stride;
  int64_t dx_batch_stride, dx_c_stride, dx_l_stride;
  int64_t dw_c_stride, dw_width_stride;
  int64_t dfinal_batch_stride, dfinal_c_stride, dfinal_l_stride;
  int64_t dinit_batch_stride, dinit_c_stride, dinit_l_stride;

  int64_t state_batch_stride, state_c_stride, state_l_stride;
  int64_t state_len;

  int64_t num_chunks;
};

constexpr int kMaxWidth = 8;
constexpr NSUInteger kThreads = 256;
constexpr int64_t kBwdChunk = 64;  // must match CC1D_BWD_CHUNK in causal_conv1d.metal

// Function constant indices, see causal_conv1d.metal.
struct Spec {
  int width = 4;
  bool silu = false;
  bool has_bias = false;
  bool has_seq_idx = false;
  bool has_initial_states = false;
  bool channel_last = false;
  bool circular = false;
  bool has_state_indices = false;
  bool has_dfinal_states = false;

  std::string key() const {
    std::string k = std::to_string(width);
    for (bool b : {silu, has_bias, has_seq_idx, has_initial_states, channel_last, circular,
                   has_state_indices, has_dfinal_states}) {
      k += b ? '1' : '0';
    }
    return k;
  }
};

id<MTLDevice> mtl_device() { return at::mps::MPSDevice::getInstance()->device(); }

id<MTLLibrary> library() {
  static id<MTLLibrary> lib = nil;
  static std::once_flag once;
  std::call_once(once, [] {
    NSError *error = nil;
#if defined(EMBEDDED_METALLIB_HEADER)
    lib = EMBEDDED_METALLIB_NAMESPACE::createLibrary(mtl_device(), &error);
#else
    const char *path = std::getenv("CAUSAL_CONV1D_METALLIB");
    if (path != nullptr) {
      NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
      lib = [mtl_device() newLibraryWithURL:url error:&error];
    }
#if defined(CC1D_DEV_SOURCE)
    else {
      MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
      opts.languageVersion = MTLLanguageVersion3_1;  // bfloat
      opts.mathMode = MTLMathModeSafe;
      NSString *src = [NSString stringWithUTF8String:cc1d_metal_source];
      lib = [mtl_device() newLibraryWithSource:src options:opts error:&error];
      [opts release];
    }
#endif
#endif
    if (lib == nil) {
      NSLog(@"causal_conv1d: could not load the Metal library: %@", error);
    }
  });
  TORCH_CHECK(lib != nil, "causal_conv1d: Metal library unavailable (see log)");
  return lib;
}

id<MTLComputePipelineState> pipeline(const std::string &name, const Spec &s) {
  static std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  static std::mutex mu;
  const std::string key = name + "/" + s.key();
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
  int width = s.width;
  bool flags[8] = {s.silu,         s.has_bias, s.has_seq_idx,       s.has_initial_states,
                   s.channel_last, s.circular, s.has_state_indices, s.has_dfinal_states};
  [cv setConstantValue:&width type:MTLDataTypeInt atIndex:0];
  for (int i = 0; i < 8; ++i) {
    [cv setConstantValue:&flags[i] type:MTLDataTypeBool atIndex:i + 1];
  }
  NSError *error = nil;
  id<MTLFunction> fn = [library() newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]
                                       constantValues:cv
                                                error:&error];
  [cv release];
  TORCH_CHECK(fn != nil, "causal_conv1d: no Metal function ", name, ": ",
              error ? error.localizedDescription.UTF8String : "");
  id<MTLComputePipelineState> pso = [mtl_device() newComputePipelineStateWithFunction:fn
                                                                                error:&error];
  [fn release];
  TORCH_CHECK(pso != nil, "causal_conv1d: pipeline for ", name, " failed: ",
              error ? error.localizedDescription.UTF8String : "");
  cache[key] = pso;
  return pso;
}

const char *dtype_tag(at::ScalarType t) {
  switch (t) {
    case at::kFloat: return "f32";
    case at::kHalf: return "f16";
    case at::kBFloat16: return "bf16";
    default: TORCH_CHECK(false, "causal_conv1d: unsupported dtype ", t);
  }
  return "";
}

bool is_float_type(at::ScalarType t) {
  return t == at::kFloat || t == at::kHalf || t == at::kBFloat16;
}

std::string kname(const char *base, const at::Tensor &x, const at::Tensor &w) {
  return std::string(base) + "_" + dtype_tag(x.scalar_type()) + "_" + dtype_tag(w.scalar_type());
}

id<MTLBuffer> buf(const at::Tensor &t) {
  return __builtin_bit_cast(id<MTLBuffer>, t.storage().data());
}

NSUInteger off(const at::Tensor &t) {
  return static_cast<NSUInteger>(t.storage_offset() * t.element_size());
}

// Binds `t` at `index`, or `fallback` when the optional input is absent (the
// shader never reads it then, but every buffer slot gets a valid binding).
// Not called `bind`: a std::optional argument would pull in std::bind through ADL,
// which matches an int index better and silently binds nothing.
void bind_tensor(id<MTLComputeCommandEncoder> enc, const std::optional<at::Tensor> &t,
                 const at::Tensor &fallback, NSUInteger index) {
  const at::Tensor &u = t.has_value() ? *t : fallback;
  [enc setBuffer:buf(u) offset:off(u) atIndex:index];
}

void bind_tensor(id<MTLComputeCommandEncoder> enc, const at::Tensor &t, NSUInteger index) {
  [enc setBuffer:buf(t) offset:off(t) atIndex:index];
}

// The shader computes offsets within one batch entry in 32 bits.
void check_span(const at::Tensor &t, const char *name) {
  int64_t last = 0;
  for (int64_t d = 1; d < t.dim(); ++d) last += std::max<int64_t>(t.size(d) - 1, 0) * t.stride(d);
  TORCH_CHECK(last < (int64_t(1) << 32) && t.size(1) <= INT32_MAX && t.size(-1) <= INT32_MAX,
              "causal_conv1d: ", name, " is too large (one batch entry must span fewer than 2^32 elements)");
}

// Called inside the stream's queue: must not throw.
void dispatch_3d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, int64_t nx,
                 int64_t ny, int64_t nz) {
  if (nx <= 0 || ny <= 0 || nz <= 0) return;
  const NSUInteger n = std::min<NSUInteger>(kThreads, pso.maxTotalThreadsPerThreadgroup);
  const NSUInteger tx = std::min<NSUInteger>(n, nx);
  const NSUInteger ty = std::min<NSUInteger>(n / tx, ny);
  const NSUInteger tz = std::min<NSUInteger>(n / (tx * ty), nz);
  [enc dispatchThreads:MTLSizeMake((NSUInteger)nx, (NSUInteger)ny, (NSUInteger)nz)
      threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

// One thread per (batch, dim, seqlen) element; must match grid_bcl in the shader.
void dispatch_bcl(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, const Spec &s,
                  int64_t batch, int64_t dim, int64_t seqlen) {
  if (s.channel_last) {
    dispatch_3d(enc, pso, dim, seqlen, batch);
  } else {
    dispatch_3d(enc, pso, seqlen, dim, batch);
  }
}

void check_mps(const at::Tensor &t, const char *name) {
  TORCH_CHECK(t.device().is_mps(), "causal_conv1d: ", name, " must be on the mps device");
}

void check_shape(const at::Tensor &t, at::IntArrayRef shape, const char *name) {
  TORCH_CHECK(t.sizes() == shape, "causal_conv1d: ", name, " must have shape ", shape, ", got ",
              t.sizes());
}

void check_common(const at::Tensor &x, const at::Tensor &weight,
                  const std::optional<at::Tensor> &bias, int64_t width) {
  check_mps(x, "x");
  check_mps(weight, "weight");
  TORCH_CHECK(is_float_type(x.scalar_type()), "causal_conv1d: x must be fp32, fp16 or bf16");
  TORCH_CHECK(is_float_type(weight.scalar_type()),
              "causal_conv1d: weight must be fp32, fp16 or bf16");
  TORCH_CHECK(width >= 2 && width <= kMaxWidth, "causal_conv1d only supports width between 2 and ",
              kMaxWidth);
  if (bias.has_value()) {
    check_mps(*bias, "bias");
    TORCH_CHECK(bias->scalar_type() == weight.scalar_type(),
                "causal_conv1d: bias must have the dtype of weight");
    check_shape(*bias, {weight.size(0)}, "bias");
    TORCH_CHECK(bias->stride(-1) == 1, "causal_conv1d: bias must be contiguous");
  }
}

void set_x_out(CausalConv1dParams &p, const at::Tensor &x, const at::Tensor &weight,
               const at::Tensor &out) {
  p.batch = x.size(0);
  p.dim = x.size(1);
  p.seqlen = x.size(2);
  p.width = weight.size(-1);
  p.x_batch_stride = x.stride(0);
  p.x_c_stride = x.stride(1);
  p.x_l_stride = x.stride(2);
  p.w_c_stride = weight.stride(0);
  p.w_width_stride = weight.stride(1);
  p.out_batch_stride = out.stride(0);
  p.out_c_stride = out.stride(1);
  p.out_l_stride = out.stride(2);
}

bool channel_last(const at::Tensor &x) { return x.stride(1) == 1 && x.stride(2) > 1; }

}  // namespace

void causal_conv1d_fwd(const at::Tensor &x, const at::Tensor &weight,
                       const std::optional<at::Tensor> &bias_,
                       const std::optional<at::Tensor> &seq_idx_,
                       const std::optional<at::Tensor> &initial_states_, at::Tensor &out,
                       const std::optional<at::Tensor> &final_states_out_,
                       bool silu_activation) {
  const int64_t batch = x.size(0), dim = x.size(1), seqlen = x.size(2);
  const int64_t width = weight.size(-1);
  check_common(x, weight, bias_, width);
  check_shape(x, {batch, dim, seqlen}, "x");
  check_shape(weight, {dim, width}, "weight");
  check_mps(out, "out");
  check_shape(out, {batch, dim, seqlen}, "out");
  TORCH_CHECK(out.scalar_type() == x.scalar_type(), "causal_conv1d: out must have the dtype of x");

  CausalConv1dParams p{};
  set_x_out(p, x, weight, out);

  Spec s;
  s.width = static_cast<int>(width);
  s.silu = silu_activation;
  s.has_bias = bias_.has_value();
  s.channel_last = channel_last(x);

  if (seq_idx_.has_value()) {
    const at::Tensor &seq_idx = *seq_idx_;
    check_mps(seq_idx, "seq_idx");
    TORCH_CHECK(seq_idx.scalar_type() == at::kInt, "causal_conv1d: seq_idx must be int32");
    TORCH_CHECK(seq_idx.is_contiguous(), "causal_conv1d: seq_idx must be contiguous");
    check_shape(seq_idx, {batch, seqlen}, "seq_idx");
    s.has_seq_idx = true;
  }
  if (initial_states_.has_value()) {
    const at::Tensor &init = *initial_states_;
    check_mps(init, "initial_states");
    TORCH_CHECK(init.scalar_type() == x.scalar_type(),
                "causal_conv1d: initial_states must have the dtype of x");
    check_shape(init, {batch, dim, width - 1}, "initial_states");
    p.init_batch_stride = init.stride(0);
    p.init_c_stride = init.stride(1);
    p.init_l_stride = init.stride(2);
    s.has_initial_states = true;
  }
  if (final_states_out_.has_value()) {
    const at::Tensor &fs = *final_states_out_;
    check_mps(fs, "final_states_out");
    TORCH_CHECK(fs.scalar_type() == x.scalar_type(),
                "causal_conv1d: final_states_out must have the dtype of x");
    check_shape(fs, {batch, dim, width - 1}, "final_states_out");
    p.final_batch_stride = fs.stride(0);
    p.final_c_stride = fs.stride(1);
    p.final_l_stride = fs.stride(2);
  }

  // Pipelines are built (and may throw) before entering the stream's queue.
  check_span(x, "x");
  check_span(out, "out");
  if (initial_states_.has_value()) check_span(*initial_states_, "initial_states");
  if (final_states_out_.has_value()) check_span(*final_states_out_, "final_states_out");
  id<MTLComputePipelineState> pso = pipeline(kname("causal_conv1d_fwd", x, weight), s);
  id<MTLComputePipelineState> fpso =
      final_states_out_.has_value()
          ? pipeline(std::string("causal_conv1d_final_states_") + dtype_tag(x.scalar_type()), s)
          : nil;
  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  dispatch_sync(stream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      bind_tensor(enc, x, 0);
      bind_tensor(enc, weight, 1);
      bind_tensor(enc, bias_, weight, 2);
      bind_tensor(enc, seq_idx_, x, 3);
      bind_tensor(enc, initial_states_, x, 4);
      bind_tensor(enc, out, 5);
      [enc setBytes:&p length:sizeof(p) atIndex:6];
      dispatch_bcl(enc, pso, s, batch, dim, seqlen);

      if (final_states_out_.has_value()) {
        [enc setComputePipelineState:fpso];
        bind_tensor(enc, x, 0);
        bind_tensor(enc, initial_states_, x, 4);
        bind_tensor(enc, *final_states_out_, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        dispatch_3d(enc, fpso, width - 1, dim, batch);
      }
    }
  });
}

void causal_conv1d_bwd(const at::Tensor &x, const at::Tensor &weight,
                       const std::optional<at::Tensor> &bias_, at::Tensor &dout_in,
                       const std::optional<at::Tensor> &seq_idx_,
                       const std::optional<at::Tensor> &initial_states_,
                       const std::optional<at::Tensor> &dfinal_states_, at::Tensor &dx,
                       at::Tensor &dweight, const std::optional<at::Tensor> &dbias_,
                       const std::optional<at::Tensor> &dinitial_states_,
                       bool silu_activation) {
  const int64_t batch = x.size(0), dim = x.size(1), seqlen = x.size(2);
  const int64_t width = weight.size(-1);
  check_common(x, weight, bias_, width);
  TORCH_CHECK(bias_.has_value() == dbias_.has_value(),
              "causal_conv1d: pass dbias exactly when bias is given");
  check_shape(x, {batch, dim, seqlen}, "x");
  check_shape(weight, {dim, width}, "weight");
  check_mps(dout_in, "dout");
  check_shape(dout_in, {batch, dim, seqlen}, "dout");
  TORCH_CHECK(dout_in.scalar_type() == x.scalar_type(), "causal_conv1d: dout must have the dtype of x");
  check_mps(dx, "dx");
  check_shape(dx, {batch, dim, seqlen}, "dx");
  TORCH_CHECK(dx.scalar_type() == x.scalar_type(), "causal_conv1d: dx must have the dtype of x");
  check_mps(dweight, "dweight");
  check_shape(dweight, {dim, width}, "dweight");
  TORCH_CHECK(dweight.scalar_type() == at::kFloat, "causal_conv1d: dweight must be fp32");
  if (dbias_.has_value()) {
    check_mps(*dbias_, "dbias");
    check_shape(*dbias_, {dim}, "dbias");
    TORCH_CHECK(dbias_->scalar_type() == at::kFloat, "causal_conv1d: dbias must be fp32");
    TORCH_CHECK(dbias_->stride(0) == 1, "causal_conv1d: dbias must be contiguous");
  }

  // The dx/dinit kernels must not read dout while writing dx in place.
  const at::Tensor dout = dout_in;
  TORCH_CHECK(!dx.is_alias_of(dout), "causal_conv1d: dx must not alias dout");

  CausalConv1dParams p{};
  set_x_out(p, x, weight, dout);
  p.dout_batch_stride = dout.stride(0);
  p.dout_c_stride = dout.stride(1);
  p.dout_l_stride = dout.stride(2);
  p.dx_batch_stride = dx.stride(0);
  p.dx_c_stride = dx.stride(1);
  p.dx_l_stride = dx.stride(2);
  p.dw_c_stride = dweight.stride(0);
  p.dw_width_stride = dweight.stride(1);

  Spec s;
  s.width = static_cast<int>(width);
  s.silu = silu_activation;
  s.has_bias = bias_.has_value();
  s.channel_last = channel_last(x);

  if (seq_idx_.has_value()) {
    const at::Tensor &seq_idx = *seq_idx_;
    check_mps(seq_idx, "seq_idx");
    TORCH_CHECK(seq_idx.scalar_type() == at::kInt, "causal_conv1d: seq_idx must be int32");
    TORCH_CHECK(seq_idx.is_contiguous(), "causal_conv1d: seq_idx must be contiguous");
    check_shape(seq_idx, {batch, seqlen}, "seq_idx");
    s.has_seq_idx = true;
  }
  if (initial_states_.has_value()) {
    const at::Tensor &init = *initial_states_;
    check_mps(init, "initial_states");
    TORCH_CHECK(init.scalar_type() == x.scalar_type(),
                "causal_conv1d: initial_states must have the dtype of x");
    check_shape(init, {batch, dim, width - 1}, "initial_states");
    p.init_batch_stride = init.stride(0);
    p.init_c_stride = init.stride(1);
    p.init_l_stride = init.stride(2);
    s.has_initial_states = true;
  }
  if (dfinal_states_.has_value()) {
    const at::Tensor &df = *dfinal_states_;
    check_mps(df, "dfinal_states");
    TORCH_CHECK(df.scalar_type() == x.scalar_type(),
                "causal_conv1d: dfinal_states must have the dtype of x");
    check_shape(df, {batch, dim, width - 1}, "dfinal_states");
    p.dfinal_batch_stride = df.stride(0);
    p.dfinal_c_stride = df.stride(1);
    p.dfinal_l_stride = df.stride(2);
    s.has_dfinal_states = true;
  }
  if (dinitial_states_.has_value()) {
    const at::Tensor &di = *dinitial_states_;
    TORCH_CHECK(initial_states_.has_value(),
                "causal_conv1d: dinitial_states needs initial_states");
    check_mps(di, "dinitial_states");
    TORCH_CHECK(di.scalar_type() == x.scalar_type(),
                "causal_conv1d: dinitial_states must have the dtype of x");
    check_shape(di, {batch, dim, width - 1}, "dinitial_states");
    p.dinit_batch_stride = di.stride(0);
    p.dinit_c_stride = di.stride(1);
    p.dinit_l_stride = di.stride(2);
  }

  check_span(x, "x");
  check_span(dout, "dout");
  check_span(dx, "dx");
  if (initial_states_.has_value()) check_span(*initial_states_, "initial_states");
  if (dfinal_states_.has_value()) check_span(*dfinal_states_, "dfinal_states");
  if (dinitial_states_.has_value()) check_span(*dinitial_states_, "dinitial_states");
  id<MTLComputePipelineState> pso = pipeline(kname("causal_conv1d_bwd_dx", x, weight), s);
  id<MTLComputePipelineState> ipso =
      dinitial_states_.has_value() ? pipeline(kname("causal_conv1d_bwd_dinit", x, weight), s)
                                   : nil;
  id<MTLComputePipelineState> rpso = pipeline("causal_conv1d_bwd_reduce", s);

  // Per-chunk partial sums of dweight / dbias, freed (back to the MPS allocator,
  // which keeps stream order) once the work is encoded.
  p.num_chunks = (seqlen + kBwdChunk - 1) / kBwdChunk;
  const at::Tensor partial =
      at::empty({batch * p.num_chunks, width + 1, dim}, dweight.options().dtype(at::kFloat));
  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  dispatch_sync(stream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();

      // dx and the dweight / dbias partial sums, one thread per chunk
      [enc setComputePipelineState:pso];
      bind_tensor(enc, x, 0);
      bind_tensor(enc, weight, 1);
      bind_tensor(enc, bias_, weight, 2);
      bind_tensor(enc, seq_idx_, x, 3);
      bind_tensor(enc, initial_states_, x, 4);
      bind_tensor(enc, dout, 5);
      bind_tensor(enc, dfinal_states_, x, 6);
      bind_tensor(enc, dx, 7);
      [enc setBytes:&p length:sizeof(p) atIndex:8];
      bind_tensor(enc, partial, 9);
      dispatch_bcl(enc, pso, s, batch, dim, p.num_chunks);

      // dinitial_states
      if (dinitial_states_.has_value()) {
        [enc setComputePipelineState:ipso];
        bind_tensor(enc, x, 0);
        bind_tensor(enc, weight, 1);
        bind_tensor(enc, bias_, weight, 2);
        bind_tensor(enc, seq_idx_, x, 3);
        bind_tensor(enc, initial_states_, x, 4);
        bind_tensor(enc, dout, 5);
        bind_tensor(enc, dfinal_states_, x, 6);
        bind_tensor(enc, *dinitial_states_, 7);
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        dispatch_3d(enc, ipso, width - 1, dim, batch);
      }

      // dweight / dbias from the partial sums the dx kernel wrote.
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [enc setComputePipelineState:rpso];
      bind_tensor(enc, partial, 0);
      bind_tensor(enc, dweight, 1);
      bind_tensor(enc, dbias_, dweight, 2);
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      dispatch_3d(enc, rpso, dim, width + (dbias_.has_value() ? 1 : 0), 1);
    }
  });
}

void causal_conv1d_update(const at::Tensor &x, const at::Tensor &conv_state,
                          const at::Tensor &weight, const std::optional<at::Tensor> &bias_,
                          at::Tensor &out, bool silu_activation,
                          const std::optional<at::Tensor> &cache_seqlens_,
                          const std::optional<at::Tensor> &conv_state_indices_) {
  const int64_t batch = x.size(0), dim = x.size(1), seqlen = x.size(2);
  const int64_t width = weight.size(-1);
  check_common(x, weight, bias_, width);
  check_shape(x, {batch, dim, seqlen}, "x");
  check_shape(weight, {dim, width}, "weight");
  check_mps(conv_state, "conv_state");
  TORCH_CHECK(conv_state.scalar_type() == x.scalar_type(),
              "causal_conv1d: conv_state must have the dtype of x");
  const int64_t state_len = conv_state.size(2);
  TORCH_CHECK(state_len >= width - 1, "causal_conv1d: conv_state is shorter than width - 1");
  check_mps(out, "out");
  check_shape(out, {batch, dim, seqlen}, "out");
  TORCH_CHECK(out.scalar_type() == x.scalar_type(), "causal_conv1d: out must have the dtype of x");

  CausalConv1dParams p{};
  set_x_out(p, x, weight, out);
  p.state_batch_stride = conv_state.stride(0);
  p.state_c_stride = conv_state.stride(1);
  p.state_l_stride = conv_state.stride(2);
  p.state_len = state_len;

  Spec s;
  s.width = static_cast<int>(width);
  s.silu = silu_activation;
  s.has_bias = bias_.has_value();

  if (conv_state_indices_.has_value()) {
    const at::Tensor &idx = *conv_state_indices_;
    check_mps(idx, "conv_state_indices");
    TORCH_CHECK(idx.scalar_type() == at::kInt, "causal_conv1d: conv_state_indices must be int32");
    TORCH_CHECK(idx.stride(0) == 1, "causal_conv1d: conv_state_indices must be contiguous");
    check_shape(idx, {batch}, "conv_state_indices");
    check_shape(conv_state, {conv_state.size(0), dim, state_len}, "conv_state");
    s.has_state_indices = true;
  } else {
    check_shape(conv_state, {batch, dim, state_len}, "conv_state");
  }
  if (cache_seqlens_.has_value()) {
    const at::Tensor &cs = *cache_seqlens_;
    check_mps(cs, "cache_seqlens");
    TORCH_CHECK(cs.scalar_type() == at::kInt, "causal_conv1d: cache_seqlens must be int32");
    TORCH_CHECK(cs.stride(-1) == 1, "causal_conv1d: cache_seqlens must be contiguous");
    check_shape(cs, {batch}, "cache_seqlens");
    s.circular = true;
  }

  id<MTLComputePipelineState> pso = pipeline(kname("causal_conv1d_update", x, weight), s);
  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  dispatch_sync(stream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      bind_tensor(enc, x, 0);
      bind_tensor(enc, weight, 1);
      bind_tensor(enc, bias_, weight, 2);
      bind_tensor(enc, conv_state, 3);
      bind_tensor(enc, cache_seqlens_, x, 4);
      bind_tensor(enc, conv_state_indices_, x, 5);
      bind_tensor(enc, out, 6);
      [enc setBytes:&p length:sizeof(p) atIndex:7];
      if (batch > 0 && dim > 0) {
        NSUInteger tg = std::min<NSUInteger>(64, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake((NSUInteger)dim, (NSUInteger)batch, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
      }
    }
  });
}
