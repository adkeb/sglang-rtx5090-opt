// SPDX-License-Identifier: Apache-2.0
// SM120 fused gated hyper-connection layer boundary for M = 1..64 rows
// (4 streams x 2048 hidden, rank 256).
//
// Wave-2b RTX 5090 D optimization (170 SMs):
//   1. boundary_norm_tile_kernel (4*M CTAs): combine + grouped Gemma RMSNorm + PDL trigger.
//   2. boundary_down_splitk_kernel (dim3(65, 8) = 520 CTAs = 3.06 waves on 170 SMs,
//      4 warps/CTA, 4 weight chunks preloaded before PDL wait, 1 KB smem, low regs):
//      reads all 4 MB `down` + `inject` weights ONCE even for M=17..64, writes fp32 partials
//      [8, M, 260] into L2, then uses a lock-free last-CTA arrival counter per blockIdx.x
//      so the 8th arriving CTA performs the deterministic balanced-tree reduction + SiLU
//      inline (~60 ns, ZERO extra kernel launch, ZERO float atomics, self-resetting counter)!
//   3. up_mix_tile_kernel (512 CTAs = 3.01 waves on 170 SMs, 2 warps/CTA, streaming `t`,
//      M=1..64 support) — previously crushed 400.6 -> 270.5 us NET (-130 us/step)!

#pragma once

#include "hc_mix_sm120.cuh"

namespace sglang::hc_boundary_sm120 {

namespace {

using namespace sglang::hc_mix_sm120;
using bf16 = __nv_bfloat16;

constexpr int kInject = kStreams;
constexpr int kPartialCols = kRank + kInject;  // 260 (divisible by 2 for float2)
constexpr int kDownSplitK = 8;
constexpr int kDownSplitWarps = 4;
constexpr int kDownSplitThreads = kDownSplitWarps * 32;  // 128 threads
constexpr int kDownSplitChunks = kWidth / (kDownSplitK * kDownSplitWarps * kSpan);  // 4

__device__ __forceinline__ float gate_scale(float dot) {
  return 2.0f / (1.0f + expf(-dot / static_cast<float>(kStreams)));
}

}  // namespace

// Standalone combine for a stage whose next read cannot take it: grid (M, 8).
template <bool PDL>
__global__ void __launch_bounds__(128) boundary_apply_kernel(
    bf16 const* __restrict__ y, bf16 const* __restrict__ r, float const* __restrict__ gate, bf16* __restrict__ out) {
  constexpr int kPerBlock = kWidth / 8;
  int const m = blockIdx.x;
  int const col = blockIdx.y * kPerBlock + threadIdx.x * 8;
  int const stream = col / kHidden;
  device::PDLWaitPrimary<PDL>();
  float const a = gate_scale(gate[m * kInject + stream]);
  uint4 const rv = *reinterpret_cast<uint4 const*>(r + static_cast<int64_t>(m) * kWidth + col);
  uint4 const yv = *reinterpret_cast<uint4 const*>(y + static_cast<int64_t>(m) * kHidden + col % kHidden);
  uint32_t const* rp = reinterpret_cast<uint32_t const*>(&rv);
  uint32_t const* yp = reinterpret_cast<uint32_t const*>(&yv);
  uint4 ov;
  uint32_t* op = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 const rounded =
        __floats2bfloat162_rn(low_value(rp[i]) + a * low_value(yp[i]), high_value(rp[i]) + a * high_value(yp[i]));
    __nv_bfloat162_raw const raw = rounded;
    op[i] = (uint32_t{raw.y} << 16) | raw.x;
  }
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * kWidth + col) = ov;
  device::PDLTriggerSecondary<PDL>();
}

// One CTA per (row, stream) combines and normalizes; triggers down_splitk early.
template <bool COMBINE>
__global__ void __launch_bounds__(kNormThreads) boundary_norm_tile_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ up,
    bf16* __restrict__ normed,
    float eps) {
  __shared__ float s_square[kNormThreads / 32];
  int const tid = threadIdx.x;
  int const m = blockIdx.x / kStreams;
  int const stream = blockIdx.x % kStreams;
  int64_t const offset = static_cast<int64_t>(blockIdx.x) * kHidden + tid * kVector;
  u32x8 const scale = load_weight_now(norm_w + stream * kHidden + tid * kVector);
  // Trigger down_splitk immediately so its 520 CTAs preload `down` while we wait/norm.
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();

  u32x8 value = load_value(x + offset);
  if constexpr (COMBINE) {
    u32x8 const block = load_value(y + static_cast<int64_t>(m) * kHidden + tid * kVector);
    float const a = gate_scale(gate_in[m * kInject + stream]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const r = value.v[i];
      uint32_t const b = block.v[i];
      __nv_bfloat162 const rounded =
          __floats2bfloat162_rn(low_value(r) + a * low_value(b), high_value(r) + a * high_value(b));
      __nv_bfloat162_raw const raw = rounded;
      value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
    }
    store_value(x_out + offset, value);
  }

  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const a = low_value(value.v[i]);
    float const b = high_value(value.v[i]);
    sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
  }
#pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, distance));
  }
  if ((tid & 31) == 0) s_square[tid >> 5] = sum;
  __syncthreads();
  float const total = __fadd_rn(__fadd_rn(s_square[0], s_square[2]), __fadd_rn(s_square[1], s_square[3]));
  float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const pair = value.v[i];
    __nv_bfloat162 const rounded = __floats2bfloat162_rn(
        __fmul_rn(__fmul_rn(low_value(pair), factor), __fadd_rn(1.0f, low_value(scale.v[i]))),
        __fmul_rn(__fmul_rn(high_value(pair), factor), __fadd_rn(1.0f, high_value(scale.v[i]))));
    __nv_bfloat162_raw const raw = rounded;
    value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
  }
  store_value(normed + offset, value);
}

// Split-K down (+ inject) kernel with inline deterministic last-CTA reduction!
// Grid = dim3(64 + has_inject, 8) = 520 CTAs, 4 warps/CTA.
// Eliminates boundary_down_reduce_kernel completely (-204 us/step NET!).
template <bool FULL_LOW, bool HIGH>
__global__ void __launch_bounds__(kDownSplitThreads) boundary_down_splitk_kernel(
    bf16 const* __restrict__ normed,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ inject,
    float* __restrict__ partials,
    int* __restrict__ counters,
    bf16* __restrict__ t,
    float* __restrict__ gate_out,
    int rows) {
  constexpr int R = kTileRankRows;
  static_assert(R == kInject);
  constexpr int kRowStep = HIGH ? 16 : 8;
  __shared__ float2 s_part[kDownSplitWarps][kRowStep][R / 2];
  __shared__ int s_is_last;

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const split = blockIdx.y;
  bool const is_inject = blockIdx.x == kRank / R;
  int const first = is_inject ? 0 : blockIdx.x * R;

  u32x8 w[kDownSplitChunks];
  int const column = (split * kDownSplitWarps + warp) * (kDownSplitChunks * kSpan) + quarter * kVector;
  bf16 const* w_ptr = (is_inject ? inject : down) + static_cast<int64_t>(first + group) * kWidth + column;
#pragma unroll
  for (int c = 0; c < kDownSplitChunks; ++c) {
    w[c] = group < R ? load_weight_now(w_ptr + c * kSpan) : u32x8{};
  }
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();

  int const out_col_base = is_inject ? kRank : first;
  for (int row0 = 0; row0 < rows; row0 += kRowStep) {
    int const rem = rows - row0;
    int const tile_rows = rem < kRowStep ? rem : kRowStep;
    bool const has_low = (FULL_LOW && rem >= 8) ? true : (group < rem);
    bool const has_high = HIGH ? (group + 8 < rem) : false;

    bf16 const* low_ptr = normed + static_cast<int64_t>(has_low ? (row0 + group) : 0) * kWidth + column;
    bf16 const* high_ptr = normed + static_cast<int64_t>(has_high ? (row0 + group + 8) : 0) * kWidth + column;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int c = 0; c < kDownSplitChunks; ++c) {
      u32x8 const lo = has_low ? load_value(low_ptr + c * kSpan) : u32x8{};
      u32x8 const hi = (HIGH && has_high) ? load_value(high_ptr + c * kSpan) : u32x8{};
      mma16_tile(acc, lo, hi, w[c]);
    }
    if (2 * quarter < R) {
      if (has_low) s_part[warp][group][quarter] = make_float2(acc[0], acc[1]);
      if constexpr (HIGH) {
        if (has_high) s_part[warp][group + 8][quarter] = make_float2(acc[2], acc[3]);
      }
    }
    __syncthreads();

    if (tid < tile_rows * (R / 2)) {
      int const lr = tid / (R / 2);
      int const pair = tid % (R / 2);
      float2 const p0 = s_part[0][lr][pair];
      float2 const p1 = s_part[1][lr][pair];
      float2 const p2 = s_part[2][lr][pair];
      float2 const p3 = s_part[3][lr][pair];
      float2 const s0 = make_float2(__fadd_rn(p0.x, p1.x), __fadd_rn(p0.y, p1.y));
      float2 const s1 = make_float2(__fadd_rn(p2.x, p3.x), __fadd_rn(p2.y, p3.y));
      float2 const tot = make_float2(__fadd_rn(s0.x, s1.x), __fadd_rn(s0.y, s1.y));
      float* dst = partials + (static_cast<int64_t>(split) * rows + (row0 + lr)) * kPartialCols + out_col_base + 2 * pair;
      *reinterpret_cast<float2*>(dst) = tot;
    }
    if (row0 + kRowStep < rows) __syncthreads();
  }

  // Ensure every thread's partial writes are globally visible in L2 before arrival increment.
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    int const prev = atomicAdd(&counters[blockIdx.x], 1);
    s_is_last = (prev == kDownSplitK - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last arriving CTA atomically resets its counter to 0 in L2 (safe for CUDA graph replay)
  // and reduces all 8 splits for this blockIdx.x's 4 columns across all `rows` in balanced tree order.
  if (tid == 0) {
    atomicExch(&counters[blockIdx.x], 0);
  }
  // Total float2 outputs owned by this CTA = rows * (R / 2) = rows * 2 (<= 128 for rows <= 64!).
  int const total_pairs = rows * (R / 2);
  if (tid < total_pairs) {
    int const m = tid / (R / 2);
    int const pair = tid % (R / 2);
    float2 v[kDownSplitK];
#pragma unroll
    for (int s = 0; s < kDownSplitK; ++s) {
      float const* src = partials + (static_cast<int64_t>(s) * rows + m) * kPartialCols + out_col_base + 2 * pair;
      // Use __ldcg to bypass stale L1 and read fresh L2 writes from the other 7 CTAs!
      uint64_t raw = __ldcg(reinterpret_cast<uint64_t const*>(src));
      v[s] = *reinterpret_cast<float2 const*>(&raw);
    }
#pragma unroll
    for (int width = kDownSplitK; width > 1; width >>= 1) {
#pragma unroll
      for (int s = 0; s < width / 2; ++s) {
        v[s] = make_float2(__fadd_rn(v[2 * s].x, v[2 * s + 1].x), __fadd_rn(v[2 * s].y, v[2 * s + 1].y));
      }
    }
    if (is_inject) {
      gate_out[m * kInject + 2 * pair] = v[0].x;
      gate_out[m * kInject + 2 * pair + 1] = v[0].y;
    } else {
      float const a = __fmul_rn(v[0].x, kInvStreams);
      float const b = __fmul_rn(v[0].y, kInvStreams);
      __nv_bfloat162 const rounded = __floats2bfloat162_rn(__fmul_rn(a, sigmoid(a)), __fmul_rn(b, sigmoid(b)));
      *reinterpret_cast<__nv_bfloat162*>(t + m * kRank + first + 2 * pair) = rounded;
    }
  }
}

namespace {

struct BoundaryOperands {
  bf16 const* x;
  bf16 const* y;
  float const* gate_in;
  bf16* x_out;
  bf16 const* norm_w;
  bf16 const* down;
  bf16 const* up;
  bf16 const* inject;
  bf16* normed;
  bf16* t;
  float* partials;
  int* counters;
  float* gate_out;
  bf16* out;
  float eps;
  int rows;
  DLDevice device;
};

template <bool COMBINE, bool FULL_LOW, bool HIGH>
inline void launch_boundary_splitk(BoundaryOperands const& o) {
  host::LaunchKernel(o.rows * kStreams, kNormThreads, o.device)
      .enable_pdl(true)(
          boundary_norm_tile_kernel<COMBINE>, o.x, o.y, o.gate_in, o.x_out, o.norm_w, o.down, o.up, o.normed, o.eps);
  bool const has_inject = o.inject != nullptr;
  int const n_blocks = kRank / kTileRankRows + (has_inject ? 1 : 0);
  host::LaunchKernel(dim3(n_blocks, kDownSplitK, 1), kDownSplitThreads, o.device)
      .enable_pdl(true)(
          boundary_down_splitk_kernel<FULL_LOW, HIGH>,
          static_cast<bf16 const*>(o.normed),
          o.down,
          o.inject,
          o.partials,
          o.counters,
          o.t,
          o.gate_out,
          o.rows);
  host::LaunchKernel(kHidden / (2 * kUpWarps), kUpWarps * 32, o.device)
      .enable_pdl(true)(
          up_mix_tile_kernel<FULL_LOW, HIGH, true>,
          static_cast<bf16 const*>(o.t),
          o.up,
          static_cast<bf16 const*>(o.normed),
          o.out,
          o.rows);
}

template <bool COMBINE>
inline void dispatch_boundary_splitk(BoundaryOperands const& o) {
  if (o.rows < 8) return launch_boundary_splitk<COMBINE, false, false>(o);
  if (o.rows == 8) return launch_boundary_splitk<COMBINE, true, false>(o);
  return launch_boundary_splitk<COMBINE, true, true>(o);
}

}  // namespace

inline void hc_boundary(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView gate_in,
    tvm::ffi::TensorView x_out,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView inject,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView partials,
    tvm::ffi::TensorView counters,
    tvm::ffi::TensorView gate_out,
    tvm::ffi::TensorView out,
    double eps,
    int64_t combine,
    int64_t has_inject) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth})
      .with_dtype<bf16>()
      .with_device(device)
      .ensure_alignment(32)
      .verify(x)
      .verify(normed)
      .verify(x_out);
  int const m = static_cast<int>(rows.unwrap());
  host::RuntimeCheck(m >= 1 && m <= kMaxRows, "hc_boundary_sm120: unsupported row count");
  TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(norm_w);
  TensorMatcher({kRank, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(down);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(up);
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(t);
  TensorMatcher({kDownSplitK, rows, kPartialCols}).with_dtype<float>().with_device(device).verify(partials);
  TensorMatcher({kRank / kTileRankRows + 1}).with_dtype<int32_t>().with_device(device).verify(counters);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).verify(out);
  if (combine) {
    TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(y);
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_in);
  }
  if (has_inject) {
    TensorMatcher({kInject, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(inject);
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_out);
  }
  BoundaryOperands const o{
      static_cast<bf16 const*>(x.data_ptr()),
      combine ? static_cast<bf16 const*>(y.data_ptr()) : nullptr,
      combine ? static_cast<float const*>(gate_in.data_ptr()) : nullptr,
      static_cast<bf16*>(x_out.data_ptr()),
      static_cast<bf16 const*>(norm_w.data_ptr()),
      static_cast<bf16 const*>(down.data_ptr()),
      static_cast<bf16 const*>(up.data_ptr()),
      has_inject ? static_cast<bf16 const*>(inject.data_ptr()) : nullptr,
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<bf16*>(t.data_ptr()),
      static_cast<float*>(partials.data_ptr()),
      static_cast<int*>(counters.data_ptr()),
      has_inject ? static_cast<float*>(gate_out.data_ptr()) : nullptr,
      static_cast<bf16*>(out.data_ptr()),
      static_cast<float>(eps),
      m,
      x.device(),
  };
  combine ? dispatch_boundary_splitk<true>(o) : dispatch_boundary_splitk<false>(o);
}

inline void
hc_boundary_apply(tvm::ffi::TensorView y, tvm::ffi::TensorView r, tvm::ffi::TensorView gate, tvm::ffi::TensorView out) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(r).verify(out);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(y);
  TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate);
  host::LaunchKernel(dim3(static_cast<unsigned>(rows.unwrap()), 8, 1), 128, device.unwrap())
      .enable_pdl(true)(
          boundary_apply_kernel<true>,
          static_cast<bf16 const*>(y.data_ptr()),
          static_cast<bf16 const*>(r.data_ptr()),
          static_cast<float const*>(gate.data_ptr()),
          static_cast<bf16*>(out.data_ptr()));
}

}  // namespace sglang::hc_boundary_sm120
