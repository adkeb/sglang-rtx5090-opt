// SPDX-License-Identifier: Apache-2.0
// Wave-3 SM120 fused gated hyper-connection layer boundary for ALL M >= 1:
//   - M = 1..4:   2-kernel path! 65-CTA `boundary_norm_down_lowm_kernel` (R=4 rank rows/CTA, early PDL overlap
//                 with 512-CTA `up_mix_tile_kernel` on remaining 105 SMs, fuses combine + RMSNorm + down + inject!).
//   - M = 5..24:  3-kernel zero-atomic path! `boundary_norm_tile_kernel` (with early PDL) -> 65-CTA R=4
//                 `boundary_down_tile_kernel` (ZERO atomics/fences, early PDL!) -> 512-CTA `up_mix_tile_kernel`.
//   - M >= 25:    Fused `hc_combine_norm_gate_prefill_kernel` (streaming x_out store keeps normed in 96 MiB L2;
//                 eliminates 10.6 GB redundant DRAM on pp4k!) + cuBLAS `down` + fused Tensor-Core
//                 `hc_prefill_up_mix_gemm_kernel` (eliminates 66.4 MB up_out buffer & 10.6 GB DRAM traffic on pp4k!).

#pragma once

#include "hc_mix_sm120.cuh"

namespace sglang::hc_boundary_sm120 {

namespace {

using namespace sglang::hc_mix_sm120;
using bf16 = __nv_bfloat16;

constexpr int kInject = kStreams;
constexpr int kDownRowsPerBlock = 4;  // 256/4 = 64 down CTAs + 4/4 = 1 inject CTA = 65 CTAs (N=4 MMA + 105 free SMs for PDL!)
constexpr int kMaxDecodeRows = 24;

__device__ __forceinline__ float gate_scale(float dot) {
  return 2.0f / (1.0f + expf(-dot / static_cast<float>(kStreams)));
}

__device__ __forceinline__ void store_value_stream(void* ptr, u32x8 const& r) {
  asm volatile(
      "st.global.cs.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
      :
      : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]), "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7])
      : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, void const* gmem_ptr, bool pred) {
  uint32_t const smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  int const src_bytes = pred ? 16 : 0;
  asm volatile(
      "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
      :
      : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, void const* smem_ptr) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace

// ======================== Standalone Apply (Any M >= 1) ========================

template <bool PDL>
__global__ void __launch_bounds__(128) boundary_apply_kernel(
    bf16 const* __restrict__ y, bf16 const* __restrict__ r, float const* __restrict__ gate, bf16* __restrict__ out) {
  constexpr int kPerBlock = kWidth / 8;
  int const m = blockIdx.x;
  int const col = blockIdx.y * kPerBlock + threadIdx.x * 8;
  int const stream = col / kHidden;
  device::PDLWaitPrimary<PDL>();
  float const a = gate_scale(gate[static_cast<int64_t>(m) * kInject + stream]);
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

// ======================== M = 1..4 Fused Norm + Down (+ Inject) Kernel (65 CTAs, R=4) ========================

template <int M, bool COMBINE>
__global__ void __launch_bounds__(kDownThreads) boundary_norm_down_lowm_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ inject,
    bf16* __restrict__ normed,
    bf16* __restrict__ t,
    float* __restrict__ gate_out,
    float eps) {
  constexpr int R = kDownRowsPerBlock;  // 4
  extern __shared__ u32x8 s_value[];
  __shared__ float s_square[M][kSlices];
  __shared__ float2 s_part[kSlices][M][R / 2];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const stream = warp >> 2;  // 16 warps / 4 streams = 4 warps per stream
  int const col_in_stream = (tid & 127) * kVector;
  bool const is_inject = blockIdx.x >= (kRank / R);
  int const first = is_inject ? (blockIdx.x - kRank / R) * R : blockIdx.x * R;

  // Trigger secondary (512-CTA up_mix_tile) IMMEDIATELY so its 4 MB `up` weight loads overlap on the other 105 SMs!
  device::PDLTriggerSecondary<true>();

  u32x8 w[kDownChunks];
  int const w_offset = (first + group) * kWidth + warp * (kDownChunks * kSpan) + quarter * kVector;
  bf16 const* w_base = is_inject ? inject : down;
  constexpr int kEarly = 4;
#pragma unroll
  for (int c = 0; c < kEarly; ++c) {
    w[c] = group < R ? load_weight_now(w_base + (w_offset + c * kSpan)) : u32x8{};
  }
  device::PDLWaitPrimary<true>();

  u32x8 value[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    value[m] = load_value(x + static_cast<int64_t>(m) * kWidth + tid * kVector);
    if constexpr (COMBINE) {
      u32x8 const block = load_value(y + static_cast<int64_t>(m) * kHidden + col_in_stream);
      float const a = gate_scale(gate_in[m * kInject + stream]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t const r = value[m].v[i];
        uint32_t const b = block.v[i];
        __nv_bfloat162 const rounded =
            __floats2bfloat162_rn(low_value(r) + a * low_value(b), high_value(r) + a * high_value(b));
        __nv_bfloat162_raw const raw = rounded;
        value[m].v[i] = (uint32_t{raw.y} << 16) | raw.x;
      }
      if (blockIdx.x == 0) {
        store_value(x_out + static_cast<int64_t>(m) * kWidth + tid * kVector, value[m]);
      }
    }
  }
  u32x8 const scale = load_weight(norm_w + tid * kVector);
#pragma unroll
  for (int c = kEarly; c < kDownChunks; ++c) {
    w[c] = group < R ? load_weight(w_base + (w_offset + c * kSpan)) : u32x8{};
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float const a = low_value(value[m].v[i]);
      float const b = high_value(value[m].v[i]);
      sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, offset));
    }
    if (lane == 0) s_square[m][warp] = sum;
  }
  __syncthreads();

  float gain[kVector];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    gain[2 * i] = __fadd_rn(1.0f, low_value(scale.v[i]));
    gain[2 * i + 1] = __fadd_rn(1.0f, high_value(scale.v[i]));
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float const* part = s_square[m] + (warp & ~3);
    float const total = __fadd_rn(__fadd_rn(part[0], part[2]), __fadd_rn(part[1], part[3]));
    float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const pair = value[m].v[i];
      __nv_bfloat162 const rounded = __floats2bfloat162_rn(
          __fmul_rn(__fmul_rn(low_value(pair), factor), gain[2 * i]),
          __fmul_rn(__fmul_rn(high_value(pair), factor), gain[2 * i + 1]));
      __nv_bfloat162_raw const raw = rounded;
      value[m].v[i] = (uint32_t{raw.y} << 16) | raw.x;
    }
    if (blockIdx.x == 0) {
      store_value(normed + static_cast<int64_t>(m) * kWidth + tid * kVector, value[m]);
    }
    s_value[m * (kWidth / kVector) + tid] = value[m];
  }
  __syncthreads();

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int const a_offset = group * (kWidth / kVector) + warp * (kDownChunks * 4) + quarter;
#pragma unroll
  for (int c = 0; c < kDownChunks; ++c) {
    u32x8 const a = group < M ? s_value[a_offset + c * 4] : u32x8{};
    mma16_low(acc, a, w[c]);
  }
  if (group < M && 2 * quarter < R) {
    s_part[warp][group][quarter] = make_float2(acc[0], acc[1]);
  }
  __syncthreads();

  if (tid < M * (R / 2)) {
    int const row = tid / (R / 2);
    int const pair = tid % (R / 2);
    float2 sum[kSlices];
#pragma unroll
    for (int s = 0; s < kSlices; ++s) {
      sum[s] = s_part[s][row][pair];
    }
#pragma unroll
    for (int width = kSlices; width > 1; width >>= 1) {
#pragma unroll
      for (int s = 0; s < width / 2; ++s) {
        sum[s] = make_float2(__fadd_rn(sum[2 * s].x, sum[2 * s + 1].x), __fadd_rn(sum[2 * s].y, sum[2 * s + 1].y));
      }
    }
    if (is_inject) {
      gate_out[row * kInject + first + 2 * pair] = sum[0].x;
      gate_out[row * kInject + first + 2 * pair + 1] = sum[0].y;
    } else {
      float const a = __fmul_rn(sum[0].x, kInvStreams);
      float const b = __fmul_rn(sum[0].y, kInvStreams);
      __nv_bfloat162 const rounded = __floats2bfloat162_rn(__fmul_rn(a, sigmoid(a)), __fmul_rn(b, sigmoid(b)));
      *reinterpret_cast<__nv_bfloat162*>(t + row * kRank + first + 2 * pair) = rounded;
    }
  }
}

// ======================== M = 5..24 Zero-Atomic Tiled Path (65 CTAs R=4 + Early PDL) ========================

template <bool COMBINE>
__global__ void __launch_bounds__(kNormThreads) boundary_norm_tile_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    bf16* __restrict__ normed,
    float eps) {
  __shared__ float s_square[kNormThreads / 32];
  device::PDLTriggerSecondary<true>();
  int const tid = threadIdx.x;
  int const m = blockIdx.x / kStreams;
  int const stream = blockIdx.x % kStreams;
  int64_t const offset = static_cast<int64_t>(blockIdx.x) * kHidden + tid * kVector;
  u32x8 const scale = load_weight_now(norm_w + stream * kHidden + tid * kVector);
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

// 65-CTA Zero-Atomic Down (+ Inject) Kernel (R=4 rank rows/CTA, 16 warps, early PDL overlap with 512-CTA up_mix!).
template <bool FULL_LOW, bool HIGH>
__global__ void __launch_bounds__(kDownThreads) boundary_down_tile_kernel(
    bf16 const* __restrict__ normed,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ inject,
    bf16* __restrict__ t,
    float* __restrict__ gate_out,
    int rows) {
  constexpr int R = kDownRowsPerBlock;  // 4
  constexpr int kRowStep = HIGH ? 16 : 8;
  __shared__ float2 s_part[kSlices][kRowStep][R / 2];  // 16 * 16 * 2 * 8B = 4 KB

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  bool const is_inject = blockIdx.x >= (kRank / R);
  int const first = is_inject ? (blockIdx.x - kRank / R) * R : blockIdx.x * R;

  device::PDLTriggerSecondary<true>();
  u32x8 w[kDownChunks];
  int const column = warp * (kDownChunks * kSpan) + quarter * kVector;
  bf16 const* w_ptr = (is_inject ? inject : down) + static_cast<int64_t>(first + group) * kWidth + column;
#pragma unroll
  for (int c = 0; c < kDownChunks; ++c) {
    w[c] = group < R ? load_weight_now(w_ptr + c * kSpan) : u32x8{};
  }
  device::PDLWaitPrimary<true>();

  for (int row0 = 0; row0 < rows; row0 += kRowStep) {
    int const rem = rows - row0;
    int const tile_rows = rem < kRowStep ? rem : kRowStep;
    bool const has_low = (FULL_LOW && rem >= 8) ? true : (group < rem);
    bool const has_high = HIGH ? (group + 8 < rem) : false;

    bf16 const* low_ptr = normed + static_cast<int64_t>(has_low ? (row0 + group) : 0) * kWidth + column;
    bf16 const* high_ptr = normed + static_cast<int64_t>(has_high ? (row0 + group + 8) : 0) * kWidth + column;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int c = 0; c < kDownChunks; ++c) {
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
      int const row = tid / (R / 2);
      int const pair = tid % (R / 2);
      float2 v[kSlices];
#pragma unroll
      for (int s = 0; s < kSlices; ++s) {
        v[s] = s_part[s][row][pair];
      }
#pragma unroll
      for (int width = kSlices; width > 1; width >>= 1) {
#pragma unroll
        for (int s = 0; s < width / 2; ++s) {
          v[s] = make_float2(__fadd_rn(v[2 * s].x, v[2 * s + 1].x), __fadd_rn(v[2 * s].y, v[2 * s + 1].y));
        }
      }
      int const m = row0 + row;
      if (is_inject) {
        gate_out[m * kInject + first + 2 * pair] = v[0].x;
        gate_out[m * kInject + first + 2 * pair + 1] = v[0].y;
      } else {
        float const a = __fmul_rn(v[0].x, kInvStreams);
        float const b = __fmul_rn(v[0].y, kInvStreams);
        __nv_bfloat162 const rounded = __floats2bfloat162_rn(__fmul_rn(a, sigmoid(a)), __fmul_rn(b, sigmoid(b)));
        *reinterpret_cast<__nv_bfloat162*>(t + m * kRank + first + 2 * pair) = rounded;
      }
    }
    if (row0 + kRowStep < rows) __syncthreads();
  }
}

// ======================== M >= 25 Fused Prefill/Large-Batch Kernels ========================

// Grid = M CTAs, 512 threads/CTA (4 warps/stream x 4 streams, 16 BF16s/thread via 256-bit v8 loads).
// Fuses: (optional) R_new = R + gate_scale(gate_in)*y (streaming CS store!) -> grouped Gemma RMSNorm -> cur_gate.
template <bool COMBINE, bool HAS_INJECT>
__global__ void __launch_bounds__(512) hc_combine_norm_gate_prefill_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ y,
    float const* __restrict__ gate_in,
    bf16* __restrict__ x_out,
    bf16 const* __restrict__ norm_w,
    bf16 const* __restrict__ inject,
    bf16* __restrict__ normed,
    float* __restrict__ gate_out,
    float eps) {
  __shared__ float s_square[kStreams][4];
  __shared__ float s_gate[kInject][16];

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const stream = tid >> 7;        // 0..3
  int const local_warp = warp & 3;    // 0..3 within stream
  int const col = (tid & 127) * kVector;
  int const m = blockIdx.x;
  int64_t const row_off = static_cast<int64_t>(m) * kWidth + stream * kHidden + col;

  u32x8 value = load_weight_now(x + row_off);
  u32x8 const scale = load_weight(norm_w + stream * kHidden + col);

  if constexpr (COMBINE) {
    u32x8 const block = load_value(y + static_cast<int64_t>(m) * kHidden + col);
    float const a = gate_scale(gate_in[static_cast<int64_t>(m) * kInject + stream]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const r = value.v[i];
      uint32_t const b = block.v[i];
      __nv_bfloat162 const rounded =
          __floats2bfloat162_rn(low_value(r) + a * low_value(b), high_value(r) + a * high_value(b));
      __nv_bfloat162_raw const raw = rounded;
      value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
    }
    store_value_stream(x_out + row_off, value);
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
  if (lane == 0) s_square[stream][local_warp] = sum;
  __syncthreads();

  float const total = __fadd_rn(
      __fadd_rn(s_square[stream][0], s_square[stream][2]),
      __fadd_rn(s_square[stream][1], s_square[stream][3]));
  float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));

  float nv[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const pair = value.v[i];
    __nv_bfloat162 const rounded = __floats2bfloat162_rn(
        __fmul_rn(__fmul_rn(low_value(pair), factor), __fadd_rn(1.0f, low_value(scale.v[i]))),
        __fmul_rn(__fmul_rn(high_value(pair), factor), __fadd_rn(1.0f, high_value(scale.v[i]))));
    __nv_bfloat162_raw const raw = rounded;
    uint32_t const packed = (uint32_t{raw.y} << 16) | raw.x;
    value.v[i] = packed;
    if constexpr (HAS_INJECT) {
      nv[2 * i] = low_value(packed);
      nv[2 * i + 1] = high_value(packed);
    }
  }
  store_value(normed + row_off, value);

  if constexpr (HAS_INJECT) {
    int const w_col = stream * kHidden + col;
#pragma unroll
    for (int j = 0; j < kInject; ++j) {
      u32x8 const iw = load_weight(inject + j * kWidth + w_col);
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot = __fmaf_rn(nv[2 * i], low_value(iw.v[i]), dot);
        dot = __fmaf_rn(nv[2 * i + 1], high_value(iw.v[i]), dot);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot = __fadd_rn(dot, __shfl_xor_sync(kFull, dot, off));
      }
      if (lane == 0) s_gate[j][warp] = dot;
    }
    __syncthreads();
    if (tid < kInject) {
      float v[16];
#pragma unroll
      for (int w = 0; w < 16; ++w) v[w] = s_gate[tid][w];
#pragma unroll
      for (int width = 16; width > 1; width >>= 1) {
#pragma unroll
        for (int w = 0; w < width / 2; ++w) v[w] = __fadd_rn(v[2 * w], v[2 * w + 1]);
      }
      gate_out[static_cast<int64_t>(m) * kInject + tid] = v[0];
    }
  }
}

// Fused Tensor-Core Up-Projection + Sigmoid + Mul(normed) + 4-Stream Mean!
// Eliminates the [M, 8192] `up_out` buffer completely (-66.4 MB alloc, -10.6 GB DRAM traffic across 80 stages on pp4k!).
// Tile: BM = 64, BN = 64, K = 256 (K_STEP = 64 double-buffered). 8 warps = 256 threads (4x2 warp layout: 16x32/warp).
// Smem: s_t[64][32] uint4 (32 KB) + s_u[2][64][8] uint4 (16 KB) = 48 KB -> 2 CTAs/SM on SM120!
__global__ void __launch_bounds__(256, 2) hc_prefill_up_mix_gemm_kernel(
    bf16 const* __restrict__ t,
    bf16 const* __restrict__ up,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out,
    int rows) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int kTChunks = kRank / 8;    // 32 uint4s per row (256 BF16)
  constexpr int kStepChunks = 64 / 8;    // 8 uint4s per row (64 BF16)

  __shared__ uint4 s_t[BM][kTChunks];       // 32 KB
  __shared__ uint4 s_u[2][BN][kStepChunks]; // 16 KB

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const m_warp = warp >> 1;  // 0..3 -> 16 rows
  int const n_warp = warp & 1;   // 0..1 -> 32 cols (4 tiles of 8)

  int const m0 = blockIdx.x * BM;
  int const c0 = blockIdx.y * BN;

  // 1) Load t[m0..m0+63, 0..255] ONCE into s_t with XOR bank-conflict-free swizzle!
  // 256 threads x 8 uint4 = 2048 uint4 = 32 KB.
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    int const idx = step * 256 + tid;
    int const r = idx >> 5;     // 0..63
    int const c8 = idx & 31;    // 0..31
    int const swiz = c8 ^ (r & 7);
    int const gm = m0 + r;
    cp_async_cg_16(&s_t[r][swiz], t + static_cast<int64_t>(gm < rows ? gm : 0) * kRank + c8 * 8, gm < rows);
  }
  // Also prefetch stream 0, k_tile 0 of `up` into s_u[0] right away!
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    int const idx = step * 256 + tid;
    int const n = idx >> 3;     // 0..63
    int const c8 = idx & 7;     // 0..7
    int const swiz = c8 ^ (n & 7);
    cp_async_cg_16(&s_u[0][n][swiz], up + static_cast<int64_t>(c0 + n) * kRank + c8 * 8, true);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  float mix[4][4] = {};

  // Precompute lane indices for ldmatrix.x4
  int const mat = lane >> 3;
  int const r_in_8 = lane & 7;
  int const a_row = m_warp * 16 + (mat & 1) * 8 + r_in_8;
  int const a_khalf = mat >> 1;
  int const b_n_sub = (mat >> 1) * 8 + r_in_8;
  int const b_khalf = mat & 1;

  int const row_lo = m0 + m_warp * 16 + (lane >> 2);
  int const row_hi = row_lo + 8;
  int const col_base = c0 + n_warp * 32 + (lane & 3) * 2;

  int cur_buf = 0;
  for (int s = 0; s < kStreams; ++s) {
    float acc[4][4] = {};

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      int const next_buf = cur_buf ^ 1;
      int const next_kt = (kt + 1) & 3;
      int const next_s = (kt == 3) ? (s + 1) : s;
      if (next_s < kStreams) {
        int64_t const u_base_row = static_cast<int64_t>(next_s) * kHidden + c0;
        int const next_k_col = next_kt * 64;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
          int const idx = step * 256 + tid;
          int const n = idx >> 3;
          int const c8 = idx & 7;
          int const swiz = c8 ^ (n & 7);
          cp_async_cg_16(&s_u[next_buf][n][swiz], up + (u_base_row + n) * kRank + next_k_col + c8 * 8, true);
        }
        cp_async_commit();
      }

#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t a0, a1, a2, a3;
        int const a_c8 = (kt * 4 + kk) * 2 + a_khalf;
        ldmatrix_x4(a0, a1, a2, a3, &s_t[a_row][a_c8 ^ (a_row & 7)]);

        uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
        int const b_c8 = kk * 2 + b_khalf;
        int const bn0 = n_warp * 32 + b_n_sub;
        int const bn2 = n_warp * 32 + 16 + b_n_sub;
        ldmatrix_x4(b0, b1, b2, b3, &s_u[cur_buf][bn0][b_c8 ^ (bn0 & 7)]);
        ldmatrix_x4(b4, b5, b6, b7, &s_u[cur_buf][bn2][b_c8 ^ (bn2 & 7)]);

        mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
        mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b4, b5);
        mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b6, b7);
      }

      if (next_s < kStreams) {
        cp_async_wait<0>();
        __syncthreads();
        cur_buf = next_buf;
      }
    }

    // Fuse sigmoid(acc) * normed[m, s*2048 + col] in registers!
    int64_t const s_off = static_cast<int64_t>(s) * kHidden;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      int const col = col_base + ni * 8;
      if (row_lo < rows) {
        uint32_t const nv = *reinterpret_cast<uint32_t const*>(
            normed + static_cast<int64_t>(row_lo) * kWidth + s_off + col);
        mix[ni][0] = __fmaf_rn(sigmoid(acc[ni][0]), low_value(nv), mix[ni][0]);
        mix[ni][1] = __fmaf_rn(sigmoid(acc[ni][1]), high_value(nv), mix[ni][1]);
      }
      if (row_hi < rows) {
        uint32_t const nv = *reinterpret_cast<uint32_t const*>(
            normed + static_cast<int64_t>(row_hi) * kWidth + s_off + col);
        mix[ni][2] = __fmaf_rn(sigmoid(acc[ni][2]), low_value(nv), mix[ni][2]);
        mix[ni][3] = __fmaf_rn(sigmoid(acc[ni][3]), high_value(nv), mix[ni][3]);
      }
    }
  }

  // Final mean (/4) and coalesced BF16x2 store to out[m, 2048]!
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    int const col = col_base + ni * 8;
    if (row_lo < rows) {
      __nv_bfloat162 const r0 =
          __floats2bfloat162_rn(__fmul_rn(mix[ni][0], kInvStreams), __fmul_rn(mix[ni][1], kInvStreams));
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(row_lo) * kHidden + col) = r0;
    }
    if (row_hi < rows) {
      __nv_bfloat162 const r1 =
          __floats2bfloat162_rn(__fmul_rn(mix[ni][2], kInvStreams), __fmul_rn(mix[ni][3], kInvStreams));
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(row_hi) * kHidden + col) = r1;
    }
  }
}

// Standalone 256-bit up_mix_reduce fallback (for small M=25..127 where cuBLAS `up` + 256-bit reduce may be tested).
__global__ void __launch_bounds__(128) hc_up_mix_reduce_prefill_kernel(
    bf16 const* __restrict__ up_out,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out) {
  int const m = blockIdx.x;
  int const col = threadIdx.x * kVector;
  int64_t const base = static_cast<int64_t>(m) * kWidth + col;

  float acc[16] = {};
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    u32x8 const u = load_value(up_out + base + s * kHidden);
    u32x8 const n = load_value(normed + base + s * kHidden);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float const u0 = low_value(u.v[i]);
      float const u1 = high_value(u.v[i]);
      float const n0 = low_value(n.v[i]);
      float const n1 = high_value(n.v[i]);
      acc[2 * i] = __fmaf_rn(sigmoid(u0), n0, acc[2 * i]);
      acc[2 * i + 1] = __fmaf_rn(sigmoid(u1), n1, acc[2 * i + 1]);
    }
  }
  u32x8 ov;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    __nv_bfloat162 const rounded =
        __floats2bfloat162_rn(__fmul_rn(acc[2 * i], kInvStreams), __fmul_rn(acc[2 * i + 1], kInvStreams));
    __nv_bfloat162_raw const raw = rounded;
    ov.v[i] = (uint32_t{raw.y} << 16) | raw.x;
  }
  store_value(out + static_cast<int64_t>(m) * kHidden + col, ov);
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
  float* gate_out;
  bf16* out;
  float eps;
  int rows;
  DLDevice device;
};

template <int M, bool COMBINE>
inline void launch_boundary_lowm(BoundaryOperands const& o) {
  constexpr int smem = M * kWidth * static_cast<int>(sizeof(bf16));
  auto kernel = boundary_norm_down_lowm_kernel<M, COMBINE>;
  if constexpr (smem > 32 * 1024) {
    static bool const configured = [&] {
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      return true;
    }();
    (void)configured;
  }
  int const n_blocks = kRank / kDownRowsPerBlock + (o.inject != nullptr ? kInject / kDownRowsPerBlock : 0);
  host::LaunchKernel(n_blocks, kDownThreads, o.device, smem)
      .enable_pdl(true)(
          kernel, o.x, o.y, o.gate_in, o.x_out, o.norm_w, o.down, o.inject, o.normed, o.t, o.gate_out, o.eps);
  host::LaunchKernel(kHidden / (2 * kUpWarps), kUpWarps * 32, o.device)
      .enable_pdl(true)(
          up_mix_tile_kernel<false, false, true>,
          static_cast<bf16 const*>(o.t),
          o.up,
          static_cast<bf16 const*>(o.normed),
          o.out,
          o.rows);
}

template <bool COMBINE, bool FULL_LOW, bool HIGH>
inline void launch_boundary_tiled(BoundaryOperands const& o) {
  host::LaunchKernel(o.rows * kStreams, kNormThreads, o.device)
      .enable_pdl(true)(
          boundary_norm_tile_kernel<COMBINE>, o.x, o.y, o.gate_in, o.x_out, o.norm_w, o.normed, o.eps);
  int const n_blocks = kRank / kDownRowsPerBlock + (o.inject != nullptr ? kInject / kDownRowsPerBlock : 0);
  host::LaunchKernel(n_blocks, kDownThreads, o.device)
      .enable_pdl(true)(
          boundary_down_tile_kernel<FULL_LOW, HIGH>,
          static_cast<bf16 const*>(o.normed),
          o.down,
          o.inject,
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
inline void dispatch_boundary(BoundaryOperands const& o) {
  switch (o.rows) {
    case 1:
      return launch_boundary_lowm<1, COMBINE>(o);
    case 2:
      return launch_boundary_lowm<2, COMBINE>(o);
    case 3:
      return launch_boundary_lowm<3, COMBINE>(o);
    case 4:
      return launch_boundary_lowm<4, COMBINE>(o);
    default:
      break;
  }
  if (o.rows < 8) return launch_boundary_tiled<COMBINE, false, false>(o);
  if (o.rows == 8) return launch_boundary_tiled<COMBINE, true, false>(o);
  return launch_boundary_tiled<COMBINE, true, true>(o);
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
  host::RuntimeCheck(m >= 1 && m <= kMaxDecodeRows, "hc_boundary_sm120: unsupported decode row count");
  TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(norm_w);
  TensorMatcher({kRank, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(down);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(up);
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(t);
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
      has_inject ? static_cast<float*>(gate_out.data_ptr()) : nullptr,
      static_cast<bf16*>(out.data_ptr()),
      static_cast<float>(eps),
      m,
      x.device(),
  };
  combine ? dispatch_boundary<true>(o) : dispatch_boundary<false>(o);
}

inline void hc_prefill_combine_norm_gate(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView gate_in,
    tvm::ffi::TensorView x_out,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView inject,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView gate_out,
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
  TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(norm_w);
  int const m = static_cast<int>(rows.unwrap());
  if (combine) {
    TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(y);
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_in);
  }
  if (has_inject) {
    TensorMatcher({kInject, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(inject);
    TensorMatcher({rows, kInject}).with_dtype<float>().with_device(device).verify(gate_out);
  }
  auto const dev = device.unwrap();
  auto const* xp = static_cast<bf16 const*>(x.data_ptr());
  auto const* yp = combine ? static_cast<bf16 const*>(y.data_ptr()) : nullptr;
  auto const* gip = combine ? static_cast<float const*>(gate_in.data_ptr()) : nullptr;
  auto* xop = static_cast<bf16*>(x_out.data_ptr());
  auto const* nwp = static_cast<bf16 const*>(norm_w.data_ptr());
  auto const* ip = has_inject ? static_cast<bf16 const*>(inject.data_ptr()) : nullptr;
  auto* np = static_cast<bf16*>(normed.data_ptr());
  auto* gop = has_inject ? static_cast<float*>(gate_out.data_ptr()) : nullptr;
  float const eps_f = static_cast<float>(eps);
  if (combine && has_inject) {
    host::LaunchKernel(m, 512, dev)(hc_combine_norm_gate_prefill_kernel<true, true>, xp, yp, gip, xop, nwp, ip, np, gop, eps_f);
  } else if (combine && !has_inject) {
    host::LaunchKernel(m, 512, dev)(hc_combine_norm_gate_prefill_kernel<true, false>, xp, yp, gip, xop, nwp, ip, np, gop, eps_f);
  } else if (!combine && has_inject) {
    host::LaunchKernel(m, 512, dev)(hc_combine_norm_gate_prefill_kernel<false, true>, xp, yp, gip, xop, nwp, ip, np, gop, eps_f);
  } else {
    host::LaunchKernel(m, 512, dev)(hc_combine_norm_gate_prefill_kernel<false, false>, xp, yp, gip, xop, nwp, ip, np, gop, eps_f);
  }
}

inline void hc_prefill_up_mix_gemm(
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView out) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(t);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(up);
  TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(normed);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(out);
  int const m = static_cast<int>(rows.unwrap());
  dim3 const grid(static_cast<unsigned>((m + 63) / 64), static_cast<unsigned>(kHidden / 64), 1);
  host::LaunchKernel(grid, 256, device.unwrap())(
      hc_prefill_up_mix_gemm_kernel,
      static_cast<bf16 const*>(t.data_ptr()),
      static_cast<bf16 const*>(up.data_ptr()),
      static_cast<bf16 const*>(normed.data_ptr()),
      static_cast<bf16*>(out.data_ptr()),
      m);
}

inline void hc_prefill_up_mix_reduce(
    tvm::ffi::TensorView up_out, tvm::ffi::TensorView normed, tvm::ffi::TensorView out) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(up_out).verify(normed);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).ensure_alignment(32).verify(out);
  int const m = static_cast<int>(rows.unwrap());
  host::LaunchKernel(m, 128, device.unwrap())(
      hc_up_mix_reduce_prefill_kernel,
      static_cast<bf16 const*>(up_out.data_ptr()),
      static_cast<bf16 const*>(normed.data_ptr()),
      static_cast<bf16*>(out.data_ptr()));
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
