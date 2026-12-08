// SPDX-License-Identifier: Apache-2.0
// Wave-3 Pareto-Optimal SM120 Hybrid Low-M NVFP4 MoE (ZERO extra VRAM!):
//   - M = 1 & M = 9..32: Native SM120 W4A4 (mxf4nvf4 m16n8k64, 4x FP4 TC throughput)
//   - M = 2..8 (DFlash2 verify): Exact W4A16 BF16-act (m16n8k16, full Marlin accept_len!)
// directly consuming canonical FlashInfer CUTLASS NVFP4 weights (ZERO extra VRAM!):
//   - w13: [E, 2*512, 2048/2] uint8 in [Up, Gate] row order
//   - s13: swizzled UE4M3 blockscales (sf_index<128>)
//   - w2:  [E, 2048, 512/2] uint8
//   - s2:  swizzled UE4M3 blockscales (sf_index<32>)
//
// Pairs with FlashInfer CUTLASS W4A4 prefill (M > 8 -> 26,300+ tok/s on RTX 5090 D!)
// while accelerating decode/verify (M = 1..8) 2x-4x over cutlass_fused_moe:
//   - M = 1: 512-CTA Split-K fc1 (12 warps/SM, inline last-CTA reduce+SwiGLU+FP4 quantize!)
//            + 512-CTA fc2 (12 warps/SM, zero Split-K) + fused shared-gate sum!
//   - M = 2..8: 1-CTA pre-routing + expert-deduplicated fc1 & fc2 (m16n8k64 packs up to 8 tokens
//               per expert into N=8 of a single MMA!) + fused shared-gate sum!

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang::nvfp4_moe_cutlass_lowm {

namespace {

constexpr int kHidden = 2048;
constexpr int kInter = 512;
constexpr int kTopK = 8;
constexpr int kMaxTokens = 32;
constexpr int kMaxRoutes = kMaxTokens * kTopK;  // 256 (covers M=1..32: decode, DFlash2 K=8, c2 M=16, c4 M=32!)
constexpr int kMaxExperts = 256;
constexpr int kSlotCap = 8;                     // N=8 of m16n8k64
constexpr uint32_t kFull = 0xffffffffu;

// M=1 Split-K constants: 8 routes * 32 (16-row pairs) * 2 split-K = 512 CTAs x 4 warps = 2048 warps (12 warps/SM).
constexpr int kM1Fc1Pairs = kInter / 16;   // 32
constexpr int kM1Fc1SplitK = 2;
constexpr int kM1Fc1Counters = kTopK * kM1Fc1Pairs;  // 256

struct Routing {
  int slots;
  int expert[kMaxRoutes];
  int count[kMaxRoutes];
  int route[kMaxRoutes][kSlotCap];
};

__device__ __forceinline__ bool is_routed(int id, int num_experts) {
  return static_cast<unsigned>(id) < static_cast<unsigned>(num_experts);
}

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t cvt_fp4x2(float hi, float lo) {
  uint32_t d;
  asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

__device__ __forceinline__ void quantize16(const float* v, uint32_t& q0, uint32_t& q1, uint8_t& sf, float global) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    amax = fmaxf(amax, fabsf(v[i]));
  __nv_fp8_e4m3 f(global * (amax * rcp_approx(6.f)));
  sf = f.__x;
  float const fval = static_cast<float>(f);
  float const scale = fval != 0.f ? rcp_approx(fval * rcp_approx(global)) : 0.f;
  q0 = 0;
  q1 = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q0 |= cvt_fp4x2(v[2 * i + 1] * scale, v[2 * i] * scale) << (8 * i);
    q1 |= cvt_fp4x2(v[8 + 2 * i + 1] * scale, v[8 + 2 * i] * scale) << (8 * i);
  }
}

__device__ __forceinline__ void quantize16_bf16(
    const __nv_bfloat16* ptr, uint32_t& q0, uint32_t& q1, uint8_t& sf, float global) {
  uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
  uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
  const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
  float v[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f0 = __bfloat1622float2(p0[i]);
    float2 f1 = __bfloat1622float2(p1[i]);
    v[2 * i] = f0.x;
    v[2 * i + 1] = f0.y;
    v[8 + 2 * i] = f1.x;
    v[8 + 2 * i + 1] = f1.y;
  }
  quantize16(v, q0, q1, sf, global);
}

// Loop-invariant base offset for row in FlashInfer CUTLASS swizzled UE4M3 blockscales.
// Advancing K by 64 (4 scale groups) simply adds +512 bytes!
template <uint32_t G>
__device__ __forceinline__ uint32_t sf_row_base(uint32_t row) {
  return (row / 128u) * (128u * G) + (row % 32u) * 16u + ((row % 128u) / 32u) * 4u;
}

__device__ __forceinline__ void mma_nvfp4(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// Stage 16 rows x 128B (256 FP4 weights) into shared memory with 144B row stride (bank-conflict-free ldmatrix).
template <uint32_t K>
__device__ __forceinline__ void cp_async_w16x256(
    uint8_t* shared, const uint8_t* weights, uint32_t row0, uint32_t k_chunk, uint32_t lane) {
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    uint32_t const r = (lane >> 3) + 4u * j;
    uint32_t const c = (lane & 7u) * 16u;
    uint32_t const dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared + r * 144u + c));
    const uint8_t* src = weights + static_cast<size_t>(row0 + r) * (K / 2u) + k_chunk * 128u + c;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void load_a_frag(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const uint8_t* shared, uint32_t lane) {
  uint32_t const addr = static_cast<uint32_t>(__cvta_generic_to_shared(shared + (lane & 15u) * 144u + (lane >> 4) * 16u));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
               : "r"(addr)
               : "memory");
}

// W4A16 scaling constants:
//   E2M1 nibble -> bf16(val * 2^-126); UE4M3 scale -> bf16(sf * 2^+112).
//   Product = bf16(val * sf * 2^-14), exact across all E2M1/UE4M3 values incl. subnormals;
//   unscaled by 2^+14 at epilogue!
constexpr float kScaleToBf16 = 0x1p+112f;
constexpr float kEpilogueUnscale = 0x1p+14f;

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

// Branchless UE4M3 blockscale byte -> bf16x2(float(sf) * 2^112) (exact for ALL 256 FP8 values incl. subnormals).
__device__ __forceinline__ uint32_t fp8_scale_to_bf16x2(uint8_t raw) {
  __nv_fp8_e4m3 f;
  f.__x = raw;
  __nv_bfloat16 b = __float2bfloat16_rn(static_cast<float>(f) * kScaleToBf16);
  __nv_bfloat162 b2 = __bfloat162bfloat162(b);
  return *reinterpret_cast<uint32_t*>(&b2);
}

// Unpack 1 byte (low nibble = even K, high nibble = odd K) -> bf16x2(w_even, w_odd) * 2^-14.
__device__ __forceinline__ uint32_t e2m1x2_to_bf16x2_scaled(uint8_t byte_val, uint32_t s_bf16x2) {
  uint32_t const u = static_cast<uint32_t>(byte_val);
  uint32_t const lo = ((u & 0x08u) << 12) | ((u & 0x07u) << 6);
  uint32_t const hi = ((u & 0x80u) << 24) | ((u & 0x70u) << 18);
  return bf16x2_mul(lo | hi, s_bf16x2);
}

__device__ __forceinline__ void mma_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ldg_u32_nc(const void* ptr) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
  return r;
}

__device__ __forceinline__ void load_scales4(
    uint32_t (&sc_lo)[4],
    uint32_t (&sc_hi)[4],
    const uint8_t* s_exp,
    uint32_t s_row_lo,
    uint32_t s_row_hi,
    uint32_t k_chunk) {
#pragma unroll
  for (uint32_t sub64 = 0; sub64 < 4; ++sub64) {
    uint32_t const sf_off = (k_chunk * 4u + sub64) * 512u;
    sc_lo[sub64] = ldg_u32_nc(s_exp + s_row_lo + sf_off);
    sc_hi[sub64] = ldg_u32_nc(s_exp + s_row_hi + sf_off);
  }
}

// Compute 16 rows x 8 cols (tokens) x 256 K BF16 MMA from staged FP4 weights + preloaded UE4M3 scales.
// Uses bank-conflict-free byte loads from `ws` (stride 144B -> 8 distinct banks across g=0..7, broadcast across t=0..3).
template <bool USE_CG>
__device__ __forceinline__ void mma_w16x256_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    const uint8_t* ws,
    const uint32_t (&sc_lo)[4],
    const uint32_t (&sc_hi)[4],
    const __nv_bfloat16* x_tok_ptr,
    bool tok_valid,
    int g,
    int t) {
  const uint8_t* ws_lo = ws + g * 144 + t;
  const uint8_t* ws_hi = ws + (g + 8) * 144 + t;
#pragma unroll
  for (uint32_t sub64 = 0; sub64 < 4; ++sub64) {
    uint32_t const slo = sc_lo[sub64];
    uint32_t const shi = sc_hi[sub64];
#pragma unroll
    for (uint32_t sub16 = 0; sub16 < 4; ++sub16) {
      uint32_t const s0 = fp8_scale_to_bf16x2(static_cast<uint8_t>(slo >> (8u * sub16)));
      uint32_t const s1 = fp8_scale_to_bf16x2(static_cast<uint8_t>(shi >> (8u * sub16)));
      uint32_t const woff = sub64 * 32u + sub16 * 8u;
      uint32_t const a0 = e2m1x2_to_bf16x2_scaled(ws_lo[woff], s0);
      uint32_t const a1 = e2m1x2_to_bf16x2_scaled(ws_hi[woff], s1);
      uint32_t const a2 = e2m1x2_to_bf16x2_scaled(ws_lo[woff + 4u], s0);
      uint32_t const a3 = e2m1x2_to_bf16x2_scaled(ws_hi[woff + 4u], s1);
      uint32_t const k_off = sub64 * 64u + sub16 * 16u;
      uint32_t b0 = 0u, b1 = 0u;
      if (tok_valid) {
        if constexpr (USE_CG) {
          b0 = __ldcg(reinterpret_cast<const unsigned int*>(x_tok_ptr + k_off));
          b1 = __ldcg(reinterpret_cast<const unsigned int*>(x_tok_ptr + k_off + 8u));
        } else {
          b0 = *reinterpret_cast<const uint32_t*>(x_tok_ptr + k_off);
          b1 = *reinterpret_cast<const uint32_t*>(x_tok_ptr + k_off + 8u);
        }
      }
      mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
  }
}


__device__ __forceinline__ float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float compute_shared_gate_cta(
    const __nv_bfloat16* __restrict__ x_row,
    const __nv_bfloat16* __restrict__ gate_w,
    int col,
    float* s_warp_dot) {
  uint4 const xv = *reinterpret_cast<const uint4*>(x_row + col);
  uint4 const wv = *reinterpret_cast<const uint4*>(gate_w + col);
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
  float dot = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 fx = __bfloat1622float2(xp[j]);
    float2 fw = __bfloat1622float2(wp[j]);
    dot = __fmaf_rn(fx.x, fw.x, dot);
    dot = __fmaf_rn(fx.y, fw.y, dot);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_xor_sync(kFull, dot, off);
  }
  int const lane = threadIdx.x & 31;
  int const warp = threadIdx.x >> 5;
  if (lane == 0) s_warp_dot[warp] = dot;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    total += s_warp_dot[w];
  }
  return 1.0f / (1.0f + expf(-total));
}

}  // namespace

// ======================== O(1) Histogram Pre-Routing Kernel (M = 2..32) ========================
// 1 CTA x 256 threads (exact 1 thread per expert & per route for routes <= 256, num_experts <= 256).
// Automatically splits any expert with >8 tokens into 8-token chunks so every slot fits N=8 of m16n8k64!
__global__ void __launch_bounds__(256) build_routing_kernel(
    const int* __restrict__ topk_ids,
    Routing* __restrict__ out,
    int routes,
    int num_experts) {
  __shared__ int s_cnt[kMaxExperts];
  __shared__ int s_slot_base[kMaxExperts];
  __shared__ int s_warp_tot[8];
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  s_cnt[tid] = 0;
  __syncthreads();

  int const raw = tid < routes ? topk_ids[tid] : -1;
  bool const valid = is_routed(raw, num_experts);
  int my_pos = 0;
  if (valid) {
    my_pos = atomicAdd(&s_cnt[raw], 1);
  }
  __syncthreads();

  // Compute number of 8-token slots needed by expert `tid` and exclusive prefix sum across 256 experts.
  int const cnt = tid < num_experts ? s_cnt[tid] : 0;
  int const n_slots = (cnt + kSlotCap - 1) >> 3;
  int val = n_slots;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int const prev = __shfl_up_sync(kFull, val, off);
    if (lane >= off) val += prev;
  }
  if (lane == 31) s_warp_tot[warp] = val;
  __syncthreads();

  int warp_off = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (w < warp) warp_off += s_warp_tot[w];
  }
  int const base = warp_off + val - n_slots;
  s_slot_base[tid] = base;

  if (cnt > 0) {
    for (int k = 0; k < n_slots; ++k) {
      int const rem = cnt - k * kSlotCap;
      out->expert[base + k] = tid;
      out->count[base + k] = rem < kSlotCap ? rem : kSlotCap;
    }
  }
  if (tid == 255) {
    out->slots = warp_off + val;
  }
  __syncthreads();

  if (valid) {
    int const slot = s_slot_base[raw] + (my_pos >> 3);
    out->route[slot][my_pos & 7] = tid;
  }
}

// ======================== M = 1 Split-K Native FP4 Fast Path (512 CTAs) ========================

// Grid = dim3(kTopK * 32, 2) = dim3(256, 2) = 512 CTAs, 4 warps/CTA (128 threads = 12 warps/SM!).
// Each CTA handles 16 Up rows + 16 Gate rows across 1024 K-elements (256 per warp).
// Inline last-CTA arrival counter fuses split-0 + split-1 reduction + SwiGLU + quantize16 directly into (z, zs)!
__global__ void __launch_bounds__(128) fc1_m1_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ topk_ids,
    const uint8_t* __restrict__ w13,      // [E, 2*512, 1024] [Up, Gate]
    const uint8_t* __restrict__ s13,      // [E, 2*512, 128] swizzled
    const float* __restrict__ a1_inv,     // [E] or [1]
    const float* __restrict__ g1_alphas,  // [E]
    const float* __restrict__ a2_inv,     // [E] or [1]
    float* __restrict__ partial,          // [2, 8, 1024] (first 512 = up, next 512 = gate)
    int* __restrict__ counters,           // [256] self-resetting to 0
    uint32_t* __restrict__ z,             // [64 * 64]
    uint8_t* __restrict__ zs,             // [64 * 32]
    int num_experts,
    int a1_stride,
    int a2_stride) {
  __shared__ __align__(16) uint8_t ws[4][2][2304];  // [warp][0=up, 1=gate][16*144] = 18.4 KB
  __shared__ uint32_t xq[128];                      // 1024 K-elements -> 128 uint32
  __shared__ uint8_t xs[64];                        // 64 scale groups
  __shared__ float red[4][32];                      // [warp][0..15=up, 16..31=gate]
  __shared__ float s_act[16];
  __shared__ int s_is_last;

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const g = lane >> 2;
  int const t = lane & 3;

  int const route = blockIdx.x / kM1Fc1Pairs;
  int const tile16 = blockIdx.x % kM1Fc1Pairs;
  int const split = blockIdx.y;
  int const expert = topk_ids[route];
  bool const active = is_routed(expert, num_experts);

  uint32_t const row_up = tile16 * 16u;
  uint32_t const row_gate = kInter + row_up;
  uint32_t const k_chunk = split * 4u + warp;  // 0..7 (each chunk = 256 K-elements)
  const uint8_t* w_exp = w13 + static_cast<size_t>(active ? expert : 0) * (2 * kInter) * (kHidden / 2);
  const uint8_t* s_exp = s13 + static_cast<size_t>(active ? expert : 0) * (2 * kInter) * (kHidden / 16);

  // Wait for topk_ids first (small primary), trigger fc2 early, then kick off async 128B weight loads!
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (!active) return;

  cp_async_w16x256<kHidden>(ws[warp][0], w_exp, row_up, k_chunk, lane);
  cp_async_w16x256<kHidden>(ws[warp][1], w_exp, row_gate, k_chunk, lane);

  // Cooperatively quantize the 1024 K-elements of this split (64 blocks of 16).
  if (tid < 64) {
    float const g1_inv = a1_inv[expert * a1_stride];
    quantize16_bf16(x + split * 1024 + tid * 16, xq[2 * tid], xq[2 * tid + 1], xs[tid], g1_inv);
  }
  __syncthreads();

  uint32_t const s_up_base = sf_row_base<kHidden / 16>(row_up + g + (t & 1) * 8) + (k_chunk * 4u) * 512u;
  uint32_t const s_gt_base = sf_row_base<kHidden / 16>(row_gate + g + (t & 1) * 8) + (k_chunk * 4u) * 512u;

  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
  float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;

  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncwarp();
#pragma unroll
  for (uint32_t sub = 0; sub < 4; ++sub) {
    uint32_t a0, a1, a2, a3;
    load_a_frag(a0, a1, a2, a3, ws[warp][0] + sub * 32u, lane);
    uint32_t const sa = *reinterpret_cast<const uint32_t*>(s_exp + s_up_base + sub * 512u);
    uint32_t const sb = *reinterpret_cast<const uint32_t*>(xs + warp * 16u + sub * 4u);
    uint32_t const b0 = xq[warp * 32u + sub * 8u + t];
    uint32_t const b1 = xq[warp * 32u + sub * 8u + t + 4u];
    mma_nvfp4(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1, sa, sb);
  }

  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncwarp();
#pragma unroll
  for (uint32_t sub = 0; sub < 4; ++sub) {
    uint32_t a0, a1, a2, a3;
    load_a_frag(a0, a1, a2, a3, ws[warp][1] + sub * 32u, lane);
    uint32_t const sa = *reinterpret_cast<const uint32_t*>(s_exp + s_gt_base + sub * 512u);
    uint32_t const sb = *reinterpret_cast<const uint32_t*>(xs + warp * 16u + sub * 4u);
    uint32_t const b0 = xq[warp * 32u + sub * 8u + t];
    uint32_t const b1 = xq[warp * 32u + sub * 8u + t + 4u];
    mma_nvfp4(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, sa, sb);
  }

  if (t == 0) {
    red[warp][g] = u0;
    red[warp][g + 8] = u2;
    red[warp][16 + g] = g0;
    red[warp][16 + g + 8] = g2;
  }
  __syncthreads();

  if (tid < 32) {
    float const tot = __fadd_rn(__fadd_rn(red[0][tid], red[1][tid]), __fadd_rn(red[2][tid], red[3][tid]));
    int const is_gate = tid >> 4;
    int const n = tid & 15;
    float* dst = partial + (static_cast<int64_t>(split) * kTopK + route) * (2 * kInter);
    dst[is_gate * kInter + tile16 * 16 + n] = tot;
    __threadfence();
  }

  __syncthreads();
  if (tid == 0) {
    int const prev = atomicAdd(&counters[blockIdx.x], 1);
    s_is_last = (prev == kM1Fc1SplitK - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) return;

  if (tid == 0) {
    atomicExch(&counters[blockIdx.x], 0);
  }
  if (tid < 16) {
    const float* p0 = partial + static_cast<int64_t>(route) * (2 * kInter);
    const float* p1 = partial + static_cast<int64_t>(kTopK + route) * (2 * kInter);
    float const alpha = g1_alphas[expert];
    float const u_sum = __fadd_rn(__ldcg(p0 + tile16 * 16 + tid), __ldcg(p1 + tile16 * 16 + tid));
    float const g_sum = __fadd_rn(__ldcg(p0 + kInter + tile16 * 16 + tid), __ldcg(p1 + kInter + tile16 * 16 + tid));
    float const uv = bf16_round(u_sum * alpha);
    float const gv = bf16_round(g_sum * alpha);
    s_act[tid] = bf16_round((gv / (1.0f + expf(-gv))) * uv);
  }
  __syncthreads();
  if (tid == 0) {
    float const g2_inv = a2_inv[expert * a2_stride];
    quantize16(s_act, z[route * 64 + tile16 * 2], z[route * 64 + tile16 * 2 + 1], zs[route * 32 + tile16], g2_inv);
  }
}

// Grid = kTopK * 64 = 512 CTAs, 4 warps/CTA (128 threads = 12 warps/SM!).
// Each CTA handles 32 output rows (2 x 16) x 2 K-halves (256 each = 512 total). ZERO Split-K!
__global__ void __launch_bounds__(128) fc2_m1_kernel(
    const uint32_t* __restrict__ z,
    const uint8_t* __restrict__ zs,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ g2_alphas,
    __nv_bfloat16* __restrict__ routed,
    int num_experts) {
  __shared__ __align__(16) uint8_t ws[4][2304];  // 9.2 KB
  __shared__ float red[2][2][16];                // [tile_pair][k_half][16]

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const g = lane >> 2;
  int const t = lane & 3;
  int const wp = warp >> 1;      // 0 or 1 (which 16-row tile of the 32-row CTA)
  int const k_half = warp & 1;   // 0 or 1 (which 256-element K-half)

  int const route = blockIdx.x / 64;
  int const tile32 = blockIdx.x % 64;
  int const expert = topk_ids[route];
  bool const active = is_routed(expert, num_experts);

  uint32_t const row0 = tile32 * 32u + wp * 16u;
  const uint8_t* w_exp = w2 + static_cast<size_t>(active ? expert : 0) * kHidden * (kInter / 2);
  const uint8_t* s_exp = s2 + static_cast<size_t>(active ? expert : 0) * kHidden * (kInter / 16);

  // Preload w2 weights BEFORE PDL wait so fc2 prefetches overlap fc1 tail wave!
  if (active) {
    cp_async_w16x256<kInter>(ws[warp], w_exp, row0, k_half, lane);
  }
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (!active) return;

  uint32_t const s_base = sf_row_base<kInter / 16>(row0 + g + (t & 1) * 8) + (k_half * 4u) * 512u;
  const uint32_t* zr = z + route * 64 + k_half * 32;
  const uint8_t* zsr = zs + route * 32 + k_half * 16;

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncwarp();
#pragma unroll
  for (uint32_t sub = 0; sub < 4; ++sub) {
    uint32_t a0, a1, a2, a3;
    load_a_frag(a0, a1, a2, a3, ws[warp] + sub * 32u, lane);
    uint32_t const sa = *reinterpret_cast<const uint32_t*>(s_exp + s_base + sub * 512u);
    uint32_t const sb = __ldcg(reinterpret_cast<const uint32_t*>(zsr + sub * 4u));
    uint32_t const b0 = __ldcg(zr + sub * 8u + t);
    uint32_t const b1 = __ldcg(zr + sub * 8u + t + 4u);
    mma_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb);
  }

  if (t == 0) {
    red[wp][k_half][g] = d0;
    red[wp][k_half][g + 8] = d2;
  }
  __syncthreads();

  if (tid < 32) {
    int const p = tid >> 4;
    int const n = tid & 15;
    float const tot = __fadd_rn(red[p][0][n], red[p][1][n]);
    float const sc = g2_alphas[expert] * topk_weights[route];
    routed[static_cast<int64_t>(route) * kHidden + tile32 * 32 + tid] = __float2bfloat16_rn(tot * sc);
  }
}

// ======================== M = 2..8 Expert-Deduplicated Native FP4 Path ========================

// Grid = slots * 32 CTAs, 4 warps/CTA (128 threads).
// Each CTA handles 1 unique expert's (16 Up rows + 16 Gate rows) for ALL `count` (1..8) tokens
// simultaneously in N=8 of m16n8k64! Double-buffered Up/Gate cp.async hides x-quantization!
__global__ void __launch_bounds__(128) fc1_dedup_kernel(
    const __nv_bfloat16* __restrict__ x,
    const Routing* __restrict__ r,
    const uint8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const float* __restrict__ a1_inv,
    const float* __restrict__ g1_alphas,
    const float* __restrict__ a2_inv,
    uint32_t* __restrict__ z,
    uint8_t* __restrict__ zs,
    int a1_stride,
    int a2_stride) {
  union Smem {
    struct {
      __align__(16) uint8_t ws[4][2][2304];  // 18.4 KB double-buffered [warp][stage]
    } w;
    struct {
      float red_u[4][kSlotCap][16];          // 2 KB
      float red_g[4][kSlotCap][16];          // 2 KB
      float s_act[kSlotCap][16];             // 512 B
    } r;
  };
  __shared__ Smem smem;
  __shared__ uint32_t xq[4][kSlotCap][64];   // 8 KB [warp][tok][512 K / 8]
  __shared__ uint8_t xs[4][kSlotCap][32];    // 1 KB [warp][tok][512 K / 16]

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const g = lane >> 2;
  int const t = lane & 3;

  device::PDLWaitPrimary<true>();
  int const slot = blockIdx.x / kM1Fc1Pairs;
  if (slot >= r->slots) return;
  device::PDLTriggerSecondary<true>();
  int const tile16 = blockIdx.x % kM1Fc1Pairs;
  int const expert = r->expert[slot];
  int const count = r->count[slot];

  uint32_t const row_up = tile16 * 16u;
  uint32_t const row_gate = kInter + row_up;
  const uint8_t* w_exp = w13 + static_cast<size_t>(expert) * (2 * kInter) * (kHidden / 2);
  const uint8_t* s_exp = s13 + static_cast<size_t>(expert) * (2 * kInter) * (kHidden / 16);

  uint32_t const kc0 = warp * 2u;
  cp_async_w16x256<kHidden>(smem.w.ws[warp][0], w_exp, row_up, kc0, lane);
  cp_async_w16x256<kHidden>(smem.w.ws[warp][1], w_exp, row_gate, kc0, lane);

  float const g1_inv = a1_inv[expert * a1_stride];
  for (int tok = 0; tok < count; ++tok) {
    int const token_id = r->route[slot][tok] / kTopK;
    quantize16_bf16(
        x + static_cast<int64_t>(token_id) * kHidden + warp * 512 + lane * 16,
        xq[warp][tok][2 * lane],
        xq[warp][tok][2 * lane + 1],
        xs[warp][tok][lane],
        g1_inv);
  }
  __syncwarp();

  uint32_t const s_up_row = sf_row_base<kHidden / 16>(row_up + g + (t & 1) * 8);
  uint32_t const s_gt_row = sf_row_base<kHidden / 16>(row_gate + g + (t & 1) * 8);
  bool const tok_valid = g < count;

  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
  float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;

  // Step 0: Up(kc0)
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncwarp();
#pragma unroll
  for (uint32_t sub = 0; sub < 4; ++sub) {
    uint32_t a0, a1, a2, a3;
    load_a_frag(a0, a1, a2, a3, smem.w.ws[warp][0] + sub * 32u, lane);
    uint32_t const sa = *reinterpret_cast<const uint32_t*>(s_exp + s_up_row + (kc0 * 4u + sub) * 512u);
    uint32_t const sb = tok_valid ? *reinterpret_cast<const uint32_t*>(&xs[warp][g][sub * 4u]) : 0u;
    uint32_t const b0 = tok_valid ? xq[warp][g][sub * 8u + t] : 0u;
    uint32_t const b1 = tok_valid ? xq[warp][g][sub * 8u + t + 4u] : 0u;
    mma_nvfp4(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1, sa, sb);
  }
  __syncwarp();
  cp_async_w16x256<kHidden>(smem.w.ws[warp][0], w_exp, row_up, kc0 + 1u, lane);

  // Step 1: Gate(kc0)
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncwarp();
#pragma unroll
  for (uint32_t sub = 0; sub < 4; ++sub) {
    uint32_t a0, a1, a2, a3;
    load_a_frag(a0, a1, a2, a3, smem.w.ws[warp][1] + sub * 32u, lane);
    uint32_t const sa = *reinterpret_cast<const uint32_t*>(s_exp + s_gt_row + (kc0 * 4u + sub) * 512u);
    uint32_t const sb = tok_valid ? *reinterpret_cast<const uint32_t*>(&xs[warp][g][sub * 4u]) : 0u;
    uint32_t const b0 = tok_valid ? xq[warp][g][sub * 8u + t] : 0u;
    uint32_t const b1 = tok_valid ? xq[warp][g][sub * 8u + t + 4u] : 0u;
    mma_nvfp4(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, sa, sb);
  }
  __syncwarp();
  cp_async_w16x256<kHidden>(smem.w.ws[warp][1], w_exp, row_gate, kc0 + 1u, lane);

  // Step 2: Up(kc0+1)
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncwarp();
#pragma unroll
  for (uint32_t sub = 0; sub < 4; ++sub) {
    uint32_t a0, a1, a2, a3;
    load_a_frag(a0, a1, a2, a3, smem.w.ws[warp][0] + sub * 32u, lane);
    uint32_t const sa = *reinterpret_cast<const uint32_t*>(s_exp + s_up_row + ((kc0 + 1u) * 4u + sub) * 512u);
    uint32_t const sb = tok_valid ? *reinterpret_cast<const uint32_t*>(&xs[warp][g][16u + sub * 4u]) : 0u;
    uint32_t const b0 = tok_valid ? xq[warp][g][32u + sub * 8u + t] : 0u;
    uint32_t const b1 = tok_valid ? xq[warp][g][32u + sub * 8u + t + 4u] : 0u;
    mma_nvfp4(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1, sa, sb);
  }

  // Step 3: Gate(kc0+1)
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncwarp();
#pragma unroll
  for (uint32_t sub = 0; sub < 4; ++sub) {
    uint32_t a0, a1, a2, a3;
    load_a_frag(a0, a1, a2, a3, smem.w.ws[warp][1] + sub * 32u, lane);
    uint32_t const sa = *reinterpret_cast<const uint32_t*>(s_exp + s_gt_row + ((kc0 + 1u) * 4u + sub) * 512u);
    uint32_t const sb = tok_valid ? *reinterpret_cast<const uint32_t*>(&xs[warp][g][16u + sub * 4u]) : 0u;
    uint32_t const b0 = tok_valid ? xq[warp][g][32u + sub * 8u + t] : 0u;
    uint32_t const b1 = tok_valid ? xq[warp][g][32u + sub * 8u + t + 4u] : 0u;
    mma_nvfp4(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1, sa, sb);
  }
  __syncthreads();  // Ensure all warps finish reading smem.w.ws before reusing union for smem.r!

  // Write MMA outputs (SM80_16x8_Row: d0=(g, 2t), d1=(g, 2t+1), d2=(g+8, 2t), d3=(g+8, 2t+1)).
  int const tok0 = 2 * t;
  int const tok1 = 2 * t + 1;
  if (tok0 < count) {
    smem.r.red_u[warp][tok0][g] = u0;
    smem.r.red_u[warp][tok0][g + 8] = u2;
    smem.r.red_g[warp][tok0][g] = g0;
    smem.r.red_g[warp][tok0][g + 8] = g2;
  }
  if (tok1 < count) {
    smem.r.red_u[warp][tok1][g] = u1;
    smem.r.red_u[warp][tok1][g + 8] = u3;
    smem.r.red_g[warp][tok1][g] = g1;
    smem.r.red_g[warp][tok1][g + 8] = g3;
  }
  __syncthreads();

  if (tid < count * 16) {
    int const tok = tid >> 4;
    int const n = tid & 15;
    float const alpha = g1_alphas[expert];
    float const usum = __fadd_rn(
        __fadd_rn(smem.r.red_u[0][tok][n], smem.r.red_u[1][tok][n]),
        __fadd_rn(smem.r.red_u[2][tok][n], smem.r.red_u[3][tok][n]));
    float const gsum = __fadd_rn(
        __fadd_rn(smem.r.red_g[0][tok][n], smem.r.red_g[1][tok][n]),
        __fadd_rn(smem.r.red_g[2][tok][n], smem.r.red_g[3][tok][n]));
    float const uv = bf16_round(usum * alpha);
    float const gv = bf16_round(gsum * alpha);
    smem.r.s_act[tok][n] = bf16_round((gv / (1.0f + expf(-gv))) * uv);
  }
  __syncthreads();

  if (tid < count) {
    int const rt = r->route[slot][tid];
    float const g2_inv = a2_inv[expert * a2_stride];
    quantize16(smem.r.s_act[tid], z[rt * 64 + tile16 * 2], z[rt * 64 + tile16 * 2 + 1], zs[rt * 32 + tile16], g2_inv);
  }
}

// Grid = slots * 32 CTAs, 4 warps/CTA (128 threads).
// Each CTA handles 1 unique expert's 64 output rows (4 x 16: 16 rows per warp!) across all 512 K
// (2 double-buffered cp.async stages of 256 K) for ALL `count` (1..8) tokens!
// ZERO inter-warp smem reduction needed! Empty slots exit IMMEDIATELY before PDLWaitPrimary!
__global__ void __launch_bounds__(128) fc2_dedup_kernel(
    const uint32_t* __restrict__ z,
    const uint8_t* __restrict__ zs,
    const Routing* __restrict__ r,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ g2_alphas,
    __nv_bfloat16* __restrict__ routed) {
  __shared__ __align__(16) uint8_t ws[4][2][2304];  // 18.4 KB [warp][k_half]

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const g = lane >> 2;
  int const t = lane & 3;

  int const slot = blockIdx.x / 32;
  // `r` was produced by build_routing_kernel (2 kernels ago) -> exit immediately for empty slots!
  if (slot >= r->slots) return;
  int const tile64 = blockIdx.x % 32;
  int const expert = r->expert[slot];
  int const count = r->count[slot];

  uint32_t const row0 = tile64 * 64u + warp * 16u;
  const uint8_t* w_exp = w2 + static_cast<size_t>(expert) * kHidden * (kInter / 2);
  const uint8_t* s_exp = s2 + static_cast<size_t>(expert) * kHidden * (kInter / 16);

  // Preload BOTH K-halves (256 + 256 = 512 K) BEFORE PDLWaitPrimary so all w2 prefetches overlap fc1 tail wave!
  cp_async_w16x256<kInter>(ws[warp][0], w_exp, row0, 0u, lane);
  cp_async_w16x256<kInter>(ws[warp][1], w_exp, row0, 1u, lane);
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  uint32_t const s_row = sf_row_base<kInter / 16>(row0 + g + (t & 1) * 8);
  bool const tok_valid = g < count;
  int const rt_g = tok_valid ? r->route[slot][g] : 0;
  const uint32_t* zr = z + rt_g * 64;
  const uint8_t* zsr = zs + rt_g * 32;

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

  // K-half 0 (0..255)
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncwarp();
#pragma unroll
  for (uint32_t sub = 0; sub < 4; ++sub) {
    uint32_t a0, a1, a2, a3;
    load_a_frag(a0, a1, a2, a3, ws[warp][0] + sub * 32u, lane);
    uint32_t const sa = *reinterpret_cast<const uint32_t*>(s_exp + s_row + sub * 512u);
    uint32_t const sb = tok_valid ? __ldcg(reinterpret_cast<const uint32_t*>(zsr + sub * 4u)) : 0u;
    uint32_t const b0 = tok_valid ? __ldcg(zr + sub * 8u + t) : 0u;
    uint32_t const b1 = tok_valid ? __ldcg(zr + sub * 8u + t + 4u) : 0u;
    mma_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb);
  }

  // K-half 1 (256..511)
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncwarp();
#pragma unroll
  for (uint32_t sub = 0; sub < 4; ++sub) {
    uint32_t a0, a1, a2, a3;
    load_a_frag(a0, a1, a2, a3, ws[warp][1] + sub * 32u, lane);
    uint32_t const sa = *reinterpret_cast<const uint32_t*>(s_exp + s_row + (4u + sub) * 512u);
    uint32_t const sb = tok_valid ? __ldcg(reinterpret_cast<const uint32_t*>(zsr + 16u + sub * 4u)) : 0u;
    uint32_t const b0 = tok_valid ? __ldcg(zr + 32u + sub * 8u + t) : 0u;
    uint32_t const b1 = tok_valid ? __ldcg(zr + 32u + sub * 8u + t + 4u) : 0u;
    mma_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb);
  }

  // Direct register-to-global epilogue (ZERO smem reduction, ZERO __syncthreads()!)
  float const alpha = g2_alphas[expert];
  int const tok0 = 2 * t;
  int const tok1 = 2 * t + 1;
  if (tok0 < count) {
    int const rt = r->route[slot][tok0];
    float const sc = alpha * topk_weights[rt];
    routed[static_cast<int64_t>(rt) * kHidden + row0 + g] = __float2bfloat16_rn(d0 * sc);
    routed[static_cast<int64_t>(rt) * kHidden + row0 + g + 8] = __float2bfloat16_rn(d2 * sc);
  }
  if (tok1 < count) {
    int const rt = r->route[slot][tok1];
    float const sc = alpha * topk_weights[rt];
    routed[static_cast<int64_t>(rt) * kHidden + row0 + g] = __float2bfloat16_rn(d1 * sc);
    routed[static_cast<int64_t>(rt) * kHidden + row0 + g + 8] = __float2bfloat16_rn(d3 * sc);
  }
}

// ======================== M = 2..w4a16_max_m W4A16 BF16-Act Dedup Path ========================

// Grid = slots * 32 CTAs, 4 warps/CTA (128 threads, ONLY 18.4 KB smem -> 20 warps/SM!).
// Zero x-quantization, zero xq/xs smem, reads BF16 x directly & writes BF16 act directly!
__global__ void __launch_bounds__(128) fc1_dedup_w4a16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const Routing* __restrict__ r,
    const uint8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const float* __restrict__ a1_inv,
    const float* __restrict__ g1_alphas,
    __nv_bfloat16* __restrict__ act,
    int a1_stride) {
  union Smem {
    struct {
      __align__(16) uint8_t ws[4][2][2304];  // 18.4 KB double-buffered [warp][stage]
    } w;
    struct {
      float red_u[4][kSlotCap][16];          // 2 KB
      float red_g[4][kSlotCap][16];          // 2 KB
    } r;
  };
  __shared__ Smem smem;

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const g = lane >> 2;
  int const t = lane & 3;

  device::PDLWaitPrimary<true>();
  int const slot = blockIdx.x / kM1Fc1Pairs;
  if (slot >= r->slots) return;
  device::PDLTriggerSecondary<true>();
  int const tile16 = blockIdx.x % kM1Fc1Pairs;
  int const expert = r->expert[slot];
  int const count = r->count[slot];

  uint32_t const row_up = tile16 * 16u;
  uint32_t const row_gate = kInter + row_up;
  const uint8_t* w_exp = w13 + static_cast<size_t>(expert) * (2 * kInter) * (kHidden / 2);
  const uint8_t* s_exp = s13 + static_cast<size_t>(expert) * (2 * kInter) * (kHidden / 16);

  uint32_t const kc0 = warp * 2u;
  cp_async_w16x256<kHidden>(smem.w.ws[warp][0], w_exp, row_up, kc0, lane);
  cp_async_w16x256<kHidden>(smem.w.ws[warp][1], w_exp, row_gate, kc0, lane);

  uint32_t const s_up_lo = sf_row_base<kHidden / 16>(row_up + g);
  uint32_t const s_up_hi = sf_row_base<kHidden / 16>(row_up + g + 8);
  uint32_t const s_gt_lo = sf_row_base<kHidden / 16>(row_gate + g);
  uint32_t const s_gt_hi = sf_row_base<kHidden / 16>(row_gate + g + 8);
  uint32_t sc_u0_lo[4], sc_u0_hi[4], sc_g0_lo[4], sc_g0_hi[4];
  load_scales4(sc_u0_lo, sc_u0_hi, s_exp, s_up_lo, s_up_hi, kc0);
  load_scales4(sc_g0_lo, sc_g0_hi, s_exp, s_gt_lo, s_gt_hi, kc0);
  bool const tok_valid = g < count;
  int const tok_id = tok_valid ? (r->route[slot][g] / kTopK) : 0;
  const __nv_bfloat16* x_ptr0 = x + static_cast<int64_t>(tok_id) * kHidden + kc0 * 256 + 2 * t;
  const __nv_bfloat16* x_ptr1 = x_ptr0 + 256;

  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
  float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;

  // Step 0: Up(kc0)
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncwarp();
  mma_w16x256_bf16<false>(u0, u1, u2, u3, smem.w.ws[warp][0], sc_u0_lo, sc_u0_hi, x_ptr0, tok_valid, g, t);
  __syncwarp();
  cp_async_w16x256<kHidden>(smem.w.ws[warp][0], w_exp, row_up, kc0 + 1u, lane);
  load_scales4(sc_u0_lo, sc_u0_hi, s_exp, s_up_lo, s_up_hi, kc0 + 1u);

  // Step 1: Gate(kc0)
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncwarp();
  mma_w16x256_bf16<false>(g0, g1, g2, g3, smem.w.ws[warp][1], sc_g0_lo, sc_g0_hi, x_ptr0, tok_valid, g, t);
  __syncwarp();
  cp_async_w16x256<kHidden>(smem.w.ws[warp][1], w_exp, row_gate, kc0 + 1u, lane);
  load_scales4(sc_g0_lo, sc_g0_hi, s_exp, s_gt_lo, s_gt_hi, kc0 + 1u);

  // Step 2: Up(kc0+1)
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncwarp();
  mma_w16x256_bf16<false>(u0, u1, u2, u3, smem.w.ws[warp][0], sc_u0_lo, sc_u0_hi, x_ptr1, tok_valid, g, t);

  // Step 3: Gate(kc0+1)
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncwarp();
  mma_w16x256_bf16<false>(g0, g1, g2, g3, smem.w.ws[warp][1], sc_g0_lo, sc_g0_hi, x_ptr1, tok_valid, g, t);
  __syncthreads();  // Wait before reusing union smem.r!

  int const tok0 = 2 * t;
  int const tok1 = 2 * t + 1;
  if (tok0 < count) {
    smem.r.red_u[warp][tok0][g] = u0;
    smem.r.red_u[warp][tok0][g + 8] = u2;
    smem.r.red_g[warp][tok0][g] = g0;
    smem.r.red_g[warp][tok0][g + 8] = g2;
  }
  if (tok1 < count) {
    smem.r.red_u[warp][tok1][g] = u1;
    smem.r.red_u[warp][tok1][g + 8] = u3;
    smem.r.red_g[warp][tok1][g] = g1;
    smem.r.red_g[warp][tok1][g + 8] = g3;
  }
  __syncthreads();

  if (tid < count * 16) {
    int const tok = tid >> 4;
    int const n = tid & 15;
    int const rt = r->route[slot][tok];
    float const w_scale2 = g1_alphas[expert] * a1_inv[expert * a1_stride] * kEpilogueUnscale;
    float const usum = __fadd_rn(
        __fadd_rn(smem.r.red_u[0][tok][n], smem.r.red_u[1][tok][n]),
        __fadd_rn(smem.r.red_u[2][tok][n], smem.r.red_u[3][tok][n]));
    float const gsum = __fadd_rn(
        __fadd_rn(smem.r.red_g[0][tok][n], smem.r.red_g[1][tok][n]),
        __fadd_rn(smem.r.red_g[2][tok][n], smem.r.red_g[3][tok][n]));
    float const uv = bf16_round(usum * w_scale2);
    float const gv = bf16_round(gsum * w_scale2);
    act[static_cast<int64_t>(rt) * kInter + row_up + n] = __float2bfloat16_rn((gv / (1.0f + expf(-gv))) * uv);
  }
}

// Grid = slots * 32 CTAs, 4 warps/CTA (128 threads, 18.4 KB smem -> 20 warps/SM!).
// Zero inter-warp smem reduction, zero __syncthreads(), empty slots exit BEFORE PDLWaitPrimary!
__global__ void __launch_bounds__(128) fc2_dedup_w4a16_kernel(
    const __nv_bfloat16* __restrict__ act,
    const Routing* __restrict__ r,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ a2_inv,
    const float* __restrict__ g2_alphas,
    __nv_bfloat16* __restrict__ routed,
    int a2_stride) {
  __shared__ __align__(16) uint8_t ws[4][2][2304];  // 18.4 KB [warp][k_half]

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const g = lane >> 2;
  int const t = lane & 3;

  int const slot = blockIdx.x / 32;
  if (slot >= r->slots) return;
  int const tile64 = blockIdx.x % 32;
  int const expert = r->expert[slot];
  int const count = r->count[slot];

  uint32_t const row0 = tile64 * 64u + warp * 16u;
  const uint8_t* w_exp = w2 + static_cast<size_t>(expert) * kHidden * (kInter / 2);
  const uint8_t* s_exp = s2 + static_cast<size_t>(expert) * kHidden * (kInter / 16);

  uint32_t const s_lo = sf_row_base<kInter / 16>(row0 + g);
  uint32_t const s_hi = sf_row_base<kInter / 16>(row0 + g + 8);
  uint32_t sc0_lo[4], sc0_hi[4], sc1_lo[4], sc1_hi[4];
  cp_async_w16x256<kInter>(ws[warp][0], w_exp, row0, 0u, lane);
  cp_async_w16x256<kInter>(ws[warp][1], w_exp, row0, 1u, lane);
  load_scales4(sc0_lo, sc0_hi, s_exp, s_lo, s_hi, 0u);
  load_scales4(sc1_lo, sc1_hi, s_exp, s_lo, s_hi, 1u);
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  bool const tok_valid = g < count;
  int const rt_g = tok_valid ? r->route[slot][g] : 0;
  const __nv_bfloat16* a_ptr0 = act + static_cast<int64_t>(rt_g) * kInter + 2 * t;
  const __nv_bfloat16* a_ptr1 = a_ptr0 + 256;

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

  asm volatile("cp.async.wait_group 1;" ::: "memory");
  __syncwarp();
  mma_w16x256_bf16<true>(d0, d1, d2, d3, ws[warp][0], sc0_lo, sc0_hi, a_ptr0, tok_valid, g, t);

  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncwarp();
  mma_w16x256_bf16<true>(d0, d1, d2, d3, ws[warp][1], sc1_lo, sc1_hi, a_ptr1, tok_valid, g, t);

  float const w_scale2 = g2_alphas[expert] * a2_inv[expert * a2_stride] * kEpilogueUnscale;
  int const tok0 = 2 * t;
  int const tok1 = 2 * t + 1;
  if (tok0 < count) {
    int const rt = r->route[slot][tok0];
    float const tw = topk_weights[rt];
    routed[static_cast<int64_t>(rt) * kHidden + row0 + g] = __float2bfloat16_rn(bf16_round(d0 * w_scale2) * tw);
    routed[static_cast<int64_t>(rt) * kHidden + row0 + g + 8] = __float2bfloat16_rn(bf16_round(d2 * w_scale2) * tw);
  }
  if (tok1 < count) {
    int const rt = r->route[slot][tok1];
    float const tw = topk_weights[rt];
    routed[static_cast<int64_t>(rt) * kHidden + row0 + g] = __float2bfloat16_rn(bf16_round(d1 * w_scale2) * tw);
    routed[static_cast<int64_t>(rt) * kHidden + row0 + g + 8] = __float2bfloat16_rn(bf16_round(d3 * w_scale2) * tw);
  }
}


// ======================== Sum + Optional Fused Shared Gate Kernel ========================

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256) sum_kernel(
    const __nv_bfloat16* __restrict__ routed,
    const int* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate_w,
    __nv_bfloat16* __restrict__ out,
    int num_experts) {
  __shared__ float s_warp_dot[8];
  int const m = blockIdx.y;
  int const col = (blockIdx.x * 256 + threadIdx.x) * 8;
  float shared_g = 0.0f;
  if constexpr (HAS_SHARED) {
    shared_g = compute_shared_gate_cta(x + static_cast<int64_t>(m) * kHidden, shared_gate_w, col, s_warp_dot);
  }
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (col >= kHidden) return;

  uint4 v[kTopK];
  bool used[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    used[k] = is_routed(topk_ids[m * kTopK + k], num_experts);
    v[k] = used[k]
               ? __ldcg(reinterpret_cast<const uint4*>(routed + static_cast<int64_t>(m * kTopK + k) * kHidden + col))
               : make_uint4(0, 0, 0, 0);
  }
  float sum[8] = {};
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    if (!used[k]) continue;
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(p[j]);
      sum[2 * j] += f.x;
      sum[2 * j + 1] += f.y;
    }
  }
  if constexpr (HAS_SHARED) {
    uint4 sv = *reinterpret_cast<const uint4*>(shared_out + static_cast<int64_t>(m) * kHidden + col);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fs = __bfloat1622float2(sp[j]);
      sum[2 * j] = bf16_round(sum[2 * j]) + shared_g * fs.x;
      sum[2 * j + 1] = bf16_round(sum[2 * j + 1]) + shared_g * fs.y;
    }
  }
  uint4 o;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    op[j] = __floats2bfloat162_rn(sum[2 * j], sum[2 * j + 1]);
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * kHidden + col) = o;
}

// ======================== Host Launchers ========================

inline void run_compute(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView a1_inv,
    tvm::ffi::TensorView g1_alphas,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView a2_inv,
    tvm::ffi::TensorView g2_alphas,
    tvm::ffi::TensorView z,
    tvm::ffi::TensorView zs,
    tvm::ffi::TensorView routed,
    tvm::ffi::TensorView routing_buf,
    tvm::ffi::TensorView counters,
    int64_t max_slots,
    int64_t w4a16_max_m) {
  using namespace host;
  auto M = SymbolicSize{"tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({M, kTopK}).with_dtype<float>().with_device(device).verify(topk_weights);
  int const tokens = static_cast<int>(M.unwrap());
  RuntimeCheck(tokens >= 1 && tokens <= kMaxTokens, "nvfp4_moe_cutlass_lowm: 1..32 tokens");
  int const num_experts = static_cast<int>(w13.size(0));
  RuntimeCheck(num_experts <= kMaxExperts, "nvfp4_moe_cutlass_lowm: num_experts <= 256");
  RuntimeCheck(
      w13.size(1) == 2 * kInter && w13.size(2) == kHidden / 2 && w2.size(1) == kHidden && w2.size(2) == kInter / 2,
      "nvfp4_moe_cutlass_lowm: expected [E, 1024, 1024] / [E, 2048, 256] uint8 CUTLASS NVFP4 weights");
  TensorMatcher({kMaxRoutes, kHidden}).with_dtype<bf16_t>().with_device(device).verify(routed);
  TensorMatcher({kM1Fc1Counters}).with_dtype<int32_t>().with_device(device).verify(counters);

  int const slots = static_cast<int>(max_slots);
  int const a1_stride = a1_inv.size(0) == 1 ? 0 : 1;
  int const a2_stride = a2_inv.size(0) == 1 ? 0 : 1;
  auto const dev = device.unwrap();
  auto const* xp = static_cast<const __nv_bfloat16*>(x.data_ptr());
  auto const* ids = static_cast<const int*>(topk_ids.data_ptr());
  auto const* tw = static_cast<const float*>(topk_weights.data_ptr());
  auto const* w13p = static_cast<const uint8_t*>(w13.data_ptr());
  auto const* s13p = static_cast<const uint8_t*>(s13.data_ptr());
  auto const* w2p = static_cast<const uint8_t*>(w2.data_ptr());
  auto const* s2p = static_cast<const uint8_t*>(s2.data_ptr());
  auto const* a1p = static_cast<const float*>(a1_inv.data_ptr());
  auto const* g1p = static_cast<const float*>(g1_alphas.data_ptr());
  auto const* a2p = static_cast<const float*>(a2_inv.data_ptr());
  auto const* g2p = static_cast<const float*>(g2_alphas.data_ptr());
  auto* zp = static_cast<uint32_t*>(z.data_ptr());
  auto* zsp = static_cast<uint8_t*>(zs.data_ptr());
  auto* routedp = static_cast<__nv_bfloat16*>(routed.data_ptr());

  if (tokens == 1) {
    // Reuse `routed` ([64, 2048] bf16 = 256 KB) as float partial scratch ([2, 8, 1024] float = 64 KB) for fc1_m1!
    // fc2_m1 writes directly to `routed[0..8, 2048]` ONLY AFTER PDLWaitPrimary (after all fc1_m1 CTAs complete!).
    auto* fscratch = reinterpret_cast<float*>(routedp);
    LaunchKernel(dim3(kTopK * kM1Fc1Pairs, kM1Fc1SplitK, 1), 128, dev)
        .enable_pdl(true)(
            fc1_m1_splitk_kernel,
            xp,
            ids,
            w13p,
            s13p,
            a1p,
            g1p,
            a2p,
            fscratch,
            static_cast<int*>(counters.data_ptr()),
            zp,
            zsp,
            num_experts,
            a1_stride,
            a2_stride);
    LaunchKernel(kTopK * 64, 128, dev)
        .enable_pdl(true)(fc2_m1_kernel, zp, zsp, ids, tw, w2p, s2p, g2p, routedp, num_experts);
    return;
  }

  auto* rbuf = static_cast<Routing*>(routing_buf.data_ptr());
  LaunchKernel(1, 256, dev)
      .enable_pdl(true)(build_routing_kernel, ids, rbuf, tokens * kTopK, num_experts);
  if (tokens <= w4a16_max_m) {
    auto* actp = static_cast<__nv_bfloat16*>(z.data_ptr());
    LaunchKernel(slots * kM1Fc1Pairs, 128, dev)
        .enable_pdl(true)(fc1_dedup_w4a16_kernel, xp, rbuf, w13p, s13p, a1p, g1p, actp, a1_stride);
    LaunchKernel(slots * 32, 128, dev)
        .enable_pdl(true)(fc2_dedup_w4a16_kernel, actp, rbuf, tw, w2p, s2p, a2p, g2p, routedp, a2_stride);
  } else {
    LaunchKernel(slots * kM1Fc1Pairs, 128, dev)
        .enable_pdl(true)(fc1_dedup_kernel, xp, rbuf, w13p, s13p, a1p, g1p, a2p, zp, zsp, a1_stride, a2_stride);
    LaunchKernel(slots * 32, 128, dev)
        .enable_pdl(true)(fc2_dedup_kernel, zp, zsp, rbuf, tw, w2p, s2p, g2p, routedp);
  }
}

inline void run_sum(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView routed,
    tvm::ffi::TensorView out,
    int64_t num_experts) {
  using namespace host;
  auto M = SymbolicSize{"tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x).verify(out);
  TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  int const tokens = static_cast<int>(M.unwrap());
  LaunchKernel(dim3(1, tokens), 256, device.unwrap())
      .enable_pdl(true)(
          sum_kernel<false>,
          static_cast<const __nv_bfloat16*>(routed.data_ptr()),
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          nullptr,
          nullptr,
          static_cast<__nv_bfloat16*>(out.data_ptr()),
          static_cast<int>(num_experts));
}

inline void run_sum_shared(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView routed,
    tvm::ffi::TensorView shared_out,
    tvm::ffi::TensorView shared_gate_w,
    tvm::ffi::TensorView out,
    int64_t num_experts) {
  using namespace host;
  auto M = SymbolicSize{"tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x).verify(shared_out).verify(out);
  TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(shared_gate_w);
  int const tokens = static_cast<int>(M.unwrap());
  LaunchKernel(dim3(1, tokens), 256, device.unwrap())
      .enable_pdl(true)(
          sum_kernel<true>,
          static_cast<const __nv_bfloat16*>(routed.data_ptr()),
          static_cast<const int*>(topk_ids.data_ptr()),
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
          static_cast<const __nv_bfloat16*>(shared_gate_w.data_ptr()),
          static_cast<__nv_bfloat16*>(out.data_ptr()),
          static_cast<int>(num_experts));
}

inline void run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView a1_inv,
    tvm::ffi::TensorView g1_alphas,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView a2_inv,
    tvm::ffi::TensorView g2_alphas,
    tvm::ffi::TensorView z,
    tvm::ffi::TensorView zs,
    tvm::ffi::TensorView routed,
    tvm::ffi::TensorView routing_buf,
    tvm::ffi::TensorView counters,
    tvm::ffi::TensorView out,
    int64_t max_slots,
    int64_t w4a16_max_m) {
  run_compute(
      x, topk_ids, topk_weights, w13, s13, a1_inv, g1_alphas, w2, s2, a2_inv, g2_alphas, z, zs, routed, routing_buf, counters, max_slots, w4a16_max_m);
  run_sum(x, topk_ids, routed, out, w13.size(0));
}

}  // namespace sglang::nvfp4_moe_cutlass_lowm
