// SPDX-License-Identifier: Apache-2.0
// SM120 routed NVFP4 MoE for 1..8 tokens on Marlin-repacked experts (W4A16),
// specialized for hidden 2048, intermediate 512, top-8.
//
// Wave-2 RTX 5090 D optimizations (170 SMs):
// 1. M=1 Split-K fast path:
//    - gate_up_m1_splitk_kernel: 8 slots * 8 pairs * 8 split-K = 512 CTAs (3.01 waves on 170 SMs),
//      2 warps/CTA, kBatch=2, 1 KB smem -> followed by 8-CTA PDL-hidden reduce+SiLU.
//    - down_m1_splitk_kernel: 8 slots * 32 n_tiles * 2 split-K = 512 CTAs (3.01 waves on 170 SMs),
//      1 warp/CTA, kBatch=2 -> followed by fused sum_m1_splitk_kernel.
// 2. M=2..8 High-occupancy down_kernel:
//    - kBatch=2 (slashes ~48 regs/thread vs kBatch=8) and kWarps=2 (2x CTAs on 170 SMs)
//      to raise occupancy from 18.4% -> 45%+ and DRAM BW from 948 -> 1400+ GB/s.
// 3. Optional fused shared_expert_gate_sigmoid_mul_add inside sum_kernel (and sum_m1_splitk_kernel):
//    eliminates 40 separate elementwise launches + 40 full R+W of MoE output per forward!

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::nvfp4_moe_lowm {

namespace {

constexpr int kHidden = 2048;
constexpr int kInter = 512;
constexpr int kTopK = 8;
constexpr int kMaxTokens = 8;
constexpr int kMaxRoutes = kMaxTokens * kTopK;
constexpr int kTileN = 64;
constexpr int kTileK = 16;
constexpr int kTileWords = kTileN * kTileK / 8;
// Wave-2c: M=1 4-warp/CTA Split-K (2048 warps = 12 warps/SM -> 4x down occupancy!);
// M=2..8 kDownWarps=2 (576 active CTAs = 3.39 waves on 170 SMs) + kBatch=8 full MLP
// + 2-warp __match_any_sync bitmask routing!
constexpr int kDownWarps = 2;
constexpr int kDownThreads = kDownWarps * 32;
constexpr uint32_t kFull = 0xffffffffu;

constexpr int kUpNTiles = 2 * kInter / kTileN;
constexpr int kUpKTiles = kHidden / kTileK;      // 128
constexpr int kPairs = kInter / kTileN;          // 8
constexpr int kDownNTiles = kHidden / kTileN;    // 32
constexpr int kDownKTiles = kInter / kTileK;     // 32
constexpr int64_t kUpExpertWords = static_cast<int64_t>(kUpKTiles) * kUpNTiles * kTileWords;
constexpr int64_t kDownExpertWords = static_cast<int64_t>(kDownKTiles) * kDownNTiles * kTileWords;
constexpr float kGlobalToOut = 0x1p-111f;

// M=1 Split-K constants: 8*8*8 = 512 CTAs x 4 warps = 2048 warps (12 warps/SM) for gate_up,
// 8*32*2 = 512 CTAs x 4 warps = 2048 warps (12 warps/SM) for down!
constexpr int kM1UpSplitK = 8;
constexpr int kM1UpWarps = 4;
constexpr int kM1DownSplitK = 2;
constexpr int kM1DownWarps = 4;

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int kShift>
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t q) {
  uint32_t sign = kShift ? (q << kShift) & 0x80008000u : q & 0x80008000u;
  uint32_t magnitude = (kShift <= 6 ? q >> (6 - kShift) : q << (kShift - 6)) & 0x01C001C0u;
  return sign | magnitude;
}

template <int kByte>
__device__ __forceinline__ uint32_t nvfp4_scale(uint32_t word) {
  return __byte_perm(word, 0, 0x4040 | (kByte << 8) | kByte) * 16u + 0x6F806F80u;
}

__device__ __forceinline__ void fragments(const uint4& q, const uint2& s, uint32_t (&a)[4][4]) {
  uint32_t const qw[4] = {q.x, q.y, q.z, q.w};
  uint32_t const sw[2] = {s.x, s.y};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t s_lo, s_hi;
    if (w & 1) {
      s_lo = nvfp4_scale<1>(sw[w >> 1]);
      s_hi = nvfp4_scale<3>(sw[w >> 1]);
    } else {
      s_lo = nvfp4_scale<0>(sw[w >> 1]);
      s_hi = nvfp4_scale<2>(sw[w >> 1]);
    }
    a[w][0] = bf16x2_mul(e2m1_pair<12>(qw[w]), s_lo);
    a[w][1] = bf16x2_mul(e2m1_pair<4>(qw[w]), s_hi);
    a[w][2] = bf16x2_mul(e2m1_pair<8>(qw[w]), s_lo);
    a[w][3] = bf16x2_mul(e2m1_pair<0>(qw[w]), s_hi);
  }
}

__device__ __forceinline__ uint4 ldg_weight(const uint32_t* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ uint2 ldg_scale(const uint8_t* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

__device__ __forceinline__ bool is_routed(int id, int num_experts) {
  return static_cast<unsigned>(id) < static_cast<unsigned>(num_experts);
}

template <int kTok>
struct Routing {
  static constexpr int kRoutes = kTok * kTopK;
  int slots;
  int expert[kRoutes];
  int count[kRoutes];
  int route[kRoutes][kTok];
  int slot_of[kRoutes];
  int row_of[kRoutes];
};

template <int kTok>
__device__ __forceinline__ void build_routing_warp(const int* topk_ids, int routes, int num_experts, Routing<kTok>& r) {
  int const lane = threadIdx.x & 31;
  int const raw = lane < routes ? topk_ids[lane] : -1;
  bool const valid = is_routed(raw, num_experts);
  int const id = valid ? raw : 0x7fffffff;
  unsigned const same = __match_any_sync(kFull, id);
  bool const first = valid && (__ffs(same) - 1) == lane;
  int rank = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    int const other = device::warp::broadcast(id, j);
    bool const other_first = device::warp::broadcast(first, j);
    rank += (other_first && other < id) ? 1 : 0;
  }
  int const pos = __popc(same & ((1u << lane) - 1u));
  if (first) {
    r.expert[rank] = id;
    r.count[rank] = __popc(same);
  }
  if (valid) {
    r.route[rank][pos] = lane;
    r.slot_of[lane] = rank;
    r.row_of[lane] = pos;
  }
  unsigned const firsts = __ballot_sync(kFull, first);
  if (lane == 0) r.slots = __popc(firsts);
}

template <int kTok>
__device__ __forceinline__ void
build_routing(const int* topk_ids, int routes, int num_experts, Routing<kTok>& r, int* s_ids, unsigned* s_first_mask) {
  if constexpr (kTok <= 4) {
    if (threadIdx.x < 32) build_routing_warp(topk_ids, routes, num_experts, r);
    __syncthreads();
    return;
  } else {
    if (routes <= 32) {
      if (threadIdx.x < 32) build_routing_warp(topk_ids, routes, num_experts, r);
      __syncthreads();
      return;
    }
    // Fast 2-warp __match_any_sync bitmask routing for 33..64 routes (requires blockDim.x >= 64).
    int const i = threadIdx.x;
    int const lane = i & 31;
    int const warp = i >> 5;
    int const raw = i < routes ? topk_ids[i] : -1;
    bool const valid = is_routed(raw, num_experts);
    int const id = valid ? raw : 0x7fffffff;
    unsigned same = 0u;
    int pos_in_warp = 0;
    int count_self = 0;
    if (warp < 2) {
      same = __match_any_sync(kFull, id);
      pos_in_warp = __popc(same & ((1u << lane) - 1u));
      count_self = __popc(same);
      s_ids[i] = id;
    }
    __syncthreads();
    int pos = pos_in_warp;
    bool first = false;
    if (warp == 0) {
      first = valid && (pos == 0);
      unsigned const m0 = __ballot_sync(kFull, first);
      if (lane == 0) s_first_mask[0] = m0;
    } else if (warp == 1) {
      if (valid) {
        int prev = 0;
#pragma unroll 4
        for (int j = 0; j < 32; ++j)
          prev += (s_ids[j] == id) ? 1 : 0;
        pos += prev;
        first = (pos == 0);
      }
      unsigned const m1 = __ballot_sync(kFull, first);
      if (lane == 0) s_first_mask[1] = m1;
    }
    __syncthreads();
    if (valid && warp < 2) {
      unsigned const m0 = s_first_mask[0];
      unsigned const m1 = s_first_mask[1];
      int rank = 0;
      unsigned m = m0;
      while (m) {
        int const j = __ffs(m) - 1;
        m &= m - 1;
        rank += (s_ids[j] < id) ? 1 : 0;
      }
      m = m1;
      while (m) {
        int const j = __ffs(m) - 1;
        m &= m - 1;
        rank += (s_ids[32 + j] < id) ? 1 : 0;
      }
      if (first) {
        int count = count_self;
        if (warp == 0) {
          for (int j = 32; j < routes; ++j)
            count += (s_ids[j] == id) ? 1 : 0;
        }
        r.expert[rank] = id;
        r.count[rank] = count;
      }
      r.route[rank][pos] = i;
      r.slot_of[i] = rank;
      r.row_of[i] = pos;
    }
    if (i == 0) {
      r.slots = __popc(s_first_mask[0]) + __popc(s_first_mask[1]);
    }
    __syncthreads();
  }
}

__device__ __forceinline__ float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

// Compute sigmoid(dot(x[m], shared_gate_w)) across a 256-thread CTA (8 cols/thread, 256*8 = 2048).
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

// ======================== M = 1 Split-K Fast Path (512 CTAs) ========================

// Grid = dim3(kTopK * kPairs, kM1UpSplitK) = dim3(64, 8) = 512 CTAs, 4 warps/CTA (128 threads = 12 warps/SM!).
// Each CTA processes 16 k-tiles (4 per warp, single unrolled kBatch=4 burst) of one (expert route, 64-col gate/up pair),
// then uses an inline lock-free last-CTA arrival counter to reduce all 8 splits + SiLU*up directly into `act`
// with ZERO extra reduce kernel launch and unbroken PDL into down_m1_splitk_kernel!
__global__ void __launch_bounds__(kM1UpWarps * 32) gate_up_m1_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ topk_ids,
    const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ global_scale,
    float* __restrict__ partial,  // [kM1UpSplitK, kTopK, 2 * kInter]
    int* __restrict__ counters,   // [kTopK * kPairs] = [64], self-resetting to 0
    __nv_bfloat16* __restrict__ act,
    int num_experts) {
  __shared__ float red[kM1UpWarps][2 * kTileN];
  __shared__ int s_is_last;
  int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int const g = lane >> 2, t = lane & 3;
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  int const route = blockIdx.x / kPairs;
  int const pair = blockIdx.x % kPairs;
  int const split = blockIdx.y;
  int const expert = topk_ids[route];
  if (!is_routed(expert, num_experts)) return;

  constexpr int kPerSplit = kUpKTiles / kM1UpSplitK;     // 16
  constexpr int kPerWarp = kPerSplit / kM1UpWarps;       // 4
  int const k0 = split * kPerSplit + warp * kPerWarp;

  const uint32_t* w_gate =
      weight + expert * kUpExpertWords + (static_cast<int64_t>(k0) * kUpNTiles + pair) * kTileWords + lane * 4;
  const uint32_t* w_up = w_gate + kPairs * kTileWords;
  const uint8_t* s_gate =
      scales + (static_cast<int64_t>(expert) * kUpKTiles + k0) * (2 * kInter) + pair * kTileN + g * 8;
  const uint8_t* s_up = s_gate + kInter;
  const __nv_bfloat16* xrow = x + k0 * kTileK + 2 * t;

  float acc_g[4][4] = {}, acc_u[4][4] = {};
  uint4 qg[kPerWarp], qu[kPerWarp];
  uint2 sg[kPerWarp], su[kPerWarp];
  uint32_t b0[kPerWarp], b1[kPerWarp];
#pragma unroll
  for (int u = 0; u < kPerWarp; ++u) {
    int64_t const off = static_cast<int64_t>(u) * kUpNTiles * kTileWords;
    qg[u] = ldg_weight(w_gate + off);
    qu[u] = ldg_weight(w_up + off);
    sg[u] = ldg_scale(s_gate + u * (2 * kInter));
    su[u] = ldg_scale(s_up + u * (2 * kInter));
    b0[u] = g == 0 ? *reinterpret_cast<const uint32_t*>(xrow + u * kTileK) : 0u;
    b1[u] = g == 0 ? *reinterpret_cast<const uint32_t*>(xrow + u * kTileK + 8) : 0u;
  }
#pragma unroll
  for (int u = 0; u < kPerWarp; ++u) {
    uint32_t a[4][4];
    fragments(qg[u], sg[u], a);
#pragma unroll
    for (int w = 0; w < 4; ++w)
      mma(acc_g[w], a[w], b0[u], b1[u]);
    fragments(qu[u], su[u], a);
#pragma unroll
    for (int w = 0; w < 4; ++w)
      mma(acc_u[w], a[w], b0[u], b1[u]);
  }

  // Only row 0 (t == 0, i in {0, 2}) is active for M=1!
  if (t == 0) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      red[warp][w * 16 + g] = acc_g[w][0];
      red[warp][w * 16 + g + 8] = acc_g[w][2];
      red[warp][kTileN + w * 16 + g] = acc_u[w][0];
      red[warp][kTileN + w * 16 + g + 8] = acc_u[w][2];
    }
  }
  __syncthreads();

  // 128 threads write 64 gate + 64 up partials (1 float/thread, balanced 4-warp sum!)
  int const col = threadIdx.x & 63;
  int const is_up = threadIdx.x >> 6;
  int const rbase = is_up * kTileN + col;
  float const val = __fadd_rn(__fadd_rn(red[0][rbase], red[1][rbase]), __fadd_rn(red[2][rbase], red[3][rbase]));
  float* dst = partial + (static_cast<int64_t>(split) * kTopK + route) * (2 * kInter);
  dst[is_up * kInter + pair * kTileN + col] = val;

  // Ensure every thread's partial writes are globally visible in L2 before arrival increment.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    int const prev = atomicAdd(&counters[blockIdx.x], 1);
    s_is_last = (prev == kM1UpSplitK - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last arriving CTA atomically resets its counter to 0 in L2 (CUDA-graph-safe) and
  // performs deterministic balanced-tree reduction + SiLU*up directly into `act`.
  if (threadIdx.x == 0) {
    atomicExch(&counters[blockIdx.x], 0);
  }
  if (threadIdx.x < kTileN) {
    float const scale = __bfloat162float(global_scale[expert]) * kGlobalToOut;
    float gv[kM1UpSplitK], uv[kM1UpSplitK];
#pragma unroll
    for (int s = 0; s < kM1UpSplitK; ++s) {
      const float* base = partial + (static_cast<int64_t>(s) * kTopK + route) * (2 * kInter);
      gv[s] = __ldcg(base + pair * kTileN + col);
      uv[s] = __ldcg(base + kInter + pair * kTileN + col);
    }
#pragma unroll
    for (int width = kM1UpSplitK; width > 1; width >>= 1) {
#pragma unroll
      for (int s = 0; s < width / 2; ++s) {
        gv[s] = __fadd_rn(gv[2 * s], gv[2 * s + 1]);
        uv[s] = __fadd_rn(uv[2 * s], uv[2 * s + 1]);
      }
    }
    float const gval = bf16_round(gv[0] * scale);
    float const uval = bf16_round(uv[0] * scale);
    float const out_val = (gval / (1.0f + expf(-gval))) * uval;
    act[route * kInter + pair * kTileN + col] = __float2bfloat16_rn(out_val);
  }
}

// Grid = dim3(kTopK * kDownNTiles, kM1DownSplitK) = dim3(256, 2) = 512 CTAs, 4 warps/CTA (128 threads = 12 warps/SM!).
// Each warp handles 4 k-tiles in a single unrolled burst (4x occupancy vs 1-warp/CTA!).
__global__ void __launch_bounds__(kM1DownWarps * 32) down_m1_splitk_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int* __restrict__ topk_ids,
    const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    float* __restrict__ routed_partial,  // [kM1DownSplitK, kTopK, kHidden]
    int num_experts) {
  __shared__ float red[kM1DownWarps][kTileN];
  int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int const g = lane >> 2, t = lane & 3;
  int const route = blockIdx.x / kDownNTiles;
  int const n_tile = blockIdx.x % kDownNTiles;
  int const split = blockIdx.y;
  int const expert = topk_ids[route];
  bool const active = is_routed(expert, num_experts);

  constexpr int kPerSplit = kDownKTiles / kM1DownSplitK;  // 16
  constexpr int kPerWarp = kPerSplit / kM1DownWarps;      // 4
  int const k0 = split * kPerSplit + warp * kPerWarp;
  const uint32_t* w = weight + (active ? expert : 0) * kDownExpertWords + n_tile * kTileWords;
  const uint8_t* s = scales + static_cast<int64_t>(active ? expert : 0) * kDownKTiles * kHidden + n_tile * kTileN;
  if (active) {
    int const kt = k0 + (lane >> 3);
    prefetch_l2(w + static_cast<int64_t>(kt) * kDownNTiles * kTileWords + (lane & 7) * 16);
    if ((lane & 7) == 0) prefetch_l2(s + kt * kHidden);
  }
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (!active) return;

  const __nv_bfloat16* arow = act + route * kInter + k0 * kTileK + 2 * t;
  const uint32_t* wl = w + static_cast<int64_t>(k0) * kDownNTiles * kTileWords + lane * 4;
  const uint8_t* sl = s + k0 * kHidden + g * 8;
  float acc[4][4] = {};
  uint4 q[kPerWarp];
  uint2 sc[kPerWarp];
  uint32_t b0[kPerWarp], b1[kPerWarp];
#pragma unroll
  for (int u = 0; u < kPerWarp; ++u) {
    q[u] = ldg_weight(wl + static_cast<int64_t>(u) * kDownNTiles * kTileWords);
    sc[u] = ldg_scale(sl + u * kHidden);
    b0[u] = g == 0 ? __ldcg(reinterpret_cast<const unsigned int*>(arow + u * kTileK)) : 0u;
    b1[u] = g == 0 ? __ldcg(reinterpret_cast<const unsigned int*>(arow + u * kTileK + 8)) : 0u;
  }
#pragma unroll
  for (int u = 0; u < kPerWarp; ++u) {
    uint32_t a[4][4];
    fragments(q[u], sc[u], a);
#pragma unroll
    for (int ww = 0; ww < 4; ++ww)
      mma(acc[ww], a[ww], b0[u], b1[u]);
  }
  if (t == 0) {
#pragma unroll
    for (int ww = 0; ww < 4; ++ww) {
      red[warp][ww * 16 + g] = acc[ww][0];
      red[warp][ww * 16 + g + 8] = acc[ww][2];
    }
  }
  __syncthreads();
  if (threadIdx.x < kTileN) {
    int const col = threadIdx.x;
    float const tot = __fadd_rn(__fadd_rn(red[0][col], red[1][col]), __fadd_rn(red[2][col], red[3][col]));
    routed_partial[(static_cast<int64_t>(split) * kTopK + route) * kHidden + n_tile * kTileN + col] = tot;
  }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256) sum_m1_splitk_kernel(
    const float* __restrict__ routed_partial,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ global_scale,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate_w,
    __nv_bfloat16* __restrict__ out,
    int num_experts) {
  __shared__ float s_warp_dot[8];
  int const col = threadIdx.x * 8;
  float shared_g = 0.0f;
  if constexpr (HAS_SHARED) {
    // x and shared_gate_w are ready before down_m1 finishes; overlap dot with wait!
    shared_g = compute_shared_gate_cta(x, shared_gate_w, col, s_warp_dot);
  }
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  float sum[8] = {};
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    int const expert = topk_ids[k];
    if (!is_routed(expert, num_experts)) continue;
    float const gscale = __bfloat162float(global_scale[expert]) * kGlobalToOut;
    float const tw = topk_weights[k];
    const float* p0 = routed_partial + static_cast<int64_t>(k) * kHidden + col;
    const float* p1 = routed_partial + static_cast<int64_t>(kTopK + k) * kHidden + col;
    float4 a0 = *reinterpret_cast<const float4*>(p0);
    float4 a1 = *reinterpret_cast<const float4*>(p0 + 4);
    float4 b0 = *reinterpret_cast<const float4*>(p1);
    float4 b1 = *reinterpret_cast<const float4*>(p1 + 4);
    float v[8] = {a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w,
                  a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sum[j] += bf16_round(bf16_round(v[j] * gscale) * tw);
    }
  }
  if constexpr (HAS_SHARED) {
    uint4 sv = *reinterpret_cast<const uint4*>(shared_out + col);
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
  *reinterpret_cast<uint4*>(out + col) = o;
}

// ======================== M = 2..8 High-Occupancy Path ========================

template <int kUpWarps, int kTok>
__global__ void __launch_bounds__(kUpWarps * 32) gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ topk_ids,
    const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ global_scale,
    __nv_bfloat16* __restrict__ act,
    int tokens,
    int num_experts) {
  __shared__ Routing<kTok> r;
  __shared__ int s_ids[Routing<kTok>::kRoutes];
  __shared__ unsigned s_first_mask[2];
  __shared__ float red[kUpWarps][kTok][2 * kTileN];
  int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int const g = lane >> 2, t = lane & 3;
  device::PDLWaitPrimary<true>();
  build_routing(topk_ids, tokens * kTopK, num_experts, r, s_ids, s_first_mask);

  int const slot = blockIdx.x / kPairs, pair = blockIdx.x % kPairs;
  if (slot >= r.slots) return;
  int const expert = r.expert[slot];
  int const count = r.count[slot];
  constexpr int per = kUpKTiles / kUpWarps;
  int const k0 = warp * per;

  const uint32_t* w_gate =
      weight + expert * kUpExpertWords + (static_cast<int64_t>(k0) * kUpNTiles + pair) * kTileWords + lane * 4;
  const uint32_t* w_up = w_gate + kPairs * kTileWords;
  const uint8_t* s_gate =
      scales + (static_cast<int64_t>(expert) * kUpKTiles + k0) * (2 * kInter) + pair * kTileN + g * 8;
  const uint8_t* s_up = s_gate + kInter;
  int const token = g < count ? r.route[slot][g] / kTopK : -1;
  const __nv_bfloat16* xrow = x + (token >= 0 ? token : 0) * kHidden + k0 * kTileK + 2 * t;

  float acc_g[4][4] = {}, acc_u[4][4] = {};
  constexpr int kBatch = 4;
#pragma unroll
  for (int kb = 0; kb < per; kb += kBatch) {
    uint4 qg[kBatch], qu[kBatch];
    uint2 sg[kBatch], su[kBatch];
    uint32_t b0[kBatch], b1[kBatch];
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      int64_t const off = static_cast<int64_t>(kb + u) * kUpNTiles * kTileWords;
      qg[u] = ldg_weight(w_gate + off);
      qu[u] = ldg_weight(w_up + off);
      sg[u] = ldg_scale(s_gate + (kb + u) * (2 * kInter));
      su[u] = ldg_scale(s_up + (kb + u) * (2 * kInter));
      b0[u] = token >= 0 ? *reinterpret_cast<const uint32_t*>(xrow + (kb + u) * kTileK) : 0u;
      b1[u] = token >= 0 ? *reinterpret_cast<const uint32_t*>(xrow + (kb + u) * kTileK + 8) : 0u;
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      uint32_t a[4][4];
      fragments(qg[u], sg[u], a);
#pragma unroll
      for (int w = 0; w < 4; ++w)
        mma(acc_g[w], a[w], b0[u], b1[u]);
      fragments(qu[u], su[u], a);
#pragma unroll
      for (int w = 0; w < 4; ++w)
        mma(acc_u[w], a[w], b0[u], b1[u]);
    }
  }

#pragma unroll
  for (int w = 0; w < 4; ++w)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const row = 2 * t + (i & 1);
      int const n = w * 16 + g + (i >= 2 ? 8 : 0);
      if (row < count) {
        red[warp][row][n] = acc_g[w][i];
        red[warp][row][kTileN + n] = acc_u[w][i];
      }
    }
  __syncthreads();

  float const scale = __bfloat162float(global_scale[expert]) * kGlobalToOut;
  for (int i = threadIdx.x; i < count * kTileN; i += kUpWarps * 32) {
    int const row = i / kTileN, n = i % kTileN;
    float gate = 0.0f, up = 0.0f;
#pragma unroll
    for (int w = 0; w < kUpWarps; ++w) {
      gate += red[w][row][n];
      up += red[w][row][kTileN + n];
    }
    gate = bf16_round(gate * scale);
    up = bf16_round(up * scale);
    float const silu = gate / (1.0f + expf(-gate));
    act[static_cast<int64_t>(r.route[slot][row]) * kInter + pair * kTileN + n] = __float2bfloat16_rn(silu * up);
  }
  device::PDLTriggerSecondary<true>();
}

// M=2..8 down_kernel: kDownWarps = 4 (128 threads/CTA, 512 CTAs for M=8),
// kBatch = 8 (#pragma unroll) for maximum GDDR7 memory-level parallelism!
template <int kTok>
__global__ void __launch_bounds__(kDownThreads) down_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ global_scale,
    __nv_bfloat16* __restrict__ routed,
    int tokens,
    int num_experts) {
  __shared__ Routing<kTok> r;
  __shared__ int s_ids[Routing<kTok>::kRoutes];
  __shared__ unsigned s_first_mask[2];
  int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int const g = lane >> 2, t = lane & 3;
  build_routing(topk_ids, tokens * kTopK, num_experts, r, s_ids, s_first_mask);

  int const unit = blockIdx.x * kDownWarps + warp;
  bool const active = unit < r.slots * kDownNTiles;
  int const n_tile = unit % kDownNTiles;
  int const slot = active ? unit / kDownNTiles : 0;
  int const expert = r.expert[slot];
  int const count = r.count[slot];
  const uint32_t* w = weight + expert * kDownExpertWords + n_tile * kTileWords;
  const uint8_t* s = scales + static_cast<int64_t>(expert) * kDownKTiles * kHidden + n_tile * kTileN;
  if (active) {
    for (int kt = lane >> 2; kt < kDownKTiles; kt += 8) {
      prefetch_l2(w + static_cast<int64_t>(kt) * kDownNTiles * kTileWords + (lane & 3) * 32);
      if ((lane & 3) == 0) prefetch_l2(s + kt * kHidden);
    }
  }
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (!active) return;

  int const route = g < count ? r.route[slot][g] : -1;
  const __nv_bfloat16* arow = act + (route >= 0 ? route : 0) * kInter + 2 * t;
  const uint32_t* wl = w + lane * 4;
  const uint8_t* sl = s + g * 8;
  float acc[4][4] = {};
  constexpr int kBatch = 8;
#pragma unroll
  for (int kb = 0; kb < kDownKTiles; kb += kBatch) {
    uint4 q[kBatch];
    uint2 sc[kBatch];
    uint32_t b0[kBatch], b1[kBatch];
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      q[u] = ldg_weight(wl + static_cast<int64_t>(kb + u) * kDownNTiles * kTileWords);
      sc[u] = ldg_scale(sl + (kb + u) * kHidden);
      b0[u] = route >= 0 ? __ldcg(reinterpret_cast<const unsigned int*>(arow + (kb + u) * kTileK)) : 0u;
      b1[u] = route >= 0 ? __ldcg(reinterpret_cast<const unsigned int*>(arow + (kb + u) * kTileK + 8)) : 0u;
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      uint32_t a[4][4];
      fragments(q[u], sc[u], a);
#pragma unroll
      for (int ww = 0; ww < 4; ++ww)
        mma(acc[ww], a[ww], b0[u], b1[u]);
    }
  }

  float const scale = __bfloat162float(global_scale[expert]) * kGlobalToOut;
#pragma unroll
  for (int ww = 0; ww < 4; ++ww)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const row = 2 * t + (i & 1);
      int const n = ww * 16 + g + (i >= 2 ? 8 : 0);
      if (row < count) {
        int const rt = r.route[slot][row];
        routed[static_cast<int64_t>(rt) * kHidden + n_tile * kTileN + n] =
            __float2bfloat16_rn(bf16_round(acc[ww][i] * scale) * topk_weights[rt]);
      }
    }
}

// out[m] = bf16(sum_k routed[m * 8 + k]) (+ sigmoid(x[m] @ gate_w) * shared_out[m] when HAS_SHARED).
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

inline void
run_impl(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView g13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView g2,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView routed,
    tvm::ffi::TensorView counters,
    tvm::ffi::TensorView out,
    int64_t max_slots,
    const __nv_bfloat16* shared_out_ptr,
    const __nv_bfloat16* shared_gate_w_ptr,
    bool has_shared) {
  using namespace host;
  auto M = SymbolicSize{"tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x).verify(out);
  TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({M, kTopK}).with_dtype<float>().with_device(device).verify(topk_weights);
  int const tokens = static_cast<int>(M.unwrap());
  RuntimeCheck(tokens >= 1 && tokens <= kMaxTokens, "nvfp4_moe_lowm: 1..8 tokens");
  RuntimeCheck(
      w13.size(1) * w13.size(2) == kUpExpertWords && w2.size(1) * w2.size(2) == kDownExpertWords,
      "weights are not Marlin-packed 2048x1024 / 512x2048 NVFP4 experts");
  TensorMatcher({kMaxRoutes, kInter}).with_dtype<bf16_t>().with_device(device).verify(act);
  TensorMatcher({kMaxRoutes, kHidden}).with_dtype<bf16_t>().with_device(device).verify(routed);
  TensorMatcher({kTopK * kPairs}).with_dtype<int32_t>().with_device(device).verify(counters);
  int const slots = static_cast<int>(max_slots);
  int const num_experts = static_cast<int>(w13.size(0));
  auto const dev = device.unwrap();
  auto const* xp = static_cast<const __nv_bfloat16*>(x.data_ptr());
  auto const* ids = static_cast<const int*>(topk_ids.data_ptr());
  auto const* tw = static_cast<const float*>(topk_weights.data_ptr());
  auto* actp = static_cast<__nv_bfloat16*>(act.data_ptr());
  auto* outp = static_cast<__nv_bfloat16*>(out.data_ptr());

  if (tokens == 1) {
    // Reuse `routed` ([64, 2048] bf16 = 256 KB) as float scratch for M=1 split-K!
    // gate_up partial: [8, 8, 1024] float = 256 KB (exact fit in `routed`!).
    // down partial:    [2, 8, 2048] float = 128 KB (fits in first half of `routed`!).
    // Inline last-CTA arrival counter eliminates gate_up_m1_reduce_silu_kernel launch completely!
    auto* fscratch = reinterpret_cast<float*>(routed.data_ptr());
    LaunchKernel(dim3(kTopK * kPairs, kM1UpSplitK, 1), kM1UpWarps * 32, dev)
        .enable_pdl(true)(
            gate_up_m1_splitk_kernel,
            xp,
            ids,
            static_cast<const uint32_t*>(w13.data_ptr()),
            static_cast<const uint8_t*>(s13.data_ptr()),
            static_cast<const __nv_bfloat16*>(g13.data_ptr()),
            fscratch,
            static_cast<int*>(counters.data_ptr()),
            actp,
            num_experts);
    LaunchKernel(dim3(kTopK * kDownNTiles, kM1DownSplitK, 1), kM1DownWarps * 32, dev)
        .enable_pdl(true)(
            down_m1_splitk_kernel,
            static_cast<const __nv_bfloat16*>(actp),
            ids,
            static_cast<const uint32_t*>(w2.data_ptr()),
            static_cast<const uint8_t*>(s2.data_ptr()),
            fscratch,
            num_experts);
    if (has_shared) {
      LaunchKernel(1, 256, dev)
          .enable_pdl(true)(
              sum_m1_splitk_kernel<true>,
              static_cast<const float*>(fscratch),
              ids,
              tw,
              static_cast<const __nv_bfloat16*>(g2.data_ptr()),
              xp,
              shared_out_ptr,
              shared_gate_w_ptr,
              outp,
              num_experts);
    } else {
      LaunchKernel(1, 256, dev)
          .enable_pdl(true)(
              sum_m1_splitk_kernel<false>,
              static_cast<const float*>(fscratch),
              ids,
              tw,
              static_cast<const __nv_bfloat16*>(g2.data_ptr()),
              xp,
              nullptr,
              nullptr,
              outp,
              num_experts);
    }
    return;
  }

  bool const small = tokens <= 4;
  auto const gate_up = small ? gate_up_kernel<16, 4> : gate_up_kernel<8, 8>;
  LaunchKernel(slots * kPairs, (tokens <= 4 ? 16 : 8) * 32, dev)
      .enable_pdl(true)(
          gate_up,
          xp,
          ids,
          static_cast<const uint32_t*>(w13.data_ptr()),
          static_cast<const uint8_t*>(s13.data_ptr()),
          static_cast<const __nv_bfloat16*>(g13.data_ptr()),
          actp,
          tokens,
          num_experts);
  LaunchKernel((slots * kDownNTiles + kDownWarps - 1) / kDownWarps, kDownThreads, dev)
      .enable_pdl(true)(
          small ? down_kernel<4> : down_kernel<8>,
          static_cast<const __nv_bfloat16*>(actp),
          ids,
          tw,
          static_cast<const uint32_t*>(w2.data_ptr()),
          static_cast<const uint8_t*>(s2.data_ptr()),
          static_cast<const __nv_bfloat16*>(g2.data_ptr()),
          static_cast<__nv_bfloat16*>(routed.data_ptr()),
          tokens,
          num_experts);
  if (has_shared) {
    LaunchKernel(dim3(1, tokens), 256, dev)
        .enable_pdl(true)(
            sum_kernel<true>,
            static_cast<const __nv_bfloat16*>(routed.data_ptr()),
            ids,
            xp,
            shared_out_ptr,
            shared_gate_w_ptr,
            outp,
            num_experts);
  } else {
    LaunchKernel(dim3(1, tokens), 256, dev)
        .enable_pdl(true)(
            sum_kernel<false>,
            static_cast<const __nv_bfloat16*>(routed.data_ptr()),
            ids,
            xp,
            nullptr,
            nullptr,
            outp,
            num_experts);
  }
}

inline void
run_compute(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView g13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView g2,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView routed,
    tvm::ffi::TensorView counters,
    int64_t max_slots) {
  using namespace host;
  auto M = SymbolicSize{"tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({M, kTopK}).with_dtype<float>().with_device(device).verify(topk_weights);
  int const tokens = static_cast<int>(M.unwrap());
  RuntimeCheck(tokens >= 1 && tokens <= kMaxTokens, "nvfp4_moe_lowm: 1..8 tokens");
  RuntimeCheck(
      w13.size(1) * w13.size(2) == kUpExpertWords && w2.size(1) * w2.size(2) == kDownExpertWords,
      "weights are not Marlin-packed 2048x1024 / 512x2048 NVFP4 experts");
  TensorMatcher({kMaxRoutes, kInter}).with_dtype<bf16_t>().with_device(device).verify(act);
  TensorMatcher({kMaxRoutes, kHidden}).with_dtype<bf16_t>().with_device(device).verify(routed);
  TensorMatcher({kTopK * kPairs}).with_dtype<int32_t>().with_device(device).verify(counters);
  int const slots = static_cast<int>(max_slots);
  int const num_experts = static_cast<int>(w13.size(0));
  auto const dev = device.unwrap();
  auto const* xp = static_cast<const __nv_bfloat16*>(x.data_ptr());
  auto const* ids = static_cast<const int*>(topk_ids.data_ptr());
  auto const* tw = static_cast<const float*>(topk_weights.data_ptr());
  auto* actp = static_cast<__nv_bfloat16*>(act.data_ptr());

  if (tokens == 1) {
    auto* fscratch = reinterpret_cast<float*>(routed.data_ptr());
    LaunchKernel(dim3(kTopK * kPairs, kM1UpSplitK, 1), kM1UpWarps * 32, dev)
        .enable_pdl(true)(
            gate_up_m1_splitk_kernel,
            xp,
            ids,
            static_cast<const uint32_t*>(w13.data_ptr()),
            static_cast<const uint8_t*>(s13.data_ptr()),
            static_cast<const __nv_bfloat16*>(g13.data_ptr()),
            fscratch,
            static_cast<int*>(counters.data_ptr()),
            actp,
            num_experts);
    LaunchKernel(dim3(kTopK * kDownNTiles, kM1DownSplitK, 1), kM1DownWarps * 32, dev)
        .enable_pdl(true)(
            down_m1_splitk_kernel,
            static_cast<const __nv_bfloat16*>(actp),
            ids,
            static_cast<const uint32_t*>(w2.data_ptr()),
            static_cast<const uint8_t*>(s2.data_ptr()),
            fscratch,
            num_experts);
    return;
  }

  bool const small = tokens <= 4;
  auto const gate_up = small ? gate_up_kernel<16, 4> : gate_up_kernel<8, 8>;
  LaunchKernel(slots * kPairs, (tokens <= 4 ? 16 : 8) * 32, dev)
      .enable_pdl(true)(
          gate_up,
          xp,
          ids,
          static_cast<const uint32_t*>(w13.data_ptr()),
          static_cast<const uint8_t*>(s13.data_ptr()),
          static_cast<const __nv_bfloat16*>(g13.data_ptr()),
          actp,
          tokens,
          num_experts);
  LaunchKernel((slots * kDownNTiles + kDownWarps - 1) / kDownWarps, kDownThreads, dev)
      .enable_pdl(true)(
          small ? down_kernel<4> : down_kernel<8>,
          static_cast<const __nv_bfloat16*>(actp),
          ids,
          tw,
          static_cast<const uint32_t*>(w2.data_ptr()),
          static_cast<const uint8_t*>(s2.data_ptr()),
          static_cast<const __nv_bfloat16*>(g2.data_ptr()),
          static_cast<__nv_bfloat16*>(routed.data_ptr()),
          tokens,
          num_experts);
}

inline void
run_sum_shared(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView g2,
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
  TensorMatcher({M, kTopK}).with_dtype<float>().with_device(device).verify(topk_weights);
  TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(shared_gate_w);
  int const tokens = static_cast<int>(M.unwrap());
  auto const dev = device.unwrap();
  auto const* xp = static_cast<const __nv_bfloat16*>(x.data_ptr());
  auto const* ids = static_cast<const int*>(topk_ids.data_ptr());
  auto const* tw = static_cast<const float*>(topk_weights.data_ptr());
  auto const* so = static_cast<const __nv_bfloat16*>(shared_out.data_ptr());
  auto const* gw = static_cast<const __nv_bfloat16*>(shared_gate_w.data_ptr());
  auto* outp = static_cast<__nv_bfloat16*>(out.data_ptr());

  if (tokens == 1) {
    LaunchKernel(1, 256, dev)
        .enable_pdl(true)(
            sum_m1_splitk_kernel<true>,
            reinterpret_cast<const float*>(routed.data_ptr()),
            ids,
            tw,
            static_cast<const __nv_bfloat16*>(g2.data_ptr()),
            xp,
            so,
            gw,
            outp,
            static_cast<int>(num_experts));
  } else {
    LaunchKernel(dim3(1, tokens), 256, dev)
        .enable_pdl(true)(
            sum_kernel<true>,
            static_cast<const __nv_bfloat16*>(routed.data_ptr()),
            ids,
            xp,
            so,
            gw,
            outp,
            static_cast<int>(num_experts));
  }
}

inline void
run(tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView g13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView g2,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView routed,
    tvm::ffi::TensorView counters,
    tvm::ffi::TensorView out,
    int64_t max_slots) {
  run_impl(
      x, topk_ids, topk_weights, w13, s13, g13, w2, s2, g2, act, routed, counters, out, max_slots, nullptr, nullptr, false);
}

inline void
run_fused_shared(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView g13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView g2,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView routed,
    tvm::ffi::TensorView counters,
    tvm::ffi::TensorView shared_out,
    tvm::ffi::TensorView shared_gate_w,
    tvm::ffi::TensorView out,
    int64_t max_slots) {
  run_impl(
      x,
      topk_ids,
      topk_weights,
      w13,
      s13,
      g13,
      w2,
      s2,
      g2,
      act,
      routed,
      counters,
      out,
      max_slots,
      static_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
      static_cast<const __nv_bfloat16*>(shared_gate_w.data_ptr()),
      true);
}

}  // namespace sglang::nvfp4_moe_lowm
