// src/kernels/cuda/draft_lmq.cu - Draft-only 1-bit sign lm_head screen + exact NVFP4 block-union rescore.
//
// Pipeline (100% CUDA-graph-safe, zero extra scratch VRAM by reusing Shared::hraw):
//   0. Quantize [M][K] BF16 activations -> [M][K/32][4] uint2 int8 (pre-packed in m16n8k32 B-fragment order) + xs[M].
//   1. 1-bit INT8 TC screen (mma.m16n8k32.s32.s8.s8.s32): 1 warp per 16 rows, 8 warps = one 128-row block,
//      zero SMEM in K loop, evict_first 128B coalesced loads (~160 MiB -> ~0.19 ms on RTX 5080), outputs blk_max[M][n_blks].
//   2. Pick top-B blocks per slot across all M slots -> deduplicated union blk_list[0..cnt-1] (cnt <= 512).
//   3. Exact NVFP4 BF16 TC rescore (mma.m16n8k16.f32.bf16.bf16.f32, narrow_bf16.cuh) over ONLY blk_list[0..cnt-1]
//      using a persistent grid of 252 CTAs (~6-14% of vocab -> ~0.10 ms).
//   4. Extract exact sorted top-K per slot into row_logprobs layout (`lp_out[m*stride + 2+2k] = id`,
//      `lp_out[m*stride + 3+2k] = logit - top1_logit`, shift-invariant for candidate_tree / candidate_path).
#include "basalt/kernels/draft_lmq.hpp"

#include "basalt/kernels/narrow_bf16.cuh"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

inline size_t up256(size_t x) noexcept { return (x + 255u) & ~(size_t) 255u; }

__device__ __forceinline__ float ue4m3_decode(uint32_t c) {
    c &= 0x7Fu;
    if (c == 0x7Fu) return 0.0f;
    return (c >= 8u) ? __uint_as_float((c << 20) + 0x3C000000u) : ((float) c * 0.001953125f);
}

__device__ __forceinline__ float e2m1_abs(uint32_t mag3) {
    constexpr float kTab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return kTab[mag3 & 7u];
}

__device__ __forceinline__ uint32_t ldg_ef_u32(const uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::evict_first.b32 %0, [%1];" : "=r"(v) : "l"(p));
#else
    v = __ldg(p);
#endif
    return v;
}

__device__ __forceinline__ void ld_nc32_bf16(const void* p, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w), "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(p));
#else
    lo = *reinterpret_cast<const uint4*>(p);
    hi = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(p) + 16);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                  unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt4_1b(uint32_t b4) {
    // LUT: 0 -> -100 (0x9C), 1 -> +100 (0x64)
    const uint32_t sel = (b4 & 1u) | (((b4 >> 1) & 1u) << 4) | (((b4 >> 2) & 1u) << 8) | (((b4 >> 3) & 1u) << 12);
    return __byte_perm(0x0000649Cu, 0u, sel);
}

// =============================================================================
// Load-time pack: NVFP4_PLANES -> 1-bit sign [K/64, N/16, 32] + row MAD scales
// Grid: dim3(N/16, K/64), 32 threads (1 warp per 16x64 tile).
// =============================================================================
__global__ __launch_bounds__(32) void lmq_pack_nvfp4_kernel(const uint8_t* __restrict__ head_w, int64_t N, int64_t K,
                                                            uint32_t* __restrict__ w1_out,
                                                            float* __restrict__ row_abs) {
    const int64_t tn = (int64_t) blockIdx.x;
    const int64_t kp2 = (int64_t) blockIdx.y;
    const int lane = (int) threadIdx.x;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int64_t r_lo = tn * 16 + group;
    const int64_t r_hi = r_lo + 8;
    const int64_t k0 = kp2 * 64;
    const int64_t half_k = K >> 1;
    const uint8_t* scales = head_w + nvfp4p::scale_offset(N, K);

    uint32_t bits = 0u;
    float abs_lo = 0.0f, abs_hi = 0.0f;

    // 4 consecutive 16-element groups: g = kp2*4 + s (s = 0..3).
    // Bit layout inside `bits` (32 bits):
    //   s=0: a0 (bits 0..3, r_lo), a1 (bits 4..7, r_hi)
    //   s=1: a2 (bits 8..11, r_lo), a3 (bits 12..15, r_hi)
    //   s=2: b0 (bits 16..19, r_lo), b1 (bits 20..23, r_hi)
    //   s=3: b2 (bits 24..27, r_lo), b3 (bits 28..31, r_hi)
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int64_t g = kp2 * 4 + s;
        const int64_t byte_off = (k0 + s * 16 + tid4 * 4) >> 1;
        const float sc_lo = ue4m3_decode(scales[nvfp4p::scale_index(r_lo, g, K)]);
        const float sc_hi = ue4m3_decode(scales[nvfp4p::scale_index(r_hi, g, K)]);
        const uint8_t lo_b0 = head_w[r_lo * half_k + byte_off];
        const uint8_t lo_b1 = head_w[r_lo * half_k + byte_off + 1];
        const uint8_t hi_b0 = head_w[r_hi * half_k + byte_off];
        const uint8_t hi_b1 = head_w[r_hi * half_k + byte_off + 1];

        const uint32_t q_lo[4] = {(uint32_t) (lo_b0 & 15u), (uint32_t) (lo_b0 >> 4),
                                  (uint32_t) (lo_b1 & 15u), (uint32_t) (lo_b1 >> 4)};
        const uint32_t q_hi[4] = {(uint32_t) (hi_b0 & 15u), (uint32_t) (hi_b0 >> 4),
                                  (uint32_t) (hi_b1 & 15u), (uint32_t) (hi_b1 >> 4)};
        uint32_t m_lo = 0u, m_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((q_lo[j] & 8u) == 0u) m_lo |= (1u << j);
            if ((q_hi[j] & 8u) == 0u) m_hi |= (1u << j);
            abs_lo += e2m1_abs(q_lo[j]) * sc_lo;
            abs_hi += e2m1_abs(q_hi[j]) * sc_hi;
        }
        bits |= (m_lo << (s * 8)) | (m_hi << (s * 8 + 4));
    }

    const int64_t tiles_n = N >> 4;
    w1_out[(kp2 * tiles_n + tn) * 32 + lane] = bits;

    abs_lo += __shfl_xor_sync(0xffffffffu, abs_lo, 1);
    abs_lo += __shfl_xor_sync(0xffffffffu, abs_lo, 2);
    abs_hi += __shfl_xor_sync(0xffffffffu, abs_hi, 1);
    abs_hi += __shfl_xor_sync(0xffffffffu, abs_hi, 2);
    if (tid4 == 0) {
        atomicAdd(row_abs + r_lo, abs_lo);
        atomicAdd(row_abs + r_hi, abs_hi);
    }
}

__global__ __launch_bounds__(256) void lmq_finalize_scl_kernel(float* __restrict__ row_scl,
                                                               const float* __restrict__ head_scale, int64_t N,
                                                               int64_t K) {
    const int64_t r = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (r >= N) return;
    const float gs = head_scale ? *head_scale : 1.0f;
    row_scl[r] = (row_scl[r] * (1.0f / (float) K) * gs) * 0.01f;   // / 100.0f for {-100, +100} LUT
}

// =============================================================================
// Stage 0: Quantize [M][K] BF16 -> [M][K/32][4] uint2 int8 (exact m16n8k32 B-fragment order) + xs[M]
// Grid: M, 256 threads.
// =============================================================================
__global__ __launch_bounds__(256) void lmq_quant_x_kernel(const uint16_t* __restrict__ act_bf16, int64_t K,
                                                          uint2* __restrict__ x_q8, float* __restrict__ xs) {
    pdl_wait();
    const int m = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const uint16_t* row = act_bf16 + (size_t) m * K;

    float amax = 0.0f;
    for (int i = tid; i < (int) K; i += 256) {
        const float v = __bfloat162float(__ushort_as_bfloat16(row[i]));
        amax = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float gmax = sm[0];
        for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, sm[w]);
        sm[0] = gmax;
        xs[m] = gmax > 0.0f ? gmax / 127.0f : 0.0f;
    }
    __syncthreads();

    const float inv = sm[0] > 0.0f ? 127.0f / sm[0] : 0.0f;
    const int n_k32 = (int) (K >> 5);
    const int total = n_k32 * 4;
    uint2* dst = x_q8 + (size_t) m * total;
    auto pack4 = [&](int k_off) -> uint32_t {
        uint32_t u = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float f = __bfloat162float(__ushort_as_bfloat16(row[k_off + j])) * inv;
            int q = __float2int_rn(f);
            q = max(-127, min(127, q));
            u |= ((uint32_t) (uint8_t) (int8_t) q) << (8 * j);
        }
        return u;
    };
    for (int idx = tid; idx < total; idx += 256) {
        const int k32 = idx >> 2;
        const int tid4 = idx & 3;
        const int kbase = k32 * 32 + tid4 * 4;
        dst[idx] = make_uint2(pack4(kbase), pack4(kbase + 16));
    }
}

// =============================================================================
// Stage 1: 1-bit INT8 Tensor Core screen -> blk_max[M][n_blks] (128-row blocks)
// Grid: N / 128, 256 threads (8 warps = 8 x 16 = 128 rows per block!).
// =============================================================================
template <int PASSES>
__global__ __launch_bounds__(256, 4) void lmq_screen1b_blkmax_kernel(const uint2* __restrict__ x_q8,
                                                                     const float* __restrict__ xs,
                                                                     const uint32_t* __restrict__ w1,
                                                                     const float* __restrict__ row_scl,
                                                                     float* __restrict__ blk_max,
                                                                     int M, int K, int N, int n_vocab) {
    pdl_wait();
    const int blk = (int) blockIdx.x;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int tn = blk * 8 + warp;
    const int tiles_n = N >> 4;
    const int n_kp2 = K >> 6;
    const int x_row_stride = (K >> 5) * 4;   // uint2 per row

    int d[PASSES][4] = {};
    const size_t w_stride = (size_t) tiles_n * 32;
    const uint32_t* gp = w1 + (size_t) tn * 32 + lane;
    const uint2* xp = x_q8 + (size_t) group * x_row_stride + tid4;

#pragma unroll 1
    for (int kp2 = 0; kp2 < n_kp2; ++kp2) {
        uint2 xv0[PASSES], xv1[PASSES];
#pragma unroll
        for (int q = 0; q < PASSES; ++q) {
            if (q * 8 + group < M) {
                xv0[q] = __ldg(xp + (size_t) (q * 8) * x_row_stride);
                xv1[q] = __ldg(xp + (size_t) (q * 8) * x_row_stride + 4);
            } else {
                xv0[q] = make_uint2(0u, 0u);
                xv1[q] = make_uint2(0u, 0u);
            }
        }
        xp += 8;
        const uint32_t bits = ldg_ef_u32(gp);
        gp += w_stride;
        const uint32_t a0 = prmt4_1b(bits),       a1 = prmt4_1b(bits >> 4);
        const uint32_t a2 = prmt4_1b(bits >> 8),  a3 = prmt4_1b(bits >> 12);
        const uint32_t b0 = prmt4_1b(bits >> 16), b1 = prmt4_1b(bits >> 20);
        const uint32_t b2 = prmt4_1b(bits >> 24), b3 = prmt4_1b(bits >> 28);
#pragma unroll
        for (int q = 0; q < PASSES; ++q) {
            mma_m16n8k32_s8(d[q], a0, a1, a2, a3, xv0[q].x, xv0[q].y);
            mma_m16n8k32_s8(d[q], b0, b1, b2, b3, xv1[q].x, xv1[q].y);
        }
    }

    // Reduce block max across all 128 rows for each m < M.
    // d[q][0..3] holds: (r_lo, m0), (r_lo, m0+1), (r_hi, m0), (r_hi, m0+1) where m0 = q*8 + tid4*2.
    const int r_lo = tn * 16 + group;
    const int r_hi = r_lo + 8;
    const float scl_lo = r_lo < n_vocab ? __ldg(row_scl + r_lo) : 0.0f;
    const float scl_hi = r_hi < n_vocab ? __ldg(row_scl + r_hi) : 0.0f;

    __shared__ float wmax[8][16];   // [warp][m]
    const int n_blks = N >> 7;
#pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        const int m0 = q * 8 + tid4 * 2;
        const int m1 = m0 + 1;
        const float v0_lo = r_lo < n_vocab ? (float) d[q][0] * scl_lo : -1e30f;
        const float v0_hi = r_hi < n_vocab ? (float) d[q][2] * scl_hi : -1e30f;
        const float v1_lo = r_lo < n_vocab ? (float) d[q][1] * scl_lo : -1e30f;
        const float v1_hi = r_hi < n_vocab ? (float) d[q][3] * scl_hi : -1e30f;
        float b0 = fmaxf(v0_lo, v0_hi);
        float b1 = fmaxf(v1_lo, v1_hi);
        // Reduce across group = 0..7 (xor offsets 4, 8, 16 keep tid4 fixed!)
        b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, 4));
        b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, 8));
        b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, 16));
        b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, 4));
        b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, 8));
        b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, 16));
        if (group == 0) {
            if (m0 < M) wmax[warp][m0] = b0 * xs[m0];
            if (m1 < M) wmax[warp][m1] = b1 * xs[m1];
        }
    }
    __syncthreads();
    if (threadIdx.x < (unsigned) M) {
        const int m = (int) threadIdx.x;
        float bm = wmax[0][m];
#pragma unroll
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, wmax[w][m]);
        blk_max[(size_t) m * n_blks + blk] = bm;
    }
}

// =============================================================================
// Stage 2: Pick top_b blocks per slot (M <= 16) -> deduplicated union blk_list[0..cnt-1]
// Grid: 1, 512 threads (warps 0..M-1 own slots 0..M-1).
// =============================================================================
__global__ __launch_bounds__(512) void lmq_pick_blks_kernel(const float* __restrict__ blk_max, int M, int n_blks,
                                                            int top_b, uint16_t* __restrict__ blk_list,
                                                            int* __restrict__ blk_cnt) {
    __shared__ uint32_t s_flag[64];   // covers up to 2048 blocks
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 64) s_flag[tid] = 0u;
    __syncthreads();

    if (warp < M) {
        const float* row = blk_max + (size_t) warp * n_blks;
        uint32_t used0 = 0u, used1 = 0u;   // covers up to 64 * 32 = 2048 blocks
        const int lim = min(top_b, 32);
        const int n_iter = (n_blks + 31) >> 5;
        for (int k = 0; k < lim; ++k) {
            float bv = -1e30f;
            int bi = -1, bj = -1;
            for (int j = 0; j < n_iter; ++j) {
                const int blk = j * 32 + lane;
                if (blk >= n_blks) break;
                const bool u = j < 32 ? ((used0 >> j) & 1u) : ((used1 >> (j - 32)) & 1u);
                if (!u) {
                    const float v = __ldg(row + blk);
                    if (v > bv) { bv = v; bi = blk; bj = j; }
                }
            }
            float wv = bv;
            int wi = bi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float pv = __shfl_xor_sync(0xffffffffu, wv, o);
                const int pi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }
            }
            if (wi >= 0 && bi == wi) {
                if (bj < 32) used0 |= (1u << bj);
                else used1 |= (1u << (bj - 32));
                atomicOr(&s_flag[wi >> 5], 1u << (wi & 31));
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = 0;
        const int nw = (n_blks + 31) >> 5;
        for (int w = 0; w < nw && cnt < DraftLmQ::kMaxResBlks; ++w) {
            uint32_t m = s_flag[w];
            while (m && cnt < DraftLmQ::kMaxResBlks) {
                const int b = __ffs((int) m) - 1;
                blk_list[cnt++] = (uint16_t) (w * 32 + b);
                m &= (m - 1u);
            }
        }
        *blk_cnt = cnt;
    }
}

// =============================================================================
// Stage 3: Exact NVFP4 BF16 Tensor Core rescore over ONLY blk_list[0..cnt-1]
// Persistent grid (252 CTAs), 256 threads (8 warps = 1 warp per 16 rows = 128 rows).
// Uses window_gemm's exact K-permuted m16n8k16 dot product + narrow_bf16 exact E2M1*UE4M3 decode.
// =============================================================================
template <int PASSES>
__global__ __launch_bounds__(256, 3) void lmq_rescore_nvfp4_kernel(const uint16_t* __restrict__ act_bf16,
                                                                   const uint8_t* __restrict__ head_w,
                                                                   const float* __restrict__ head_scale,
                                                                   const uint16_t* __restrict__ blk_list,
                                                                   const int* __restrict__ blk_cnt,
                                                                   float* __restrict__ res_vals,
                                                                   int M, int K, int N) {
    const int cnt = *blk_cnt;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int group = lane >> 2;
    const int c = lane & 3;
    const int64_t half_k = (int64_t) K >> 1;
    const int n_kc = K >> 6;
    const uint8_t* scales = head_w + nvfp4p::scale_offset(N, K);
    const float gs = head_scale ? *head_scale : 1.0f;
    constexpr int kOutStride = DraftLmQ::kMaxResBlks * 128;

    __shared__ float s_out[8][128];

    for (int idx = (int) blockIdx.x; idx < cnt; idx += (int) gridDim.x) {
        const int blk = (int) blk_list[idx];
        const int64_t r_lo = (int64_t) blk * 128 + warp * 16 + group;
        const int64_t r_hi = r_lo + 8;
        const uint8_t* p_lo = head_w + r_lo * half_k + c * 8;
        const uint8_t* p_hi = head_w + r_hi * half_k + c * 8;
        const uint8_t* sc_tile_base = scales + ((int64_t) blk * n_kc) * 512;
        const int sc_lo_off = (int) ((r_lo & 31) * 16 + ((r_lo & 127) >> 5) * 4 + c);
        const int sc_hi_off = (int) ((r_hi & 31) * 16 + ((r_hi & 127) >> 5) * 4 + c);

        float d[PASSES][4] = {};

#pragma unroll 1
        for (int kc = 0; kc < n_kc; ++kc) {
            const uint2 c0 = *reinterpret_cast<const uint2*>(p_lo + (size_t) kc * 32);
            const uint2 c8 = *reinterpret_cast<const uint2*>(p_hi + (size_t) kc * 32);
            const uint32_t s0b = sc_tile_base[(size_t) kc * 512 + sc_lo_off];
            const uint32_t s8b = sc_tile_base[(size_t) kc * 512 + sc_hi_off];
            const unsigned sc0 = e4m3x2_bf16x2(s0b | (s0b << 8));
            const unsigned sc8 = e4m3x2_bf16x2(s8b | (s8b << 8));

            unsigned w0_lo[4], w0_hi[4], w8_lo[4], w8_hi[4];
            e2m1x8_bf16x2_scaled(c0.x, sc0, w0_lo);
            e2m1x8_bf16x2_scaled(c0.y, sc0, w0_hi);
            e2m1x8_bf16x2_scaled(c8.x, sc8, w8_lo);
            e2m1x8_bf16x2_scaled(c8.y, sc8, w8_hi);

#pragma unroll
            for (int q = 0; q < PASSES; ++q) {
                const int m = q * 8 + group;
                uint4 xlo = make_uint4(0u, 0u, 0u, 0u), xhi = make_uint4(0u, 0u, 0u, 0u);
                if (m < M) {
                    ld_nc32_bf16(act_bf16 + (size_t) m * K + kc * 64 + c * 16, xlo, xhi);
                }
                mma_m16n8k16_bf16(d[q], w0_lo[0], w8_lo[0], w0_lo[1], w8_lo[1], xlo.x, xlo.y);
                mma_m16n8k16_bf16(d[q], w0_lo[2], w8_lo[2], w0_lo[3], w8_lo[3], xlo.z, xlo.w);
                mma_m16n8k16_bf16(d[q], w0_hi[0], w8_hi[0], w0_hi[1], w8_hi[1], xhi.x, xhi.y);
                mma_m16n8k16_bf16(d[q], w0_hi[2], w8_hi[2], w0_hi[3], w8_hi[3], xhi.z, xhi.w);
            }
        }

        // Coalesced write via SMEM [8][128]
        const int col_lo = warp * 16 + group;
        const int col_hi = col_lo + 8;
        const int m_local = c * 2;
#pragma unroll
        for (int q = 0; q < PASSES; ++q) {
            s_out[m_local][col_lo]     = d[q][0] * gs;
            s_out[m_local + 1][col_lo] = d[q][1] * gs;
            s_out[m_local][col_hi]     = d[q][2] * gs;
            s_out[m_local + 1][col_hi] = d[q][3] * gs;
            __syncthreads();
            const int m = q * 8 + warp;
            if (m < M) {
                const float* src = s_out[warp] + lane * 4;
                *reinterpret_cast<float4*>(res_vals + (size_t) m * kOutStride + idx * 128 + lane * 4) =
                    make_float4(src[0], src[1], src[2], src[3]);
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// Stage 4: Extract sorted top-K per slot into row_logprobs layout
// Grid: M, 256 threads. Writes lp_out[m*stride + 2 + 2*k] = id, lp_out[m*stride + 3 + 2*k] = val - top1_val.
// =============================================================================
__global__ __launch_bounds__(256) void lmq_exact_topk_to_lp_kernel(float* __restrict__ res_vals,
                                                                   const uint16_t* __restrict__ blk_list,
                                                                   const int* __restrict__ blk_cnt, int n_vocab,
                                                                   int top_k, int lp_stride,
                                                                   float* __restrict__ lp_out) {
    const int m = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int cnt = *blk_cnt;
    const int n_vals = cnt * 128;
    float* row = res_vals + (size_t) m * (DraftLmQ::kMaxResBlks * 128);
    float* out = lp_out + (size_t) m * lp_stride;

    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ float top0_val;

    if (tid == 0) {
        out[0] = 0.0f;
        out[1] = 0.0f;
        top0_val = 0.0f;
    }

    for (int k = 0; k < top_k; ++k) {
        float bv = -1e30f;
        int bl = -1;
        for (int i = tid; i < n_vals; i += 256) {
            const int tok = (int) blk_list[i >> 7] * 128 + (i & 127);
            if (tok >= n_vocab) continue;
            const float v = row[i];
            if (v > bv) { bv = v; bl = i; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int pl = __shfl_xor_sync(0xffffffffu, bl, o);
            if (pl >= 0 && (pv > bv || (pv == bv && (bl < 0 || pl < bl)))) { bv = pv; bl = pl; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bl; }
        __syncthreads();
        if (tid == 0) {
            float mv = -1e30f;
            int ml = -1;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (wi[w] >= 0 && (wv[w] > mv || (wv[w] == mv && (ml < 0 || wi[w] < ml)))) {
                    mv = wv[w];
                    ml = wi[w];
                }
            }
            if (ml >= 0) {
                row[ml] = -1e30f;
                const int tok = (int) blk_list[ml >> 7] * 128 + (ml & 127);
                if (k == 0) top0_val = mv;
                out[2 + 2 * k] = __int_as_float(tok);
                out[3 + 2 * k] = mv - top0_val;
            } else {
                out[2 + 2 * k] = __int_as_float(-1);
                out[3 + 2 * k] = -1e30f;
            }
        }
        __syncthreads();
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

size_t draft_lmq_scratch_bytes(int64_t rows, int64_t K) noexcept {
    const size_t x_q8_b = up256((size_t) DraftLmQ::kMaxRows * (size_t) (K >> 5) * 4u * sizeof(uint2));
    const size_t xs_b = up256((size_t) DraftLmQ::kMaxRows * sizeof(float));
    const size_t blk_max_b = up256((size_t) DraftLmQ::kMaxRows * (size_t) (rows >> 7) * sizeof(float));
    const size_t blk_list_b = up256((size_t) DraftLmQ::kMaxResBlks * sizeof(uint16_t));
    const size_t blk_cnt_b = 256u;
    const size_t res_vals_b = up256((size_t) DraftLmQ::kMaxRows * (size_t) DraftLmQ::kMaxResBlks * 128u * sizeof(float));
    return x_q8_b + xs_b + blk_max_b + blk_list_b + blk_cnt_b + res_vals_b;
}

void draft_lmq_pack_nvfp4(const uint8_t* head_w, const float* head_scale, int64_t rows, int64_t K,
                          uint32_t* w1, float* row_scl, void* stream) {
    if (!nvfp4p::fits(rows, K) || (rows >> 7) > DraftLmQ::kMaxVocabBlks) {
        basalt::log::error("basalt", "draft_lmq_pack_nvfp4: unsupported shape [%lld x %lld]", (long long) rows,
                           (long long) K);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    cudaMemsetAsync(row_scl, 0, (size_t) rows * sizeof(float), s);
    const dim3 grid((unsigned) (rows >> 4), (unsigned) (K >> 6));
    lmq_pack_nvfp4_kernel<<<grid, 32, 0, s>>>(head_w, rows, K, w1, row_scl);
    lmq_finalize_scl_kernel<<<(unsigned) ((rows + 255) / 256), 256, 0, s>>>(row_scl, head_scale, rows, K);
    check("draft_lmq_pack_nvfp4");
}

void draft_lmq_screen_rescore_nvfp4(const DraftLmQ& q, const uint8_t* head_w, const float* head_scale,
                                    const void* act_bf16, int M, int n_vocab, int top_k, int lp_stride,
                                    void* scratch, float* lp_out, void* stream) {
    if (!q.ready() || M <= 0 || M > DraftLmQ::kMaxRows || top_k <= 0 || top_k > DraftLmQ::kMaxTop) {
        basalt::log::error("basalt", "draft_lmq_screen_rescore_nvfp4: invalid M=%d top_k=%d", M, top_k);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_blks = (int) (q.rows >> 7);
    uint8_t* base = static_cast<uint8_t*>(scratch);
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = base;
        base += up256(bytes);
        return p;
    };
    uint2* x_q8 = reinterpret_cast<uint2*>(take((size_t) DraftLmQ::kMaxRows * (size_t) (q.K >> 5) * 4u * sizeof(uint2)));
    float* xs = reinterpret_cast<float*>(take((size_t) DraftLmQ::kMaxRows * sizeof(float)));
    float* blk_max = reinterpret_cast<float*>(take((size_t) DraftLmQ::kMaxRows * (size_t) n_blks * sizeof(float)));
    uint16_t* blk_list = reinterpret_cast<uint16_t*>(take((size_t) DraftLmQ::kMaxResBlks * sizeof(uint16_t)));
    int* blk_cnt = reinterpret_cast<int*>(take(sizeof(int)));
    float* res_vals = reinterpret_cast<float*>(
        take((size_t) DraftLmQ::kMaxRows * (size_t) DraftLmQ::kMaxResBlks * 128u * sizeof(float)));

    launch_pdl(lmq_quant_x_kernel, dim3((unsigned) M), dim3(256), 0, s,
               static_cast<const uint16_t*>(act_bf16), q.K, x_q8, xs);
    if (M <= 8) {
        launch_pdl(lmq_screen1b_blkmax_kernel<1>, dim3((unsigned) n_blks), dim3(256), 0, s,
                   x_q8, xs, q.w1, q.row_scl, blk_max, M, (int) q.K, (int) q.rows, n_vocab);
    } else {
        launch_pdl(lmq_screen1b_blkmax_kernel<2>, dim3((unsigned) n_blks), dim3(256), 0, s,
                   x_q8, xs, q.w1, q.row_scl, blk_max, M, (int) q.K, (int) q.rows, n_vocab);
    }
    lmq_pick_blks_kernel<<<1, 512, 0, s>>>(blk_max, M, n_blks, q.top_b, blk_list, blk_cnt);
    if (M <= 8) {
        lmq_rescore_nvfp4_kernel<1><<<252, 256, 0, s>>>(static_cast<const uint16_t*>(act_bf16), head_w, head_scale,
                                                        blk_list, blk_cnt, res_vals, M, (int) q.K, (int) q.rows);
    } else {
        lmq_rescore_nvfp4_kernel<2><<<252, 256, 0, s>>>(static_cast<const uint16_t*>(act_bf16), head_w, head_scale,
                                                        blk_list, blk_cnt, res_vals, M, (int) q.K, (int) q.rows);
    }
    lmq_exact_topk_to_lp_kernel<<<(unsigned) M, 256, 0, s>>>(res_vals, blk_list, blk_cnt, n_vocab, top_k, lp_stride,
                                                             lp_out);
    check("draft_lmq_screen_rescore_nvfp4");
}

}  // namespace basalt::kernels
