// src/kernels/cuda/dense_ops_candidates_entry.cuh - the candidate path, the candidate tree and the compact tree,
// with their entry points.
#pragma once

#include "dense_ops_candidates.cuh"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {

void candidate_path(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred, const uint16_t* succ,
                    int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, const CandidateDraw& draw,
                    void* stream, const float* u_scale, const float* c_scale, float* pairs, const SelectorRows& sel,
                    const CandidateDraw* draw_dev) {
    if (n <= 0) return;
    if (top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_path: %d candidates of rank %d", top, rank);
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (pairs != nullptr && n <= 65535) {   // the positions are the pair launch's grid height
        launch_pdl(candidate_pairs_kernel<false>, dim3((unsigned) top, (unsigned) n), dim3((unsigned) (std::min(top, 32) * 32)), 0, st,
                   lp_rows, stride, top, h, pred, succ, rank, anchor, pairs, sel, u_scale, c_scale);
        if (draw_dev != nullptr)
            launch_pdl(candidate_walk_dev_kernel, dim3(1), dim3(kWalkThreads), 0, st, lp_rows, stride, top, anchor, n,
                       (const float*) pairs, ids, conf, draw_dev, u_scale, c_scale);
        else
            launch_pdl(candidate_walk_kernel, dim3(1), dim3(kWalkThreads), 0, st, lp_rows, stride, top, anchor, n, (const float*) pairs,
                       ids, conf, draw, u_scale, c_scale);
    } else {
        candidate_path_kernel<<<1, rank, 0, st>>>(lp_rows, stride, top, h, pred, succ, rank, anchor, n, ids, conf, draw,
                                                  u_scale, c_scale, 0, 0, 0, 0, sel, draw_dev);
    }
    check("candidate_path");
}

size_t candidate_path_pair_floats(int n, int top) { return (size_t) n * top * top; }

void candidate_path_slots(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred,
                          const uint16_t* succ, int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, int nslots,
                          int64_t lp_slot, int64_t h_slot, int64_t anchor_slot, int64_t out_slot, void* stream,
                          const SelectorRows& sel, const CandidateDraw* draws, const float* c_scale) {
    if (n <= 0 || nslots <= 0) return;
    if (top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_path_slots: %d candidates of rank %d", top, rank);
        std::exit(1);
    }
    candidate_path_kernel<<<nslots, rank, 0, (cudaStream_t) stream>>>(
        lp_rows, stride, top, h, pred, succ, rank, anchor, n, ids, conf, CandidateDraw{}, nullptr, c_scale, lp_slot, h_slot,
        anchor_slot, out_slot, sel, draws);
    check("candidate_path_slots");
}

__global__ void candidate_tree_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                      const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                      const int32_t* __restrict__ anchor, int max_depth, int n_nodes,
                                      DraftTree* __restrict__ out, const float* __restrict__ u_scale,
                                      const float* __restrict__ c_scale) {
    extern __shared__ float ph[];   // [rank]
    __shared__ float edge_s[64];
    __shared__ float best_score[32];
    __shared__ int best_index[32];
    __shared__ float pool_score[32 * 64];
    __shared__ int32_t pool_tok[32 * 64];
    __shared__ uint8_t pool_active[32 * 64];
    __shared__ float node_score[32];
    __shared__ float node_edge_p[32];
    __shared__ int32_t node_tok[32];
    __shared__ int32_t node_par[32];
    __shared__ int32_t node_dep[32];
    __shared__ int32_t expand_tok;
    __shared__ int32_t expand_dep;
    __shared__ float expand_base;

    const int r = threadIdx.x, lane = r & 31, warp = r >> 5, warps = blockDim.x >> 5;
    for (int i = r; i < n_nodes * top; i += blockDim.x) pool_active[i] = 0;
    if (r == 0) {
        node_tok[0] = *anchor;
        node_par[0] = -1;
        node_dep[0] = 0;
        node_score[0] = 0.0f;
        node_edge_p[0] = 1.0f;
        expand_tok = node_tok[0];
        expand_dep = 0;
        expand_base = 0.0f;
    }
    __syncthreads();

    auto expand_node = [&](int node_idx) {
        const int p = expand_dep;
        const int32_t prev = expand_tok;
        const float* row = lp_rows + (size_t) p * stride;
        ph[r] = prev >= 0 ? __uint_as_float((uint32_t) pred[(size_t) prev * rank + r] << 16) * h[(size_t) p * rank + r] : 0.0f;
        __syncthreads();
        for (int k = warp; k < top; k += warps) {
            const int32_t cand = __float_as_int(row[2 + 2 * k]);
            float v = 0.0f;
            if (cand >= 0) {
                for (int i = lane; i < rank; i += 32)
                    v += ph[i] * __uint_as_float((uint32_t) succ[(size_t) cand * rank + i] << 16);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) {
                const float us = u_scale ? u_scale[p] : 1.0f;
                const float cs = c_scale ? c_scale[p] : 1.0f;
                edge_s[k] = cand >= 0 ? tree_edge(p, us, row[3 + 2 * k], cs, v) : -INFINITY;
            }
        }
        __syncthreads();
        if (r == 0) {
            float m = -INFINITY;
            for (int k = 0; k < top; ++k)
                if (!isnan(edge_s[k]) && edge_s[k] > m) m = edge_s[k];
            float z = 0.0f;
            if (isfinite(m)) {
                for (int k = 0; k < top; ++k)
                    if (isfinite(edge_s[k])) z += expf(edge_s[k] - m);
            }
            const float lse = (isfinite(m) && z > 0.0f) ? m + logf(z) : 0.0f;
            const int base_idx = node_idx * top;
            for (int k = 0; k < top; ++k) {
                const int32_t cand = __float_as_int(row[2 + 2 * k]);
                if (cand >= 0 && isfinite(edge_s[k])) {
                    pool_score[base_idx + k] = expand_base + (edge_s[k] - lse);
                    pool_tok[base_idx + k] = cand;
                    pool_active[base_idx + k] = 1;
                } else {
                    pool_active[base_idx + k] = 0;
                }
            }
        }
        __syncthreads();
    };

    if (max_depth > 0 && n_nodes > 1) expand_node(0);

    for (int node = 1; node < n_nodes; ++node) {
        float score = -INFINITY;
        int index = -1;
        for (int idx = r; idx < node * top; idx += blockDim.x) {
            if (pool_active[idx] && pool_score[idx] > score) {
                score = pool_score[idx];
                index = idx;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_score = __shfl_xor_sync(0xffffffffu, score, offset);
            const int other_index = __shfl_xor_sync(0xffffffffu, index, offset);
            if (other_index >= 0 && (other_score > score || (other_score == score && (index < 0 || other_index < index)))) {
                score = other_score;
                index = other_index;
            }
        }
        if (lane == 0) {
            best_score[warp] = score;
            best_index[warp] = index;
        }
        __syncthreads();
        if (r == 0) {
            int best_idx = -1;
            float best_s = -INFINITY;
            for (int w = 0; w < warps; ++w) {
                const int idx = best_index[w];
                if (idx >= 0 && (best_score[w] > best_s || (best_score[w] == best_s && (best_idx < 0 || idx < best_idx)))) {
                    best_s = best_score[w];
                    best_idx = idx;
                }
            }
            if (best_idx >= 0) {
                pool_active[best_idx] = 0;
                const int par = best_idx / top;
                node_tok[node] = pool_tok[best_idx];
                node_par[node] = par;
                node_dep[node] = node_dep[par] + 1;
                node_score[node] = best_s;
                node_edge_p[node] = expf(best_s - node_score[par]);
            } else {
                node_tok[node] = 0;
                node_par[node] = 0;
                node_dep[node] = 1;
                node_score[node] = -INFINITY;
                node_edge_p[node] = 0.0f;
            }
            expand_tok = node_tok[node];
            expand_dep = node_dep[node];
            expand_base = node_score[node];
        }
        __syncthreads();
        if (node + 1 < n_nodes && expand_dep < max_depth) expand_node(node);
    }

    if (r == 0) {
        out->n_nodes = n_nodes;
        uint32_t m[32];
        for (int i = 0; i < n_nodes; ++i) {
            out->tokens[i] = node_tok[i];
            out->parent[i] = node_par[i];
            out->depth[i] = node_dep[i];
            out->edge_p[i] = node_edge_p[i];
            m[i] = (i == 0) ? 1u : (m[node_par[i]] | (1u << i));
            out->mask[i] = m[i];
        }
    }
}

// Grow the same tree as candidate_tree_kernel from the normalized rows. Each expanded node keeps
// its best remaining child, with the lowest pool index winning ties.
__global__ void __launch_bounds__(32) candidate_tree_pairs_kernel(
    const float* __restrict__ lp_rows, int stride, int top, const int32_t* __restrict__ anchor, int max_depth, int n_nodes,
    DraftTree* __restrict__ out, const float* __restrict__ pairs) {
    pdl_wait();
    __shared__ float pool[32 * 64];
    __shared__ float rb_score[32];
    __shared__ int rb_k[32];
    __shared__ float node_score[32];
    __shared__ float node_edge_p[32];
    __shared__ int32_t node_tok[32];
    __shared__ int32_t node_par[32];
    __shared__ int32_t node_dep[32];
    __shared__ int32_t node_k[32];   // a node's candidate in its row (the anchor's: 0)
    const int lane = threadIdx.x;
    const int32_t a0 = *anchor;

    // The highest score, then the lowest index. Row and pool indices both belong to lane index % 32.
    // Order the float bits as signed integers, tying the two zeros. Read the winner's original bits.
    const auto best = [](float& score, int& index) {
        const int bits = __float_as_int(score);
        const int key = bits < 0 ? -(bits & 0x7fffffff) : bits;
        const int top_key = __reduce_max_sync(0xffffffffu, key);
        const int win = __reduce_min_sync(0xffffffffu, key == top_key && index >= 0 ? index : 64);
        score = __shfl_sync(0xffffffffu, score, win & 31);
        index = win == 64 ? -1 : win;
    };
    // row n's best entry into rb_score[n], rb_k[n] (-1: none)
    const auto row_best = [&](int n) {
        float b = -INFINITY;
        int bk = -1;
        for (int k = lane; k < top; k += 32)
            if (pool[n * top + k] > b) b = pool[n * top + k], bk = k;
        best(b, bk);
        if (lane == 0) rb_score[n] = b, rb_k[n] = bk;
        __syncwarp();
    };
    // node n's children into its pool row, when it has them
    const auto expand = [&](int n) {
        const int p = node_dep[n];
        const float* nr = pairs + ((size_t) p * top + node_k[n]) * top;
        for (int k = lane; k < top; k += 32) pool[n * top + k] = node_score[n] + nr[k];
        __syncwarp();
        row_best(n);
    };
    if (lane == 0) {
        node_tok[0] = a0;
        node_par[0] = -1;
        node_dep[0] = 0;
        node_k[0] = 0;
        node_score[0] = 0.0f;
        node_edge_p[0] = 1.0f;
    }
    rb_k[lane] = -1;
    __syncwarp();
    if (max_depth > 0 && n_nodes > 1) expand(0);
    for (int node = 1; node < n_nodes; ++node) {
        int br = lane < node && rb_k[lane] >= 0 ? lane : -1;   // a row never expanded has no entries (nor a score)
        float b = br >= 0 ? rb_score[lane] : -INFINITY;
        best(b, br);
        if (br >= 0) {
            const int k = rb_k[br];
            __syncwarp();
            if (lane == 0) {
                pool[br * top + k] = -INFINITY;
                node_tok[node] = __float_as_int(lp_rows[(size_t) node_dep[br] * stride + 2 + 2 * k]);
                node_par[node] = br;
                node_dep[node] = node_dep[br] + 1;
                node_k[node] = k;
                node_score[node] = b;
                node_edge_p[node] = expf(b - node_score[br]);
            }
            __syncwarp();
            row_best(br);
            if (node + 1 < n_nodes && node_dep[node] < max_depth) expand(node);
        } else {
            if (lane == 0) {
                node_tok[node] = 0;
                node_par[node] = 0;
                node_dep[node] = 1;
                node_k[node] = 0;
                node_score[node] = -INFINITY;
                node_edge_p[node] = 0.0f;
            }
            __syncwarp();
        }
    }
    if (lane == 0) {
        out->n_nodes = n_nodes;
        uint32_t m[32];
        for (int i = 0; i < n_nodes; ++i) {
            out->tokens[i] = node_tok[i];
            out->parent[i] = node_par[i];
            out->depth[i] = node_dep[i];
            out->edge_p[i] = node_edge_p[i];
            m[i] = (i == 0) ? 1u : (m[node_par[i]] | (1u << i));
            out->mask[i] = m[i];
        }
    }
}

void candidate_tree(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred, const uint16_t* succ,
                    int rank, const int32_t* anchor, int max_depth, int n_nodes, DraftTree* out, void* stream,
                    const float* u_scale, const float* c_scale, float* pairs) {
    if (n_nodes <= 0 || n_nodes > 32 || top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_tree: invalid n_nodes=%d top=%d rank=%d", n_nodes, top, rank);
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (pairs != nullptr && max_depth > 0 && max_depth <= 65535) {   // the depths are the pair launch's grid height
        static const bool use_smem = [] {
            const char* v = std::getenv("BASALT_CAND_SMEM");
            return !v || !*v || (std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0);
        }();
        const size_t smem_bytes = (size_t) rank * sizeof(float) + 2u * (size_t) top * (size_t) rank * sizeof(uint16_t) +
                                  3u * (size_t) top * sizeof(float);
        if (use_smem && top <= 32 && smem_bytes <= 48u * 1024u) {
            launch_pdl(candidate_pairs_tree_smem_kernel, dim3((unsigned) max_depth), dim3((unsigned) (top * 32)),
                       smem_bytes, st, lp_rows, stride, top, h, pred, succ, rank, anchor, pairs, u_scale, c_scale);
        } else {
            launch_pdl(candidate_pairs_kernel<true>, dim3((unsigned) top, (unsigned) max_depth),
                       dim3((unsigned) (std::min(top, 32) * 32)), 0, st, lp_rows, stride, top, h, pred, succ, rank,
                       anchor, pairs, SelectorRows{}, u_scale, c_scale);
        }
        launch_pdl(candidate_tree_pairs_kernel, dim3(1), dim3(32), 0, st, lp_rows, stride, top, anchor, max_depth,
                   n_nodes, out, (const float*) pairs);
    } else {
        candidate_tree_kernel<<<1, rank, (size_t) rank * sizeof(float), st>>>(lp_rows, stride, top, h, pred, succ, rank, anchor,
                                                                               max_depth, n_nodes, out, u_scale, c_scale);
    }
    check("candidate_tree");
}

// Grow a stochastic without-replacement UBTree (n_nodes <= 32, top <= 16) from normalized `pairs` and device `ctl`.
// Each node `u` maintains remaining un-drawn proposal weights `qw[u][k]` and expected value of its next child:
//   opt[u] = np[u] * (sum_k qw[u][k] * p_est[u][k]) / (sum_k qw[u][k]).
// Notice opt[u] does NOT depend on which token will be drawn next; the child index k is drawn AFTER choosing parent u,
// making multi-round without-replacement rejection sampling 100% distribution-exact.
__global__ void __launch_bounds__(32) candidate_tree_stoch_pairs_kernel(
    const float* __restrict__ lp_rows, int stride, int top, const int32_t* __restrict__ anchor, int max_depth, int n_nodes,
    DraftTree* __restrict__ out, StochTreeData* __restrict__ sdata, const StochTreeCtl* __restrict__ ctl,
    const float* __restrict__ pairs) {
    pdl_wait();
    constexpr int kN = StochTreeData::kMaxNodes;
    constexpr int kT = StochTreeData::kMaxTop;
    __shared__ float p_est[kN][kT];
    __shared__ float qw[kN][kT];
    __shared__ float opt[kN];
    __shared__ float np[kN];
    __shared__ int32_t node_tok[kN];
    __shared__ int32_t node_par[kN];
    __shared__ int32_t node_dep[kN];
    __shared__ int32_t node_k[kN];
    __shared__ float node_edge_p[kN];
    __shared__ uint8_t n_ch[kN];
    __shared__ uint8_t ch_pick[kN][kT];

    const int lane = (int) threadIdx.x;
    const int32_t a0 = *anchor;
    const StochTreeCtl c = *ctl;
    const float gamma = c.gamma > 0.01f ? c.gamma : 0.01f;
    const int T = top < kT ? top : kT;

    if (lane < kN) {
        opt[lane] = -1.0f;
        np[lane] = 0.0f;
        n_ch[lane] = 0;
    }
    if (lane == 0) {
        node_tok[0] = a0;
        node_par[0] = -1;
        node_dep[0] = 0;
        node_k[0] = 0;
        np[0] = 1.0f;
        node_edge_p[0] = 1.0f;
        sdata->top = T;
    }
    __syncwarp();

    auto recompute_opt = [&](int u) {
        const float w = lane < T ? qw[u][lane] : 0.0f;
        const float e = lane < T ? w * p_est[u][lane] : 0.0f;
        float sw = w, se = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sw += __shfl_xor_sync(0xffffffffu, sw, o);
            se += __shfl_xor_sync(0xffffffffu, se, o);
        }
        if (lane == 0) opt[u] = sw > 0.0f ? np[u] * (se / sw) : -1.0f;
        __syncwarp();
    };

    auto expand_node = [&](int u) {
        const int d = node_dep[u];
        if (d >= max_depth) {
            if (lane < kT) {
                sdata->q_ids[u * kT + lane] = -1;
                sdata->q_p[u * kT + lane] = 0.0f;
            }
            if (lane == 0) opt[u] = -1.0f;
            __syncwarp();
            return;
        }
        const float* nr = pairs + ((size_t) d * top + node_k[u]) * top;
        const float* lprow = lp_rows + (size_t) d * stride;
        const float v = lane < T ? nr[lane] : -INFINITY;
        float mx = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane < kT) {
            const int32_t cid = lane < T ? __float_as_int(lprow[2 + 2 * lane]) : -1;
            const bool valid = lane < T && cid >= 0 && isfinite(v) && isfinite(mx);
            const float pe = valid ? expf(v) : 0.0f;
            const float qv = valid ? expf(gamma * (v - mx)) : 0.0f;
            p_est[u][lane] = pe;
            qw[u][lane] = qv;
            sdata->q_ids[u * kT + lane] = valid ? cid : -1;
            sdata->q_p[u * kT + lane] = qv;
        }
        __syncwarp();
        recompute_opt(u);
    };

    if (max_depth > 0 && n_nodes > 1) expand_node(0);
    else if (lane < kT) {
        sdata->q_ids[lane] = -1;
        sdata->q_p[lane] = 0.0f;
    }

    for (int node = 1; node < n_nodes; ++node) {
        // Choose parent u in [0, node) maximizing opt[u] (tie-break: lower u)
        float ov = lane < node ? opt[lane] : -2.0f;
        int oi = lane < node ? lane : -1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffffffffu, ov, o);
            const int pi = __shfl_xor_sync(0xffffffffu, oi, o);
            if (pi >= 0 && (pv > ov || (pv == ov && (oi < 0 || pi < oi)))) { ov = pv; oi = pi; }
        }
        const int u = (oi >= 0 && ov > 0.0f) ? oi : -1;
        if (u >= 0) {
            if (lane == 0) {
                float wsum = 0.0f;
                for (int k = 0; k < T; ++k) wsum += qw[u][k];
                const float r = philox_uniform(c.seed, c.counter, kPhiloxTreeDraft + (uint32_t) node) * wsum;
                float cum = 0.0f;
                int k = -1;
                for (int i = 0; i < T; ++i) {
                    if (qw[u][i] <= 0.0f) continue;
                    k = i;
                    cum += qw[u][i];
                    if (r < cum) break;
                }
                if (k < 0) k = 0;
                const int du = node_dep[u];
                const int32_t cid = __float_as_int(lp_rows[(size_t) du * stride + 2 + 2 * k]);
                node_tok[node] = cid >= 0 ? cid : 0;
                node_par[node] = u;
                node_dep[node] = du + 1;
                node_k[node] = k;
                np[node] = np[u] * p_est[u][k];
                node_edge_p[node] = p_est[u][k];
                const uint8_t ci = n_ch[u];
                if (ci < kT) {
                    ch_pick[u][ci] = (uint8_t) k;
                    n_ch[u] = (uint8_t) (ci + 1);
                }
                qw[u][k] = 0.0f;
            }
            __syncwarp();
            recompute_opt(u);
            if (node + 1 < n_nodes) expand_node(node);
            else if (lane < kT) {
                sdata->q_ids[node * kT + lane] = -1;
                sdata->q_p[node * kT + lane] = 0.0f;
            }
        } else {
            if (lane == 0) {
                node_tok[node] = 0;
                node_par[node] = 0;
                node_dep[node] = 1;
                node_k[node] = 0;
                np[node] = 0.0f;
                node_edge_p[node] = 0.0f;
            }
            if (lane < kT) {
                sdata->q_ids[node * kT + lane] = -1;
                sdata->q_p[node * kT + lane] = 0.0f;
            }
            __syncwarp();
        }
    }

    if (lane < n_nodes) {
        sdata->n_children[lane] = n_ch[lane];
        for (int r = 0; r < kT; ++r) sdata->child_pick[lane * kT + r] = ch_pick[lane][r];
    }
    if (lane == 0) {
        out->n_nodes = n_nodes;
        uint32_t m[kN];
        for (int i = 0; i < n_nodes; ++i) {
            out->tokens[i] = node_tok[i];
            out->parent[i] = node_par[i];
            out->depth[i] = node_dep[i];
            out->edge_p[i] = node_edge_p[i];
            m[i] = (i == 0) ? 1u : (m[node_par[i]] | (1u << i));
            out->mask[i] = m[i];
        }
    }
}

void candidate_tree_stoch(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred,
                          const uint16_t* succ, int rank, const int32_t* anchor, int max_depth, int n_nodes,
                          DraftTree* out, StochTreeData* sdata, const StochTreeCtl* ctl, void* stream,
                          const float* u_scale, const float* c_scale, float* pairs) {
    if (n_nodes <= 0 || n_nodes > StochTreeData::kMaxNodes || top <= 0 || top > StochTreeData::kMaxTop || rank <= 0 ||
        rank % 32 || rank > 1024 || pairs == nullptr || sdata == nullptr || ctl == nullptr) {
        basalt::log::error("basalt", "candidate_tree_stoch: invalid args n_nodes=%d top=%d rank=%d", n_nodes, top, rank);
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    static const bool use_smem = [] {
        const char* v = std::getenv("BASALT_CAND_SMEM");
        return !v || !*v || (std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0);
    }();
    const size_t smem_bytes = (size_t) rank * sizeof(float) + 2u * (size_t) top * (size_t) rank * sizeof(uint16_t) +
                              3u * (size_t) top * sizeof(float);
    if (use_smem && smem_bytes <= 48u * 1024u) {
        launch_pdl(candidate_pairs_tree_smem_kernel, dim3((unsigned) max_depth), dim3((unsigned) (top * 32)),
                   smem_bytes, st, lp_rows, stride, top, h, pred, succ, rank, anchor, pairs, u_scale, c_scale);
    } else {
        launch_pdl(candidate_pairs_kernel<true>, dim3((unsigned) top, (unsigned) max_depth),
                   dim3((unsigned) (top * 32)), 0, st, lp_rows, stride, top, h, pred, succ, rank,
                   anchor, pairs, SelectorRows{}, u_scale, c_scale);
    }
    launch_pdl(candidate_tree_stoch_pairs_kernel, dim3(1), dim3(32), 0, st, lp_rows, stride, top, anchor, max_depth,
               n_nodes, out, sdata, ctl, (const float*) pairs);
    check("candidate_tree_stoch");
}

__global__ void compact_tree_rec_kernel(float* __restrict__ dacc, int H, float* __restrict__ rec_h,
                                        float* __restrict__ rec_qkv, float* __restrict__ rec_gate,
                                        float* __restrict__ rec_beta, int n_gdn, int batch_stride, int C, int HV,
                                        TreePath path) {
    const int bi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (bi < n_gdn) {
        const size_t bc = (size_t) bi * batch_stride * C;
        const size_t bv = (size_t) bi * batch_stride * HV;
        for (int k = 1; k < path.len; ++k) {
            const int src = path.idx[k];
            if (src != k) {
                for (int i = tid; i < C; i += blockDim.x) {
                    rec_h[bc + (size_t) k * C + i] = rec_h[bc + (size_t) src * C + i];
                    rec_qkv[bc + (size_t) k * C + i] = rec_qkv[bc + (size_t) src * C + i];
                }
                for (int i = tid; i < HV; i += blockDim.x) {
                    rec_gate[bv + (size_t) k * HV + i] = rec_gate[bv + (size_t) src * HV + i];
                    rec_beta[bv + (size_t) k * HV + i] = rec_beta[bv + (size_t) src * HV + i];
                }
            }
            __syncthreads();
        }
    } else if (dacc != nullptr) {
        for (int k = 1; k < path.len; ++k) {
            const int src = path.idx[k];
            if (src != k) {
                for (int i = tid; i < H; i += blockDim.x)
                    dacc[(size_t) k * H + i] = dacc[(size_t) src * H + i];
            }
            __syncthreads();
        }
    }
}

void compact_tree_rec(float* dacc, int H, float* rec_h, float* rec_qkv, float* rec_gate, float* rec_beta, int n_gdn,
                      int batch_stride, int C, int HV, TreePath path, void* stream) {
    if (path.len <= 1) return;
    compact_tree_rec_kernel<<<(unsigned) (n_gdn + 1), 256, 0, (cudaStream_t) stream>>>(
        dacc, H, rec_h, rec_qkv, rec_gate, rec_beta, n_gdn, batch_stride, C, HV, path);
    check("compact_tree_rec");
}

__global__ void compact_tree_kv_kernel(KvCompactPlan plan, int64_t pos0, TreePath path) {
    const int bi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    uint8_t* base = plan.ptr[bi];
    const size_t st = plan.stride[bi];
    const uint32_t nb = plan.bytes[bi];
    const bool aligned4 = (((uintptr_t) base | st | nb) & 3u) == 0;
    for (int k = 1; k < path.len; ++k) {
        const int src = path.idx[k];
        if (src != k) {
            uint8_t* dst_p = base + (size_t) (pos0 + k) * st;
            const uint8_t* src_p = base + (size_t) (pos0 + src) * st;
            if (aligned4) {
                uint32_t* d4 = reinterpret_cast<uint32_t*>(dst_p);
                const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src_p);
                const uint32_t n4 = nb >> 2;
                for (uint32_t i = (uint32_t) tid; i < n4; i += (uint32_t) blockDim.x) d4[i] = s4[i];
            } else {
                for (uint32_t i = (uint32_t) tid; i < nb; i += (uint32_t) blockDim.x) dst_p[i] = src_p[i];
            }
        }
        __syncthreads();
    }
}

void compact_tree_kv(const KvCompactPlan& plan, int64_t pos0, TreePath path, void* stream) {
    if (path.len <= 1 || plan.n_planes <= 0) return;
    compact_tree_kv_kernel<<<(unsigned) plan.n_planes, 256, 0, (cudaStream_t) stream>>>(plan, pos0, path);
    check("compact_tree_kv");
}

}  // namespace basalt::kernels
