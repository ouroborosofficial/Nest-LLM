// include/basalt/kernels/draft_lmq.hpp - Draft-only 1-bit sign lm_head screen + exact NVFP4 block-union rescore.
// 100% target-lossless: only proposes draft top-K candidates for DFlash-2; target verify still uses exact lm_head.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

struct DraftLmQ {
    static constexpr int kMaxRows = 16;       // max drafted rows per pass (B - 1 <= 15)
    static constexpr int kMaxTop = 16;        // max top-K candidates extracted per row
    static constexpr int kMaxResBlks = 512;   // max union of 128-row blocks rescored
    static constexpr int kMaxVocabBlks = 2048; // supports up to 262,144 vocab rows

    uint32_t* w1 = nullptr;       // [K / 64][N / 16][32]: 1-bit sign in m16n8k32 A-fragment order (160.5 MiB @ 202K x 6656)
    float* row_scl = nullptr;     // [N]: per-row mean(|w|) / 100.0f scale (0.77 MiB)
    int64_t rows = 0;             // padded N (multiple of 128)
    int64_t K = 0;                // hidden dim (multiple of 64)
    int top_b = 24;               // top 128-row blocks selected per drafted slot before union rescore

    bool ready() const noexcept { return w1 != nullptr && row_scl != nullptr && rows > 0 && K > 0; }
};

/// Bytes needed for `w1` (256-aligned) and `row_scl` for an NVFP4_PLANES lm_head of [rows][K].
inline size_t draft_lmq_w1_bytes(int64_t rows, int64_t K) noexcept {
    return (size_t) (K / 64) * (size_t) (rows / 16) * 32u * sizeof(uint32_t);
}
inline size_t draft_lmq_scl_bytes(int64_t rows) noexcept {
    return (size_t) rows * sizeof(float);
}
inline size_t draft_lmq_total_bytes(int64_t rows, int64_t K) noexcept {
    const size_t a = (draft_lmq_w1_bytes(rows, K) + 255u) & ~(size_t) 255u;
    const size_t b = (draft_lmq_scl_bytes(rows) + 255u) & ~(size_t) 255u;
    return a + b;
}

/// Workspace bytes required inside a reusable device buffer (e.g. `Shared::hraw`) for screen + rescore.
size_t draft_lmq_scratch_bytes(int64_t rows, int64_t K) noexcept;

/// Pack 1-bit sign copy + exact row MAD scales directly on GPU from an NVFP4_PLANES matrix `head_w` [rows][K].
/// `w1` and `row_scl` must already be allocated on the current device.
void draft_lmq_pack_nvfp4(const uint8_t* head_w, const float* head_scale, int64_t rows, int64_t K,
                          uint32_t* w1, float* row_scl, void* stream);

/// Run 1-bit INT8 Tensor Core screen -> top-B 128-row block union -> exact NVFP4 rescore -> sorted top-`top_k`
/// directly into `lp_out` (`[M][kLogprobStride]`, with `lp_out[m*stride + 2 + 2*k] = id`, `lp_out[m*stride + 3 + 2*k] = logit - max_logit`).
/// `act_bf16` is [M][K] BF16 (`M <= 16`). `scratch` must hold at least `draft_lmq_scratch_bytes(q.rows, q.K)`.
void draft_lmq_screen_rescore_nvfp4(const DraftLmQ& q, const uint8_t* head_w, const float* head_scale,
                                    const void* act_bf16, int M, int n_vocab, int top_k, int lp_stride,
                                    void* scratch, float* lp_out, void* stream);

}  // namespace basalt::kernels
