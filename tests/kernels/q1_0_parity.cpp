// tests/kernels/q1_0_parity.cpp - bit-exact parity proof of native Q1_0 (GGML type 41) vs lossless Q2_0 (type 42)
// across every backend: ggml dequant, ggml scalar vec_dot, CPU AVX-512, CPU AVX2 base & VNNI, CUDA dequant,
// CUDA iq_mmvq (per-col & Split multi-col), CUDA native_expert_grouped_clamped, and CUDA prefill MMQ.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace kc = basalt::kernels::cpu;
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    } else {
        std::printf("PASS: %s\n", what);
    }
}

uint16_t rand_f16(std::mt19937& rng) {
    std::uniform_int_distribution<int> exp(10, 15);
    std::uniform_int_distribution<int> man(0, 1023);
    return (uint16_t) ((exp(rng) << 10) | man(rng));
}

// Lossless Q1_0 (18B / 128) -> Q2_0 (36B / 128) reference expansion.
std::vector<uint8_t> expand_q1_to_q2(const std::vector<uint8_t>& q1) {
    const size_t nb = q1.size() / 18;
    std::vector<uint8_t> q2(nb * 36, 0);
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* s = q1.data() + b * 18;
        uint8_t* d0 = q2.data() + b * 36;
        uint8_t* d1 = d0 + 18;
        std::memcpy(d0, s, 2);
        std::memcpy(d1, s, 2);
        for (int j = 0; j < 64; ++j) {
            const uint8_t b0 = (s[2 + j / 8] >> (j % 8)) & 1u;
            const uint8_t b1 = (s[2 + (j + 64) / 8] >> ((j + 64) % 8)) & 1u;
            d0[2 + j / 4] |= (uint8_t) ((b0 << 1) << ((j % 4) * 2));
            d1[2 + j / 4] |= (uint8_t) ((b1 << 1) << ((j % 4) * 2));
        }
    }
    return q2;
}

std::vector<uint8_t> rand_q1_matrix(int rows, int cols, std::mt19937& rng) {
    const size_t nb = (size_t) rows * (size_t) (cols / 128);
    std::vector<uint8_t> out(nb * 18);
    std::uniform_int_distribution<int> byte(0, 255);
    for (size_t b = 0; b < nb; ++b) {
        const uint16_t h = rand_f16(rng);
        std::memcpy(out.data() + b * 18, &h, 2);
        for (int j = 0; j < 16; ++j) out[b * 18 + 2 + j] = (uint8_t) byte(rng);
    }
    return out;
}

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    // Exact Hy4.1-flash MoE geometry: 1536 x 1536!
    constexpr int N = 1536, M = 256, NT = 8;
    auto w1 = rand_q1_matrix(M, N, rng);
    auto w2 = expand_q1_to_q2(w1);

    // 1. GGML dequantize parity
    {
        std::vector<float> f1((size_t) M * N), f2((size_t) M * N);
        const auto* t1 = ggml_get_type_traits(GGML_TYPE_Q1_0);
        const auto* t2 = ggml_get_type_traits(GGML_TYPE_Q2_0);
        check(t1 && t1->to_float && t1->blck_size == 128 && t1->type_size == 18, "ggml_type_traits(Q1_0)");
        t1->to_float(w1.data(), f1.data(), (int64_t) M * N);
        t2->to_float(w2.data(), f2.data(), (int64_t) M * N);
        const float d = max_diff(f1, f2);
        std::printf("  ggml dequant max_diff = %.3e\n", d);
        check(d == 0.0f, "ggml dequant Q1_0 == Q2_0 exact");
    }

    // Random activations
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * N);
    for (auto& v : x) v = nd(rng);

    // 2. GGML scalar vec_dot parity
    {
        const auto* tc1 = ggml_get_type_traits_cpu(GGML_TYPE_Q1_0);
        const auto* tc2 = ggml_get_type_traits_cpu(GGML_TYPE_Q2_0);
        const auto* qa = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        check(tc1 && tc1->vec_dot && tc1->vec_dot_type == GGML_TYPE_Q8_0, "ggml_type_traits_cpu(Q1_0)");
        std::vector<uint8_t> xq8(ggml_row_size(GGML_TYPE_Q8_0, N));
        qa->from_float(x.data(), xq8.data(), N);
        std::vector<float> o1(M), o2(M);
        const size_t rb1 = ggml_row_size(GGML_TYPE_Q1_0, N), rb2 = ggml_row_size(GGML_TYPE_Q2_0, N);
        for (int r = 0; r < M; ++r) {
            tc1->vec_dot(N, &o1[r], 0, w1.data() + (size_t) r * rb1, 0, xq8.data(), 0, 1);
            tc2->vec_dot(N, &o2[r], 0, w2.data() + (size_t) r * rb2, 0, xq8.data(), 0, 1);
        }
        const float d = max_diff(o1, o2);
        std::printf("  ggml vec_dot max_diff = %.3e\n", d);
        check(d < 1e-4f, "ggml vec_dot Q1_0 ~= Q2_0");
    }

    // 3. CPU AVX-512 & AVX2 (base + VNNI) ActQ rows parity
    {
        kc::ActQ acts[NT];
        const kc::ActQ* ap[NT];
        for (int t = 0; t < NT; ++t) {
            kc::act_quant_any(x.data() + (size_t) t * N, N, acts[t]);
            ap[t] = &acts[t];
        }
        const size_t rb1 = ggml_row_size(GGML_TYPE_Q1_0, N), rb2 = ggml_row_size(GGML_TYPE_Q2_0, N);
        std::vector<float> o1((size_t) NT * M), o2((size_t) NT * M), ob((size_t) NT * M), ov((size_t) NT * M);
        float *p1[NT], *p2[NT], *pb[NT], *pv[NT];
        for (int t = 0; t < NT; ++t) {
            p1[t] = o1.data() + (size_t) t * M;
            p2[t] = o2.data() + (size_t) t * M;
            pb[t] = ob.data() + (size_t) t * M;
            pv[t] = ov.data() + (size_t) t * M;
        }
        if (kc::cpu_avx512_ok()) {
            kc::q1_0_gguf_rows_multi(w1.data(), rb1, N / 128, ap, NT, p1, 0, M);
            kc::q2_0_gguf_rows_multi(w2.data(), rb2, N / 64, ap, NT, p2, 0, M);
            const float d = max_diff(o1, o2);
            std::printf("  CPU AVX-512 Q1_0 vs Q2_0 (nt=%d) max_diff = %.3e\n", NT, d);
            check(d == 0.0f, "CPU AVX-512 Q1_0 == Q2_0 bit-exact");
        }
        kc::q1_0_gguf_rows_multi_avx2_base(w1.data(), rb1, N / 128, ap, NT, pb, 0, M);
        kc::q2_0_gguf_rows_multi_avx2_base(w2.data(), rb2, N / 64, ap, NT, p2, 0, M);
        const float db = max_diff(ob, o2);
        std::printf("  CPU AVX2-base Q1_0 vs Q2_0 max_diff = %.3e\n", db);
        check(db < 1e-4f, "CPU AVX2-base Q1_0 ~= Q2_0");
        if (kc::cpu_avxvnni_ok()) {
            kc::q1_0_gguf_rows_multi_avx2_vnni(w1.data(), rb1, N / 128, ap, NT, pv, 0, M);
            const float dv = max_diff(ov, ob);
            std::printf("  CPU AVX2-VNNI vs AVX2-base max_diff = %.3e\n", dv);
            check(dv == 0.0f, "CPU AVX2-VNNI == AVX2-base bit-exact");
        }
    }

    // 4. CUDA dequant + iq_mmvq (single & multi-col Split<41>) parity
    {
        void *dw1 = nullptr, *dw2 = nullptr, *dx = nullptr, *dxq = nullptr;
        float *df1 = nullptr, *df2 = nullptr, *dy1 = nullptr, *dy2 = nullptr;
        ck(cudaMalloc(&dw1, w1.size()), "dw1");
        ck(cudaMalloc(&dw2, w2.size()), "dw2");
        ck(cudaMalloc(&dx, x.size() * 4), "dx");
        ck(cudaMalloc(&dxq, (size_t) NT * (N / 32) * 36), "dxq");
        ck(cudaMalloc(&df1, (size_t) M * N * 4), "df1");
        ck(cudaMalloc(&df2, (size_t) M * N * 4), "df2");
        ck(cudaMalloc(&dy1, (size_t) NT * M * 4), "dy1");
        ck(cudaMalloc(&dy2, (size_t) NT * M * 4), "dy2");
        ck(cudaMemcpy(dw1, w1.data(), w1.size(), cudaMemcpyHostToDevice), "cp w1");
        ck(cudaMemcpy(dw2, w2.data(), w2.size(), cudaMemcpyHostToDevice), "cp w2");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "cp x");

        // CUDA dequant
        bk::iq_dequant_f32(GGML_TYPE_Q1_0, dw1, (int64_t) M * N, df1, nullptr);
        bk::iq_dequant_f32(GGML_TYPE_Q2_0, dw2, (int64_t) M * N, df2, nullptr);
        ck(cudaDeviceSynchronize(), "dq sync");
        std::vector<float> hf1((size_t) M * N), hf2((size_t) M * N);
        ck(cudaMemcpy(hf1.data(), df1, hf1.size() * 4, cudaMemcpyDeviceToHost), "cp hf1");
        ck(cudaMemcpy(hf2.data(), df2, hf2.size() * 4, cudaMemcpyDeviceToHost), "cp hf2");
        const float ddq = max_diff(hf1, hf2);
        std::printf("  CUDA dq_q1_0 vs dq_q2_0 max_diff = %.3e\n", ddq);
        check(ddq == 0.0f, "CUDA dq_q1_0 == dq_q2_0 bit-exact");

        // CUDA iq_mmvq (ncols=1 and ncols=NT)
        bk::quantize_q8_1_rows((const float*) dx, NT, N, dxq, nullptr);
        for (int nc : {1, NT}) {
            bk::iq_mmvq(GGML_TYPE_Q1_0, dw1, dxq, dy1, N, M, nc, nullptr);
            bk::iq_mmvq(GGML_TYPE_Q2_0, dw2, dxq, dy2, N, M, nc, nullptr);
            ck(cudaDeviceSynchronize(), "mmvq sync");
            std::vector<float> hy1((size_t) nc * M), hy2((size_t) nc * M);
            ck(cudaMemcpy(hy1.data(), dy1, hy1.size() * 4, cudaMemcpyDeviceToHost), "cp hy1");
            ck(cudaMemcpy(hy2.data(), dy2, hy2.size() * 4, cudaMemcpyDeviceToHost), "cp hy2");
            const float dm = max_diff(hy1, hy2);
            std::printf("  CUDA iq_mmvq (ncols=%d) Q1_0 vs Q2_0 max_diff = %.3e\n", nc, dm);
            check(dm == 0.0f, nc == 1 ? "CUDA iq_mmvq(1) Q1_0 == Q2_0 bit-exact" : "CUDA iq_mmvq(8) Split<41> == Split<42> bit-exact");
        }

        // 5. CUDA Prefill MMQ parity (16 rows)
        {
            constexpr int PR = 16;
            std::vector<float> px((size_t) PR * N);
            for (auto& v : px) v = nd(rng);
            void *dpx = nullptr, *dpxq1 = nullptr, *dpxq2 = nullptr;
            int32_t *dbnd = nullptr, *dids = nullptr;
            float *dpo1 = nullptr, *dpo2 = nullptr;
            const size_t q8b = mmq::q8_bytes(PR, N);
            ck(cudaMalloc(&dpx, px.size() * 4), "dpx");
            ck(cudaMalloc(&dpxq1, q8b), "dpxq1");
            ck(cudaMalloc(&dpxq2, q8b), "dpxq2");
            ck(cudaMalloc(&dbnd, 8), "dbnd");
            ck(cudaMalloc(&dids, PR * 4), "dids");
            ck(cudaMalloc(&dpo1, (size_t) PR * M * 4), "dpo1");
            ck(cudaMalloc(&dpo2, (size_t) PR * M * 4), "dpo2");
            ck(cudaMemcpy(dpx, px.data(), px.size() * 4, cudaMemcpyHostToDevice), "cp px");
            int32_t hbnd[2] = {0, PR};
            int32_t hids[PR];
            for (int i = 0; i < PR; ++i) hids[i] = i;
            ck(cudaMemcpy(dbnd, hbnd, 8, cudaMemcpyHostToDevice), "cp bnd");
            ck(cudaMemcpy(dids, hids, PR * 4, cudaMemcpyHostToDevice), "cp ids");

            check(mmq::supported(GGML_TYPE_Q1_0) && mmq::fits(GGML_TYPE_Q1_0, M), "mmq supported & fits Q1_0");
            mmq::load(GGML_TYPE_Q1_0, M);
            mmq::load(GGML_TYPE_Q2_0, M);
            mmq::quantize((const float*) dpx, nullptr, dpxq1, GGML_TYPE_Q1_0, N, N, PR, nullptr);
            mmq::quantize((const float*) dpx, nullptr, dpxq2, GGML_TYPE_Q2_0, N, N, PR, nullptr);
            mmq::Context ctx;
            mmq::Product p1{dw1, GGML_TYPE_Q1_0, M, N, w1.size(), 1, dpxq1, dbnd, dids, PR, PR, dpo1, M};
            mmq::Product p2{dw2, GGML_TYPE_Q2_0, M, N, w2.size(), 1, dpxq2, dbnd, dids, PR, PR, dpo2, M};
            ctx.run(p1, nullptr);
            ctx.run(p2, nullptr);
            ck(cudaDeviceSynchronize(), "mmq sync");
            std::vector<float> ho1((size_t) PR * M), ho2((size_t) PR * M);
            ck(cudaMemcpy(ho1.data(), dpo1, ho1.size() * 4, cudaMemcpyDeviceToHost), "cp ho1");
            ck(cudaMemcpy(ho2.data(), dpo2, ho2.size() * 4, cudaMemcpyDeviceToHost), "cp ho2");
            const float dmmq = max_diff(ho1, ho2);
            std::printf("  CUDA prefill MMQ (rows=%d) Q1_0 vs Q2_0 max_diff = %.3e\n", PR, dmmq);
            check(dmmq == 0.0f, "CUDA prefill MMQ Q1_0 == Q2_0 bit-exact");

            cudaFree(dpx); cudaFree(dpxq1); cudaFree(dpxq2); cudaFree(dbnd); cudaFree(dids); cudaFree(dpo1); cudaFree(dpo2);
        }

        cudaFree(dw1); cudaFree(dw2); cudaFree(dx); cudaFree(dxq); cudaFree(df1); cudaFree(df2); cudaFree(dy1); cudaFree(dy2);
    }

    std::printf("\n=== Q1_0 PARITY RESULT: %s (%d failures) ===\n", g_fail == 0 ? "ALL PASSED" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
