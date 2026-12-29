// SPDX-License-Identifier: MIT
// Explicit instantiation of the MMQ kernel for Q1_0 (1-bit signed +-d, QK1_0=128).
#include "../mmq.cuh"

DECL_MMQ_CASE(GGML_TYPE_Q1_0);
