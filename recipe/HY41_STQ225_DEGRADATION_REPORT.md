# Quantization Degradation Report: Ouroboros Hy4.1-flash 64GB STQ-2.25 (All-41 Hessian LDLQ + Q8_0 Dense + BF16 Head + Gen4 Engram)

- **Base Model (Full-Precision Reference):** `tencent/Hy4.1-flash (220B MoE, 10B active, BF16)`
- **Evaluated Pack:** `Ouroboros Hy4.1-flash 64GB STQ-2.25 (All-41 Hessian LDLQ + Q8_0 Dense + BF16 Head + Gen4 Engram)`
- **Generated:** `2026-12-29 23:04:41 UTC`
- **Notes:** Tier 1 exact 25,500-token WikiText-2 BF16 KLD (T=1, FP16 KV) + Tier 2 non-saturated frontier evals (GPQA-Diamond + AIME 2026, limit=20/suite, max_tokens=10240, temp=0.0). RTX 5080 16GB (360W) + Ryzen 9 9950X3D + 64GB DDR5 (39.28 GiB pinned RAM, 3,526 GPU slots, 0% SSD expert spill); weights on Crucial P1 1TB (load-time only); 59.01 GiB E4M3 Engram on GIGABYTE AORUS Gen4 7300 2TB (--ple-io direct).

## Hardware & Storage Specification

| Component | Detected Specification |
| --- | --- |
| GPU 0 | NVIDIA GeForce RTX 5080 (15.9 GiB VRAM, Driver 621.40, 360 W limit) |
| CPU | AMD Ryzen 9 9950X3D 16-Core Processor (16C/32T) |
| System RAM | 61.61 GiB |
| Weights SSD (`D:`) | **CT1000P1SSD8** (NVMe SSD, 931.5 GB) — `D:\hy41-work\Ouroboros-Hy4.1-flash-64GB-STQ-2.25.basalt` (50.29 GiB) |
| Engram / PLE SSD (`C:`) | **GIGABYTE AG4732TB N** (NVMe SSD, 1863 GB) — `C:\models\hy41-engram-e4m3.bin` (59.01 GiB) |

## Tier 1: Exact Logit-Level Degradation vs Real BF16 (`basalt-bench --kld`)

| Quantization / Pack | Top-1 vs BF16 | Mean KLD (nats) | Median KLD | p99 KLD | WikiText-2 PPL | PPL / BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 Reference (exact) | 100.00% | 0.00000 | 0.00000 | 0.0000 | 31.7396 | 1.0000x |
| 41x Q6_K (Nest/Basalt) | 89.39% | 0.14432 | 0.01294 | 2.7655 | 32.4719 | 1.0231x |
| Standard 17 Q6_K / 24 Q5_K | 89.32% | 0.15431 | 0.01399 | 2.9473 | 32.4142 | 1.0213x |
| STQ-Trellis 4.000 bpw | 87.36% | 0.19599 | 0.02147 | 3.6763 | 33.3018 | 1.0492x |
| STQ-Trellis 3.500 bpw | 86.32% | 0.22329 | 0.02695 | 3.6531 | 33.1552 | 1.0446x |
| 41x NVFP4 | 85.97% | 0.22734 | 0.02861 | 3.8803 | 32.6976 | 1.0302x |
| STQ-Trellis 3.000 bpw | 83.79% | 0.28973 | 0.03854 | 4.6259 | 34.2807 | 1.0801x |
| **Ouroboros Hy4.1-flash 64GB STQ-2.25 (All-41 Hessian LDLQ + Q8_0 Dense + BF16 Head + Gen4 Engram) (Measured)** | 80.40% | 0.40297 | 0.06997 | 5.6028 | 36.7959 | 1.1593x |

## Tier 2: Downstream Degradation vs Official BF16 Reference

| Suite | Measured | 95% Wilson CI | Official BF16 Ref | Δ vs BF16 | Truncated | Avg tok/s |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| GPQA-Diamond | **90.00%** (18/20) | [69.9%, 97.2%] | 92.76% | **-2.76 pp** | 0/20 | 65.1 |
| AIME 2026 | **90.00%** (18/20) | [69.9%, 97.2%] | — | **—** | 0/20 | 70.6 |

## Published Upstream Reference Table (Official Lab BF16 & ISTA-DASLab GSQ-RCO)

| Variant | Weights | AIME 25 | GPQA-D | LCB v6 | TB 2.1 | DeepSWE 1.1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 (Full Precision Ref) | 440.00 GB | 99.58% | 92.76% | 83.05% | 78.57% | 63.72% |
| GSQ-RCO Q3_K_S (ISTA-DASLab) | 68.67 GB | 98.75% | 93.31% | 84.59% | 77.67% | 65.24% |
| GSQ-RCO Q2_K_XL (ISTA-DASLab) | 58.93 GB | 99.58% | 92.93% | 84.11% | 77.15% | 64.86% |
| GSQ-RCO IQ2_S (ISTA-DASLab) | 54.10 GB | 99.17% | 91.67% | 83.86% | 77.08% | 64.75% |
| GSQ-RCO IQ2_XXS (ISTA-DASLab) | 44.41 GB | 99.58% | 90.74% | 84.76% | 76.40% | 64.60% |

## Reference Citations

- tencent/Hy4.1-flash official release & ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF model card
- Nest-LLM docs/precision/hy41-flash.md (jabbatheduck/basalt-kld rev a9683535, 25,500 WikiText-2 tokens, base PPL 31.7396)
