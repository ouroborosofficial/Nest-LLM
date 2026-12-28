<p align="center">
  <a href="https://github.com/ouroborosofficial/Nest-LLM">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/nest-logo-dark.png">
      <img src="assets/nest-logo-light.png" alt="Nest-LLM" width="220">
    </picture>
  </a>
</p>
> **Part of [`ouroborosofficial/Nest-LLM`](https://github.com/ouroborosofficial/Nest-LLM)** — [← Back to Hardware Flowchart Hub (`main`)](https://github.com/ouroborosofficial/Nest-LLM/tree/main)
> **Hardware Match:** Single **16 GB Blackwell GPU** (RTX 5080 / 5070 Ti / 5060 Ti 16 GB) + **48–64 GB+ System RAM**.
> *(Only have **32 GB System RAM**? Use **[`recipe/mistral5-nano-95b-32gb`](https://github.com/ouroborosofficial/Nest-LLM/tree/recipe/mistral5-nano-95b-32gb)** instead!)*

# Recipe V4: Mistral-5-Nano / NemoChonk-95B-A7B (64 GB RAM Edition) — 219–282 tok/s + 512K FP8 + Vision on 16 GB VRAM

**Download the pack:** [`ouroborosofficial/nemochonk-nano-95b`](https://huggingface.co/ouroborosofficial/nemochonk-nano-95b) — `Mistral-5-Nano-Heretic-EXL3.basalt` (`41.84 GiB`, full **`3.12 bpw` type-166 EXL3** gateless `relu²` routed experts from `turboderp` + surgical Heretic abliteration + Pixtral vision + MTP drafter).

> **Nest-LLM Recipe V4 Innovation:** Load-time Blackwell **`NVFP4` (`4.5 bpw`) dense-trunk quantization** (`BASALT_MISTRAL5_NVFP3=nvfp4`) compresses the 149 dense MXFP8 trunk + MTP matrices using 4-op branchless E2M1 unpack + 1-op IEEE `UE4M3` int8 Tensor Core MMVQ — leaving all `512×28` EXL3 experts, `lm_head`, embeddings, SDSA indexer `idx_q`, Pixtral vision, and FP8 KV untouched. It achieves **`0.0442` assistant KLD / `92.97%` Top-1** (`0.0383` KLD with `nvfp4+gdp`), frees **`1.42 GiB` VRAM (+638 extra GPU EXL3 experts → `4,495` slots / `77.8%` hit rate)**, and pushes 95B MoE + 512K lossless FP8 to **219–282 tok/s decode** and **3.5–3.8k tok/s prefill** on a single 16 GB RTX 5080.

---

## Verified Numbers (V1 `v0.9` → V3 MXFP8 → **V4 Nest-LLM `NVFP4 4.5 bpw`**)

| Metric | V1 (`v0.9`, 262K) | V3 (MXFP8 ctrl) | **V4 (`NVFP4 4.5 bpw`, WINNER)** | `nvfp4+gdp` *(MXFP8 attn)* |
|---|---:|---:|---:|---:|
| **Assistant Mean KLD vs MXFP8** *(768 rows)* | — | `0.0000` (ref) | **`0.0442`** *(med `0.0094`)* | **`0.0383`** *(med `0.0062`)* |
| **Assistant Top-1 Agreement vs MXFP8** | — | `100.00%` | **`92.97%`** | **`92.58%`** |
| **2,681-Token PPL vs MXFP8 (`3.4679`)** | — | `3.4679` | **`3.4394` (`-0.82%`)** | **`3.4482` (`-0.57%`)** |
| **Decode — conversational (`temp=1.0`)** | 144.7 | 172.4 | **218.9 tok/s** *(+27.0% vs V3)* | 209.2 *(+21.3%)* |
| **Decode — structured / code (`temp=1.0`)** | 176.9 | 211.1 | **233.9–276.6 tok/s** | **242.1 tok/s** |
| **Decode — greedy JSON (`temp=0.0`)** | 192.5 | 230.9 | **267.4 tok/s** | **272.1 tok/s** |
| **Decode — 35K Pillar 4 long-context audit** | N/A | 242.3 | **282.1 tok/s** (`10/10`) | — |
| **Prompt prefill (11K / 35K / 116K)** | 1,754 | 3,508 / 3,885 | **3,463 / 3,778 / 3,783 tok/s** | **3,488 tok/s** |
| **GPU EXL3 slots · hit rate · MTP accept** | ~3,700 (72.3%) | 3,857 · 72.6% · 61.0% | **4,495 (+638) · 77.8% · 65.8%** | 4,466 · 77.7% · 64.3% |
| **Hard gates (P3 / P4 35K / 116K / Vision)** | GSM8K 98% | 9/9 · 10/10 · 449K · OK | **9/9 · 10/10 · 116K FOUND · Vision OK** | 7/7 quick gate |

---

## Hardware Floor

- **GPU:** Single 16 GB NVIDIA Blackwell GPU (RTX 5080 / 5070 Ti / 5060 Ti 16 GB, CUDA 13.0+ / `sm_120`).
- **System RAM:** **48 GB minimum, 64 GB recommended** (`~35 GiB` RAM expert complement + OS). If you have 32 GB RAM, jump to [`recipe/mistral5-nano-95b-32gb`](https://github.com/ouroborosofficial/Nest-LLM/tree/recipe/mistral5-nano-95b-32gb).
- **CPU:** Modern 8–16+ core CPU (AVX-512 VNNI on Zen 5 / Ryzen 9000 accelerates RAM-tier EXL3 experts).

---

## Quick Start

### 1. Download the Pack (`41.84 GiB`)
```bash
huggingface-cli download ouroborosofficial/nemochonk-nano-95b \
  Mistral-5-Nano-Heretic-EXL3.basalt --local-dir ./models
```

### 2. Build Nest-LLM (or reuse your `main` build!)
```bash
git clone -b recipe/mistral5-nano-95b-64gb https://github.com/ouroborosofficial/Nest-LLM.git
cd Nest-LLM
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --target basalt basalt-bench basalt-vision -j 16
uv sync
```

### 3. Pick Your Config & Launch
- **[`recipe/basalt_config_512k_desktop.json`](recipe/basalt_config_512k_desktop.json)** — **Recommended Desktop 512K FP8** (`vram-reserve-mib: 512`)
- **[`recipe/basalt_config_262k_max_igpu.json`](recipe/basalt_config_262k_max_igpu.json)** — **Max iGPU / Headless 262K FP8** (`vram-reserve-mib: 192`, max GPU expert slots!)

```bash
# Recommended V4 (4.5 bpw NVFP4 trunk, KLD 0.0442, +638 GPU slots):
BASALT_MISTRAL5_NVFP3=nvfp4 ./bin/basalt serve --config recipe/basalt_config_512k_desktop.json

# Ultra-high-fidelity V4 (keeps attention & mtp.eh_proj in pure MXFP8, KLD 0.0383):
BASALT_MISTRAL5_NVFP3=nvfp4+gdp ./bin/basalt serve --config recipe/basalt_config_512k_desktop.json

# 100%-target-lossless mode (only 5 MTP drafter matrices compressed, bit-exact greedy parity):
BASALT_MISTRAL5_NVFP3=mtp ./bin/basalt serve --config recipe/basalt_config_512k_desktop.json
```

Full engineering writeup & A/B sweeps: [`docs/mistral5-exl3-16gb-recipe.md`](docs/mistral5-exl3-16gb-recipe.md).
