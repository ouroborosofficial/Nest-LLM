<p align="center">
  <a href="https://github.com/ouroborosofficial/Nest-LLM">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/nest-logo-dark.png">
      <img src="assets/nest-logo-light.png" alt="Nest-LLM" width="220">
    </picture>
  </a>
</p>

> **Part of [`ouroborosofficial/Nest-LLM`](https://github.com/ouroborosofficial/Nest-LLM)** — [← Back to Hardware Flowchart Hub (`main`)](https://github.com/ouroborosofficial/Nest-LLM/tree/main)
> **Hardware Match:** Single **16 GB Blackwell GPU** + **64 GB System RAM** + **Gen4/Gen5 NVMe SSD** (`39.28 GiB` pinned RAM experts, **`0.0%` SSD expert spill**, `3,526` GPU slots, `59.01 GiB` E4M3 Engram on SSD via `--ple-io direct`, SigLIP2 Vision, DFly2.1).
> **Pre-Built Pack & Engram on Hugging Face:** **[`ouroborosofficial/Hy4.1-flash-220B-STQ-2.25-64GB`](https://huggingface.co/ouroborosofficial/Hy4.1-flash-220B-STQ-2.25-64GB)**

# Recipe: Hy4.1-Flash 220B-A12B — 64 GB RAM Zero-Spill Edition (`STQ-2.25`)

**Tencent's 220-Billion-Parameter `Hy4.1-flash` (`440 GB` BF16) running on a single stock 360 W RTX 5080 16 GB + 64 GB DDR5 RAM with ZERO SSD expert spill (`file = 0.0%`) — `83.4 tok/s` aggregate (`86.8` warmed), `110.2 tok/s` structured peak, `2,082 tok/s` 16K prefill (`1.8×` faster decode & `2.5×` faster prefill than a `$4,000` NVIDIA DGX Spark GB10), and `80.40%` exact BF16 Top-1 (`0.403` Mean KLD / `0.070` Median KLD over 25,500 tokens).**

---

## Pre-Built Files (`ouroborosofficial/Hy4.1-flash-220B-STQ-2.25-64GB`)

| File | Disk Size | Contents & Role |
|---|---:|---|
| **`Ouroboros-Hy4.1-flash-64GB-STQ-2.25.basalt`** | `50.29 GiB` | All 41 routed-expert layers (`39.28 GiB`, Hessian-LDLQ + E2E-QAT `STQ PAIR1 W16`, `2.2500 bpw` avg), **Full BF16 `lm_head`**, **All-`Q8_0` dense trunk**, **SigLIP2 Vision (`0.97 GiB`, dynamic)**, **DFly2.1 drafter (`1.59 GiB`)** |
| **`hy41-engram-e4m3.bin`** | `59.01 GiB` | Split-drive `F8_E4M3` Engram table (place on a fast Gen4/Gen5 NVMe drive and run with `--ple-io direct` — `0–9 ms` prompt lookup, `0 ms` decode stall) |

---

## Verified RTX 5080 16 GB Benchmarks (`Nest-LLM`, `0%` SSD Expert Spill)

### Hardware & Storage Specs (Full Disclosure)
- **GPU:** NVIDIA GeForce RTX 5080 16 GB (360 W stock, display on CPU iGPU)
- **CPU / RAM:** AMD Ryzen 9 9950X3D (16C/32T, 128 MB 3D V-Cache) · 64 GB DDR5 (`39.28 GiB` RAM experts pinned, `3,526` GPU slots, `66–75%` VRAM cache hit rate, **`0 / 20,992` experts spilled to SSD**)
- **Split-Drive NVMe Layout:**
  - `C:` **GIGABYTE AORUS Gen4 7300 2TB NVMe** (DRAM cache) — hosts `hy41-engram-e4m3.bin` (`59.01 GiB`, `--ple-io direct`)
  - `D:` **Crucial P1 1TB NVMe** — hosts `.basalt` weights (cold load only: `26 s`; **`0` runtime expert reads**)

### 1. Throughput vs Community Leaderboard (`basalt-bench`, `dec_tok / dec_ms` exact formula)

| System & Engine | Quant | Decode Agg (`tok/s`) | `conv` / `struct` / `prose` | 16K Prefill (`tok/s`) | SSD Expert Spill |
|---|---|---:|---|---:|---:|
| **Nest-LLM · RTX 5080 16 GB + 64 GB RAM** | **Ouroboros `STQ-2.25`** | **83.4** *(**86.8** warmed)* | **53.7 / 104.6 (`110.2` pk) / 54.3 (`57.2` pk)** | **2,081.6** | **0 (0.0%)** |
| RTX 5090 Laptop 24 GB + 96 GB RAM *(stock Basalt)* | `NVFP4` | 63.0 | — | 1,915.9 | 0 |
| RTX 5080 16 GB + 64 GB RAM *(stock Basalt v0.11, `reah74`)* | `STQ-2.50` | ~51 | 34.6 / 60.2–64.6 / 33.1–33.6 | 930.3 | 2,050–2,788 (`4.4–6.0 GiB`) |
| **NVIDIA DGX Spark GB10 128 GB (`$4,000`)** | `NVFP4` | 46.0–47.2 | 31.4 / 58.2 / 27.7 | 835.8 | 0 |
| RTX 5060 Ti 16 GB + 192 GB RAM *(stock Basalt)* | `NVFP4` | 28.5 | — | 57.1 | 0 |

### 2. Transparent Degradation Audit (Exact 25,500-Token BF16 Logit KLD)
Measured via `basalt-bench --kld 100 --kld-t 1` against the official 440 GB BF16 reference (`hy41flash-bf16-base.kld`, base PPL `31.7396`, FP16 KV):

| Pack | Loaded RAM+VRAM | BF16 Top-1 (25.5k) | Mean KLD | Median KLD | p99 KLD | WikiText-2 PPL |
|---|---:|---:|---:|---:|---:|---:|
| BF16 Reference (exact) | 440.0 GiB | 100.00% | 0.0000 | 0.0000 | 0.00 | 31.74 |
| `41× NVFP4` *(needs 128 GB RAM)* | 86.4 GiB | 85.97% | 0.2273 | 0.0286 | 3.88 | 32.70 |
| `STQ-Trellis 3.000 bpw` *(needs 96 GB RAM)* | 60.9 GiB | 83.79% | 0.2897 | 0.0385 | 4.63 | 34.28 |
| **Ouroboros `STQ-2.25` (this recipe, 64 GB RAM)** | **46.8 GiB** | **80.40%** | **0.4030** | **0.0700** | **5.60** | **36.80** (`1.159×`) |
| *Prior STQ-3.0 + GSQ-IQ2 Hybrid (retired)* | *49.4 GiB* | *75.48%* | *0.6061* | *0.1253* | *7.76* | *37.15* (`1.170×`) |
| *GSQ-RCO `IQ2_XXS` (retired)* | *39.5 GiB* | *72.04%* | *0.8477* | *0.1771* | *10.39* | *38.36* (`1.209×`) |

### 3. Tier 2: Non-Saturated Frontier Benchmarks (`temp = 0.0`, `max_tokens = 10240`)
Measured live against Nest-LLM `:8080` (`--ple-io direct --vram-reserve-mib 32`, `0%` SSD expert spill, **`0 / 40` truncated**; raw evidence in [`recipe/HY41_STQ225_DEGRADATION_REPORT.md`](recipe/HY41_STQ225_DEGRADATION_REPORT.md) and [`recipe/HY41_STQ225_DEGRADATION_REPORT.json`](recipe/HY41_STQ225_DEGRADATION_REPORT.json)):

| Suite | Measured (`STQ-2.25`) | 95% Wilson CI | Official 440 GB BF16 | Δ vs BF16 | Truncated | Avg Live Decode |
|---|---:|---:|---:|---:|---:|---:|
| **GPQA-Diamond** *(20 PhD STEM)* | **90.00%** (`18/20`) | `[69.9%, 97.2%]` | 92.76% | **-2.76 pp** *(97.0% retained)* | 0/20 | **65.1 tok/s** |
| **AIME 2026** *(20 Olympiad math)* | **90.00%** (`18/20`) | `[69.9%, 97.2%]` | — | — | 0/20 | **70.6 tok/s** |
| **LiveCodeBench v6** *(20 competitive coding, 15/15 tests)* | **80.00%** (`16/20`, `16/16` completed) | `[58.4%, 91.9%]` | 83.05% | **-3.05 pp** *(96.3% retained)* | 4/20 *(8192 cap)* | **67.0 tok/s** |

---

## What Makes Nest-LLM +65–70% Faster Here

1. **Contiguous Dense + DFly VRAM Arena (`+562 MiB` VRAM):** Eliminates WDDM/CUDA fragmentation across dense/drafter allocations.
2. **Unlocked STQ `warm_routes_` & Warm-Only VRAM Reclaim:** Unlocks `3,526` VRAM expert slots (`86 / 512` per layer, `66–75%` decode hit rate) with only `0.27 GiB` prompt scratch lending instead of evicting cold/warm pools.
3. **All-41-Layer Hessian-LDLQ + E2E-QAT `STQ PAIR1 W16` (`39.28 GiB`):** Losslessly ported from Apple-Silicon Sushi (`beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw`) with verified 41/41 router bijection (`min_cos = 0.99999940`, `max_bias = 0.000e+00`) — fits 100% in 64 GB RAM with `0%` SSD expert spill and unlocks Nest-LLM's pure-STQ Blackwell MXFP8/TMA prefill path (`2,082 tok/s`).
4. **Split-Drive External E4M3 Engram (`NEST_ENGRAM_FILE` + `--ple-io direct`):** Decouples the `59.01 GiB` Engram table onto your fastest Gen4/Gen5 NVMe drive (`0 GiB` RAM locked).

---

## Ready-to-Use Presets (`recipe/`)

1. **Build unified `Nest-LLM`** (from `main` or this branch):
   ```bat
   call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
   cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
   cmake --build build --target basalt basalt-bench basalt-vision -j 16
   uv sync
   ```
2. **Download both files** from [`ouroborosofficial/Hy4.1-flash-220B-STQ-2.25-64GB`](https://huggingface.co/ouroborosofficial/Hy4.1-flash-220B-STQ-2.25-64GB):
   ```bash
   hf download ouroborosofficial/Hy4.1-flash-220B-STQ-2.25-64GB Ouroboros-Hy4.1-flash-64GB-STQ-2.25.basalt --local-dir models
   hf download ouroborosofficial/Hy4.1-flash-220B-STQ-2.25-64GB hy41-engram-e4m3.bin --local-dir C:/models
   ```
3. **Launch your preset** (set `NEST_ENGRAM_FILE` if your Engram is not at `C:\models\hy41-engram-e4m3.bin`):
   - **64 GB RAM + iGPU Display (Max Speed, `3,526` GPU slots):** [`recipe/basalt_config_hy41_64gb_igpu.json`](recipe/basalt_config_hy41_64gb_igpu.json)
   - **64 GB RAM + Monitor on RTX 5080 (`vram-reserve-mib: 1024`):** [`recipe/basalt_config_hy41_64gb_desktop.json`](recipe/basalt_config_hy41_64gb_desktop.json)
   - **64 GB RAM + 128K Context (`INT8` KV + Vision):** [`recipe/basalt_config_hy41_64gb_128k.json`](recipe/basalt_config_hy41_64gb_128k.json)

```powershell
$env:NEST_ENGRAM_FILE = "C:\models\hy41-engram-e4m3.bin"
.\bin\basalt.exe serve --config recipe\basalt_config_hy41_64gb_igpu.json
```

---

## Build It Yourself From Scratch (Reproducible)

```bash
python tools/convert/hy4flash_stq_pack.py \
  --engram-external C:/models/hy41-engram-e4m3.bin \
  --out models/Ouroboros-Hy4.1-flash-64GB-STQ-2.25.basalt
```
*(Streams the 10 GiB BF16-head + Q8_0-dense + SigLIP2 + DFly2.1 trunk from `florian862-art/Hy4.1-flash-STQ-Basalt` and all 41 Hessian-LDLQ STQ-2.25 layers from `beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw` via HTTP Range, verifying 41/41 router bijection + SHA-256 hashes.)*

---

## Credits & Attribution

- **Base Model & License:** **Tencent** — [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) (Tencent Hy License 1.0).
- **Hessian-LDLQ + E2E-QAT `STQ-2.25` Routed Experts & `PAIR1` Format:** [**`beamster`**](https://huggingface.co/beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw) & [**`beamivalice/sushi`**](https://github.com/beamivalice/sushi) (MIT).
- **Upstream Engine & Hy4 STQ v8 Architecture:** [**`jesdga95/basalt`**](https://github.com/jesdga95/basalt) (MIT) & [**`florian862-art`**](https://huggingface.co/florian862-art/Hy4.1-flash-STQ-Basalt).
