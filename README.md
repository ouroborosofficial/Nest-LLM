<p align="center">
  <a href="https://github.com/ouroborosofficial/Nest-LLM">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/nest-logo-dark.png">
      <img src="assets/nest-logo-light.png" alt="Nest-LLM" width="220">
    </picture>
  </a>
</p>
> **Part of [`ouroborosofficial/Nest-LLM`](https://github.com/ouroborosofficial/Nest-LLM)** — [← Back to Hardware Flowchart Hub (`main`)](https://github.com/ouroborosofficial/Nest-LLM/tree/main)
> **Hardware Match:** Single **16 GB Blackwell GPU** (RTX 5080 / 5070 Ti / 5060 Ti 16 GB) + **32 GB RAM workable (`48+ GB` recommended for 8×64K parallel agents)**.

# Recipe: Qwen4-35B-A3B — 406–1,622 tok/s + 262K–1M Context + 8 Parallel Agents + Vision/Video on 16 GB VRAM

**Download the quant:** [`sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt`](https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt) — `34.40 GB`, GPTQ-calibrated NVFP4 (`KLD 0.0467` vs BF16, `93%` Top-1, PPL ratio `0.999`), DFlash-2 in-pack, Heretic abliterated (`0/5` refusals).
*(Sibling variants [`OpenUncensored`](https://huggingface.co/sandpies/Qwen4-35B-A3B-OpenUncensored-Calib-NVFP4-Basalt), [`Unbound`](https://huggingface.co/sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt), and upstream non-abliterated [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) share the exact same engine settings and speeds.)*

---

## Verified Numbers (Single RTX 5080 16 GB, PCIe 4.0 x16 Riser, Windows 11)

| Metric | `v0.10.0` Baseline | **Nest-LLM / `v0.11.0+` Optimized** | Gain |
|---|---:|---:|---:|
| **Decode — structured / agentic (fixture)** | 810 tok/s | **1,622 tok/s** *(99.1% acc, `spec: 32`)* | **+100% (2.0×)** |
| **Decode — uniform JSON 3K (HTTP e2e)** | 728 / 788 tok/s | **1,403–1,659 tok/s** *(1,714 eng)* | **+111% (2.1×)** |
| **Decode — conversational (fixture)** | 370 tok/s | **406 tok/s** *(412 warm)* | **+10%** |
| **Decode — prose (fixture / cold HTTP)** | 298 / 222 tok/s | **323 / 316–335 tok/s** | **+8.5% / +42–51%** |
| **Prefill — warm 16K unique prompts** | ~18.4–19.0k tok/s | **22.9–24.2k tok/s** eng *(16.2–16.6k e2e)* | **+21–27%** |
| **Startup / engine ready** | 17–21 s | **11–13 s** | **-35%** |
| **Concurrency — 8 agents @ 2K / 32K / 64K** | 861 / 671 / 398 ⚠ | **876 / 730 / 593 tok/s** agg *(cliff gone!)* | **+48.8% @ 8×64K** |
| **Context — production 262K (fresh)** | 225–268 tok/s | **260–273 tok/s e2e** *(269–291 eng)* + needle PASS | **+9.2% med** |
| **Context — max tested ~1M (`980K`)** | 77.7 s / 142.9 e2e | **67.5 s ingest / 154.8 tok/s e2e** + needle PASS | **-10.3 s / +8.3%** |
| **Video 30s 1080p (`fps: 0.5`) / Image OCR** | 1.55–2.02 s | **1.25 s cold → 0.09 s warm** / **0.75 s → 0.05 s** (`media-cache`) | **14–15× warm** |
| **Optional 100%-lossless `NVFP3-DUAL` DFlash-2** | — | **`-153 MiB` VRAM → `+86` GPU experts** (`BASALT_QWEN4_DFLASH_NVFP3=1`) | 100% lossless |

---

## Hardware Floor

| Resource | Reference Host | Floor | Notes |
|---|---:|---:|---|
| **GPU VRAM** | 16 GiB (RTX 5080) | ~12 GiB (est.) | `~15.1 GiB` after load (`~813–847 MiB` free) |
| **System RAM** | 62 GiB | **32 GB workable**, **48+ GB recommended** | `~23 GiB` idle working set, up to `~28.9 GiB` under `8×64K` agents |
| **Storage** | NVMe | NVMe | `ple-io: direct` streams the `10.7 GiB` n-gram table without locking extra RAM |

---

## Quick Start

### 1. Download the Pack
```bash
huggingface-cli download sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt \
  Qwen4-35B-A3B-Heretic-GPTQ-NVFP4-DFlash2-v07.basalt --local-dir ./models
```

### 2. Build Nest-LLM (or reuse your `main` build!)
```bash
git clone -b recipe/qwen4-35b-16gb https://github.com/ouroborosofficial/Nest-LLM.git
cd Nest-LLM
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --target basalt basalt-bench basalt-vision -j 16
uv sync
```

### 3. Launch
Edit the `"model"` path in [`recipe/basalt_config.json`](recipe/basalt_config.json), then run:
```bash
# Standard production launch (262K NVFP4 KV, max-running: 8, spec: 32, vision+video + media-cache):
./bin/basalt serve --config recipe/basalt_config.json

# Optional Nest-LLM 100%-lossless DFlash-2 NVFP3-DUAL compression (-153 MiB VRAM -> +86 GPU experts):
BASALT_QWEN4_DFLASH_NVFP3=1 ./bin/basalt serve --config recipe/basalt_config.json
```

---

## Key Rules (Do Not Break These!)
- **Keep `max-running: 8` (or `4`) with `spec: 32`:** On 16 GB cards, `max-running: 1` silently clamps `spec: 32` down to 8 rows (`902` instead of `1,622 tok/s`).
- **Keep `kv: nvfp4`:** Beats `int8` by `+9.4%` conv and `+9.3%` prefill while using `41%` less KV VRAM.
- **Do not add `kv-resident`:** Disables GPU-KV 32-row verification (`1,622 → 872 tok/s`, `-46%`).
- **Video input on Windows:** Keep the 7 shared FFmpeg 9.x DLLs beside `basalt-vision.exe` and verify `["text", "image", "video"]` at `/v1/models`.

Full raw logs and paired sweeps live in [`recipe/evidence/`](recipe/evidence/) and [`recipe/FULL_REPORT.md`](recipe/FULL_REPORT.md).
