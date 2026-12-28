<p align="center">
  <a href="https://github.com/ouroborosofficial/Nest-LLM">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/nest-logo-dark.png">
      <img src="assets/nest-logo-light.png" alt="Nest-LLM" width="220">
    </picture>
  </a>
</p>
> **Part of [`ouroborosofficial/Nest-LLM`](https://github.com/ouroborosofficial/Nest-LLM)** — [← Back to Hardware Flowchart Hub (`main`)](https://github.com/ouroborosofficial/Nest-LLM/tree/main)
> **Hardware Match:** Single **16 GB Blackwell GPU** (RTX 5080 / 5070 Ti / 5060 Ti 16 GB) + **16 GB+ System RAM** (`~1–2 GiB` live host RAM!).

# Recipe: Muse Glimmer 1.5 30B (Dense) — 194–1,032 tok/s + 262K Context + Vision/Video on 16 GB VRAM

**Download the pack:** [`ouroborosofficial/Muse-Glimmer-1.5-30B-STQ-NVFP-Dual-16GB`](https://huggingface.co/ouroborosofficial/Muse-Glimmer-1.5-30B-STQ-NVFP-Dual-16GB) — `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` (`15.32 GiB`, **STQ-Trellis 3.50 bpw + 4.00 bpw attention** with built-in **5-layer DFlash 2** speculative drafter). Base STQ pack quantized by [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), paired with **Nest-LLM** load-time **NVFP-Dual** compression & 16 GB presets. Measured BF16 KLD is **`0.03635` / `94.26%` Top-1** — cleaner than Meta's official NVFP4 (`0.0493` / `93.09%`).

> **Why Nest-LLM is required:** Stock upstream Basalt cannot start this pack with `--spec 16` DFlash 2 on a 16 GB GPU (`largest_context: 0` — OOMs even at 1K context). Nest-LLM's load-time **NVFP-Dual** drafter compression (`nvfp25_mix`), SMEM candidate-selector cache, and wave-exact STQ prefill free **1.18–1.26 GiB VRAM** and run the full **30B dense model + DFlash 2 + Vision + Native Video + 152K pure-VRAM / 262K hybrid context** at **100% target-lossless fidelity** (`0.000000` KLD delta, `4/4` bitwise greedy parity).

![Muse Glimmer 1.5 30B 16 GB RTX 5080 Benchmarks](recipe/assets/museglimmer_16gb_benchmark.png)

---

> [!TIP]
> **Verified Full Terminal-Bench 2.1 Score (`89/89` completed on single RTX 5080 16 GB):** **`84.9%` OE-88 graded (`73/86`, 95% CI `[77.2%, 92.6%]`) / `83.0%` strict `/88` floor (`73/88`)** under stricter `1.0×` timeouts — matching/beating OpenEvals `38 GB Q8_0` (`80.7%`) and Meta official `NVFP4` (`78.4%`) at **4.6×–24× the speed**! Full 89-task audit & raw Harbor logs: **[`tests/muse-glimmer-30b-tb21`](https://github.com/ouroborosofficial/Nest-LLM/tree/tests/muse-glimmer-30b-tb21)**.

## Verified Numbers (Single RTX 5080 16 GB, Stock 360 W, PCIe 4.0 x16 Riser, Windows 11)

| Setup | Context | `pp16384` | `pp65536` | `tg conv` | `tg struct` | `tg prose` | Weighted `decode` | Fidelity vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stock `basalt` (`--spec 16`) | any | OOM | OOM | OOM | OOM | OOM | OOM | fails to start |
| Stock `basalt` (`--spec 0 --kv int8`) | 131K | 4,314 | 3,620 | 64.4 | 63.1 | 64.4 | 63.4 | `KLD 0.036354` |
| HF OpenEvals `#1 <= 16 GB` (`Ora 3.1bpw`, llama.cpp) | 262K | — | — | 43.6 | 43.6 | 43.6 | 43.6 | 3.1 bpw |
| **Nest-LLM — Pure VRAM (`--kv int8`, live desktop)** | **72K** | **4,360** | **3,680** | **194.0** | **1,023.8** | **137.9** | **427.6** | **`0.036354` (0.0 Δ)** |
| **Nest-LLM — Max iGPU Pure VRAM (`--kv int8`, display on iGPU / headless)** | **152K** | **4,425** | **3,719** | **194.8** | **1,032.3** | **138.3** | **429.6** | **`0.036354` (0.0 Δ)** |
| **Nest-LLM — Production 262K (`--kv int8 --kv-resident auto`)** | **262K** | **4,409** | **3,704** | **192.3** | **1,001.8** | **136.5** | **421.8** | **`0.036354` (0.0 Δ)** |
| **Nest-LLM — 262K + `BASALT_STQ_UGU_BF16=1` (`-52 MiB`)** | **262K** | **4,430** | **3,719** | 182.2* | **1,006.4** | **138.2** | **420.1** | **`0.036081` (better!)** |

### Live Filled-Context Depth Curve (262K Server over HTTP, PCIe 4.0 x16 Riser)

| Filled Context | Exact Prompt Tokens | Wall Prefill | Wall Decode | Needle Recall |
|---|---:|---:|---:|:---:|
| ~16K | 16,587 | 3,989 tok/s (4.16 s) | **138.0 tok/s** | PASS |
| ~60K | 59,788 | 3,680 tok/s (16.25 s) | **105.8 tok/s** | PASS |
| ~120K | 119,188 | 3,006 tok/s (39.65 s) | **92.5 tok/s** | PASS |
| ~190K | 189,388 | 2,483 tok/s (76.26 s) | **61.6 tok/s** | PASS |

---

## Hardware Floor (Dense Model — Runs on 16 GB System RAM!)

- **GPU:** Single 16 GB NVIDIA Blackwell GPU (RTX 5080 / 5070 Ti / 5060 Ti 16 GB, CUDA 13.0+ / `sm_120`).
- **System RAM:** **16 GB minimum** (`~0.8–2 GiB` live `basalt.exe` physical working set; the entire dense 30B model lives in VRAM, with only ~197 MiB pinned selector + spilled global KV on host in 262K hybrid mode).
- **Disk:** `~16 GB` free for the `.basalt` pack.

---

## Quick Start

### 1. Download the Pack
```bash
huggingface-cli download ouroborosofficial/Muse-Glimmer-1.5-30B-STQ-NVFP-Dual-16GB \
  Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --local-dir ./models
```
*(On Windows, if Xet throws `os error 183`, prefix with `HF_HUB_DISABLE_XET=1`.)*

### 2. Build Nest-LLM (or reuse your `main` build!)
```bash
git clone -b recipe/muse-glimmer-30b-16gb https://github.com/ouroborosofficial/Nest-LLM.git
cd Nest-LLM
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --target basalt basalt-bench basalt-vision -j 16
uv sync
```

### 3. Pick Your Config & Launch
Edit the `"model"` path in your chosen preset inside `recipe/`:
- **[`recipe/basalt_config.json`](recipe/basalt_config.json)** — **Recommended Desktop 262K** (`--kv int8 --kv-resident auto`, works with monitor on GPU)
- **[`recipe/basalt_config_max_igpu_152k.json`](recipe/basalt_config_max_igpu_152k.json)** — **Max iGPU / Headless 152K Pure VRAM** (zero KV spill, `429.6` weighted `tok/s`)
- **[`recipe/basalt_config_pure_vram.json`](recipe/basalt_config_pure_vram.json)** — **Desktop 64K Pure VRAM**

Launchers: [`recipe/run_museglimmer_windows.cmd`](recipe/run_museglimmer_windows.cmd) | [`recipe/run_museglimmer_linux.sh`](recipe/run_museglimmer_linux.sh)

Server listens on `http://127.0.0.1:8080/v1` (OpenAI + Anthropic APIs). For **native video**, keep the 7 FFmpeg 9.x shared DLLs next to `basalt.exe` / `basalt-vision.exe` and verify `["text", "image", "video"]` at `/v1/models`.

---

## Technical Deep Dive & Evidence

- Full NVFP-Dual specification & porting guide: [`docs/nvfp-dual-quantization.md`](docs/nvfp-dual-quantization.md)
- Full Muse Glimmer 16 GB engineering log: [`docs/museglimmer-stq-16gb-recipe.md`](docs/museglimmer-stq-16gb-recipe.md)
- Raw benchmark & parity logs: [`recipe/evidence/`](recipe/evidence/)
