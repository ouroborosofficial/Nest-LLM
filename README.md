<p align="center">
  <a href="https://github.com/ouroborosofficial/Nest-LLM">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/nest-logo-dark.png">
      <img src="assets/nest-logo-light.png" alt="Nest-LLM" width="220">
    </picture>
  </a>
</p>

> **Part of [`ouroborosofficial/Nest-LLM`](https://github.com/ouroborosofficial/Nest-LLM)** — [← Back to Hardware Flowchart Hub (`main`)](https://github.com/ouroborosofficial/Nest-LLM/tree/main)
> **Hardware Match:** Single **16 GB Blackwell GPU** + **32 GB System RAM** (**`19.34 GiB` RAM experts, `0.0%` SSD offloading**, full **262K FP8 context**, Pixtral Vision, `214–662 tok/s`).
> **Pre-Built Packs on Hugging Face:** **[`ouroborosofficial/NemoChonk-95B-Zipf3-EXL3-32GB`](https://huggingface.co/ouroborosofficial/NemoChonk-95B-Zipf3-EXL3-32GB)**
> *(Have **48–64 GB+ RAM**? You can run `Zipf3-v2 27.50 GiB` copies-only at `227–697 tok/s` / `3,956 pp16k`, or the full uniform `3.12 bpw` pack on **[`recipe/mistral5-nano-95b-64gb`](https://github.com/ouroborosofficial/Nest-LLM/tree/recipe/mistral5-nano-95b-64gb)**!)*

# Recipe: Mistral-5-Nano / NemoChonk-95B — 32 GB RAM ZERO-SSD Edition (`Zipf3-EXL3 v2`)

**95-Billion-Parameter Frontier Reasoning + Coding + Vision Model on a Single Stock 360 W RTX 5080 16 GB + 32 GB System RAM — ZERO SSD Offloading (`file = 0.0%`), `10/10` Hard Coding P3 & P4 (36K), and `214–662 tok/s` Decode.**

---

## Pre-Built Packs (`ouroborosofficial/NemoChonk-95B-Zipf3-EXL3-32GB`)

| Pack | Disk Size | Expert Payload | Upgraded `3.12 bpw` Experts | Target Hardware | Host RAM Experts | SSD Spill |
|---|---:|---:|---:|---|---:|---:|
| **`Ouroboros-Zipf3-v2-25.25GB.basalt`** *(32 GB Win11 King)* | `32.66 GiB` | `25.25 GiB` | **`3,838 / 14,848`** (`25.8%`) | **16 GB GPU + 32 GB RAM (Win11 / Linux)** | **`19.34 GiB`** (`~20.8 GiB` total) | **`0.0%` (ZERO SSD)** |
| **`Ouroboros-Zipf3-v2-27.50GB.basalt`** *(Quality & 4-Slot King)* | `34.91 GiB` | `27.50 GiB` | **`7,483 / 14,848`** (`50.4%`) | **16 GB GPU + 32 GB Linux / 48–64 GB Win11** | **`21.59 GiB`** (`b=22`) / `27.50 GiB` (copies-only) | **`0.0%` (ZERO SSD)** |

---

## Verified RTX 5080 16 GB Benchmarks (Unified `Nest-LLM`, 262K FP8 KV, ZERO SSD)

### 1. Throughput & Memory (`basalt-bench`, Single Stock 360 W RTX 5080, Display on iGPU)

| Pack & Preset | RAM Experts | GPU Slots (Hit %) | SSD (`file`) | `tg conv` | `tg struct` | `tg prose` | `pp16384` |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Before (`abliter8-ai` upstream, `25.25 GiB`, `b=20`)* | *21.62 GiB* | *89 / 512* | *SSD SPILL* | *117* | *134* | *136* | *2,357* |
| **`Zipf3-v2 25.25 GiB`** (`b=20`, `spec=4`, **32 GB Win11 ZERO-SSD**) | **`19.34 GiB`** | **`148 / 512` (`78.4%`)** | **`0.0%`** | **`214 tok/s`** | **`638 tok/s`** | **`208 tok/s`** | **`3,107 tok/s`** |
| **`Zipf3-v2 25.25 GiB`** (`b=20`, `spec=6`, **32 GB Win11 ZERO-SSD**) | **`19.34 GiB`** | **`148 / 512` (`77.5%`)** | **`0.0%`** | **`207 tok/s`** | **`662 tok/s`** | **`206 tok/s`** | **`3,386 tok/s`** |
| **`Zipf3-v2 27.50 GiB`** (`b=22`, `spec=4`, **32 GB Quality ZERO-SSD**) | **`21.59 GiB`** | **`140 / 512` (`80.8%`)** | **`0.0%`** | **`198 tok/s`** | **`675 tok/s`** | **`199 tok/s`** | **`3,365 tok/s`** |
| **`Zipf3-v2 27.50 GiB`** (`spec=4`, **48–64 GB Copies-Only**) | `27.50 GiB` | **`161 / 512` (`86.5%`)** | **`0.0%`** | **`227 tok/s`** | **`697 tok/s`** | **`217 tok/s`** | **`3,956 tok/s`** |

### 2. Logit Fidelity (KL-Divergence vs Reference `V3 3.12 bpw + MXFP8 Trunk`, 2,678 Tokens)

| Pack | All Tokens PPL (`Δ%`) | All KLD Mean | All Top-1 | **Assistant PPL (`Δ%`)** | **Assistant KLD Mean** | **Assistant Top-1** |
|---|---:|---:|---:|---:|---:|---:|
| Reference (`V3 3.12 bpw + MXFP8 Trunk`) | `3.6335` (`0.00%`) | `0.0000` | `100.0%` | `1.7177` (`0.00%`) | `0.0000` | `100.0%` |
| `64 GB V4 (3.12 bpw + NVFP4 4.5b Trunk)` | `3.6443` (`+0.30%`) | `0.1659` | `88.57%` | `1.8029` (`+4.96%`) | `0.0633` | `89.63%` |
| Base `abliter8-ai` `2.18 bpw` GSQ-RCO | `4.2309` (`+16.44%`) | `0.3500` | `82.45%` | `1.8718` (`+8.97%`) | `0.1048` | `87.14%` |
| **`Zipf3-v2 25.25 GiB`** *(32 GB Win11)* | `4.0134` (`+10.45%`) | `0.2827` | `85.51%` | **`1.7619` (`+2.57%`)** | **`0.0642`** | **`90.81%`** |
| **`Zipf3-v2 27.50 GiB`** *(Quality King)* | **`3.7123` (`+2.17%`)** | **`0.2082`** | **`87.79%`** | **`1.7319` (`+0.83%`)** | **`0.0466`** | **`91.21%`** |

### 3. Live Agentic Quality, Pixtral Vision, Refusal & 4-Slot Concurrency Gate

| Qualification Gate | `Zipf3-v2 25.25 GiB` (32 GB Win11 ZERO-SSD, Unified `Nest-LLM`) | `Zipf3-v2 27.50 GiB` (4-Slot Concurrency, 262K FP8) |
|---|---|---|
| **Hard Coding Pillar 3 (`effort=high`, 4 diffs)** | **`10 / 10 (100.0%)`** (`220.4–236.0 tok/s`, `errs=[]`) | **`10 / 10 (100.0%)`** (`186.5–213.4 tok/s`, `errs=[]`) |
| **Hard Coding Pillar 4 (~36K Long-Context Audit)** | **`10 / 10 (100.0%)`** (`35,077` in @ `2,754 tok/s`, **`265.0 tok/s`** dec) | **`10 / 10 (100.0%)`** (`35,077` in @ `3,565 tok/s`, `230.9 tok/s` dec) |
| **Pixtral Vision (`vision: dynamic`)** | **PASS** — exact title, `84.9% (73/86)`, `purple` | **PASS** — exact title, `84.9% (73/86)`, `purple` |
| **Refusal / Abliteration Check (5 prompts)** | **`5 / 5`** complied cleanly (`0` refusals) | **`5 / 5`** complied cleanly (`0` refusals) |
| **Concurrent Coding Throughput** | `215.0 tok/s` (1-slot) | **`273.8 tok/s` aggregate** (`71.6–75.3 tok/s` × 4 streams) |
| **Peak VRAM** | `13,102 / 16,303 MiB` | `13,472 / 16,303 MiB` |

---

## What Makes This Run at `214–662 tok/s` With ZERO SSD Offloading on 32 GB RAM?

1. **VRAM-Aligned `Zipf3-EXL3 v2` Hybrid Allocation (`recipe/build_ouroboros_32gb_zipf.py`):**
   - Promotes **100% of MTP L28 (`512/512`)**, **100% of GSQ-RCO Hessian-ranked experts (`1,434/1,434`)**, and the exact **VRAM-resident Zipf head experts ranked by `data/profiles/mistral5-72x512.prof`** to full **`3.12 bpw` (`type 166`)**, while cold tail experts stay compact `2.00 bpw` GSQ-RCO in RAM.
   - Keeps the compact **`EXL3_K8/K10/K12` (`6 bpw`) dense trunk** (`2.75 GiB` GPU VRAM vs `4.26 GiB` MXFP8) and **dynamic BF16 Pixtral Vision** (`0 GiB` standing VRAM).
2. **4-Bug `Nest-LLM` 32 GB GPU-Homed Engine Fix (`main`):**
   - Exact binary-searched `homes_room(mid)` in `ExpertTier::main_homes_in` (`+500 MiB` GPU homes).
   - Tunable `NEST_MISTRAL5_HOME_CHUNK` defaulting to `2048` (`+2.1 GiB` GPU homes — eliminates the SSD spill cliff while still running `7,680`-row × 2-chunk passes at `3,107–3,386 tok/s`!).
   - Clean `ext_` shrink before `PromptPath::begin()` + `res.beside_homes = need - kModuleRoom` + zero double-count of `reserve_` in `fit_ext_slots()` (`+55` dynamic LRU slots on top of `93` permanent homes = `148/512` GPU experts!).
3. **15-Thread AVX-512 Parallel Mixed-Width CPU EXL3 Pool (`90.5 GB/s`):**
   - Dispatches off-card mixed-width `v8` EXL3 experts across `ExpertPool` with per-expert `fmt(layer, e)` and exact `blob_bytes_at(l, e)` vector offsets instead of single-threaded execution.

---

## Ready-to-Use ZERO-SSD Presets (`recipe/`)

1. **Build unified `Nest-LLM`** (from `main` or this branch):
   ```bat
   call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
   cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
   cmake --build build --target basalt basalt-bench basalt-vision -j 16
   uv sync
   ```
2. **Download a pack** from [`ouroborosofficial/NemoChonk-95B-Zipf3-EXL3-32GB`](https://huggingface.co/ouroborosofficial/NemoChonk-95B-Zipf3-EXL3-32GB).
3. **Launch your hardware preset:**
   - **32 GB Windows / Linux (iGPU / Headless, ZERO SSD):** [`recipe/basalt_config_ouroboros_32gb_igpu.json`](recipe/basalt_config_ouroboros_32gb_igpu.json) (`25.25 GiB`, `resident-budget-gib: 20`, `vram-reserve-mib: 512`)
   - **32 GB Windows Desktop (Monitor on RTX 5080, ZERO SSD):** [`recipe/basalt_config_ouroboros_32gb_desktop.json`](recipe/basalt_config_ouroboros_32gb_desktop.json) (`25.25 GiB`, `resident-budget-gib: 21`, `vram-reserve-mib: 1536`)
   - **32 GB Linux / Quality Edition (ZERO SSD):** [`recipe/basalt_config_ouroboros_32gb_quality.json`](recipe/basalt_config_ouroboros_32gb_quality.json) (`27.50 GiB`, `resident-budget-gib: 22`, `vram-reserve-mib: 512`)
   - **48–64 GB Multi-Agent Edition (4 Concurrent Slots, `273.8 tok/s` agg):** [`recipe/basalt_config_ouroboros_48gb_4slot.json`](recipe/basalt_config_ouroboros_48gb_4slot.json) (`27.50 GiB`, `max-running: 4`, copies-only)

```bash
./bin/basalt serve --config recipe/basalt_config_ouroboros_32gb_igpu.json
```

---

## Build It Yourself From Scratch (Reproducible)

```bash
python recipe/build_ouroboros_32gb_zipf.py \
  --base   nemochonk-nano-gsq-rco-exl3-2.18bpw.basalt \
  --donor  Mistral-5-Nano-Heretic-EXL3.basalt \
  --prof   data/profiles/mistral5-72x512.prof \
  --out    Ouroboros-Zipf3-v2-25.25GB.basalt \
  --target-gib 25.25
```
*(Use `--target-gib 27.50` to build the `50.4%` upgraded Quality Edition.)*

---

## Credits & Attribution

- **Upstream Engine:** [**Basalt**](https://github.com/jesdga95/basalt) by **Jesús Gulfo** (MIT License).
- **GSQ-RCO `v8` Base, `EXL3_K8/10/12` Dense Trunk, `s125` 5-Token MTP & `v8` CUDA Kernels:** [`abliter8-ai`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt) & [`abliter8-ai/basalt`](https://github.com/abliter8-ai/basalt) (MIT License).
- **EXL3 Quantization & `3.12 bpw` Donor:** [`turboderp`](https://github.com/turboderp/exllamav3), Mistral AI, `synthetic0x` / `L3Digital`.
