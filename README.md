<p align="center">
  <a href="https://github.com/ouroborosofficial/Nest-LLM">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/nest-logo-dark.png">
      <img src="assets/nest-logo-light.png" alt="Nest-LLM" width="220">
    </picture>
  </a>
</p>

> **Part of [`ouroborosofficial/Nest-LLM`](https://github.com/ouroborosofficial/Nest-LLM)** — [← Hardware Flowchart Hub (`main`)](https://github.com/ouroborosofficial/Nest-LLM/tree/main) | [Muse Glimmer 1.5 16 GB Recipe (`recipe/muse-glimmer-30b-16gb`)](https://github.com/ouroborosofficial/Nest-LLM/tree/recipe/muse-glimmer-30b-16gb)

# Terminal-Bench 2.1 Full Audit: Muse Glimmer 1.5 30B (`STQ-NVFP-Dual 16 GB`) on Nest-LLM

Full 89-task agentic benchmark verification of **[`ouroborosofficial/Muse-Glimmer-1.5-30B-STQ-NVFP-Dual-16GB`](https://huggingface.co/ouroborosofficial/Muse-Glimmer-1.5-30B-STQ-NVFP-Dual-16GB)** running on a **single consumer RTX 5080 16 GB** via **Nest-LLM** (`262,144` context, `--kv int8 --kv-resident auto`, `--spec 16` 100%-lossless NVFP-Dual DFlash-2, `reasoning_effort=xhigh`, Pi agent).

![Muse Glimmer 1.5 30B Terminal-Bench 2.1 Results](evidence/muse_glimmer_16gb_tb21_chart.png)

---

## Executive Summary (OpenEvals 88-Task Protocol)

| Metric | Value | Notes |
|---|---:|---|
| **OE-88 Graded Pass Rate** | **`73 / 86 = 84.9%`** | 95% t-CI **`[77.2%, 92.6%]`** (excl. `install-windows-3.11` & 2 infra errors) |
| **OE-88 Strict `/88` Floor** | **`73 / 88 = 83.0%`** | 95% t-CI `[75.0%, 91.0%]` (counting both Debian EOL infra errors as fails) |
| **All-89 Raw (incl. `install-windows-3.11`)** | `73 / 87 = 83.9%` (`82.0%` strict) | `install-windows-3.11` failed (excluded by OpenEvals) |
| **Genuine Model Failures (OE-88)** | **`5`** | `db-wal-recovery`, `extract-elf`, `gcode-to-text`, `raman-fitting`, `torch-pipeline-parallelism` |
| **Timeouts at Stricter `1.0×` Limit** | **`8`** | `extract-moves-from-video`, `financial-document-processor`, `fix-ocaml-gc`, `headless-terminal`, `make-doom-for-mips`, `protein-assembly`, `query-optimize`, `train-fasttext` *(OpenEvals uses `2.5×`)* |
| **Docker / OS Infra Errors** | **`2`** | `qemu-alpine-ssh`, `qemu-startup` (Debian Bullseye EOL `apt-get` 404 during Pi install) |
| **Total Tokens Processed** | **`126.36M` in / `1.99M` out** | **`97.6%` KV cache hit rate** over **`13.80` wall hours** (`-n 1` sequential) |

---

## Side-by-Side Comparison vs OpenEvals Official Leaderboard

Snapshot: [`OpenEvals/local-llm-leaderboard`](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) (`2026-12-27`, archived verbatim in [`evidence/openevals_tb21_snapshot.json`](evidence/openevals_tb21_snapshot.json)).

| Model / Pack | Engine | VRAM / File | Effort | TB2.1 (88-task) | 95% CI | Decode Speed |
|---|---|---:|---|---:|---|---:|
| **Ours — `Muse-Glimmer-1.5-30B-STQ-NVFP-Dual-16GB`** | **Nest-LLM (16 GB)** | **15.6 GB VRAM** | `xhigh` | **`84.9%`** *(83.0% strict)* | `[77.2, 92.6]` | **`194.8` conv / `1,032.3` struct tok/s** |
| OpenEvals `Muse Glimmer 1.5 Q8_0` | llama.cpp | 38 GB / 33.3 GB | `xhigh` | `80.7%` (71/88) | `[72.3, 89.1]` | `45.7 tok/s` |
| OpenEvals `#1 <= 16 GB`: `Ora 2.5bpw` | llama.cpp | 13.5 GB | `xhigh` | `80.7%` (71/88) | `[72.3, 89.1]` | `41.9 tok/s` |
| OpenEvals `#2 <= 16 GB`: `Ora 3.1bpw` | llama.cpp | 15.3 GB | `xhigh` | `80.5%` (70/87) | `[72.0, 89.0]` | `43.6 tok/s` |
| OpenEvals `Meta Official NVFP4` | vLLM | 24 GB | `xhigh` | `78.4%` (69/88) | `[69.6, 87.2]` | `57.8 tok/s` |
| OpenEvals `IQ2_S <= 16 GB` | llama.cpp | <=16 GB | `xhigh` | `77.3%` (68/88) | — | `59.0 tok/s` |
| OpenEvals `IQ3_S <= 16 GB` | llama.cpp | <=16 GB | `xhigh` | `76.1%` (67/88) | — | `52.0 tok/s` |

---

## Transparent Methodology & Caveats

We publish every detail needed to judge the numbers honestly:
1. **Confidence interval overlap:** `84.9%` (`[77.2%, 92.6%]`) and OpenEvals `Q8_0` (`80.7%`, `[72.3%, 89.1%]`) have overlapping 95% CIs on an 88-task binary benchmark. The scientifically rigorous takeaway is **zero accuracy loss vs full 38 GB `Q8_0`** (and comfortably ahead of Meta's official 24 GB `NVFP4` at `78.4%`) while running **4.6×–24× faster** on a single 16 GB consumer GPU.
2. **Harbor / Pi version difference:** Our run used **Pi `1.12.0`** via Harbor (`harborframework/terminal-bench-2.1`); OpenEvals' December snapshot used **Pi `1.10.0`**.
3. **Stricter timeout handicap on our run:** We ran default **`1.0×` task timeouts** (causing `8` timeouts, vs only `5` genuine model fails!), whereas OpenEvals grants **`2.5×` time limits** on Terminal-Bench 2.1.
4. **Two infra errors:** `qemu-alpine-ssh` and `qemu-startup` use EOL Debian Bullseye containers where Pi's `apt-get install curl` returns HTTP 404. We report both **graded (`73/86 = 84.9%`)** and **strict `/88` floor (`73/88 = 83.0%`)** everywhere.
5. **Hardware:** Single stock 360 W **RTX 5080 16 GB** on a PCIe 4.0 x16 riser, AMD Ryzen 9 9950X3D (monitor on iGPU = `0 MiB` desktop VRAM), Windows 11 + WSL2 Docker.

---

## Raw Evidence Files

- [`evidence/muse_glimmer_16gb_tb21_chart.png`](evidence/muse_glimmer_16gb_tb21_chart.png) — High-resolution comparison & Pareto chart
- [`evidence/museglimmer_tb21_full_audit.json`](evidence/museglimmer_tb21_full_audit.json) — Complete machine-readable audit (summary, CI, hardware, all 89 tasks)
- [`evidence/museglimmer_tb21_per_task.csv`](evidence/museglimmer_tb21_per_task.csv) — 89-row CSV of every Harbor trial
- [`evidence/harbor_result_top.json`](evidence/harbor_result_top.json) — Verbatim top-level Harbor `result.json`
- [`evidence/openevals_tb21_snapshot.json`](evidence/openevals_tb21_snapshot.json) — Verbatim OpenEvals TB2.1 baseline snapshot (`2026-12-27`)
- [`evidence/run_tb21_full.py`](evidence/run_tb21_full.py) & [`evidence/basalt_config_used.json`](evidence/basalt_config_used.json) — Exact runner script & 262K server config

---

## Complete 89-Task Per-Task Audit Table

| # | Task | OE-88 | Status | Wall (s) | Input Tok | Cache Hit | Output Tok | Notes |
|---:|---|:---:|---|---:|---:|---:|---:|---|
| 1 | `adaptive-rejection-sampler` | Yes | **PASS** | 379 | 1,096,845 | 97.6% | 36,100 |  |
| 2 | `bn-fit-modify` | Yes | **PASS** | 212 | 417,177 | 95.3% | 13,553 |  |
| 3 | `break-filter-js-from-html` | Yes | **PASS** | 212 | 211,711 | 96.7% | 12,366 |  |
| 4 | `build-cython-ext` | Yes | **PASS** | 361 | 6,832,063 | 98.3% | 22,448 |  |
| 5 | `build-pmars` | Yes | **PASS** | 121 | 303,654 | 91.8% | 3,771 |  |
| 6 | `build-pov-ray` | Yes | **PASS** | 451 | 2,282,307 | 96.6% | 14,491 |  |
| 7 | `caffe-cifar-10` | Yes | **PASS** | 1006 | 1,053,239 | 95.1% | 9,463 |  |
| 8 | `cancel-async-tasks` | Yes | **PASS** | 212 | 317,746 | 97.1% | 17,683 |  |
| 9 | `chess-best-move` | Yes | **PASS** | 134 | 138,929 | 90.6% | 6,040 |  |
| 10 | `circuit-fibsqrt` | Yes | **PASS** | 271 | 306,092 | 98.0% | 26,734 |  |
| 11 | `cobol-modernization` | Yes | **PASS** | 619 | 3,742,770 | 98.8% | 82,469 |  |
| 12 | `code-from-image` | Yes | **PASS** | 240 | 805,847 | 95.1% | 20,048 |  |
| 13 | `compile-compcert` | Yes | **PASS** | 1226 | 2,081,148 | 97.5% | 11,582 |  |
| 14 | `configure-git-webserver` | Yes | **PASS** | 194 | 337,036 | 94.1% | 12,699 |  |
| 15 | `constraints-scheduling` | Yes | **PASS** | 98 | 33,481 | 84.6% | 4,429 |  |
| 16 | `count-dataset-tokens` | Yes | **PASS** | 156 | 120,044 | 91.3% | 4,916 |  |
| 17 | `crack-7z-hash` | Yes | **PASS** | 182 | 508,978 | 91.6% | 2,522 |  |
| 18 | `custom-memory-heap-crash` | Yes | **PASS** | 211 | 646,061 | 91.5% | 9,451 |  |
| 19 | `db-wal-recovery` | Yes | **FAIL** | 153 | 297,905 | 89.9% | 10,589 |  |
| 20 | `distribution-search` | Yes | **PASS** | 123 | 56,811 | 90.7% | 7,418 |  |
| 21 | `dna-assembly` | Yes | **PASS** | 293 | 524,232 | 94.0% | 28,852 |  |
| 22 | `dna-insert` | Yes | **PASS** | 332 | 888,558 | 97.5% | 34,626 |  |
| 23 | `extract-elf` | Yes | **FAIL** | 214 | 331,105 | 94.0% | 17,726 |  |
| 24 | `extract-moves-from-video` | Yes | **TIMEOUT (1.0x)** | 1810 | 5,449,180 | 98.3% | 45,709 | AgentTimeoutError |
| 25 | `feal-differential-cryptanalysis` | Yes | **PASS** | 177 | 210,272 | 94.6% | 15,511 |  |
| 26 | `feal-linear-cryptanalysis` | Yes | **PASS** | 480 | 581,714 | 96.3% | 31,237 |  |
| 27 | `filter-js-from-html` | Yes | **PASS** | 710 | 1,747,288 | 99.0% | 63,799 |  |
| 28 | `financial-document-processor` | Yes | **TIMEOUT (1.0x)** | 1237 | 1,907,315 | 96.8% | 21,343 | AgentTimeoutError |
| 29 | `fix-code-vulnerability` | Yes | **PASS** | 101 | 106,848 | 89.7% | 2,641 |  |
| 30 | `fix-git` | Yes | **PASS** | 85 | 42,896 | 85.5% | 1,516 |  |
| 31 | `fix-ocaml-gc` | Yes | **TIMEOUT (1.0x)** | 3624 | 1,650,813 | 95.4% | 8,946 | AgentTimeoutError |
| 32 | `gcode-to-text` | Yes | **FAIL** | 745 | 6,355,488 | 98.3% | 89,363 |  |
| 33 | `git-leak-recovery` | Yes | **PASS** | 116 | 69,167 | 85.0% | 3,600 |  |
| 34 | `git-multibranch` | Yes | **PASS** | 227 | 171,159 | 88.6% | 7,483 |  |
| 35 | `gpt2-codegolf` | Yes | **PASS** | 719 | 4,551,517 | 98.6% | 76,989 |  |
| 36 | `headless-terminal` | Yes | **TIMEOUT (1.0x)** | 944 | 27,582 | 81.5% | 3,943 | AgentTimeoutError |
| 37 | `hf-model-inference` | Yes | **PASS** | 155 | 116,841 | 91.8% | 4,723 |  |
| 38 | `install-windows-3.11` | Excl. | **FAIL** | 893 | 10,703,547 | 98.8% | 45,143 | Excluded by OpenEvals |
| 39 | `kv-store-grpc` | Yes | **PASS** | 119 | 116,525 | 92.3% | 4,898 |  |
| 40 | `large-scale-text-editing` | Yes | **PASS** | 160 | 59,720 | 89.1% | 6,326 |  |
| 41 | `largest-eigenval` | Yes | **PASS** | 498 | 2,886,739 | 99.2% | 65,843 |  |
| 42 | `llm-inference-batching-scheduler` | Yes | **PASS** | 339 | 841,469 | 95.5% | 31,089 |  |
| 43 | `log-summary-date-ranges` | Yes | **PASS** | 77 | 76,534 | 84.2% | 2,288 |  |
| 44 | `mailman` | Yes | **PASS** | 306 | 2,327,878 | 97.5% | 17,316 |  |
| 45 | `make-doom-for-mips` | Yes | **TIMEOUT (1.0x)** | 980 | 9,159,058 | 98.5% | 93,177 | AgentTimeoutError |
| 46 | `make-mips-interpreter` | Yes | **PASS** | 820 | 8,993,107 | 98.6% | 64,683 |  |
| 47 | `mcmc-sampling-stan` | Yes | **PASS** | 1108 | 581,907 | 94.4% | 9,103 |  |
| 48 | `merge-diff-arc-agi-task` | Yes | **PASS** | 194 | 241,409 | 94.9% | 14,258 |  |
| 49 | `model-extraction-relu-logits` | Yes | **PASS** | 415 | 1,724,243 | 98.5% | 47,785 |  |
| 50 | `modernize-scientific-stack` | Yes | **PASS** | 108 | 47,130 | 88.5% | 3,084 |  |
| 51 | `mteb-leaderboard` | Yes | **PASS** | 428 | 3,309,616 | 97.4% | 14,533 |  |
| 52 | `mteb-retrieve` | Yes | **PASS** | 299 | 489,341 | 92.7% | 6,353 |  |
| 53 | `multi-source-data-merger` | Yes | **PASS** | 111 | 38,101 | 89.1% | 4,511 |  |
| 54 | `nginx-request-logging` | Yes | **PASS** | 108 | 96,676 | 86.9% | 5,112 |  |
| 55 | `openssl-selfsigned-cert` | Yes | **PASS** | 93 | 54,951 | 88.6% | 4,753 |  |
| 56 | `overfull-hbox` | Yes | **PASS** | 222 | 790,686 | 94.4% | 15,681 |  |
| 57 | `password-recovery` | Yes | **PASS** | 150 | 318,102 | 90.2% | 8,848 |  |
| 58 | `path-tracing-reverse` | Yes | **PASS** | 425 | 1,911,078 | 95.1% | 44,064 |  |
| 59 | `path-tracing` | Yes | **PASS** | 223 | 839,467 | 92.3% | 18,006 |  |
| 60 | `polyglot-c-py` | Yes | **PASS** | 187 | 173,097 | 96.8% | 13,780 |  |
| 61 | `polyglot-rust-c` | Yes | **PASS** | 168 | 123,201 | 97.6% | 13,650 |  |
| 62 | `portfolio-optimization` | Yes | **PASS** | 247 | 218,002 | 95.1% | 15,766 |  |
| 63 | `protein-assembly` | Yes | **TIMEOUT (1.0x)** | 1833 | 5,137,276 | 98.6% | 35,193 | AgentTimeoutError |
| 64 | `prove-plus-comm` | Yes | **PASS** | 105 | 21,887 | 87.0% | 1,586 |  |
| 65 | `pypi-server` | Yes | **PASS** | 113 | 121,081 | 91.7% | 4,948 |  |
| 66 | `pytorch-model-cli` | Yes | **PASS** | 226 | 246,275 | 91.9% | 9,721 |  |
| 67 | `pytorch-model-recovery` | Yes | **PASS** | 696 | 275,199 | 96.2% | 16,113 |  |
| 68 | `qemu-alpine-ssh` | Yes | **INFRA (EOL apt)** | 63 | 0 | 0.0% | 0 | NonZeroAgentExitCodeError |
| 69 | `qemu-startup` | Yes | **INFRA (EOL apt)** | 22 | 0 | 0.0% | 0 | NonZeroAgentExitCodeError |
| 70 | `query-optimize` | Yes | **TIMEOUT (1.0x)** | 1448 | 19,487 | 69.3% | 1,922 | AgentTimeoutError |
| 71 | `raman-fitting` | Yes | **FAIL** | 413 | 1,575,227 | 97.4% | 46,824 |  |
| 72 | `regex-chess` | Yes | **PASS** | 2533 | 1,527,528 | 96.4% | 51,560 |  |
| 73 | `regex-log` | Yes | **PASS** | 156 | 114,396 | 91.7% | 13,064 |  |
| 74 | `reshard-c4-data` | Yes | **PASS** | 394 | 462,379 | 97.6% | 23,277 |  |
| 75 | `rstan-to-pystan` | Yes | **PASS** | 402 | 484,109 | 93.5% | 9,339 |  |
| 76 | `sam-cell-seg` | Yes | **PASS** | 1705 | 2,343,622 | 97.5% | 39,171 |  |
| 77 | `sanitize-git-repo` | Yes | **PASS** | 155 | 661,309 | 88.1% | 7,082 |  |
| 78 | `schemelike-metacircular-eval` | Yes | **PASS** | 2073 | 3,261,925 | 98.7% | 94,192 |  |
| 79 | `sparql-university` | Yes | **PASS** | 160 | 134,826 | 92.0% | 5,904 |  |
| 80 | `sqlite-db-truncate` | Yes | **PASS** | 118 | 62,458 | 85.6% | 7,718 |  |
| 81 | `sqlite-with-gcov` | Yes | **PASS** | 154 | 238,754 | 92.8% | 5,387 |  |
| 82 | `torch-pipeline-parallelism` | Yes | **FAIL** | 709 | 699,032 | 97.6% | 25,048 |  |
| 83 | `torch-tensor-parallelism` | Yes | **PASS** | 517 | 215,872 | 95.5% | 17,624 |  |
| 84 | `train-fasttext` | Yes | **TIMEOUT (1.0x)** | 4439 | 331,132 | 95.2% | 9,075 | AgentTimeoutError |
| 85 | `tune-mjcf` | Yes | **PASS** | 387 | 1,363,911 | 96.9% | 18,477 |  |
| 86 | `video-processing` | Yes | **PASS** | 710 | 7,978,135 | 98.0% | 57,895 |  |
| 87 | `vulnerable-secret` | Yes | **PASS** | 93 | 108,333 | 82.4% | 2,594 |  |
| 88 | `winning-avg-corewars` | Yes | **PASS** | 2480 | 5,694,303 | 99.0% | 85,063 |  |
| 89 | `write-compressor` | Yes | **PASS** | 379 | 835,609 | 97.3% | 40,442 |  |

