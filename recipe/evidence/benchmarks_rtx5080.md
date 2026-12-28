# Measured Evidence — RTX 5080 16 GB (Stock 360 W, PCIe 4.0 x16 Riser, Windows 11)

- **GPU:** NVIDIA GeForce RTX 5080 (16,303 MiB GDDR7, `sm_120`, 84 SMs, stock 360 W / 15,001 MHz mem)
- **CPU / RAM:** AMD Ryzen 9 9950X3D, 64 GB DDR5-6000
- **Pack:** `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` (`15.32 GiB`, SHA-256 `fe98f7c78d...6a`)
- **Engine Branch:** `ouroborosofficial/basalt` `museglimmer-stq-16gb` (Round 3 commit `05e7a3f5b`)

## 1. Interleaved ABAB Flanking Benchmark (Round 2C vs Round 3, `262K` `--kv int8 --kv-resident auto`)

Command:
```text
basalt-bench --model Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt \
  -p 16k,64k -t conv,struct,prose --seed 1 -- \
  --kv int8 --kv-resident auto --max-context 262144 --spec 16 --vram-reserve-mib 192
```

```text
=== ARM R2C_CTRL1 (35.5 C) ===
  run 1 conv    192.4 tok/s, 1026 tokens  (20.6% acc, 14.91 draft len)
  run 1 struct  1004.3 tok/s, 6156 tokens (95.2% acc, 31.12 draft len)
  run 1 prose   136.8 tok/s, 1119 tokens  (12.7% acc, 14.84 draft len)
  run 1 pp16384 16546 tokens, 4383 t/s engine, 4322 t/s wall
  run 1 pp65536 65698 tokens, 3693 t/s engine, 3670 t/s wall

=== ARM R3_CAND1 (41.4 C) ===
  run 1 conv    192.4 tok/s, 1026 tokens  (20.6% acc, 14.91 draft len)
  run 1 struct  1002.7 tok/s, 6156 tokens (95.2% acc, 31.12 draft len)
  run 1 prose   136.7 tok/s, 1119 tokens  (12.7% acc, 14.84 draft len)
  run 1 pp16384 16546 tokens, 4412 t/s engine, 4349 t/s wall
  run 1 pp65536 65698 tokens, 3706 t/s engine, 3684 t/s wall

=== ARM R2C_CTRL2 (42.7 C) ===
  run 1 conv    192.5 tok/s, 1026 tokens  (20.6% acc, 14.91 draft len)
  run 1 struct  1001.1 tok/s, 6156 tokens (95.2% acc, 31.12 draft len)
  run 1 prose   136.6 tok/s, 1119 tokens  (12.7% acc, 14.84 draft len)
  run 1 pp16384 16546 tokens, 4370 t/s engine, 4296 t/s wall
  run 1 pp65536 65698 tokens, 3685 t/s engine, 3662 t/s wall

=== ARM R3_CAND2 (42.8 C) ===
  run 1 conv    192.2 tok/s, 1026 tokens  (20.6% acc, 14.91 draft len)
  run 1 struct  1000.4 tok/s, 6156 tokens (95.2% acc, 31.12 draft len)
  run 1 prose   136.4 tok/s, 1119 tokens  (12.7% acc, 14.84 draft len)
  run 1 pp16384 16546 tokens, 4405 t/s engine, 4341 t/s wall
  run 1 pp65536 65698 tokens, 3701 t/s engine, 3679 t/s wall
```

## 2. Round 3 Clean Build (`262K` FP32 Default & Opt-In `BASALT_STQ_UGU_BF16=1`)

```text
=== R3 262K AUTO (FP32 default) ===
  run 1 conv    192.3 tok/s, 1026 tokens
  run 1 struct  1001.8 tok/s, 6156 tokens
  run 1 prose   136.5 tok/s, 1119 tokens
  run 1 pp16384 16546 tokens, 4409 t/s engine, 4340 t/s wall
  run 1 pp65536 65698 tokens, 3704 t/s engine, 3682 t/s wall

=== R3 262K AUTO (BASALT_STQ_UGU_BF16=1, -52 MiB VRAM) ===
  run 1 conv    182.2 tok/s, 1139 tokens
  run 1 struct  1006.4 tok/s, 6161 tokens
  run 1 prose   138.2 tok/s, 1200 tokens
  run 1 pp16384 16546 tokens, 4430 t/s engine, 4364 t/s wall
  run 1 pp65536 65698 tokens, 3719 t/s engine, 3696 t/s wall
```

## 3. Pure-VRAM 72K Peak Decode (Round 2C, `--kv int8 --max-context 73728`)

```text
  run 1 conv    194.0 tok/s, 1026 tokens  (20.6% acc, 14.91 draft len)
  run 1 struct  1023.8 tok/s, 6156 tokens (95.2% acc, 31.12 draft len)
  run 1 prose   137.9 tok/s, 1119 tokens  (12.7% acc, 14.84 draft len)
  run 1 pp16384 16546 tokens, 4360 t/s engine, 4320 t/s wall
  run 1 pp65536 65698 tokens, 3680 t/s engine, 3672 t/s wall
```

## 4. 4-Prompt Bitwise Greedy Parity (`--spec 0` vs `--spec 16`, Round 3)

```text
PARITY PASS [coding]: 100% IDENTICAL (256 tok) | spec0=41.4 -> spec16=57.0 tok/s (1.38x)
PARITY PASS [math]:   100% IDENTICAL (256 tok) | spec0=65.7 -> spec16=311.7 tok/s (4.74x)
PARITY PASS [json]:   100% IDENTICAL (256 tok) | spec0=65.9 -> spec16=232.7 tok/s (3.53x)
PARITY PASS [prose]:  100% IDENTICAL (256 tok) | spec0=65.6 -> spec16=195.0 tok/s (2.97x)
TOTAL BITWISE GREEDY PARITY: 4/4 (1,024 / 1,024 tokens)
```

## 5. Official `basalt-quality-v2` BF16 Smoke Gate (Round 3, `20,894` Assistant Rows, `21` Convs)

```text
Mean KLD           0.036354 +- 0.003371    (exact 0.000000 delta vs stock --spec 0)
  median   KLD     0.000970
  p90      KLD     0.106503
  p95      KLD     0.185527
  p99      KLD     0.463434
Same top p        94.261510 +- 0.520872 %
PPL(Q)/PPL(base)   1.041483 +- 0.004163
```

## 6. Harbor + Pi Terminal-Bench 2.0 (`terminal-bench-sample@2.0`, 5 Tasks, `effort=xhigh`)

- **Score:** `4 / 5 = 80.0%` (`0.800` Mean, 0 errors, 15m 14s total, `6.02M` input tokens @ `97.5%` prefix cache hit):
  - `build-cython-ext`: PASS (`1.0`)
  - `chess-best-move`: PASS (`1.0`)
  - `configure-git-webserver`: FAIL (`0.0`)
  - `fix-code-vulnerability`: PASS (`1.0`)
  - `log-summary-date-ranges`: PASS (`1.0`)

## 7. Live Multimodal + 81K Needle Check (`05e7a3f5b`, `262K` Server)

```text
PASS modalities: ['text', 'image', 'video']
IMAGE VISION CHECK: PASS (0.89s)
NATIVE VIDEO CHECK (temporal words + exact RGB order): PASS (1.24s)
81,377-TOKEN NEEDLE CHECK (262K kv-resident auto): PASS (23.74s)
```

## 8. Max iGPU / Headless Pure-VRAM Preset (`0 MiB` Desktop VRAM on RTX 5080, `152K` Zero-Spill `int8` KV)

Moving the monitor to the Ryzen 9 9950X3D iGPU frees `+1,429 MiB` of desktop WDDM VRAM (`15,977 MiB` free on the RTX 5080), more than doubling the zero-spill pure-VRAM `int8` context ceiling from `72K` to **`152K` (`155,648` tokens)** while setting new decode and prefill highs:

```text
basalt-bench --model Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt \
  -p 16384,65536 -t conv,struct,prose --seed 1 -- \
  --kv int8 --max-context 155648 --vram-reserve-mib 96 --spec 16
(BASALT_MUSEGLIMMER_DFLASH_QUANT=nvfp25_mix, BASALT_CAND_SMEM=1,
 BASALT_MUSEGLIMMER_DFLASH_GRAPH=1, BASALT_MUSEGLIMMER_VERIFY_ROWS=64, BASALT_STQ_GU_STRIP=3328)

  run 1 conv    194.8 tok/s, 1026 tokens  (20.6% acc, 14.91 draft len)
  run 1 struct  1032.3 tok/s, 6156 tokens (95.2% acc, 31.12 draft len)
  run 1 prose   138.3 tok/s, 1119 tokens  (12.7% acc, 14.84 draft len)
  run 1 pp16384 16546 tokens, 4425 t/s engine, 4400 t/s wall
  run 1 pp65536 65698 tokens, 3719 t/s engine, 3710 t/s wall
  weighted decode = 429.6 tok/s (152K 100% pure VRAM, zero host KV spill)
```
