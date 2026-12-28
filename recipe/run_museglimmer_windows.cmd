@echo off
REM Muse Glimmer 1.5 30B (STQ-3.50bpw-Attn4.00) + Lossless DFlash 2 (NVFP-Dual) on a single 16 GB GPU
REM Update BASALT_BIN and the "model" path in basalt_config.json before running.

set "BASALT_BIN=.\bin\basalt.exe"
set "CONFIG_FILE=%~dp0basalt_config.json"

set "BASALT_MUSEGLIMMER_DFLASH_QUANT=nvfp25_mix"
set "BASALT_MUSEGLIMMER_DFLASH_GRAPH=1"
set "BASALT_MUSEGLIMMER_VERIFY_ROWS=64"
set "BASALT_CAND_SMEM=1"
set "BASALT_STQ_GU_STRIP=3328"

REM Optional knobs (uncomment if desired):
REM set "BASALT_STQ_UGU_BF16=1"
REM set "BASALT_MUSEGLIMMER_PROMPT_CHUNK=2048"

"%BASALT_BIN%" serve --config "%CONFIG_FILE%"
