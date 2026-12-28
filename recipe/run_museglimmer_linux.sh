#!/usr/bin/env bash
# Muse Glimmer 1.5 30B (STQ-3.50bpw-Attn4.00) + Lossless DFlash 2 (NVFP-Dual) on a single 16 GB GPU
# Update BASALT_BIN and the "model" path in basalt_config.json before running.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_BIN="${BASALT_BIN:-./bin/basalt}"
CONFIG_FILE="${CONFIG_FILE:-${SCRIPT_DIR}/basalt_config.json}"

export BASALT_MUSEGLIMMER_DFLASH_QUANT=nvfp25_mix
export BASALT_MUSEGLIMMER_DFLASH_GRAPH=1
export BASALT_MUSEGLIMMER_VERIFY_ROWS=64
export BASALT_CAND_SMEM=1
export BASALT_STQ_GU_STRIP=3328

# Optional knobs (uncomment if desired):
# export BASALT_STQ_UGU_BF16=1
# export BASALT_MUSEGLIMMER_PROMPT_CHUNK=2048

exec "$BASALT_BIN" serve --config "$CONFIG_FILE"
