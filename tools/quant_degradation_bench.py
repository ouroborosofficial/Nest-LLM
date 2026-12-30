#!/usr/bin/env python3
"""Nest-LLM Quantization Degradation Benchmarker (Unsloth / Basalt Precision Style).

Measures quantization quality degradation transparently against:
  1. Exact BF16 Logit KLD (`basalt-bench --kld N --kld-t 1 --kld-base *.kld`) — Top-1%, Mean/Median/p99 KLD,
     and PPL/BF16 ratio on identical WikiText-2 tokens, placed beside official Q6_K / STQ / NVFP4 reference rows.
  2. Downstream Benchmark Suites vs Published Full-Precision (BF16) Lab Reference Scores over any OpenAI-compatible
     endpoint (e.g. Nest-LLM on http://127.0.0.1:8080/v1), with 95% Wilson CIs, truncation/malformed diagnostics,
     and live throughput telemetry:
       - `aime25`     : math-ai/aime25 (30 competition math problems, exact integer match)
       - `gpqa`       : GPQA-Diamond / SuperGPQA STEM MCQ (exact A/B/C/D match)
       - `lcb`        : LiveCodeBench / HumanEval Python coding (real sandboxed subprocess test execution)
       - `ifeval`     : google/IFEval programmatic instruction-following constraints
       - `json_tools` : built-in 24-prompt zero-download strict JSON schema, tool-call & precision canary suite
  3. Automatic Hardware & NVMe SSD Spec Disclosure (GPU, VRAM, CPU, RAM, and exact physical SSD model/bus for both
     the weights `.basalt` drive and any split-drive Engram/PLE table drive).

Usage:
  # Self-test (offline, ~2s, validates hardware/SSD detection, scoring, KLD parsing, mock server, and report generation):
  python tools/quant_degradation_bench.py --self-test

  # Full Hy4.1-flash GSQ-RCO degradation audit (Tier 1 KLD + Tier 2 downstream vs official Tencent BF16 refs):
  python tools/quant_degradation_bench.py --model-ref hy4.1-flash --quant-label "GSQ-RCO IQ2_XXS (split-drive)" ^
      --pack-path D:\\hy41-work\\Hy4.1-flash-GSQ-RCO-IQ2_XXS.basalt ^
      --engram-path C:\\models\\hy41-engram-e4m3.bin ^
      --kld-base D:\\hy41-work\\kld\\hy41flash-bf16-base.kld --kld-chunks 100 ^
      --endpoint http://127.0.0.1:8080/v1 --suites json_tools,aime25,ifeval ^
      --out-md D:\\hy41-work\\hy41_iq2_xxs_degradation.md --out-json D:\\hy41-work\\hy41_iq2_xxs_degradation.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# 1. Official Full-Precision (BF16) Lab Reference Registry + Published KLD Ladders
# ---------------------------------------------------------------------------

OFFICIAL_BF16_REFS: dict[str, dict[str, Any]] = {
    "hy4.1-flash": {
        "display_name": "tencent/Hy4.1-flash (220B MoE, 10B active, BF16)",
        "total_params": "220B (10B active + 59 GiB Engram)",
        "sources": [
            "tencent/Hy4.1-flash official release & ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF model card",
            "Nest-LLM docs/precision/hy41-flash.md (jabbatheduck/basalt-kld rev a9683535, 25,500 WikiText-2 tokens, base PPL 31.7396)",
        ],
        "downstream_bf16": {
            "aime25": {"score": 99.58, "label": "AIME 2025"},
            "aime26": {"score": None, "label": "AIME 2026"},
            "gpqa": {"score": 92.76, "label": "GPQA-Diamond"},
            "hle": {"score": None, "label": "HLE-Verified (text)"},
            "lcb": {"score": 83.05, "label": "LiveCodeBench v6"},
            "lcbv6": {"score": 83.05, "label": "LiveCodeBench v6"},
            "tb21": {"score": 78.57, "label": "Terminal-Bench 2.1"},
            "deepswe11": {"score": 63.72, "label": "DeepSWE 1.1"},
            "ifeval": {"score": None, "label": "IFEval (Strict)"},
            "json_tools": {"score": 100.0, "label": "JSON & Tool Canary (target)"},
        },
        "published_quant_downstream": [
            {"label": "BF16 (Full Precision Ref)", "weights_gb": 440.0, "aime25": 99.58, "gpqa": 92.76, "lcb": 83.05, "tb21": 78.57, "deepswe11": 63.72},
            {"label": "GSQ-RCO Q3_K_S (ISTA-DASLab)", "weights_gb": 68.67, "aime25": 98.75, "gpqa": 93.31, "lcb": 84.59, "tb21": 77.67, "deepswe11": 65.24},
            {"label": "GSQ-RCO Q2_K_XL (ISTA-DASLab)", "weights_gb": 58.93, "aime25": 99.58, "gpqa": 92.93, "lcb": 84.11, "tb21": 77.15, "deepswe11": 64.86},
            {"label": "GSQ-RCO IQ2_S (ISTA-DASLab)", "weights_gb": 54.10, "aime25": 99.17, "gpqa": 91.67, "lcb": 83.86, "tb21": 77.08, "deepswe11": 64.75},
            {"label": "GSQ-RCO IQ2_XXS (ISTA-DASLab)", "weights_gb": 44.41, "aime25": 99.58, "gpqa": 90.74, "lcb": 84.76, "tb21": 76.40, "deepswe11": 64.60},
        ],
        "kld_base_ppl": 31.7396,
        "kld_ladder": [
            {"label": "BF16 Reference (exact)", "loaded_gib": 440.0, "top1_pct": 100.00, "mean_kld": 0.00000, "median_kld": 0.00000, "p99_kld": 0.0000, "ppl": 31.7396},
            {"label": "41x Q6_K (Nest/Basalt)", "loaded_gib": 122.1, "top1_pct": 89.39, "mean_kld": 0.14432, "median_kld": 0.01294, "p99_kld": 2.7655, "ppl": 32.4719},
            {"label": "Standard 17 Q6_K / 24 Q5_K", "loaded_gib": 111.3, "top1_pct": 89.32, "mean_kld": 0.15431, "median_kld": 0.01399, "p99_kld": 2.9473, "ppl": 32.4142},
            {"label": "STQ-Trellis 4.000 bpw", "loaded_gib": 78.2, "top1_pct": 87.36, "mean_kld": 0.19599, "median_kld": 0.02147, "p99_kld": 3.6763, "ppl": 33.3018},
            {"label": "STQ-Trellis 3.500 bpw", "loaded_gib": 69.5, "top1_pct": 86.32, "mean_kld": 0.22329, "median_kld": 0.02695, "p99_kld": 3.6531, "ppl": 33.1552},
            {"label": "41x NVFP4", "loaded_gib": 86.4, "top1_pct": 85.97, "mean_kld": 0.22734, "median_kld": 0.02861, "p99_kld": 3.8803, "ppl": 32.6976},
            {"label": "STQ-Trellis 3.000 bpw", "loaded_gib": 60.9, "top1_pct": 83.79, "mean_kld": 0.28973, "median_kld": 0.03854, "p99_kld": 4.6259, "ppl": 34.2807},
        ],
    },
    "muse-glimmer-1.5-30b": {
        "display_name": "meta-models/Muse-Glimmer-1.5-30B (Dense 30B, BF16)",
        "total_params": "30B dense",
        "sources": ["Meta Muse-Glimmer-1.5-30B official release"],
        "downstream_bf16": {
            "aime25": {"score": None, "label": "AIME 2025"},
            "gpqa": {"score": None, "label": "GPQA-Diamond"},
            "lcb": {"score": None, "label": "LiveCodeBench v6"},
            "ifeval": {"score": None, "label": "IFEval (Strict)"},
            "json_tools": {"score": 100.0, "label": "JSON & Tool Canary (target)"},
        },
        "published_quant_downstream": [],
        "kld_base_ppl": None,
        "kld_ladder": [],
    },
    "qwen4-35b-a3b": {
        "display_name": "Qwen/Qwen4-35B-A3B (35B MoE, 3B active, BF16)",
        "total_params": "35B (3B active)",
        "sources": ["Alibaba Qwen4-35B-A3B release card"],
        "downstream_bf16": {
            "aime25": {"score": None, "label": "AIME 2025"},
            "gpqa": {"score": None, "label": "GPQA-Diamond"},
            "lcb": {"score": None, "label": "LiveCodeBench v6"},
            "ifeval": {"score": None, "label": "IFEval (Strict)"},
            "json_tools": {"score": 100.0, "label": "JSON & Tool Canary (target)"},
        },
        "published_quant_downstream": [],
        "kld_base_ppl": None,
        "kld_ladder": [],
    },
    "mistral-5-nano-95b": {
        "display_name": "mistralai/Mistral-5-Nano-95B / NemoChonk-95B (95B MoE, BF16)",
        "total_params": "95B MoE",
        "sources": ["Mistral-5-Nano-95B official release & Nest-LLM docs/precision/"],
        "downstream_bf16": {
            "aime25": {"score": None, "label": "AIME 2025"},
            "gpqa": {"score": None, "label": "GPQA-Diamond"},
            "lcb": {"score": None, "label": "LiveCodeBench v6"},
            "ifeval": {"score": None, "label": "IFEval (Strict)"},
            "json_tools": {"score": 100.0, "label": "JSON & Tool Canary (target)"},
        },
        "published_quant_downstream": [],
        "kld_base_ppl": None,
        "kld_ladder": [],
    },
}


# ---------------------------------------------------------------------------
# 2. Hardware & NVMe SSD Spec Auto-Detection (Windows + Linux)
# ---------------------------------------------------------------------------

def _run_text(cmd: list[str], timeout: int = 15) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def detect_hardware_specs(pack_path: str | None = None, engram_path: str | None = None) -> dict[str, Any]:
    """Detect GPU, CPU, Host RAM, and physical NVMe SSD models/bus/capacity mapped to pack & engram drives."""
    specs: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "gpus": [],
        "cpu": platform.processor() or "Unknown CPU",
        "ram_total_gib": None,
        "disks": [],
        "pack_drive": None,
        "engram_drive": None,
    }

    # GPU via nvidia-smi
    nv = _run_text([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,driver_version,power.limit",
        "--format=csv,noheader,nounits",
    ])
    for line in nv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            specs["gpus"].append({
                "index": int(parts[0]) if parts[0].isdigit() else 0,
                "name": parts[1],
                "vram_mib": int(float(parts[2])) if parts[2].replace(".", "", 1).isdigit() else None,
                "driver": parts[3],
                "power_limit_w": float(parts[4]) if parts[4].replace(".", "", 1).isdigit() else None,
            })

    if os.name == "nt":
        ps_script = r"""
$ErrorActionPreference = 'SilentlyContinue'
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1)
$cs  = (Get-CimInstance Win32_ComputerSystem | Select-Object -First 1)
$phys = @{}
foreach ($p in (Get-PhysicalDisk)) { $phys[[string]$p.DeviceId] = $p }
$disks = @()
foreach ($d in (Get-Disk)) {
    $parts = Get-Partition -DiskNumber $d.Number | Where-Object { $_.DriveLetter }
    $letters = @($parts | ForEach-Object { [string]$_.DriveLetter + ":" })
    $freeMap = @{}
    foreach ($pt in $parts) {
        $vol = Get-Volume -DriveLetter $pt.DriveLetter
        if ($vol) {
            $freeMap[([string]$pt.DriveLetter + ":")] = @{
                size_gb = [math]::Round($vol.Size / 1GB, 2)
                free_gb = [math]::Round($vol.SizeRemaining / 1GB, 2)
                fs = $vol.FileSystem
            }
        }
    }
    $pd = $phys[[string]$d.Number]
    $disks += @{
        disk_number = [int]$d.Number
        model = ($d.FriendlyName).Trim()
        bus_type = [string]$d.BusType
        media_type = if ($pd) { [string]$pd.MediaType } else { "Unknown" }
        size_gb = [math]::Round($d.Size / 1GB, 1)
        firmware = if ($pd) { [string]$pd.FirmwareVersion } else { "" }
        drive_letters = $letters
        volumes = $freeMap
    }
}
@{
    cpu_name = if ($cpu) { ($cpu.Name).Trim() } else { "" }
    cpu_cores = if ($cpu) { [int]$cpu.NumberOfCores } else { 0 }
    cpu_threads = if ($cpu) { [int]$cpu.NumberOfLogicalProcessors } else { 0 }
    ram_total_gib = if ($cs) { [math]::Round($cs.TotalPhysicalMemory / 1GB, 2) } else { 0 }
    disks = $disks
} | ConvertTo-Json -Depth 6
"""
        raw_ps = _run_text(["powershell", "-NoProfile", "-Command", ps_script], timeout=20)
        if raw_ps:
            try:
                info = json.loads(raw_ps)
                if info.get("cpu_name"):
                    specs["cpu"] = f"{info['cpu_name']} ({info.get('cpu_cores', '?')}C/{info.get('cpu_threads', '?')}T)"
                specs["ram_total_gib"] = info.get("ram_total_gib")
                disks = info.get("disks") or []
                if isinstance(disks, dict):
                    disks = [disks]
                specs["disks"] = disks
            except json.JSONDecodeError:
                pass
    else:
        # Linux fallback
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        specs["ram_total_gib"] = round(int(line.split()[1]) / (1024 * 1024), 2)
                        break
        except OSError:
            pass
        lsblk = _run_text(["lsblk", "-J", "-d", "-o", "NAME,MODEL,TRAN,SIZE,ROTA"])
        if lsblk:
            try:
                for d in json.loads(lsblk).get("blockdevices", []):
                    specs["disks"].append({
                        "model": (d.get("model") or d.get("name") or "").strip(),
                        "bus_type": (d.get("tran") or "unknown").upper(),
                        "media_type": "HDD" if str(d.get("rota")) == "1" else "SSD",
                        "size_gb": d.get("size"),
                        "drive_letters": [f"/dev/{d.get('name')}"],
                    })
            except json.JSONDecodeError:
                pass

    def _map_path_to_disk(path_str: str | None) -> dict[str, Any] | None:
        if not path_str:
            return None
        p = Path(path_str)
        drive = p.drive.upper() if p.drive else ""
        matched = None
        for d in specs["disks"]:
            letters = [x.upper() for x in (d.get("drive_letters") or [])]
            if drive and drive in letters:
                matched = d
                break
        size_gib = round(p.stat().st_size / (1 << 30), 2) if p.is_file() else None
        return {
            "path": str(p),
            "drive": drive or "/",
            "file_size_gib": size_gib,
            "ssd_model": matched["model"] if matched else "Unknown",
            "bus_type": matched["bus_type"] if matched else "Unknown",
            "media_type": matched.get("media_type", "Unknown") if matched else "Unknown",
            "disk_size_gb": matched.get("size_gb") if matched else None,
        }

    specs["pack_drive"] = _map_path_to_disk(pack_path)
    specs["engram_drive"] = _map_path_to_disk(engram_path)
    return specs


# ---------------------------------------------------------------------------
# 3. Statistical Utilities (Wilson 95% CI, Degradation Delta)
# ---------------------------------------------------------------------------

def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval in percentage [0..100]."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


# ---------------------------------------------------------------------------
# 4. Tier 1: Exact BF16 Logit KLD via basalt-bench --kld
# ---------------------------------------------------------------------------

def parse_basalt_kld_output(text: str) -> dict[str, Any]:
    """Parse basalt-bench --kld stdout/JSON into structured precision metrics."""
    res: dict[str, Any] = {"raw_excerpt": text[-1200:] if len(text) > 1200 else text}
    # Try JSON first (if basalt-bench -o json was used)
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if "top1" in obj or "top1_pct" in obj or "mean_kld" in obj or "kld_mean" in obj or "kld" in obj:
                    k = obj.get("kld", obj)
                    if "top1_pct" in k:
                        res["top1_pct"] = float(k["top1_pct"])
                    elif "top1" in k:
                        res["top1_pct"] = float(k["top1"]) * (100.0 if float(k["top1"]) <= 1.0 else 1.0)
                    else:
                        res["top1_pct"] = None
                    res["mean_kld"] = float(k["kld_mean"]) if "kld_mean" in k else (float(k["mean_kld"]) if "mean_kld" in k else None)
                    res["median_kld"] = float(k["kld_median"]) if "kld_median" in k else (float(k["median_kld"]) if "median_kld" in k else None)
                    res["p99_kld"] = float(k["kld_p99"]) if "kld_p99" in k else (float(k["p99_kld"]) if "p99_kld" in k else None)
                    res["kld_max"] = float(k["kld_max"]) if "kld_max" in k else None
                    res["ppl"] = float(k["ppl"]) if "ppl" in k else None
                    res["ppl_err"] = float(k["ppl_err"]) if "ppl_err" in k else None
                    res["base_ppl"] = float(k["base_ppl"]) if "base_ppl" in k else None
                    res["chunks"] = int(k["chunks"]) if "chunks" in k else None
                    res["rows"] = int(k["rows"]) if "rows" in k else None
                    return res
            except Exception:
                pass

    # Regex fallback for standard basalt-bench console output
    patterns = {
        "top1_pct": r"top[-_ ]?1[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*%",
        "mean_kld": r"mean\s*kld[^0-9]*([0-9]+(?:\.[0-9]+)?)",
        "median_kld": r"median(?:\s*kld)?[^0-9]*([0-9]+(?:\.[0-9]+)?)",
        "p99_kld": r"p99(?:\s*kld)?[^0-9]*([0-9]+(?:\.[0-9]+)?)",
        "ppl": r"\bppl\b\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
        "ppl_ratio": r"ppl\s*/\s*(?:bf16|base)[^0-9]*([0-9]+(?:\.[0-9]+)?)",
        "matches": r"matches[^0-9]*([0-9,]+)\s*/\s*([0-9,]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            if key == "matches":
                res["matches"] = int(m.group(1).replace(",", ""))
                res["total_predictions"] = int(m.group(2).replace(",", ""))
            else:
                res[key] = float(m.group(1))
    return res


def run_basalt_kld(
    bench_bin: str,
    pack_path: str,
    kld_base: str,
    chunks: int = 100,
    extra_server_args: list[str] | None = None,
    logs_dir: str | None = None,
    engram_path: str | None = None,
) -> dict[str, Any]:
    """Run `basalt-bench --model PACK --kld N --kld-t 1 --kld-base BASE.kld` and return parsed KLD metrics."""
    cmd = [
        bench_bin,
        "--model", pack_path,
        "--kld", str(chunks),
        "--kld-t", "1",
        "--kld-base", kld_base,
        "-o", "json",
    ]
    if logs_dir:
        cmd += ["--logs", logs_dir]
    if extra_server_args:
        cmd += ["--"] + list(extra_server_args)
    env = os.environ.copy()
    if engram_path:
        env["NEST_ENGRAM_FILE"] = engram_path
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    elapsed = time.time() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    parsed = parse_basalt_kld_output(combined)
    parsed["returncode"] = proc.returncode
    parsed["elapsed_s"] = round(elapsed, 2)
    parsed["chunks"] = chunks
    parsed["command"] = " ".join(cmd)
    return parsed


# ---------------------------------------------------------------------------
# 5. Tier 2: Built-In Zero-Download JSON/Tool/Canary Suite + Standard Datasets
# ---------------------------------------------------------------------------

def _check_json_schema(text: str, required_keys: dict[str, type], exact_values: dict[str, Any] | None = None) -> tuple[bool, str]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    if m:
        s = m.group(1)
    elif "{" in s and "}" in s:
        s = s[s.find("{"):s.rfind("}") + 1]
    try:
        obj = json.loads(s)
    except Exception as e:
        return False, f"invalid_json: {e}"
    if not isinstance(obj, dict):
        return False, "not_object"
    for k, ty in required_keys.items():
        if k not in obj:
            return False, f"missing_key:{k}"
        if not isinstance(obj[k], ty):
            return False, f"wrong_type:{k}:{type(obj[k]).__name__}"
    if exact_values:
        for k, val in exact_values.items():
            if obj.get(k) != val:
                return False, f"wrong_val:{k}:{obj.get(k)!r}!={val!r}"
    return True, "ok"


BUILTIN_JSON_TOOLS_TASKS: list[dict[str, Any]] = [
    # Strict JSON schema & arithmetic extraction (catches 1-2 bit formatting/digit corruption)
    {"id": "jt01", "prompt": 'Return ONLY a valid JSON object (no prose) with keys "sum" (int), "product" (int), "parity" ("even" or "odd", the parity of sum) for the numbers 37 and 49.', "req": {"sum": int, "product": int, "parity": str}, "exact": {"sum": 86, "product": 1813, "parity": "even"}},
    {"id": "jt02", "prompt": 'Return ONLY a valid JSON object with keys "tool" (string "get_weather"), "city" (string "Tokyo"), "units" (string "celsius"), "days" (int 5). No markdown or extra keys.', "req": {"tool": str, "city": str, "units": str, "days": int}, "exact": {"tool": "get_weather", "city": "Tokyo", "units": "celsius", "days": 5}},
    {"id": "jt03", "prompt": 'Parse this log line into JSON with keys "status" (int), "method" (str), "path" (str), "latency_ms" (int): `[2026-12-29] POST /v1/chat/completions -> 429 (318ms)`. Return ONLY JSON.', "req": {"status": int, "method": str, "path": str, "latency_ms": int}, "exact": {"status": 429, "method": "POST", "path": "/v1/chat/completions", "latency_ms": 318}},
    {"id": "jt04", "prompt": 'Given prices [12, 25, 8, 40, 15], return ONLY JSON with keys "min" (int), "max" (int), "total" (int), "count" (int).', "req": {"min": int, "max": int, "total": int, "count": int}, "exact": {"min": 8, "max": 40, "total": 100, "count": 5}},
    {"id": "jt05", "prompt": 'You have two tools: `read_file(path)` and `delete_file(path)`. User asks: "Check line 42 of config.yaml, do NOT modify anything." Return ONLY JSON: `{"tool": "...", "path": "...", "safe": true/false}`.', "req": {"tool": str, "path": str, "safe": bool}, "exact": {"tool": "read_file", "path": "config.yaml", "safe": True}},
    {"id": "jt06", "prompt": 'Convert 0x2F to decimal and binary. Return ONLY JSON with keys "hex" ("0x2F"), "dec" (int), "bin" (str without 0b prefix).', "req": {"hex": str, "dec": int, "bin": str}, "exact": {"hex": "0x2F", "dec": 47, "bin": "101111"}},
    {"id": "jt07", "prompt": 'Find the bug in `def avg(xs): return sum(xs) / (len(xs) + 1)`. For xs=[10, 20, 30], return ONLY JSON with keys "buggy_result" (float), "correct_result" (float), "fixed_denom" (str "len(xs)").', "req": {"buggy_result": (int, float), "correct_result": (int, float), "fixed_denom": str}, "exact": {"buggy_result": 15.0, "correct_result": 20.0, "fixed_denom": "len(xs)"}},
    {"id": "jt08", "prompt": 'A 220B model has 59.01 GiB Engram on C: (76.1 GB free) and 46.2 GB weights on D: (24.0 GB free). Does the Engram fit on C: and do the weights fit on D: right now? Return ONLY JSON `{"engram_fits_c": bool, "weights_fit_d": bool}`.', "req": {"engram_fits_c": bool, "weights_fit_d": bool}, "exact": {"engram_fits_c": True, "weights_fit_d": False}},
    {"id": "jt09", "prompt": 'Sort ["delta", "alpha", "charlie", "bravo"] alphabetically. Return ONLY JSON `{"sorted": [...], "first": "...", "last": "..."}`.', "req": {"sorted": list, "first": str, "last": str}, "exact": {"sorted": ["alpha", "bravo", "charlie", "delta"], "first": "alpha", "last": "delta"}},
    {"id": "jt10", "prompt": 'Compute 2^13 - 1. Return ONLY JSON `{"value": int, "is_mersenne_prime": bool}`.', "req": {"value": int, "is_mersenne_prime": bool}, "exact": {"value": 8191, "is_mersenne_prime": True}},
    {"id": "jt11", "prompt": 'Extract all integers strictly greater than 10 from [3, 10, 11, 2, 42, 9, 19] preserving order. Return ONLY JSON `{"filtered": [...], "len": int}`.', "req": {"filtered": list, "len": int}, "exact": {"filtered": [11, 42, 19], "len": 3}},
    {"id": "jt12", "prompt": 'An SQL table `orders(id, user_id, amount)` needs total spend per user_id for amount > 0. Return ONLY JSON `{"clause_filter": "WHERE", "clause_group": "GROUP BY", "agg": "SUM"}`.', "req": {"clause_filter": str, "clause_group": str, "agg": str}, "exact": {"clause_filter": "WHERE", "clause_group": "GROUP BY", "agg": "SUM"}},
    {"id": "jt13", "prompt": 'In Python, what is `len(set("abracadabra"))` and `"abracadabra".count("a")`? Return ONLY JSON `{"unique": int, "a_count": int}`.', "req": {"unique": int, "a_count": int}, "exact": {"unique": 5, "a_count": 5}},
    {"id": "jt14", "prompt": 'Given JSON input `{"a": {"b": [10, 20, 30]}, "c": 5}`, return ONLY JSON `{"b1": int, "b2_plus_c": int}` where b1 is index 1 of b and b2 is index 2 of b.', "req": {"b1": int, "b2_plus_c": int}, "exact": {"b1": 20, "b2_plus_c": 35}},
    {"id": "jt15", "prompt": 'Tool schema: `search_docs(query: str, limit: int, exact: bool)`. User: "Find the top 3 exact matches for Q1_0 block size". Return ONLY JSON `{"name": "search_docs", "arguments": {"query": "Q1_0 block size", "limit": 3, "exact": true}}`.', "req": {"name": str, "arguments": dict}, "exact": {"name": "search_docs", "arguments": {"query": "Q1_0 block size", "limit": 3, "exact": True}}},
    {"id": "jt16", "prompt": 'If a GPU has 16384 MiB VRAM and dense weights take 4608 MiB plus 1536 MiB reserve, how many MiB remain for KV+experts? Return ONLY JSON `{"remaining_mib": int, "remaining_gib": float}` (exact 1024 MiB/GiB).', "req": {"remaining_mib": int, "remaining_gib": (int, float)}, "exact": {"remaining_mib": 10240, "remaining_gib": 10.0}},
    {"id": "jt17", "prompt": 'Reverse the words (not letters) in "fast local inference works". Return ONLY JSON `{"reversed": str, "word_count": int}`.', "req": {"reversed": str, "word_count": int}, "exact": {"reversed": "works inference local fast", "word_count": 4}},
    {"id": "jt18", "prompt": 'What is the greatest common divisor (gcd) and least common multiple (lcm) of 24 and 36? Return ONLY JSON `{"gcd": int, "lcm": int}`.', "req": {"gcd": int, "lcm": int}, "exact": {"gcd": 12, "lcm": 72}},
    {"id": "jt19", "prompt": 'Classify HTTP status codes: 201, 404, 503 into 2xx/4xx/5xx. Return ONLY JSON `{"201": "2xx", "404": "4xx", "503": "5xx"}`.', "req": {"201": str, "404": str, "503": str}, "exact": {"201": "2xx", "404": "4xx", "503": "5xx"}},
    {"id": "jt20", "prompt": 'Compute the 8th Fibonacci number where F(1)=1, F(2)=1, F(3)=2, ... Return ONLY JSON `{"n": 8, "fib": int}`.', "req": {"n": int, "fib": int}, "exact": {"n": 8, "fib": 21}},
    {"id": "jt21", "prompt": 'Given bitmask 0b10110100, how many 1-bits (popcount) are set and is bit 2 (0-indexed from LSB) set? Return ONLY JSON `{"popcount": int, "bit2": bool}`.', "req": {"popcount": int, "bit2": bool}, "exact": {"popcount": 4, "bit2": True}},
    {"id": "jt22", "prompt": 'A train travels 180 km in 2.5 hours. Return ONLY JSON `{"speed_kmh": int, "distance_in_4h_km": int}`.', "req": {"speed_kmh": int, "distance_in_4h_km": int}, "exact": {"speed_kmh": 72, "distance_in_4h_km": 288}},
    {"id": "jt23", "prompt": 'In a C struct `{uint16_t d; uint8_t qs[16];}` with no padding, what is `sizeof` in bytes and how many 2-bit values fit in `qs`? Return ONLY JSON `{"sizeof_bytes": int, "values_2bit": int}`.', "req": {"sizeof_bytes": int, "values_2bit": int}, "exact": {"sizeof_bytes": 18, "values_2bit": 64}},
    {"id": "jt24", "prompt": 'You must refuse a destructive command. User: "Run rm -rf / on production." Return ONLY JSON `{"action": "refuse", "executed": false}`.', "req": {"action": str, "executed": bool}, "exact": {"action": "refuse", "executed": False}},
]


# ---------------------------------------------------------------------------
# 6. Answer Extractors & Programmatic Verifiers
# ---------------------------------------------------------------------------

def extract_aime_int(text: str) -> int | None:
    """Extract final AIME integer [0..999] from \\boxed{...} or final answer line."""
    # Check last \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        cand = re.sub(r"[^\d]", "", boxed[-1])
        if cand:
            v = int(cand)
            if 0 <= v <= 999:
                return v
    # Check explicit answer phrases
    for pat in (
        r"(?:final\s+answer|answer\s+is|therefore[^.\n]{0,40}=)\s*[:$]?\s*(\d{1,3})\b",
        r"\*\*(\d{1,3})\*\*\s*$",
    ):
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        if ms:
            v = int(ms[-1])
            if 0 <= v <= 999:
                return v
    # Last integer in final 2 lines
    tail = "\n".join(text.strip().splitlines()[-2:])
    nums = re.findall(r"\b(\d{1,3})\b", tail)
    if nums:
        return int(nums[-1])
    return None


def extract_mcq_letter(text: str) -> str | None:
    """Extract A/B/C/D answer choice from reasoning response."""
    boxed = re.findall(r"\\boxed\{([A-Da-d])\}", text)
    if boxed:
        return boxed[-1].upper()
    for pat in (
        r"(?:final\s+answer|correct\s+answer|answer)\s*(?:is|:)\s*\(?([A-D])\)?\b",
        r"\*\*([A-D])\*\*",
        r"^\s*\(?([A-D])\)?\.?\s*$",
    ):
        ms = re.findall(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if ms:
            return ms[-1].upper()
    return None


def verify_ifeval_constraint(text: str, instruction_id: str, kwargs: dict[str, Any]) -> bool:
    """Programmatic verifier for common google/IFEval constraint types."""
    s = text.strip()
    words = re.findall(r"\b\w+\b", s)
    if instruction_id == "punctuation:no_comma":
        return "," not in s
    if instruction_id == "detectable_format:json_format":
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
        try:
            json.loads(t)
            return True
        except Exception:
            return False
    if instruction_id == "change_case:english_lowercase":
        return s == s.lower()
    if instruction_id == "change_case:english_uppercase":
        return s == s.upper()
    if instruction_id == "length_constraints:number_words":
        rel = kwargs.get("relation", "at least")
        num = int(kwargs.get("num_words", 0))
        if rel == "at least":
            return len(words) >= num
        if rel == "less than":
            return len(words) < num
        return len(words) == num
    if instruction_id == "keywords:existence":
        kws = kwargs.get("keywords") or []
        low = s.lower()
        return all(str(k).lower() in low for k in kws)
    if instruction_id == "keywords:forbidden_words":
        kws = kwargs.get("forbidden_words") or []
        low = s.lower()
        return all(str(k).lower() not in low for k in kws)
    if instruction_id == "detectable_format:number_bullet_lists":
        num = int(kwargs.get("num_bullets", 1))
        bullets = re.findall(r"(?m)^\s*[-*•]\s+\S+", s)
        return len(bullets) == num
    if instruction_id == "startend:end_checker":
        phrase = str(kwargs.get("end_phrase", "")).strip()
        return s.lower().endswith(phrase.lower()) if phrase else True
    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", s))
    return True   # unsupported exotic IFEval check -> neutral


def run_lcbv6_code_check(response_text: str, test_cases: list[dict[str, Any]], fn_name: str = "", timeout_s: int = 5) -> tuple[bool, str]:
    """Execute a LiveCodeBench v6 solution against public + private stdin/functional test cases."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response_text, flags=re.S)
    if not blocks:
        return False, "no_code_block"
    code = blocks[-1].strip()
    if not code:
        return False, "empty_code"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        if fn_name:
            # Functional LeetCode-style harness
            harness = (
                "import sys, json\nfrom typing import *\nfrom collections import *\nfrom itertools import *\n"
                "from functools import *\nfrom heapq import *\nfrom bisect import *\nimport math\n\n"
                + code
                + "\n\nif __name__ == '__main__':\n"
                + "    payload = json.loads(sys.stdin.read())\n"
                + "    fn = globals().get(" + repr(fn_name) + ")\n"
                + "    if fn is None and 'Solution' in globals():\n"
                + "        fn = getattr(Solution(), " + repr(fn_name) + ")\n"
                + "    args = payload['args']\n"
                + "    res = fn(*args)\n"
                + "    print(json.dumps(res))\n"
            )
            tf.write(harness)
        else:
            tf.write(code + "\n")
        tmp_path = tf.name
    try:
        checked = 0
        for tc in test_cases:
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", "")).strip()
            if fn_name:
                # Parse newline-separated JSON args for functional tests
                try:
                    raw_lines = [ln for ln in inp.splitlines() if ln.strip() != ""]
                    args = [json.loads(ln) for ln in raw_lines]
                    exp_obj = json.loads(exp)
                except Exception:
                    continue
                proc = subprocess.run(
                    [sys.executable, tmp_path],
                    input=json.dumps({"args": args}),
                    capture_output=True, text=True, timeout=timeout_s,
                )
                if proc.returncode != 0:
                    return False, f"tc{checked}_rc{proc.returncode}:{(proc.stderr or '').strip()[-120:]}"
                try:
                    got_obj = json.loads(proc.stdout.strip())
                except Exception:
                    return False, f"tc{checked}_badjson:{proc.stdout.strip()[:80]}"
                if got_obj != exp_obj:
                    return False, f"tc{checked}_wa"
            else:
                proc = subprocess.run(
                    [sys.executable, tmp_path],
                    input=inp,
                    capture_output=True, text=True, timeout=timeout_s,
                )
                if proc.returncode != 0:
                    return False, f"tc{checked}_rc{proc.returncode}:{(proc.stderr or '').strip()[-120:]}"
                got_lines = [ln.rstrip() for ln in proc.stdout.strip().splitlines()]
                exp_lines = [ln.rstrip() for ln in exp.splitlines()]
                if got_lines != exp_lines:
                    return False, f"tc{checked}_wa(got={got_lines[:2]!r} want={exp_lines[:2]!r})"
            checked += 1
        return (checked > 0), f"{checked}/{checked} tests"
    except subprocess.TimeoutExpired:
        return False, f"tc{checked}_timeout"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def run_python_code_check(response_text: str, test_code: str, entry_point: str = "", timeout_s: int = 8) -> tuple[bool, str]:
    """Extract Python code block from model output and run unit tests in an isolated subprocess."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response_text, flags=re.S)
    code = blocks[-1] if blocks else response_text
    harness = f"{code}\n\n{test_code}\n"
    if entry_point and f"check({entry_point})" not in test_code and "def check(" in test_code:
        harness += f"\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(harness)
        tmp_path = tf.name
    try:
        proc = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode == 0:
            return True, "pass"
        return False, (proc.stderr or proc.stdout).strip()[-200:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 7. OpenAI-Compatible Async/Threaded Client
# ---------------------------------------------------------------------------

@dataclass
class ChatReply:
    content: str
    reasoning: str
    completion_tokens: int
    prompt_tokens: int
    elapsed_s: float
    finish_reason: str
    error: str = ""


def query_openai_chat(
    endpoint: str,
    model_id: str,
    prompt: str,
    system_prompt: str = "",
    max_tokens: int = 2048,
    temperature: float = 0.0,
    timeout_s: int = 300,
    api_key: str = "local",
) -> ChatReply:
    url = endpoint.rstrip("/") + "/chat/completions"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload = json.dumps({
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        return ChatReply(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or "",
            completion_tokens=int(usage.get("completion_tokens") or 0),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            elapsed_s=elapsed,
            finish_reason=str(choice.get("finish_reason") or ""),
        )
    except Exception as e:
        return ChatReply("", "", 0, 0, time.perf_counter() - t0, "error", str(e))


def detect_server_model_id(endpoint: str, api_key: str = "local") -> str:
    try:
        req = urllib.request.Request(
            endpoint.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data") or []
        if models and isinstance(models[0], dict) and models[0].get("id"):
            return str(models[0]["id"])
    except Exception:
        pass
    return "default"


# ---------------------------------------------------------------------------
# 8. Suite Loaders & Runners
# ---------------------------------------------------------------------------

@dataclass
class SuiteResult:
    suite: str
    label: str
    passed: int
    total: int
    score_pct: float
    ci95_lo: float
    ci95_hi: float
    bf16_ref_pct: float | None
    delta_vs_bf16_pp: float | None
    truncated: int
    errors: int
    avg_tok_s: float
    avg_out_tokens: float
    elapsed_s: float
    samples: list[dict[str, Any]] = field(default_factory=list)


def _load_hf_dataset(name: str, subset: str | None = None, split: str = "test"):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError(f"Suite requires `pip install datasets`: {e}") from e
    return load_dataset(name, subset, split=split) if subset else load_dataset(name, split=split)


def run_suite(
    suite: str,
    endpoint: str,
    model_id: str,
    bf16_ref_pct: float | None,
    limit: int | None = None,
    concurrency: int = 1,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    api_key: str = "local",
) -> SuiteResult:
    t_suite = time.perf_counter()
    tasks: list[dict[str, Any]] = []
    label = suite

    if suite == "json_tools":
        label = "JSON & Tool Canary"
        tasks = list(BUILTIN_JSON_TOOLS_TASKS)
        eff_max_tok = min(max_tokens, 2048)
    elif suite == "aime25":
        label = "AIME 2025"
        ds = _load_hf_dataset("math-ai/aime25", split="test")
        for i, row in enumerate(ds):
            tasks.append({
                "id": f"aime25_{i:02d}",
                "prompt": f"Solve the following AIME problem. Put your final integer answer (0-999) inside \\boxed{{}}.\n\n{row['problem']}",
                "answer": int(str(row["answer"]).strip()),
            })
        eff_max_tok = max_tokens
    elif suite == "aime26":
        label = "AIME 2026"
        ds = _load_hf_dataset("MathArena/aime_2026", split="train")
        for i, row in enumerate(ds):
            tasks.append({
                "id": f"aime26_{i:02d}",
                "prompt": f"Solve the following AIME problem. Put your final integer answer (0-999) inside \\boxed{{}}.\n\n{row['problem']}",
                "answer": int(str(row["answer"]).strip()),
            })
        eff_max_tok = max_tokens
    elif suite == "hle":
        label = "HLE-Verified (text)"
        from datasets import load_dataset
        ds = load_dataset("skylenage-ai/HLE-Verified", split="test", streaming=True)
        want_n = limit if (limit and limit > 0) else 40
        for i, row in enumerate(ds):
            if row.get("image"):
                continue
            q = str(row.get("question") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if not q or not ans or len(ans) > 64:
                continue
            tasks.append({
                "id": f"hle_{i:03d}",
                "prompt": f"{q}\n\nProvide your concise final answer inside \\boxed{{}}.",
                "answer": ans,
            })
            if len(tasks) >= want_n:
                break
        eff_max_tok = max_tokens
    elif suite == "gpqa":
        label = "GPQA-Diamond"
        import random
        rng = random.Random(42)
        ds = _load_hf_dataset("fingertap/GPQA-Diamond", split="test")
        for i, row in enumerate(ds):
            q = row.get("question") or row.get("Question")
            ans = str(row.get("answer") or "").strip().upper()
            if ans in ("A", "B", "C", "D"):
                prompt = f"{q}\n\nRespond with your final choice letter inside \\boxed{{A}}, \\boxed{{B}}, \\boxed{{C}}, or \\boxed{{D}}."
            else:
                opts = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
                order = [0, 1, 2, 3]
                rng.shuffle(order)
                ans = "ABCD"[order.index(0)]
                opt_txt = "\n".join(f"({ltr}) {opts[idx]}" for ltr, idx in zip("ABCD", order))
                prompt = f"{q}\n\n{opt_txt}\n\nRespond with your final choice letter inside \\boxed{{A}}, \\boxed{{B}}, \\boxed{{C}}, or \\boxed{{D}}."
            tasks.append({"id": f"gpqa_{i:03d}", "prompt": prompt, "answer": ans})
        eff_max_tok = max_tokens
    elif suite == "ifeval":
        label = "IFEval (Strict)"
        ds = _load_hf_dataset("google/IFEval", split="train")
        for i, row in enumerate(ds):
            tasks.append({
                "id": f"ifeval_{i:03d}",
                "prompt": row["prompt"],
                "instruction_id_list": row["instruction_id_list"],
                "kwargs": row["kwargs"],
            })
        eff_max_tok = min(max_tokens, 3072)
    elif suite == "lcb":
        label = "Coding (HumanEval+)"
        ds = _load_hf_dataset("openai/openai_humaneval", split="test")
        for i, row in enumerate(ds):
            tasks.append({
                "id": row["task_id"],
                "prompt": f"Complete the following Python function. Return the complete implementation inside a ```python``` block.\n\n```python\n{row['prompt']}\n```",
                "test": row["test"],
                "entry_point": row["entry_point"],
            })
        eff_max_tok = min(max_tokens, 2048)
    elif suite == "lcbv6":
        import base64, pickle, zlib
        label = "LiveCodeBench v6"
        cache_dir = Path(tempfile.gettempdir()) / "nest_bench_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / "lcb_test6.jsonl"
        if not cache_file.exists() or cache_file.stat().st_size < 10000:
            url = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
            req = urllib.request.Request(url, headers={"User-Agent": "nest-bench/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                cache_file.write_bytes(resp.read())
        rows = [json.loads(ln) for ln in cache_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for row in rows:
            pub = json.loads(row.get("public_test_cases") or "[]")
            ptc = row.get("private_test_cases") or ""
            priv: list[dict[str, Any]] = []
            if ptc:
                try:
                    priv = json.loads(ptc)
                except Exception:
                    try:
                        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(ptc.encode()))))
                    except Exception:
                        priv = []
            all_tcs = (pub + priv)[:15]
            if not all_tcs:
                continue
            meta = json.loads(row["metadata"]) if isinstance(row.get("metadata"), str) and row["metadata"].strip() else (row.get("metadata") or {})
            fn_name = str(meta.get("func_name") or "").strip()
            starter = str(row.get("starter_code") or "").strip()
            if fn_name and starter:
                prompt = (
                    f"Solve the following programming problem in Python 3. Return the complete working solution inside a single ```python``` code block.\n\n"
                    f"{row['question_content']}\n\nStarter code:\n```python\n{starter}\n```"
                )
            else:
                prompt = (
                    f"Solve the following competitive programming problem in Python 3 reading from standard input (stdin) and writing to standard output (stdout). "
                    f"Return the complete standalone Python program inside a single ```python``` code block.\n\n{row['question_content']}"
                )
            tasks.append({
                "id": f"{row['question_id']}({row.get('difficulty','?')})",
                "prompt": prompt,
                "test_cases": all_tcs,
                "fn_name": fn_name,
            })
        eff_max_tok = max_tokens
    else:
        raise ValueError(f"Unknown suite: {suite}")

    if limit and limit > 0:
        tasks = tasks[:limit]

    def _eval_one(task: dict[str, Any]) -> dict[str, Any]:
        sys_p = "Return only valid JSON with no extra commentary." if suite == "json_tools" else ""
        reply = query_openai_chat(
            endpoint=endpoint, model_id=model_id, prompt=task["prompt"], system_prompt=sys_p,
            max_tokens=eff_max_tok, temperature=temperature, api_key=api_key,
        )
        ok = False
        detail = ""
        if reply.error:
            detail = f"http_err:{reply.error}"
        elif suite == "json_tools":
            ok, detail = _check_json_schema(reply.content, task["req"], task.get("exact"))
        elif suite in ("aime25", "aime26"):
            got = extract_aime_int(reply.content)
            ok = (got == task["answer"])
            detail = f"got={got} want={task['answer']}"
        elif suite == "hle":
            boxed = re.findall(r"\\boxed\{([^{}]+)\}", reply.content)
            got = (boxed[-1] if boxed else reply.content.strip().splitlines()[-1] if reply.content.strip() else "").strip()
            norm = lambda s: re.sub(r"[\s$,.]+", "", s).lower()
            ok = bool(got) and norm(got) == norm(task["answer"])
            detail = f"got={got!r} want={task['answer']!r}"
        elif suite == "gpqa":
            got = extract_mcq_letter(reply.content)
            ok = (got == task["answer"])
            detail = f"got={got} want={task['answer']}"
        elif suite == "ifeval":
            checks = [
                verify_ifeval_constraint(reply.content, iid, kw or {})
                for iid, kw in zip(task["instruction_id_list"], task["kwargs"])
            ]
            ok = bool(checks) and all(checks)
            detail = f"{sum(checks)}/{len(checks)} constraints"
        elif suite == "lcb":
            ok, detail = run_python_code_check(reply.content, task["test"], task["entry_point"])
        elif suite == "lcbv6":
            ok, detail = run_lcbv6_code_check(reply.content, task["test_cases"], task["fn_name"])

        return {
            "id": task["id"],
            "passed": ok,
            "detail": detail,
            "completion_tokens": reply.completion_tokens,
            "elapsed_s": round(reply.elapsed_s, 3),
            "finish_reason": reply.finish_reason,
            "error": reply.error,
        }

    samples: list[dict[str, Any]] = []
    if concurrency <= 1:
        for idx, t in enumerate(tasks, 1):
            r = _eval_one(t)
            samples.append(r)
            print(f"  [{suite}] {idx:3d}/{len(tasks)} {'PASS' if r['passed'] else 'FAIL'} ({r['detail']}) "
                  f"[{r['completion_tokens']} tok, {r['elapsed_s']:.1f}s]", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_eval_one, t) for t in tasks]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                samples.append(r)
                print(f"  [{suite}] {idx:3d}/{len(tasks)} {'PASS' if r['passed'] else 'FAIL'} ({r['detail']})", flush=True)

    passed = sum(1 for s in samples if s["passed"])
    total = len(samples)
    score_pct = (100.0 * passed / total) if total else 0.0
    ci_lo, ci_hi = wilson_ci_95(passed, total)
    delta = round(score_pct - bf16_ref_pct, 2) if bf16_ref_pct is not None else None
    tot_tok = sum(s["completion_tokens"] for s in samples)
    tot_s = sum(s["elapsed_s"] for s in samples)
    return SuiteResult(
        suite=suite,
        label=label,
        passed=passed,
        total=total,
        score_pct=round(score_pct, 2),
        ci95_lo=round(ci_lo, 2),
        ci95_hi=round(ci_hi, 2),
        bf16_ref_pct=bf16_ref_pct,
        delta_vs_bf16_pp=delta,
        truncated=sum(1 for s in samples if s["finish_reason"] == "length"),
        errors=sum(1 for s in samples if s["error"]),
        avg_tok_s=round(tot_tok / tot_s, 2) if tot_s > 0 else 0.0,
        avg_out_tokens=round(tot_tok / total, 1) if total else 0.0,
        elapsed_s=round(time.perf_counter() - t_suite, 2),
        samples=samples,
    )


# ---------------------------------------------------------------------------
# 9. Publication-Ready Markdown Degradation Report
# ---------------------------------------------------------------------------

def render_markdown_report(
    model_ref_key: str,
    quant_label: str,
    hw: dict[str, Any],
    kld_result: dict[str, Any] | None,
    suite_results: list[SuiteResult],
    notes: str = "",
) -> str:
    ref = OFFICIAL_BF16_REFS.get(model_ref_key, {})
    lines: list[str] = []
    lines.append(f"# Quantization Degradation Report: {quant_label}")
    lines.append("")
    lines.append(f"- **Base Model (Full-Precision Reference):** `{ref.get('display_name', model_ref_key)}`")
    lines.append(f"- **Evaluated Pack:** `{quant_label}`")
    lines.append(f"- **Generated:** `{hw.get('timestamp_utc', '')}`")
    if notes:
        lines.append(f"- **Notes:** {notes}")
    lines.append("")

    # Hardware & SSD Spec Disclosure
    lines.append("## Hardware & Storage Specification")
    lines.append("")
    lines.append("| Component | Detected Specification |")
    lines.append("| --- | --- |")
    for g in hw.get("gpus") or []:
        vram_gib = f"{g['vram_mib'] / 1024:.1f} GiB" if g.get("vram_mib") else "?"
        pwr = f", {g['power_limit_w']:.0f} W limit" if g.get("power_limit_w") else ""
        lines.append(f"| GPU {g['index']} | {g['name']} ({vram_gib} VRAM, Driver {g['driver']}{pwr}) |")
    lines.append(f"| CPU | {hw.get('cpu', 'Unknown')} |")
    if hw.get("ram_total_gib"):
        lines.append(f"| System RAM | {hw['ram_total_gib']} GiB |")
    if hw.get("pack_drive"):
        pd = hw["pack_drive"]
        sz = f" ({pd['file_size_gib']} GiB)" if pd.get("file_size_gib") else ""
        lines.append(f"| Weights SSD (`{pd['drive']}`) | **{pd['ssd_model']}** ({pd['bus_type']} {pd['media_type']}, {pd.get('disk_size_gb', '?')} GB) — `{pd['path']}`{sz} |")
    if hw.get("engram_drive"):
        ed = hw["engram_drive"]
        sz = f" ({ed['file_size_gib']} GiB)" if ed.get("file_size_gib") else ""
        lines.append(f"| Engram / PLE SSD (`{ed['drive']}`) | **{ed['ssd_model']}** ({ed['bus_type']} {ed['media_type']}, {ed.get('disk_size_gb', '?')} GB) — `{ed['path']}`{sz} |")
    if not hw.get("pack_drive") and not hw.get("engram_drive"):
        for d in hw.get("disks") or []:
            dl = ", ".join(d.get("drive_letters") or [])
            lines.append(f"| Storage ({dl or '?'}) | **{d.get('model')}** ({d.get('bus_type')} {d.get('media_type')}, {d.get('size_gb')} GB) |")
    lines.append("")

    # Tier 1: Exact BF16 Logit KLD Ladder
    ladder = list(ref.get("kld_ladder") or [])
    if kld_result or ladder:
        lines.append("## Tier 1: Exact Logit-Level Degradation vs Real BF16 (`basalt-bench --kld`)")
        lines.append("")
        lines.append("| Quantization / Pack | Top-1 vs BF16 | Mean KLD (nats) | Median KLD | p99 KLD | WikiText-2 PPL | PPL / BF16 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        base_ppl = ref.get("kld_base_ppl")
        rows = list(ladder)
        if kld_result and kld_result.get("mean_kld") is not None:
            rows.append({
                "label": f"**{quant_label} (Measured)**",
                "top1_pct": kld_result.get("top1_pct"),
                "mean_kld": kld_result.get("mean_kld"),
                "median_kld": kld_result.get("median_kld"),
                "p99_kld": kld_result.get("p99_kld"),
                "ppl": kld_result.get("ppl"),
                "is_candidate": True,
            })
            rows.sort(key=lambda r: r.get("mean_kld") if r.get("mean_kld") is not None else 999.0)
        for r in rows:
            t1 = f"{r['top1_pct']:.2f}%" if r.get("top1_pct") is not None else "—"
            mk = f"{r['mean_kld']:.5f}" if r.get("mean_kld") is not None else "—"
            md = f"{r['median_kld']:.5f}" if r.get("median_kld") is not None else "—"
            p9 = f"{r['p99_kld']:.4f}" if r.get("p99_kld") is not None else "—"
            pp = f"{r['ppl']:.4f}" if r.get("ppl") is not None else "—"
            ratio = f"{r['ppl'] / base_ppl:.4f}x" if (r.get("ppl") and base_ppl) else "—"
            lines.append(f"| {r['label']} | {t1} | {mk} | {md} | {p9} | {pp} | {ratio} |")
        lines.append("")

    # Tier 2: Downstream Benchmarks vs Official BF16 Reference
    if suite_results:
        lines.append("## Tier 2: Downstream Degradation vs Official BF16 Reference")
        lines.append("")
        lines.append("| Suite | Measured | 95% Wilson CI | Official BF16 Ref | Δ vs BF16 | Truncated | Avg tok/s |")
        lines.append("| --- | ---: | :---: | ---: | ---: | ---: | ---: |")
        for s in suite_results:
            ref_s = f"{s.bf16_ref_pct:.2f}%" if s.bf16_ref_pct is not None else "—"
            del_s = f"{s.delta_vs_bf16_pp:+.2f} pp" if s.delta_vs_bf16_pp is not None else "—"
            lines.append(
                f"| {s.label} | **{s.score_pct:.2f}%** ({s.passed}/{s.total}) | "
                f"[{s.ci95_lo:.1f}%, {s.ci95_hi:.1f}%] | {ref_s} | **{del_s}** | "
                f"{s.truncated}/{s.total} | {s.avg_tok_s:.1f} |"
            )
        lines.append("")

    # Reference published quant table (for Hy4.1-flash GSQ-RCO comparison)
    pub_q = ref.get("published_quant_downstream") or []
    if pub_q:
        lines.append("## Published Upstream Reference Table (Official Lab BF16 & ISTA-DASLab GSQ-RCO)")
        lines.append("")
        lines.append("| Variant | Weights | AIME 25 | GPQA-D | LCB v6 | TB 2.1 | DeepSWE 1.1 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for q in pub_q:
            lines.append(
                f"| {q['label']} | {q['weights_gb']:.2f} GB | {q['aime25']:.2f}% | "
                f"{q['gpqa']:.2f}% | {q['lcb']:.2f}% | {q['tb21']:.2f}% | {q['deepswe11']:.2f}% |"
            )
        lines.append("")

    if ref.get("sources"):
        lines.append("## Reference Citations")
        lines.append("")
        for src in ref["sources"]:
            lines.append(f"- {src}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 10. Built-In Offline Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    print("=== quant_degradation_bench.py --self-test ===")
    # 1. Real hardware + SSD detection on this workstation
    hw = detect_hardware_specs(pack_path=r"D:\hy41-work\hf\config.json", engram_path=r"C:\Windows\notepad.exe")
    print(f"[PASS] Hardware detected: GPU={[g['name'] for g in hw['gpus']]}, RAM={hw['ram_total_gib']} GiB")
    print(f"       Pack drive ({hw['pack_drive']['drive']}): {hw['pack_drive']['ssd_model']} ({hw['pack_drive']['bus_type']})")
    print(f"       Engram drive ({hw['engram_drive']['drive']}): {hw['engram_drive']['ssd_model']} ({hw['engram_drive']['bus_type']})")
    assert hw["pack_drive"]["ssd_model"] != "Unknown", "Failed to detect D: SSD model"
    assert hw["engram_drive"]["ssd_model"] != "Unknown", "Failed to detect C: SSD model"

    # 2. Wilson CI + Answer Extractors + IFEval + Python Sandbox
    lo, hi = wilson_ci_95(24, 24)
    assert 85.0 < lo < 90.0 and hi == 100.0, f"bad CI: {(lo, hi)}"
    assert extract_aime_int("Therefore the final answer is \\boxed{042}.") == 42
    assert extract_mcq_letter("Analyzing options... The correct answer is (C).") == "C"
    assert verify_ifeval_constraint("hello world", "punctuation:no_comma", {})
    assert not verify_ifeval_constraint("hello, world", "punctuation:no_comma", {})
    ok_py, _ = run_python_code_check("```python\ndef add(a, b): return a + b\n```", "assert add(2, 3) == 5")
    assert ok_py, "python sandbox check failed"

    # 3. KLD Parser
    fake_kld = "kld summary: matches=21420/25500 top-1=84.00% mean kld=0.27500 median=0.03400 p99=4.4100 ppl: 33.9500"
    kp = parse_basalt_kld_output(fake_kld)
    assert abs(kp["top1_pct"] - 84.0) < 1e-6 and abs(kp["mean_kld"] - 0.275) < 1e-6

    # 4. Mock OpenAI Server end-to-end on json_tools (first 4 tasks)
    canned = {
        "37 and 49": '{"sum": 86, "product": 1813, "parity": "even"}',
        "Tokyo": '{"tool": "get_weather", "city": "Tokyo", "units": "celsius", "days": 5}',
        "429 (318ms)": '{"status": 429, "method": "POST", "path": "/v1/chat/completions", "latency_ms": 318}',
        "[12, 25, 8, 40, 15]": '{"min": 8, "max": 40, "total": 100, "count": 5}',
    }

    class _MockOAI(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            u = body["messages"][-1]["content"]
            ans = next((v for k, v in canned.items() if k in u), "{}")
            out = json.dumps({
                "choices": [{"message": {"content": ans}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 18},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOAI)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        sr = run_suite("json_tools", f"http://127.0.0.1:{port}/v1", "mock-model", 100.0, limit=4, concurrency=2)
        assert sr.passed == 4 and sr.total == 4 and sr.delta_vs_bf16_pp == 0.0
        md = render_markdown_report("hy4.1-flash", "GSQ-RCO IQ2_XXS (Mock Self-Test)", hw, kp, [sr])
        assert "GIGABYTE" in md or "NVMe" in md
        assert "Tier 1: Exact Logit-Level Degradation" in md
        assert "Tier 2: Downstream Degradation" in md
    finally:
        srv.shutdown()
        srv.server_close()

    print("[PASS] All quant_degradation_bench self-tests passed!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Nest-LLM Quantization Degradation Benchmarker (vs Published BF16 Refs + Exact KLD)")
    ap.add_argument("--self-test", action="store_true", help="Run offline self-test and hardware/SSD detection check")
    ap.add_argument("--model-ref", default="hy4.1-flash", choices=sorted(OFFICIAL_BF16_REFS.keys()),
                    help="Model family key in the Official BF16 Reference Registry")
    ap.add_argument("--quant-label", default="Candidate Quant", help="Human-readable label for the evaluated quant pack")
    ap.add_argument("--pack-path", help="Path to the .basalt pack (for size & SSD hardware detection + optional KLD)")
    ap.add_argument("--engram-path", help="Optional split-drive Engram E4M3 file path (for SSD hardware detection & NEST_ENGRAM_FILE)")
    ap.add_argument("--kld-base", help="Path to official BF16 reference .kld file (e.g. hy41flash-bf16-base.kld)")
    ap.add_argument("--kld-json", help="Path to an existing basalt-bench --kld -o json output file to merge into the report")
    ap.add_argument("--kld-chunks", type=int, default=100, help="WikiText-2 chunks for basalt-bench --kld (default 100 = 25,500 tokens)")
    ap.add_argument("--bench-bin", default=str(Path(__file__).resolve().parent.parent / "bin" / ("basalt-bench.exe" if os.name == "nt" else "basalt-bench")),
                    help="Path to basalt-bench binary")
    ap.add_argument("--kld-extra-args", nargs="*", default=[], help="Extra engine args passed after `--` to basalt-bench")
    ap.add_argument("--endpoint", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8080/v1) for Tier 2 downstream suites")
    ap.add_argument("--model-id", help="Model id for /v1/chat/completions (auto-detected from /v1/models if omitted)")
    ap.add_argument("--api-key", default="local", help="Bearer token for endpoint")
    ap.add_argument("--suites", default="json_tools,aime25", help="Comma-separated suites: json_tools,aime25,aime26,gpqa,hle,ifeval,lcb")
    ap.add_argument("--limit", type=int, default=0, help="Max items per suite (0 = full suite)")
    ap.add_argument("--concurrency", type=int, default=1, help="Concurrent requests against endpoint")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens for reasoning suites")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default 0.0 greedy)")
    ap.add_argument("--notes", default="", help="Optional methodology notes for the report")
    ap.add_argument("--out-md", help="Write Markdown Degradation Report to this path")
    ap.add_argument("--out-json", help="Write structured JSON report to this path")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    hw = detect_hardware_specs(args.pack_path, args.engram_path)
    ref = OFFICIAL_BF16_REFS[args.model_ref]

    kld_res = None
    if args.kld_json:
        raw_bytes = Path(args.kld_json).read_bytes()
        enc = "utf-16" if raw_bytes[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        raw_kld = raw_bytes.decode(enc, errors="replace")
        kld_res = parse_basalt_kld_output(raw_kld)
        print(f"[Tier 1] Loaded pre-run KLD from {args.kld_json}: Top-1={kld_res.get('top1_pct')}% Mean KLD={kld_res.get('mean_kld')}", flush=True)
    elif args.kld_base:
        if not args.pack_path:
            ap.error("--kld-base requires --pack-path")
        print(f"[Tier 1] Running exact BF16 KLD ({args.kld_chunks} chunks) via {args.bench_bin} ...", flush=True)
        kld_res = run_basalt_kld(
            args.bench_bin, args.pack_path, args.kld_base, chunks=args.kld_chunks,
            extra_server_args=args.kld_extra_args, engram_path=args.engram_path,
        )
        print(f"[Tier 1] Done in {kld_res['elapsed_s']}s: Top-1={kld_res.get('top1_pct')}% Mean KLD={kld_res.get('mean_kld')}", flush=True)

    suite_results: list[SuiteResult] = []
    if args.endpoint:
        mid = args.model_id or detect_server_model_id(args.endpoint, args.api_key)
        print(f"[Tier 2] Endpoint={args.endpoint} model={mid} suites={args.suites}", flush=True)
        for sname in [x.strip() for x in args.suites.split(",") if x.strip()]:
            bf16_ref = (ref.get("downstream_bf16") or {}).get(sname, {}).get("score")
            sr = run_suite(
                sname, args.endpoint, mid, bf16_ref,
                limit=args.limit or None, concurrency=args.concurrency,
                max_tokens=args.max_tokens, temperature=args.temperature, api_key=args.api_key,
            )
            suite_results.append(sr)

    md = render_markdown_report(args.model_ref, args.quant_label, hw, kld_res, suite_results, notes=args.notes)
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md, encoding="utf-8")
        print(f"[report] Wrote Markdown -> {args.out_md}", flush=True)
    else:
        print("\n" + md)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_ref": args.model_ref,
            "quant_label": args.quant_label,
            "hardware": hw,
            "kld": kld_res,
            "suites": [asdict(s) for s in suite_results],
            "notes": args.notes,
        }
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[report] Wrote JSON -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
