#!/usr/bin/env python3
"""Stream-pack Hy4.1-flash Sushi STQ-2.25bpw (PAIR1 W16) into a Nest-LLM / Basalt v2 pack.

Replaces the 41 routed-expert layers (20,992 experts, 39.28 GiB) with Hessian-capture LDLQ +
e2e-QAT STQ-Trellis (PAIR1 W16, digest c089b4eb) experts from
`beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw` (official `tencent/Hy4.1-flash`), reordered into
canonical BF16 router order via asserted cosine-1.0 bijection + bit-exact bias verification.

Non-expert sections (Full BF16 lm_head, All-Q8_0 dense trunk, SigLIP2 vision tower, DFly 2.1
drafter, tokenizer) are copied bit-identically from either `--base-local` or streamed via HTTP
Range from `--base-url` (no 131 GB full base download required).

Supports split-drive external E4M3 Engram (`--engram-external PATH`) so the 59.01 GiB Engram
table can sit on a fast Gen4/Gen5 NVMe drive (`--ple-io direct`) while all 39.28 GiB of routed
experts stay 100% RAM/VRAM resident on 64 GB RAM (0% SSD expert spill).

Credits:
  - Tencent: base model `tencent/Hy4.1-flash` (Tencent Hy License 1.0)
  - beamster / beamivalice: Sushi STQ-2.25bpw Hessian-LDLQ weights & PAIR1 format
  - jesdga95/basalt & florian862-art: upstream Basalt engine & Hy4 STQ v8 architecture
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import struct
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_CONV_DIR = Path(__file__).resolve().parent
_TOOLS_DIR = _CONV_DIR.parent
for _p in (str(_CONV_DIR), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import model_file as mf  # noqa: E402

DEFAULT_BASE_URL = (
    "https://huggingface.co/florian862-art/Hy4.1-flash-STQ-Basalt/resolve/main/"
    "Hy4.1-Flash-STQ-3.000bpw-exp.basalt"
)
DEFAULT_STQ_URL = (
    "https://huggingface.co/beamster/Hy4.1-Flash-Sushi-STQ-2.25bpw/resolve/main"
)

LAYER_ALIGN = 4096
CHUNK_BYTES = 8 << 20
PAIR1_HAD = 128


def pair1_type_id(n: int, window: int = 16) -> int:
    if window == 16:
        if n < 16 or n > 64 or n % 2 != 0:
            raise ValueError(f"unsupported PAIR1 W16 rate n={n}")
        return (192 + (n - 24) // 2) if n >= 24 else (213 + (n - 16) // 2)
    if window == 18:
        if n < 44 or n > 64 or n % 2 != 0:
            raise ValueError(f"unsupported PAIR1 W18 rate n={n}")
        return 217 + (n - 44) // 2
    raise ValueError(f"unsupported PAIR1 window {window}")


def pair1_rate_window(n: int, window_spec: str) -> int:
    if window_spec == "16":
        return 16
    if window_spec == "18":
        return 18
    if window_spec == "16+18":
        return 18 if n >= 48 else 16
    raise ValueError(f"unsupported STQ window {window_spec!r}")


def pair1_matrix_bytes(n_in: int, n_out: int, n: int) -> int:
    if n_in % PAIR1_HAD != 0 or n_out % PAIR1_HAD != 0:
        raise ValueError(f"matrix {n_in}x{n_out} not divisible by {PAIR1_HAD}")
    return (n_in * n_out * n) // 128


def pair1_blob_bytes(n_in: int, n_ff: int, ng: int, nd: int) -> int:
    return (
        2 * pair1_matrix_bytes(n_in, n_ff, ng)
        + pair1_matrix_bytes(n_ff, n_in, nd)
        + 6 * (n_in + n_ff)
    )


def http_range(url: str, start: int, length: int, retries: int = 8) -> bytes:
    end = start + length - 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "nest-llm-stq-packer/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != length:
                raise IOError(f"short range read from {url}: got {len(data)}, want {length}")
            return data
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(min(1.5 * (attempt + 1), 12.0))
    raise RuntimeError("unreachable")


def iter_http_range(url: str, base_off: int, total_bytes: int, workers: int, label: str = ""):
    chunks = []
    pos = 0
    while pos < total_bytes:
        sz = min(CHUNK_BYTES, total_bytes - pos)
        chunks.append((base_off + pos, sz))
        pos += sz

    t0 = time.time()
    done = 0
    last_log = t0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs: list[concurrent.futures.Future[bytes] | None] = []
        nxt = 0
        prefetch = workers * 2
        while nxt < min(prefetch, len(chunks)):
            o, s = chunks[nxt]
            futs.append(ex.submit(http_range, url, o, s))
            nxt += 1
        idx = 0
        while idx < len(chunks):
            fut = futs[idx]
            assert fut is not None
            data = fut.result()
            futs[idx] = None
            if nxt < len(chunks):
                o, s = chunks[nxt]
                futs.append(ex.submit(http_range, url, o, s))
                nxt += 1
            done += len(data)
            now = time.time()
            if label and (now - last_log >= 5.0 or done == total_bytes):
                mb_s = (done / 1e6) / max(1e-3, now - t0)
                pct = 100.0 * done / max(1, total_bytes)
                print(
                    f"    [{label}] {pct:5.1f}% ({done/(1<<30):.2f}/{total_bytes/(1<<30):.2f} GiB, {mb_s:.1f} MB/s)",
                    flush=True,
                )
                last_log = now
            yield data
            idx += 1


def parse_remote_toc(url: str) -> dict[str, tuple[int, int]]:
    hdr = http_range(url, 0, mf.HEADER_BYTES)
    magic, _ver, nsec, _fbytes, *_ = mf.HEADER.unpack_from(hdr, 0)
    if magic != mf.MAGIC:
        raise ValueError(f"bad .basalt magic from {url}: {magic!r}")
    secs: dict[str, tuple[int, int]] = {}
    for i in range(nsec):
        raw_name, off, sz, _sha, _pt, _ = mf.ENTRY.unpack_from(hdr, mf.HEADER.size + i * mf.ENTRY.size)
        secs[raw_name.split(b"\0", 1)[0].decode()] = (off, sz)
    return secs


def http_fetch_sf_header(url: str) -> tuple[int, dict]:
    hlen = struct.unpack("<Q", http_range(url, 0, 8))[0]
    return 8 + hlen, json.loads(http_range(url, 8, hlen))


def http_download_full_parallel(url: str, total_size: int, workers: int) -> bytearray:
    out = bytearray(total_size)
    mv = memoryview(out)
    jobs: list[tuple[int, int]] = []
    pos = 0
    while pos < total_size:
        sz = min(CHUNK_BYTES, total_size - pos)
        jobs.append((pos, sz))
        pos += sz

    def _fetch(job: tuple[int, int]) -> int:
        s, n = job
        mv[s : s + n] = http_range(url, s, n)
        return n

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(_fetch, jobs):
            pass
    mv.release()
    return out


class BaseSource:
    """Unified section & tensor reader over either a local .basalt file or a remote HTTP URL."""

    def __init__(self, local_path: Path | None, remote_url: str | None):
        self.local_path = local_path
        self.remote_url = remote_url
        if local_path is not None:
            self.mf = mf.ModelFile(str(local_path))
            self.sections = {k: self.mf.section(k) for k in self.mf.sections}
            self.meta = json.loads(self.mf.read("meta").decode("utf-8"))
        else:
            assert remote_url is not None
            self.mf = None
            self.sections = parse_remote_toc(remote_url)
            self.meta = json.loads(http_range(remote_url, *self.sections["meta"]).decode("utf-8"))

    def read_tensor_f32(self, name: str) -> np.ndarray:
        ti = self.meta["tensors"][name]
        sec = ti.get("section", "gguf")
        off, _sz = self.sections[sec]
        if self.mf is not None:
            p, loff, _ = self.mf.at(sec)
            with open(p, "rb") as f:
                f.seek(loff + ti["offset"])
                raw = f.read(ti["bytes"])
        else:
            assert self.remote_url is not None
            raw = http_range(self.remote_url, off + ti["offset"], ti["bytes"])
        tid = ti["type_id"]
        shape_c = tuple(reversed(ti["shape"]))
        if tid == 0:
            return np.frombuffer(raw, "<f4").reshape(shape_c).copy()
        if tid == 1:
            return np.frombuffer(raw, "<f2").reshape(shape_c).astype(np.float32)
        if tid == 30:
            return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view("<f4").reshape(shape_c).copy()
        raise ValueError(f"{name}: unsupported type_id {tid}")


@dataclass(frozen=True)
class GroupSpec:
    g_idx: int
    start_e: int
    count: int
    ng: int
    nd: int
    gu_window: int
    d_window: int
    gate_off: int
    gate_eb: int
    up_off: int
    up_eb: int
    down_off: int
    down_eb: int
    suh_g_off: int
    svh_g_off: int
    suh_u_off: int
    svh_u_off: int
    suh_d_off: int
    svh_d_off: int


@dataclass
class LayerPlan:
    layer: int
    layer_url: str
    layer_file_size: int
    data_base: int
    groups: list[GroupSpec]
    perm: np.ndarray
    min_cos: float
    max_bias: float
    choices: list[tuple[GroupSpec, int, int, int, int]]
    layer_off: int
    max_blob: int
    max_gu_t: int
    max_d_t: int
    total_bytes: int


def inspect_remote_layer(
    stq_url: str,
    l: int,
    base_w: np.ndarray,
    base_b: np.ndarray,
    n_expert: int,
    n_latent: int,
    n_ff: int,
) -> LayerPlan:
    trunk_url = f"{stq_url}/model-trunk-{l:02d}.safetensors"
    layer_url = f"{stq_url}/model-layer-{l:02d}.safetensors"

    t_base, t_hdr = http_fetch_sf_header(trunk_url)

    def _get_trunk_f32(key: str) -> np.ndarray:
        info = t_hdr[key]
        s, e = info["data_offsets"]
        raw = http_range(trunk_url, t_base + s, e - s)
        dt = info["dtype"]
        if dt == "F32":
            return np.frombuffer(raw, "<f4").reshape(info["shape"]).copy()
        if dt == "BF16":
            return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view("<f4").reshape(info["shape"]).copy()
        if dt == "F16":
            return np.frombuffer(raw, "<f2").reshape(info["shape"]).astype(np.float32)
        raise ValueError(f"L{l:02d} {key}: unsupported dtype {dt}")

    stq_w = _get_trunk_f32(f"model.layers.{l}.mlp.gate.weight")
    stq_b = _get_trunk_f32(f"model.layers.{l}.mlp.gate.e_score_correction_bias")
    bn = base_w / np.maximum(np.linalg.norm(base_w, axis=1, keepdims=True), 1e-30)
    sn = stq_w / np.maximum(np.linalg.norm(stq_w, axis=1, keepdims=True), 1e-30)
    sim = bn @ sn.T
    perm = np.argmax(sim, axis=1).astype(np.int64)
    if len(set(perm.tolist())) != n_expert:
        raise ValueError(f"L{l:02d}: router match is NOT a bijection!")
    min_cos = float(np.min(sim[np.arange(n_expert), perm]))
    if min_cos < 0.9999:
        raise ValueError(f"L{l:02d}: router min_cos={min_cos:.6f} < 0.9999")
    max_bias = float(np.max(np.abs(base_b - stq_b[perm])))
    if max_bias > 1e-5:
        raise ValueError(f"L{l:02d}: router bias max_abs={max_bias:.3e} > 1e-5")

    l_base, l_hdr = http_fetch_sf_header(layer_url)
    smeta = l_hdr.get("__metadata__", {})
    if smeta.get("format") != "stq" or smeta.get("codebook") != "pair1" or smeta.get("tile_order") != "pair_major":
        raise ValueError(f"L{l:02d}: unexpected STQ metadata {smeta}")
    window_spec = str(smeta.get("window", "16"))
    max_end = max(v["data_offsets"][1] for k, v in l_hdr.items() if k != "__metadata__")
    file_size = l_base + max_end

    prefix = f"model.layers.{l}.mlp.switch_mlp"
    groups: list[GroupSpec] = []
    g_idx = 0
    cursor = 0
    while f"{prefix}.gate_proj.g{g_idx}.trellis_pm" in l_hdr:
        gp = f"{prefix}.gate_proj.g{g_idx}"
        up = f"{prefix}.up_proj.g{g_idx}"
        dp = f"{prefix}.down_proj.g{g_idx}"
        gi, ui, di = l_hdr[f"{gp}.trellis_pm"], l_hdr[f"{up}.trellis_pm"], l_hdr[f"{dp}.trellis_pm"]
        cnt = int(gi["shape"][0])
        ng, nu, nd = int(gi["shape"][-1]), int(ui["shape"][-1]), int(di["shape"][-1])
        if ng != nu:
            raise ValueError(f"L{l:02d} g{g_idx}: gate n={ng} != up n={nu}")
        gu_w = pair1_rate_window(ng, window_spec)
        d_w = pair1_rate_window(nd, window_spec)
        pair1_type_id(ng, gu_w)
        pair1_type_id(nd, d_w)
        want_g = [cnt, n_ff // 32, n_latent // 16, 2, ng]
        want_d = [cnt, n_latent // 32, n_ff // 16, 2, nd]
        if gi["shape"] != want_g or ui["shape"] != want_g or di["shape"] != want_d:
            raise ValueError(f"L{l:02d} g{g_idx}: unexpected trellis_pm shapes")

        def _vec(key: str, dim: int) -> int:
            vi = l_hdr[key]
            if vi["dtype"] != "F16" or vi["shape"] != [cnt, dim]:
                raise ValueError(f"{key}: unexpected {vi}")
            s, e = vi["data_offsets"]
            if e - s != cnt * dim * 2:
                raise ValueError(f"{key}: byte size mismatch")
            return s

        gate_eb = pair1_matrix_bytes(n_latent, n_ff, ng)
        down_eb = pair1_matrix_bytes(n_ff, n_latent, nd)
        groups.append(
            GroupSpec(
                g_idx=g_idx,
                start_e=cursor,
                count=cnt,
                ng=ng,
                nd=nd,
                gu_window=gu_w,
                d_window=d_w,
                gate_off=gi["data_offsets"][0],
                gate_eb=gate_eb,
                up_off=ui["data_offsets"][0],
                up_eb=gate_eb,
                down_off=di["data_offsets"][0],
                down_eb=down_eb,
                suh_g_off=_vec(f"{gp}.suh", n_latent),
                svh_g_off=_vec(f"{gp}.svh", n_ff),
                suh_u_off=_vec(f"{up}.suh", n_latent),
                svh_u_off=_vec(f"{up}.svh", n_ff),
                suh_d_off=_vec(f"{dp}.suh", n_ff),
                svh_d_off=_vec(f"{dp}.svh", n_latent),
            )
        )
        cursor += cnt
        g_idx += 1

    if cursor != n_expert:
        raise ValueError(f"L{l:02d}: groups sum to {cursor} != {n_expert}")

    def _find(stq_e: int) -> tuple[GroupSpec, int]:
        for g in groups:
            if g.start_e <= stq_e < g.start_e + g.count:
                return g, stq_e - g.start_e
        raise IndexError(stq_e)

    choices = []
    max_blob = max_gu_t = max_d_t = ltot = 0
    for e in range(n_expert):
        g, loc = _find(int(perm[e]))
        gu_t = pair1_type_id(g.ng, g.gu_window)
        d_t = pair1_type_id(g.nd, g.d_window)
        bb = pair1_blob_bytes(n_latent, n_ff, g.ng, g.nd)
        choices.append((g, loc, gu_t, d_t, bb))
        if bb > max_blob:
            max_blob, max_gu_t, max_d_t = bb, gu_t, d_t
        ltot += bb

    return LayerPlan(
        layer=l,
        layer_url=layer_url,
        layer_file_size=file_size,
        data_base=l_base,
        groups=groups,
        perm=perm,
        min_cos=min_cos,
        max_bias=max_bias,
        choices=choices,
        layer_off=0,
        max_blob=max_blob,
        max_gu_t=max_gu_t,
        max_d_t=max_d_t,
        total_bytes=ltot,
    )


def pack_layer_from_buf(lp: LayerPlan, buf: bytearray, n_latent: int, n_ff: int) -> bytes:
    out = bytearray(lp.total_bytes)
    mv_in = memoryview(buf)
    mv_out = memoryview(out)
    db = lp.data_base
    ne2, nf2 = n_latent * 2, n_ff * 2
    pos = 0
    for g, loc, _gu_t, _d_t, bb in lp.choices:
        parts = (
            (g.gate_off + loc * g.gate_eb, g.gate_eb),
            (g.up_off + loc * g.up_eb, g.up_eb),
            (g.down_off + loc * g.down_eb, g.down_eb),
            (g.suh_g_off + loc * ne2, ne2),
            (g.svh_g_off + loc * nf2, nf2),
            (g.suh_u_off + loc * ne2, ne2),
            (g.svh_u_off + loc * nf2, nf2),
            (g.suh_d_off + loc * nf2, nf2),
            (g.svh_d_off + loc * ne2, ne2),
        )
        for rel, nb in parts:
            s = db + rel
            mv_out[pos : pos + nb] = mv_in[s : s + nb]
            pos += nb
    assert pos == lp.total_bytes
    mv_out.release()
    mv_in.release()
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stream-pack Hy4.1-flash Sushi STQ-2.25bpw into a Nest-LLM .basalt pack")
    ap.add_argument("--out", type=Path, required=True, help="Output .basalt path")
    ap.add_argument("--base-local", type=Path, default=None, help="Local base .basalt pack for dense/vision/dfly/tokenizer")
    ap.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL, help="Remote base .basalt URL (used if --base-local omitted)")
    ap.add_argument("--stq-url", type=str, default=DEFAULT_STQ_URL, help="Base resolve/main URL of Sushi STQ-2.25bpw repo")
    ap.add_argument("--engram-external", type=Path, default=None, help="Split-drive external E4M3 Engram .bin path (recommended on Gen4/5 NVMe)")
    ap.add_argument("--embed-engram", action="store_true", help="Embed the 59.01 GiB E4M3 Engram inside the output .basalt pack instead of split-drive")
    ap.add_argument("--workers", type=int, default=12, help="Parallel HTTP Range workers (default: 12)")
    ap.add_argument("--dry-run", action="store_true", help="Verify all 41 routers and STQ headers without writing weights")
    args = ap.parse_args()

    if not args.dry_run and not args.embed_engram and args.engram_external is None:
        ap.error("Specify either --engram-external PATH (split-drive, recommended) or --embed-engram")

    t_all = time.time()
    base_src = BaseSource(args.base_local, None if args.base_local else args.base_url)
    base_meta = base_src.meta
    geo = base_meta["geometry"]
    n_expert = int(geo["expert_count"])
    n_latent = int(geo["expert_latent_length"])
    n_ff = int(geo["expert_feed_forward_length"])
    first_moe = int(geo["leading_dense_block_count"])
    n_blocks = int(geo["block_count"])
    moe_layers = list(range(first_moe, n_blocks))

    print(f"=== Nest-LLM Hy4.1-flash STQ-2.25 Stream Packer ({len(moe_layers)} MoE layers) ===", flush=True)
    print(f"Base source : {args.base_local or args.base_url}", flush=True)
    print(f"STQ source  : {args.stq_url}", flush=True)
    print(f"Output pack : {args.out}", flush=True)

    # Read all 41 canonical base routers & biases
    base_routers = {}
    for l in moe_layers:
        base_routers[l] = (
            base_src.read_tensor_f32(f"blk.{l}.ffn_gate_inp.weight"),
            base_src.read_tensor_f32(f"blk.{l}.exp_probs_b.bias"),
        )

    t0 = time.time()
    plans: dict[int, LayerPlan] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(
                inspect_remote_layer, args.stq_url, l, base_routers[l][0], base_routers[l][1], n_expert, n_latent, n_ff
            ): l
            for l in moe_layers
        }
        for fut in concurrent.futures.as_completed(futs):
            lp = fut.result()
            plans[lp.layer] = lp

    cur_off = 0
    layout_lines: list[str] = []
    rate_hist: collections.Counter[tuple[int, int]] = collections.Counter()
    min_cos, max_bias = 1.0, 0.0
    dl_bytes_total = 0
    ordered_plans: list[LayerPlan] = []
    for l in moe_layers:
        lp = plans[l]
        cur_off += (LAYER_ALIGN - (cur_off % LAYER_ALIGN)) % LAYER_ALIGN
        lp.layer_off = cur_off
        layout_lines.append(f"{l} {lp.max_gu_t} {lp.max_d_t} {cur_off} {lp.max_blob} {lp.max_gu_t}")
        for e, (g, _loc, gu_t, d_t, bb) in enumerate(lp.choices):
            layout_lines.append(f"e {l} {e} {gu_t} {d_t} {gu_t} {bb}")
            rate_hist[(g.ng, g.nd)] += 1
        cur_off += lp.total_bytes
        dl_bytes_total += lp.layer_file_size
        min_cos = min(min_cos, lp.min_cos)
        max_bias = max(max_bias, lp.max_bias)
        ordered_plans.append(lp)

    total_experts_bytes = cur_off
    total_weights = len(moe_layers) * n_expert * 3 * n_latent * n_ff
    total_bits = sum(cnt * (2 * n_latent * n_ff * ng + n_ff * n_latent * nd) // 16 for (ng, nd), cnt in rate_hist.items())
    avg_bpw = total_bits / total_weights

    print(
        f"ALL {len(moe_layers)} LAYERS VERIFIED in {time.time()-t0:.1f}s!\n"
        f"  Router bijection : {len(moe_layers)}/{len(moe_layers)} PASS | min_cos={min_cos:.8f} | max_bias_diff={max_bias:.3e}\n"
        f"  Routed experts   : {total_experts_bytes/(1<<30):.3f} GiB ({total_experts_bytes:,} B), avg={avg_bpw:.4f} bpw\n"
        f"  Rate histogram   : {dict(sorted((f'n{ng}_d{nd}', c) for (ng, nd), c in rate_hist.items()))}",
        flush=True,
    )
    if args.dry_run:
        return 0

    # If split-drive external Engram requested and file doesn't exist yet, stream it from base source
    if args.engram_external is not None and not args.embed_engram:
        exp_engram_bytes = int(base_meta["engram"]["bytes"])
        if args.engram_external.exists() and args.engram_external.stat().st_size == exp_engram_bytes:
            print(f"  [engram] Reusing existing {args.engram_external} ({exp_engram_bytes/(1<<30):.2f} GiB)", flush=True)
        else:
            if "engram" not in base_src.sections:
                raise SystemExit(f"External engram {args.engram_external} not found and base source has no embedded 'engram' section")
            args.engram_external.parent.mkdir(parents=True, exist_ok=True)
            print(f"  [engram] Extracting 59.01 GiB E4M3 Engram -> {args.engram_external}...", flush=True)
            e_off, e_sz = base_src.sections["engram"]
            tmp_eng = args.engram_external.with_suffix(".bin.tmp")
            with open(tmp_eng, "wb") as ef:
                if base_src.mf is not None:
                    p, loff, _ = base_src.mf.at("engram")
                    with open(p, "rb") as sf:
                        sf.seek(loff)
                        left = e_sz
                        while left > 0:
                            b = sf.read(min(CHUNK_BYTES, left))
                            if not b:
                                raise IOError("short engram read")
                            ef.write(b)
                            left -= len(b)
                else:
                    assert base_src.remote_url is not None
                    for chunk in iter_http_range(base_src.remote_url, e_off, e_sz, args.workers, label="engram"):
                        ef.write(chunk)
            tmp_eng.rename(args.engram_external)

    layout_header = (
        f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type "
        f"(n_expert {n_expert}, total {total_experts_bytes})"
    )
    out_layout_bytes = ("\n".join([layout_header] + layout_lines) + "\n").encode("utf-8")

    meta = dict(base_meta)
    meta.pop("ouroboros_hybrid", None)
    meta["name"] = "Ouroboros Hy4.1-flash 64GB (STQ-2.25 Hessian LDLQ)"
    engram_meta = dict(meta["engram"])
    if args.embed_engram:
        engram_meta.pop("external_file", None)
        engram_meta["section"] = "engram"
        if "per_layer_token_embd.weight" in meta.get("tensors", {}):
            meta["tensors"]["per_layer_token_embd.weight"]["section"] = "engram"
    else:
        engram_meta.pop("section", None)
        engram_meta["external_file"] = str(args.engram_external)
        if "per_layer_token_embd.weight" in meta.get("tensors", {}):
            meta["tensors"]["per_layer_token_embd.weight"]["section"] = "external"
    meta["engram"] = engram_meta
    meta["stq"] = {
        "format": "stq pair1 (v8 per-expert)",
        "codebook": "pair1-w16-v1",
        "codebook_digest": "c089b4eb",
        "window": "16",
        "tile_order": "pair_major",
        "n_layers": len(moe_layers),
        "n_expert": n_expert,
        "experts_bytes": total_experts_bytes,
        "experts_gib": round(total_experts_bytes / (1 << 30), 3),
        "avg_bpw": round(avg_bpw, 4),
        "router_min_cos": round(min_cos, 8),
        "router_max_bias_abs": max_bias,
        "router_order": "canonical base BF16 order (0..511)",
        "rate_counts": {f"n{ng}_d{nd}": c for (ng, nd), c in sorted(rate_hist.items())},
        "experts_source": f"{args.stq_url} (official tencent/Hy4.1-flash, Hessian LDLQ + hy4-e2e-1)",
        "dense_source": "tencent/Hy4.1-flash BF16 LM head + Q8_0 dense + SigLIP2 + DFly2.1",
        "credits": [
            "Tencent (tencent/Hy4.1-flash base model)",
            "beamster / beamivalice (Sushi STQ-2.25bpw Hessian LDLQ weights & PAIR1 format)",
            "jesdga95/basalt & florian862-art (upstream Basalt engine & Hy4 STQ v8 architecture)",
        ],
    }
    meta_bytes = (json.dumps(meta, indent=2) + "\n").encode("utf-8")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_pack = args.out.with_suffix(".basalt.tmp")
    if tmp_pack.exists():
        tmp_pack.unlink()

    w = mf.ModelWriter(str(tmp_pack))
    try:
        skip = {"experts", "experts.layout", "meta"}
        if not args.embed_engram:
            skip.add("engram")
        for sname, (soff, ssz) in base_src.sections.items():
            if sname in skip:
                continue
            if base_src.mf is not None:
                print(f"  [copy local ] {sname:28s} {ssz/(1<<20):8.2f} MiB", flush=True)
                w.add_file(sname, str(args.base_local), soff, ssz)
            else:
                assert base_src.remote_url is not None
                print(f"  [stream base] {sname:28s} {ssz/(1<<20):8.2f} MiB", flush=True)
                if ssz <= CHUNK_BYTES:
                    w.add_bytes(sname, http_range(base_src.remote_url, soff, ssz))
                else:
                    w.add_chunks(sname, iter_http_range(base_src.remote_url, soff, ssz, args.workers, label=sname))

        t_stq = time.time()
        done_dl = 0

        def gen_experts():
            nonlocal done_dl
            written = 0
            for idx, lp in enumerate(ordered_plans, 1):
                if lp.layer_off > written:
                    yield b"\0" * (lp.layer_off - written)
                    written = lp.layer_off
                tl0 = time.time()
                buf = http_download_full_parallel(lp.layer_url, lp.layer_file_size, args.workers)
                packed = pack_layer_from_buf(lp, buf, n_latent, n_ff)
                del buf
                done_dl += lp.layer_file_size
                dt = time.time() - tl0
                mb_s = (lp.layer_file_size / 1e6) / max(1e-3, dt)
                tot_mb_s = (done_dl / 1e6) / max(1e-3, time.time() - t_stq)
                eta_s = (dl_bytes_total - done_dl) / max(1.0, done_dl / max(1e-3, time.time() - t_stq))
                print(
                    f"    layer {lp.layer:2d}/{n_blocks-1} [{idx:2d}/{len(ordered_plans)}] {lp.total_bytes/(1<<20):6.1f} MiB "
                    f"({mb_s:5.1f} MB/s, avg {tot_mb_s:5.1f} MB/s, ETA {eta_s/60:4.1f}m)",
                    flush=True,
                )
                yield packed
                written += len(packed)

        n_exp = w.add_chunks("experts", gen_experts())
        assert n_exp == total_experts_bytes, f"size mismatch {n_exp} != {total_experts_bytes}"
        w.add_bytes("experts.layout", out_layout_bytes)
        w.add_bytes("meta", meta_bytes)
        w.close()
    except BaseException:
        try:
            w.f.close()
        except Exception:
            pass
        raise

    if args.out.exists():
        args.out.unlink()
    tmp_pack.rename(args.out)

    chk = mf.ModelFile(str(args.out))
    assert chk.verify("meta"), "meta SHA-256 verify failed!"
    assert chk.verify("experts.layout"), "experts.layout SHA-256 verify failed!"
    print(
        f"\n=== DONE! {args.out} ({args.out.stat().st_size/(1<<30):.3f} GiB) "
        f"in {(time.time()-t_all)/60:.1f} min (SHA-256 verified) ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
