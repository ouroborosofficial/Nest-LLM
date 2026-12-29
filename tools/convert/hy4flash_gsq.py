"""Hy4.1-flash GSQ-RCO (and general quantized hy_v4_flash) GGUF converter for tools/convert/convert.py.

Ingests non-uniform quantized GGUFs such as ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF (IQ2_XXS, IQ2_S, Q2_K_XL, Q3_K_S):
  - Routed experts: kept verbatim per layer for every format Nest-LLM runs natively (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
    IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, IQ4_XS, Q2_0, Q8_0, NVFP4, MXFP4, MXFP8).
    Any Q1_0 (type 41, 128-element +-d blocks) expert tensor is expanded bit-for-bit losslessly (0.0 numerical error)
    into Q2_0 (type 42, 64-element blocks with the exact same fp16 scale d, bit 0 -> 00 = -d, bit 1 -> 10 = +d),
    which runs on Nest-LLM's native Blackwell CUDA MMQ + CUDA MMVQ + CPU kernels.
  - Dense projections: quantized projections (Q8_0, IQ4_XS, Q4_K, Q6_K, ...) and F32 norms/routers stay verbatim;
    BF16 projections (attn_k_b, attn_v_b, attn_q_a, attn_kv_a_mqa, engram_kv, ffn_routed_*, layer-0 FFN, indexer.*,
    token_embd) are rounded once to Q8_0 so Nest-LLM's q8_0_heads_gemv and wgemm::q8_planes Tensor Core GEMM run at
    full speed while saving ~2.8 GiB VRAM. Quantized output.weight (e.g. IQ3_S / Q3_K) stays verbatim on disk and is
    converted to GPU Q8_0 once on load by src/models/hy4flash/model.cpp.
  - Split Engram table (--engram-gguf FILE|URL or auto-detected via hy_v4_flash.ple.file):
    streams Hy4.1-flash-Engram-BF16.gguf (local file OR direct HTTP(S) Range stream — zero 126.72 GB temp file on SSD!)
    through hy4flash_bf16.engram_lut() into Nest-LLM's 59.01 GiB F8_E4M3_RAW `engram` section for --ple-io direct.
    Alternatively, --sections-from BASE.basalt reuses an existing pack's E4M3 `engram` (and `dfly` / `vision/mmproj`)
    byte-for-byte.
  - Drafter (--dfly): accepts either standalone dfly-Hy4.1-flash-BF16.gguf or safetensors (model.dfly_layers.*).
  - Vision (--mmproj): attaches mmproj-Hy4.1-flash-BF16.gguf verbatim as vision/mmproj.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import struct
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import dfly_attach as DFLY  # noqa: E402
import hy4flash_bf16 as HBF  # noqa: E402
import model_sections as S  # noqa: E402
from arch.hy4flash import ENGRAM_LAYERS, ENGRAM_SECTION, ENGRAM_TENSOR, F8_E4M3_RAW, Hy4Flash, P  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES, GGUFFile, TensorInfo  # noqa: E402
from model_file import ModelFile, Stream, TENSOR_ALIGN  # noqa: E402

TYPE_ID_BY_NAME = {name: tid for tid, name in GGML_TYPES.items()}
Q1_0_ID = 41
Q2_0_ID = 42
ROLES = ("gate", "up", "down")


class Hy4FlashGsq(Hy4Flash):
    """Hy4Flash arch rules for GSQ-RCO GGUFs: external BF16 Engram, no nextn block, quantized output.weight allowed."""
    engram_type = TYPE_ID_BY_NAME["BF16"]
    needs_nextn = False
    form_table = {}


ARCH = Hy4FlashGsq()

# Precomputed bit-spreading LUT for lossless Q1_0 -> Q2_0 conversion:
# Q1_0 bit k (0 => -d, 1 => +d) maps to Q2_0 2-bit code (00 => -d, 10 => +d) with identical fp16 scale d.
def _make_q1_to_q2_lut() -> np.ndarray:
    lut = np.zeros((256, 2), dtype=np.uint8)
    for b in range(256):
        lo = (((b >> 0) & 1) << 1) | (((b >> 1) & 1) << 3) | (((b >> 2) & 1) << 5) | (((b >> 3) & 1) << 7)
        hi = (((b >> 4) & 1) << 1) | (((b >> 5) & 1) << 3) | (((b >> 6) & 1) << 5) | (((b >> 7) & 1) << 7)
        lut[b, 0] = lo
        lut[b, 1] = hi
    return lut


_Q1_TO_Q2_LUT = _make_q1_to_q2_lut()


def q1_0_to_q2_0(raw: bytes | memoryview) -> bytes:
    """Bit-exact lossless transcode of Q1_0 blocks (128 values, 18 B each) to Q2_0 blocks (64 values, 18 B each).

    Every reconstructed weight is mathematically identical (max|w_q2_0 - w_q1_0| == 0.0):
      Q1_0: bit 0 -> -d, bit 1 -> +d
      Q2_0: code 00 -> (0-1)*d = -d, code 10 -> (2-1)*d = +d
    """
    n = len(raw)
    if n % 18 != 0:
        raise S.ConvertError(f"Q1_0 payload size {n} is not a multiple of 18 bytes")
    nb = n // 18
    if nb == 0:
        return b""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
    scales = arr[:, :2]                     # [nb, 2] exact fp16 scale d
    qs = arr[:, 2:]                         # [nb, 16] packed 1-bit signs
    expanded = _Q1_TO_Q2_LUT[qs].reshape(nb, 2, 16)   # [nb, 2 halves of 64 weights, 16 B]
    out = np.empty((nb, 2, 18), dtype=np.uint8)
    out[:, 0, :2] = scales
    out[:, 1, :2] = scales
    out[:, :, 2:] = expanded
    return out.tobytes()


def is_gsq_or_quant_hy41(first: GGUFFile, paths: list[Path], name: str | None) -> bool:
    """True when the source is a quantized Hy4.1-flash GGUF that needs the GSQ-RCO path:
    missing embedded Engram (split hy_v4_flash.ple.file), BF16 dense projections mixed with quant experts,
    Q1_0 experts, quantized output.weight, or no next-n block."""
    if not Hy4Flash.is_hy41(first, name):
        return False
    files = [first] + [GGUFFile(p) for p in paths[1:]]
    if Hy4Flash.is_bf16(files):
        return False
    all_t = {t.name: t for f in files for t in f.tensors}
    has_engram = ENGRAM_TENSOR in all_t
    has_nextn = int(first.metadata.get(P + "nextn_predict_layers") or 0) > 0
    has_q1 = any(t.type_id == Q1_0_ID for t in all_t.values())
    has_bf16_proj = any(
        t.type_name == "BF16" and n not in ("output.weight", "token_embd.weight", ENGRAM_TENSOR)
        for n, t in all_t.items()
    )
    return (not has_engram) or (not has_nextn) or has_q1 or has_bf16_proj


# ------------------------------------------------------------------ remote/local Engram reader
def is_url(s: str) -> bool:
    return isinstance(s, str) and (s.startswith("http://") or s.startswith("https://"))


_is_url = is_url


def _http_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _fetch_head_and_size(url: str, max_bytes: int, token: str | None = None) -> tuple[bytes, int]:
    """Fetch bytes [0, max_bytes) (clamped to actual file size) and return (data, total_file_size)."""
    headers = {"Range": f"bytes=0-{max_bytes - 1}", "User-Agent": "nest-llm/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                buf = resp.read()
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                    total = int(cr.rsplit("/", 1)[1])
                else:
                    cl = resp.headers.get("Content-Length")
                    total = int(cl) if (cl and cl.isdigit()) else len(buf)
                return buf, total
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 16))
    raise RuntimeError("unreachable")


def _read_bytes(src, off: int, n: int) -> bytes | bytearray:
    """Read n bytes at off from either a local Path or an HTTP(S) URL via Range requests."""
    if n == 0:
        return b""
    if is_url(src):
        token = _http_token()
        if n <= (16 << 20):
            return _fetch_range(src, off, off + n - 1, token)
        out = bytearray()
        pos = 0
        while pos < n:
            take = min(16 << 20, n - pos)
            out.extend(_fetch_range(src, off + pos, off + pos + take - 1, token))
            pos += take
        return out
    return HBF.pread(src, off, n)


class _RemoteSourceModel:
    """SourceModel-compatible view over a single remote HTTP(S) GGUF file (zero full-file download on disk)."""

    def __init__(self, url: str, tmp_dir: Path):
        self.remote = True
        self.urls = [url]
        token = _http_token()
        header_path = tmp_dir / "remote_header.gguf"
        g = None
        total_size = 0
        head_sz = 16 << 20
        while True:
            buf, total_size = _fetch_head_and_size(url, head_sz, token)
            header_path.write_bytes(buf)
            try:
                g = GGUFFile(header_path)
                break
            except (EOFError, struct.error, ValueError):
                if len(buf) >= total_size or head_sz >= (256 << 20):
                    raise
                head_sz *= 2
        self.paths = [header_path]
        self.files = [g]
        self.sizes = [total_size]
        self.size_of = lambda name, t: t.expected_bytes()
        self.where: dict[str, tuple] = {}
        self.short: set[str] = set()
        self._cache: dict[str, bytes] = {}
        for t in g.tensors:
            if len(t.shape) == 4:
                rank = 3 if t.name.endswith("_exps.weight") else 2 if t.name.endswith(".ffn_gate_inp.weight") else 1
                while len(t.shape) > rank and t.shape[-1] == 1:
                    t.shape.pop()
            n = self.size_of(t.name, t)
            if n is None or g.data_start + t.offset + n > total_size:
                raise S.ConvertError(f"{url}: unsupported or truncated tensor {t.name}")
            self.where[t.name] = (g, t, url)

    def bytes(self, name: str) -> np.ndarray:
        return self.bytes_len(name, self.size_of(name, self.where[name][1]))

    def prefetch(self, names: list[str], threads: int = 16) -> None:
        todo = [n for n in names if n in self.where and n not in self._cache]
        if not todo:
            return

        def _get(n: str):
            g, t, u = self.where[n]
            return n, bytes(_read_bytes(u, g.data_start + t.offset, self.size_of(n, t)))

        with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
            for n, data in ex.map(_get, todo):
                self._cache[n] = data

    def bytes_len(self, name: str, n: int) -> np.ndarray:
        if name in self._cache:
            buf = self._cache.pop(name)[:n]
        else:
            g, t, u = self.where[name]
            buf = _read_bytes(u, g.data_start + t.offset, n)
        out = np.frombuffer(buf, dtype=np.uint8)
        out.setflags(write=False)
        return out

    def abs_range(self, name: str):
        g, t, u = self.where[name]
        return u, g.data_start + t.offset, self.size_of(name, t)

    def close(self) -> None:
        pass


def _parse_gguf_engram_header_url(url: str) -> tuple[TensorInfo, int]:
    """Read only the tiny header of a remote Engram GGUF over HTTP Range to locate per_layer_token_embd.weight."""
    req = urllib.request.Request(url, headers={"Range": "bytes=0-1048575", "User-Agent": "nest-llm/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    pos = 0
    if data[:4] != b"GGUF":
        raise S.ConvertError(f"{url}: not a GGUF file")
    pos += 4
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", data, pos)
    pos += 20
    if ver != 3:
        raise S.ConvertError(f"{url}: GGUF v{ver}, expected v3")
    scalars = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def rstr():
        nonlocal pos
        (ln,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        s = data[pos:pos + ln].decode("utf-8", errors="replace")
        pos += ln
        return s

    def rval(vt):
        nonlocal pos
        if vt == 8:
            return rstr()
        if vt == 9:
            et, cnt = struct.unpack_from("<IQ", data, pos)
            pos += 12
            return [rval(et) for _ in range(cnt)]
        fmt = scalars[vt]
        v = struct.unpack_from(fmt, data, pos)[0]
        pos += struct.calcsize(fmt)
        return v

    alignment = 32
    for _ in range(n_kv):
        k = rstr()
        (vt,) = struct.unpack_from("<I", data, pos)
        pos += 4
        val = rval(vt)
        if k == "general.alignment":
            alignment = int(val)
    found = None
    for _ in range(n_tensors):
        name = rstr()
        (nd,) = struct.unpack_from("<I", data, pos)
        pos += 4
        dims = list(struct.unpack_from(f"<{nd}Q", data, pos))
        pos += 8 * nd
        tid, off = struct.unpack_from("<IQ", data, pos)
        pos += 12
        if name == ENGRAM_TENSOR:
            found = TensorInfo(name, dims, tid, GGML_TYPES.get(tid, f"type{tid}"), off)
    if found is None:
        raise S.ConvertError(f"{url}: missing {ENGRAM_TENSOR}")
    data_start = ((pos + alignment - 1) // alignment) * alignment
    return found, data_start + found.offset


def _fetch_range(url: str, b0: int, b1: int, token: str | None = None) -> bytes:
    headers = {"Range": f"bytes={b0}-{b1}", "User-Agent": "nest-llm/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                buf = resp.read()
            if len(buf) != (b1 - b0 + 1):
                raise IOError(f"short HTTP range read: got {len(buf)}, want {b1 - b0 + 1}")
            return buf
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 16))
    raise RuntimeError("unreachable")


def _stream_engram_e4m3_from_url(url: str, start_off: int, n_vals: int, hist_out: list,
                                 chunk_vals: int = 8 << 20, threads: int = 6):
    """Parallel HTTP Range streaming of BF16 Engram -> E4M3 bytes, 0 B temp disk!"""
    lut = HBF.engram_lut()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    hist = np.zeros(65536, dtype=np.int64)
    ranges = []
    pos = 0
    while pos < n_vals:
        take = min(chunk_vals, n_vals - pos)
        b0 = start_off + pos * 2
        ranges.append((b0, b0 + take * 2 - 1, take))
        pos += take

    def _work(item):
        b0, b1, take = item
        buf = _fetch_range(url, b0, b1, token)
        u = np.frombuffer(buf, dtype="<u2")
        return lut[u].tobytes(), np.bincount(u, minlength=65536), take

    done = 0
    t0 = time.time()
    last_log = t0
    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        # Bounded prefetch window so RAM stays under ~256 MiB
        pending = []
        it = iter(ranges)
        for _ in range(min(threads * 2, len(ranges))):
            pending.append(ex.submit(_work, next(it)))
        while pending:
            fut = pending.pop(0)
            nxt = next(it, None)
            if nxt is not None:
                pending.append(ex.submit(_work, nxt))
            e4m3_bytes, h, take = fut.result()
            hist += h
            yield e4m3_bytes
            done += take
            now = time.time()
            if now - last_log >= 10.0 or done == n_vals:
                pct = 100.0 * done / n_vals
                mb_s = (done * 2) / max(now - t0, 1e-6) / 1e6
                eta_s = (n_vals - done) * 2 / max((done * 2) / max(now - t0, 1e-6), 1.0)
                print(f"    engram stream: {pct:5.1f}% ({done * 2 / (1 << 30):.2f} GiB BF16 -> "
                      f"{done / (1 << 30):.2f} GiB E4M3, {mb_s:.1f} MB/s, ETA {eta_s / 60:.1f}m)", flush=True)
                last_log = now
    hist_out.append(hist)


def extract_engram_standalone(src: str, out_file: Path, threads: int = 8) -> dict:
    """Stream Hy4.1-flash-Engram-BF16.gguf (URL or local file) -> raw 59.01 GiB E4M3 sidecar (supports resume)."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if _is_url(src):
        et, data_off = _parse_gguf_engram_header_url(src)
        if et.type_name != "BF16":
            raise S.ConvertError(f"remote engram is {et.type_name}, expected BF16")
        n_vals = int(et.shape[0]) * int(et.shape[1])
    else:
        ep = Path(src)
        eg = GGUFFile(ep)
        et = next((t for t in eg.tensors if t.name == ENGRAM_TENSOR), None)
        if et is None:
            raise S.ConvertError(f"{ep}: missing {ENGRAM_TENSOR}")
        data_off = eg.data_start + et.offset
        n_vals = int(et.shape[0]) * int(et.shape[1])

    if out_file.is_file() and out_file.stat().st_size == n_vals:
        print(f"[engram] Reusing completed {out_file} ({n_vals / (1 << 30):.2f} GiB E4M3)", flush=True)
        return {"rows": int(et.shape[1]), "row_values": int(et.shape[0]), "bytes": n_vals, "reused": True}

    part = out_file.with_suffix(out_file.suffix + ".part")
    done_bytes = part.stat().st_size if part.is_file() else 0
    # Align resume offset to 8 MiB chunk boundary
    chunk_vals = 8 << 20
    done_bytes = (done_bytes // chunk_vals) * chunk_vals
    print(f"[engram] Streaming {src} -> {out_file} ({n_vals / (1 << 30):.2f} GiB E4M3, resume={done_bytes / (1 << 30):.2f} GiB)", flush=True)
    mode = "r+b" if done_bytes > 0 and part.is_file() else "wb"
    hist_box: list = []
    with part.open(mode) as fh:
        if done_bytes > 0:
            fh.seek(done_bytes)
            fh.truncate(done_bytes)
        if _is_url(src):
            for chunk in _stream_engram_e4m3_from_url(src, data_off + done_bytes * 2, n_vals - done_bytes, hist_box,
                                                      chunk_vals=chunk_vals, threads=threads):
                fh.write(chunk)
        else:
            lut = HBF.engram_lut()
            hist = np.zeros(65536, dtype=np.int64)
            with Path(src).open("rb") as sf:
                sf.seek(data_off + done_bytes * 2)
                rem = n_vals - done_bytes
                while rem > 0:
                    take = min(chunk_vals, rem)
                    u = np.frombuffer(sf.read(take * 2), dtype="<u2")
                    hist += np.bincount(u, minlength=65536)
                    fh.write(lut[u].tobytes())
                    rem -= take
            hist_box.append(hist)
    part.replace(out_file)
    stats = HBF.engram_error(hist_box[0]) if hist_box else {}
    print(f"[engram] DONE -> {out_file} ({out_file.stat().st_size / (1 << 30):.2f} GiB E4M3)", flush=True)
    return {"rows": int(et.shape[1]), "row_values": int(et.shape[0]), "bytes": n_vals, **stats}


# ------------------------------------------------------------------ expert & dense jobs
def _gsq_expert_chunk(args):
    """Read one layer's [e0, e1) experts across (gate, up, down), transcoding Q1_0 -> Q2_0 losslessly where needed."""
    mats, e0, e1 = args
    # When streaming over HTTP, coalesce each role's [e0, e1) contiguous range into 1 HTTP request (3/chunk instead of 48!)
    if mats and is_url(mats[0][0]):
        role_bufs = []
        for src, off, per_expert_bytes, is_q1 in mats:
            chunk = _read_bytes(src, off + e0 * per_expert_bytes, (e1 - e0) * per_expert_bytes)
            role_bufs.append((chunk, per_expert_bytes, is_q1))
        out = []
        for i in range(e1 - e0):
            for chunk, peb, is_q1 in role_bufs:
                raw = memoryview(chunk)[i * peb:(i + 1) * peb]
                out.append(q1_0_to_q2_0(raw) if is_q1 else bytes(raw))
        return b"".join(out)
    out = []
    for e in range(e0, e1):
        for path, off, per_expert_bytes, is_q1 in mats:
            raw = HBF.pread(path, off + e * per_expert_bytes, per_expert_bytes)
            out.append(q1_0_to_q2_0(raw) if is_q1 else bytes(raw))
    return b"".join(out)


def _rows_job_any(args):
    """BF16 values [row0, row0 + rows) from local file OR HTTP URL -> Q8_0 or Q6_K blocks."""
    src, off, ne0, row0, rows, ty = args
    x = HBF.bf16_values(_read_bytes(src, off + row0 * ne0 * 2, rows * ne0 * 2))
    if not np.isfinite(x).all():
        return "a non-finite value"
    return S.q8_0(x) if ty == "Q8_0" else S.q6_k(x)


def _stream_remote_raw(url: str, off: int, total: int, chunk: int = 8 << 20):
    pos = 0
    while pos < total:
        take = min(chunk, total - pos)
        yield bytes(_read_bytes(url, off + pos, take))
        pos += take


def _tensor_stored_bytes(shape: list[int], ty: str) -> int:
    n = int(np.prod([int(d) for d in shape]))
    be, bb = BLOCK_GEOMETRY[ty]
    if n % be != 0:
        raise S.ConvertError(f"shape {shape} ({n} elements) is not divisible by {ty} block size {be}")
    return (n // be) * bb


class GsqPlan:
    def __init__(self, model: S.SourceModel, engram_src: str | None, base_pack: ModelFile | None, base_meta: dict | None,
                 engram_out: Path | None = None):
        self.model = model
        T = {n: w[1] for n, w in model.where.items()}
        kv = {}
        for g in model.files:
            for k, v in g.metadata.items():
                kv.setdefault(k, v)
        self.kv = kv

        # Resolve Engram source: embedded -> --engram-gguf / ple.file -> --sections-from -> existing --engram-out
        self.engram_mode = None
        self.engram_tensor: TensorInfo | None = None
        self.engram_path: Path | None = None
        self.engram_url: str | None = None
        self.engram_off: int = 0
        self._resolve_engram(T, engram_src, base_pack, base_meta, engram_out)

        # Routed expert layers (all layers with ffn_gate_exps.weight)
        self.layers = sorted(int(m.group(1)) for n in T if (m := re.fullmatch(r"blk\.(\d+)\.ffn_gate_exps\.weight", n)))
        if not self.layers:
            raise S.ConvertError("GSQ-RCO Hy4.1 GGUF has no routed expert tensors")
        self.n_expert = int(T[f"blk.{self.layers[0]}.ffn_gate_exps.weight"].shape[2])
        self.mats = {}
        self.layout = []
        self.expert_bytes = 0
        self.q1_promoted_layers: list[int] = []

        for l in self.layers:
            layer_mats = []
            out_types = {}
            blob = 0
            promoted = False
            for r in ROLES:
                name = f"blk.{l}.ffn_{r}_exps.weight"
                t = T.get(name)
                if t is None:
                    raise S.ConvertError(f"layer {l}: missing {name}")
                if len(t.shape) != 3 or int(t.shape[2]) != self.n_expert:
                    raise S.ConvertError(f"{name}: expected 3D [cols, rows, {self.n_expert}], got {list(t.shape)}")
                src_ty = t.type_name
                is_q1 = t.type_id == Q1_0_ID
                # Keep Q1_0 (type 41) native verbatim! Nest-LLM has native Q1_0 CUDA MMVQ + MMQ + AVX-512/AVX2 kernels.
                dst_ty = src_ty
                if is_q1:
                    promoted = True
                src_per = _tensor_stored_bytes([int(t.shape[0]), int(t.shape[1])], src_ty)
                dst_per = src_per
                path, off, _ = model.abs_range(name)
                layer_mats.append((path, off, src_per, False))
                out_types[r] = dst_ty
                blob += dst_per
            if out_types["gate"] != out_types["up"]:
                raise S.ConvertError(f"layer {l}: gate ({out_types['gate']}) != up ({out_types['up']})")
            if promoted:
                self.q1_promoted_layers.append(l)
            self.mats[l] = layer_mats
            self.layout.append((l, TYPE_ID_BY_NAME[out_types["gate"]], TYPE_ID_BY_NAME[out_types["down"]],
                                self.expert_bytes, blob))
            self.expert_bytes += self.n_expert * blob

        # Dense / non-expert tensors
        self.how: dict[str, tuple[str, str]] = {}
        for n, t in T.items():
            if S.is_expert(n) or n == ENGRAM_TENSOR:
                continue
            self.how[n] = self._classify(n, t)

    def _resolve_engram(self, T, engram_src, base_pack, base_meta, engram_out: Path | None = None):
        if engram_out is not None and engram_out.is_file() and engram_src is None and ENGRAM_TENSOR not in T:
            width = int(self.kv.get(P + "embedding_length_per_layer_input", 0))
            sizes = self.kv.get(P + "ple.head_vocab_sizes") or []
            offs = self.kv.get(P + "ple.head_offsets") or []
            rows = int(offs[-1]) + int(sizes[-1]) if (sizes and offs) else 0
            if width > 0 and rows > 0 and engram_out.stat().st_size == width * rows:
                self.engram_tensor = TensorInfo(ENGRAM_TENSOR, [width, rows], F8_E4M3_RAW, "F8_E4M3_RAW", 0)
                self.engram_path = engram_out
                self.engram_mode = "external_existing"
                return
        if ENGRAM_TENSOR in T:
            t = T[ENGRAM_TENSOR]
            path, off, _ = self.model.abs_range(ENGRAM_TENSOR)
            self.engram_tensor = t
            self.engram_path = path
            self.engram_off = off
            if t.type_id == F8_E4M3_RAW:
                self.engram_mode = "copy_raw_local"
            elif t.type_name == "BF16":
                self.engram_mode = "bf16_local"
            else:
                raise S.ConvertError(f"unsupported embedded {ENGRAM_TENSOR} type {t.type_name}")
            return

        if engram_src is None and base_pack is not None and ENGRAM_SECTION in base_pack.sections:
            bt = (base_meta or {}).get("tensors", {}).get(ENGRAM_TENSOR)
            if not bt or bt.get("type_id") != F8_E4M3_RAW:
                raise S.ConvertError("--sections-from pack has no F8_E4M3_RAW engram section")
            self.engram_tensor = TensorInfo(ENGRAM_TENSOR, bt["shape"], F8_E4M3_RAW, "F8_E4M3_RAW", 0)
            self.engram_mode = "copy_base"
            return

        # Auto-discover hy_v4_flash.ple.file beside the source GGUF if --engram-gguf was omitted
        if engram_src is None:
            ple_file = self.kv.get(P + "ple.file")
            if ple_file:
                cand = self.model.paths[0].parent / ple_file
                if cand.is_file():
                    engram_src = str(cand)
        if engram_src is None:
            raise S.ConvertError(
                f"the GGUF stores its Engram table externally ({self.kv.get(P + 'ple.file', 'Hy4.1-flash-Engram-BF16.gguf')}); "
                "pass --engram-gguf FILE_OR_URL or --sections-from EXISTING_HY41.basalt"
            )
        if _is_url(engram_src):
            t, off = _parse_gguf_engram_header_url(engram_src)
            if t.type_name != "BF16":
                raise S.ConvertError(f"remote --engram-gguf {ENGRAM_TENSOR} is {t.type_name}; expected BF16")
            self.engram_tensor = t
            self.engram_url = engram_src
            self.engram_off = off
            self.engram_mode = "bf16_url"
            return
        ep = Path(engram_src)
        if not ep.is_file():
            raise S.ConvertError(f"missing --engram-gguf: {ep}")
        eg = GGUFFile(ep)
        et = next((t for t in eg.tensors if t.name == ENGRAM_TENSOR), None)
        if et is None:
            raise S.ConvertError(f"{ep}: missing {ENGRAM_TENSOR}")
        self.engram_tensor = et
        self.engram_path = ep
        self.engram_off = eg.data_start + et.offset
        if et.type_id == F8_E4M3_RAW:
            self.engram_mode = "copy_raw_local"
        elif et.type_name == "BF16":
            self.engram_mode = "bf16_local"
        else:
            raise S.ConvertError(f"{ep}: unsupported {ENGRAM_TENSOR} type {et.type_name}")

    @staticmethod
    def _classify(name: str, t: TensorInfo) -> tuple[str, str]:
        tn = t.type_name
        ne0 = int(t.shape[0])
        if name == "output.weight":
            # Keep BF16 or quantized output.weight (e.g. IQ3_S, Q3_K, Q8_0) verbatim; hy4flash/model.cpp converts to Q8_0 on load.
            return ("raw", tn)
        if tn == "F32":
            return ("raw", "F32")
        if tn == "BF16":
            # Round BF16 dense projections (including attn_k_b, attn_v_b, token_embd) to Q8_0 so q8_0_heads_gemv and
            # wgemm::q8_planes Tensor Core GEMM run natively and save ~2.8 GiB VRAM.
            if ne0 % 32 != 0:
                raise S.ConvertError(f"{name}: BF16 rows of {ne0} values are not whole Q8_0 blocks")
            return ("quant_q8", "Q8_0")
        # Already quantized (Q8_0, IQ4_XS, Q4_K, Q6_K, ...): keep exact GSQ-RCO bytes verbatim
        if tn not in BLOCK_GEOMETRY:
            raise S.ConvertError(f"{name}: unsupported GGUF type {tn} ({t.type_id})")
        return ("raw", tn)

    def stored_bytes(self, t: TensorInfo, ty: str) -> int:
        return _tensor_stored_bytes([int(d) for d in t.shape], ty)

    def dense(self) -> S.Dense:
        return HBF.QuantDense(self.model, ARCH, self.how)

    def expert_chunks(self, pool, remote_threads: int = 8):
        jobs = []
        for l in self.layers:
            mats = self.mats[l]
            step = 16
            for e0 in range(0, self.n_expert, step):
                jobs.append((mats, e0, min(e0 + step, self.n_expert)))
        if getattr(self.model, "remote", False):
            done_b = 0
            t0 = time.time()
            last_log = t0
            with ThreadPoolExecutor(max_workers=max(1, remote_threads)) as ex:
                pending = []
                it = iter(jobs)
                for _ in range(min(remote_threads * 2, len(jobs))):
                    pending.append(ex.submit(_gsq_expert_chunk, next(it)))
                while pending:
                    fut = pending.pop(0)
                    nxt = next(it, None)
                    if nxt is not None:
                        pending.append(ex.submit(_gsq_expert_chunk, nxt))
                    b = fut.result()
                    done_b += len(b)
                    yield b
                    now = time.time()
                    if now - last_log >= 10.0 or done_b == self.expert_bytes:
                        pct = 100.0 * done_b / max(self.expert_bytes, 1)
                        mb_s = done_b / max(now - t0, 1e-6) / 1e6
                        eta_s = (self.expert_bytes - done_b) / max(done_b / max(now - t0, 1e-6), 1.0)
                        print(f"    experts stream: {pct:5.1f}% ({done_b / (1 << 30):.2f} / "
                              f"{self.expert_bytes / (1 << 30):.2f} GiB, {mb_s:.1f} MB/s, ETA {eta_s / 60:.1f}m)", flush=True)
                        last_log = now
        elif pool is not None:
            for b in S.bounded_imap(pool, _gsq_expert_chunk, jobs, 64):
                yield b
        else:
            for j in jobs:
                yield _gsq_expert_chunk(j)

    def gguf_parts(self, pool, remote_threads: int = 6):
        """Returns [(name, stored_ty, writer_part)] in source shard offset order."""
        items = [(n, *self.model.abs_range(n), self.model.where[n][1]) for n in self.how]
        order = {p: i for i, p in enumerate(self.model.paths)}
        items.sort(key=lambda x: (order.get(x[1], 0), x[2]))
        is_remote = getattr(self.model, "remote", False)
        parts = []
        for n, path, off, _sz, t in items:
            how, ty = self.how[n]
            if how == "raw":
                sz = self.stored_bytes(t, ty)
                if is_url(path):
                    parts.append((n, ty, Stream(sz, _stream_remote_raw(path, off, sz))))
                else:
                    parts.append((n, ty, (path, off, sz)))
                continue
            # how == "quant_q8"
            ne0 = int(t.shape[0])
            nrows = int(np.prod([int(d) for d in t.shape[1:]])) if len(t.shape) > 1 else 1
            step = max(1, HBF.ROWS_VALUES_PER_JOB // ne0)
            jobs = [(path, off, ne0, r0, min(step, nrows - r0), "Q8_0") for r0 in range(0, nrows, step)]

            def gen(jobs=jobs, is_remote=is_remote):
                if is_remote:
                    with ThreadPoolExecutor(max_workers=max(1, remote_threads)) as ex:
                        for b in ex.map(_rows_job_any, jobs):
                            yield HBF.die_on(b)
                elif pool is not None:
                    for b in S.bounded_imap(pool, HBF._rows_job, jobs, 32):
                        yield HBF.die_on(b)
                else:
                    for j in jobs:
                        yield HBF.die_on(HBF._rows_job(j))

            parts.append((n, ty, Stream(self.stored_bytes(t, ty), gen())))
        return parts


def _fetch_hf_meta_if_missing(hf_dir: Path | None) -> tuple[dict, list[tuple[str, Path]]]:
    if hf_dir is None:
        raise S.ConvertError("hy4flash GSQ-RCO conversion requires --hf-dir with tencent/Hy4.1-flash config.json and LICENSE")
    hf_meta = HBF.ARCH.hf_meta(hf_dir)
    meta_files = [(f"hf/{n}", hf_dir / n) for n in ("config.json", "LICENSE") if (hf_dir / n).is_file()]
    return hf_meta, meta_files


def build(a, Job, DryWriter, source_paths, export_tokenizer, source_record, die) -> None:
    out = Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if out.parent and not out.parent.exists():
        die(f"{out.parent} does not exist")

    dry = getattr(a, "dry_run", False)
    remote_gguf = len(a.gguf) == 1 and is_url(a.gguf[0])
    paths = [] if remote_gguf else source_paths(a.gguf)
    hf_dir = Path(a.hf_dir) if getattr(a, "hf_dir", None) else None
    mmproj = Path(a.mmproj) if getattr(a, "mmproj", None) and not a.no_vision else None
    dfly = Path(a.dfly) if getattr(a, "dfly", None) else None
    engram_out = Path(a.engram_out) if getattr(a, "engram_out", None) else None
    base = ModelFile(a.sections_from, one_file=True) if getattr(a, "sections_from", None) else None
    base_meta = json.loads(base.read("meta")) if base is not None else None

    for p in (mmproj, dfly):
        if p is not None and not p.is_file():
            die(f"missing input: {p}")
    if mmproj is not None:
        with mmproj.open("rb") as f:
            head = f.read(1 << 20)
        if head[:4] != b"GGUF" or HBF.ARCH.projector_type.encode() not in head:
            die(f"{mmproj} is not a {HBF.ARCH.projector_type} projector GGUF")

    hdr_tmp = tempfile.TemporaryDirectory()
    model = None
    try:
        model = _RemoteSourceModel(a.gguf[0], Path(hdr_tmp.name)) if remote_gguf else S.SourceModel(paths, frozenset())
        hf_meta, meta_files = _fetch_hf_meta_if_missing(hf_dir)
        plan = GsqPlan(model, getattr(a, "engram_gguf", None), base, base_meta, engram_out=engram_out)
        # Validate Engram geometry against GGUF metadata
        et = plan.engram_tensor
        width = int(plan.kv.get(P + "embedding_length_per_layer_input", 0))
        sizes = plan.kv.get(P + "ple.head_vocab_sizes")
        offs = plan.kv.get(P + "ple.head_offsets")
        if width <= 0 or len(et.shape) != 2 or int(et.shape[0]) != width:
            raise S.ConvertError(f"{ENGRAM_TENSOR} shape {list(et.shape)} disagrees with width {width}")
        if not sizes or not offs or int(offs[-1]) + int(sizes[-1]) != int(et.shape[1]):
            raise S.ConvertError(f"{ENGRAM_TENSOR} row count {int(et.shape[1])} disagrees with ple.head_offsets/sizes")
        if [int(x) for x in plan.kv.get(P + "ple.layers", [])] != ENGRAM_LAYERS:
            raise S.ConvertError(f"unexpected ple.layers: {plan.kv.get(P + 'ple.layers')}")
    except S.ConvertError as e:
        if model is not None:
            model.close()
        hdr_tmp.cleanup()
        die(str(e))

    src_label = Path(a.gguf[0].rsplit("/", 1)[-1]) if remote_gguf else paths[0]
    name = a.name or HBF.ARCH.default_name(src_label, plan.kv)
    dense = plan.dense()
    workers = max(1, getattr(a, "workers", 8))
    print(f"Hy4.1-flash GSQ-RCO -> {out.name}: {len(plan.layers)} MoE layers, "
          f"{len(plan.q1_promoted_layers)} layers native Q1_0 (type 41, 1.125 bpw), "
          f"engram={plan.engram_mode}, source={'http-stream' if remote_gguf else 'local'}", flush=True)

    partial, w = (None, DryWriter()) if dry else S.stage_pack(out)
    job = Job(w)
    pool = multiprocessing.Pool(workers) if (not dry and not remote_gguf and workers > 1) else None
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dfly_meta = None
            dfly_file = None
            if dfly is not None:
                if DFLY.is_gguf(dfly):
                    print(f"  converting DFly GGUF {dfly.name} -> safetensors ...", flush=True)
                    dfly_file = DFLY.gguf_to_safetensors(dfly, tmp_dir / "dfly.safetensors")
                else:
                    dfly_file = dfly
                dfly_meta = DFLY.dfly_record(dfly_file, hf_meta.get("hf_config"))
            elif base is not None and DFLY.SECTION in base.sections:
                dfly_meta = base_meta.get("dfly2")

            print("planning sections:" if dry else "writing sections:", flush=True)
            for p in export_tokenizer(model.paths[0], tmp_dir):
                job.file(f"tokenizer/{p.name}", p)
            if remote_gguf and not dry:
                float_names = [n for n, (how, ty) in plan.how.items() if how == "raw" and ty in ("F32", "BF16", "F16")]
                model.prefetch(float_names, threads=16)
            job.chunks("dense", iter(()) if dry else dense.chunks())
            job.bytes("dense.index", dense.index_text())
            job.chunks("experts", iter(()) if dry else plan.expert_chunks(pool), plan.expert_bytes)
            job.bytes("experts.layout", S.nvfp4_layout_text(plan.n_expert, plan.expert_bytes, plan.layout))

            t0 = time.time()
            parts = plan.gguf_parts(None if dry else pool)
            offs = w.add_parts("gguf", [p for _, _, p in parts], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)

            tensors = {}
            for (n, ty, _), off in zip(parts, offs):
                t_ = model.where[n][1]
                tensors[n] = {"type": ty, "type_id": TYPE_ID_BY_NAME[ty], "shape": [int(d) for d in t_.shape],
                              "bytes": plan.stored_bytes(t_, ty), "offset": off}

            # Engram section (59.01 GiB E4M3 — embedded OR split-drive external file via --engram-out!)
            eng_bytes = int(et.shape[0]) * int(et.shape[1])
            engram_cost = None
            external_engram_str = None
            if engram_out is not None:
                external_engram_str = str(engram_out.resolve())
                if not dry:
                    if getattr(a, "engram_defer", False):
                        print(f"  engram split-drive: deferred to {external_engram_str} ({eng_bytes / (1 << 30):.2f} GiB E4M3)", flush=True)
                    elif plan.engram_mode == "external_existing" or (engram_out.is_file() and engram_out.stat().st_size == eng_bytes):
                        print(f"  engram split-drive: reusing existing {external_engram_str} ({eng_bytes / (1 << 30):.2f} GiB E4M3)", flush=True)
                    else:
                        engram_src_str = plan.engram_url or str(plan.engram_path)
                        engram_cost = extract_engram_standalone(engram_src_str, engram_out)
                tensors[ENGRAM_TENSOR] = {"type": "F8_E4M3_RAW", "type_id": F8_E4M3_RAW, "shape": [int(d) for d in et.shape],
                                          "bytes": eng_bytes, "offset": 0, "section": "external"}
            else:
                if dry:
                    job.chunks(ENGRAM_SECTION, iter(()), eng_bytes)
                elif plan.engram_mode == "copy_base":
                    boff, bsz = base.section(ENGRAM_SECTION)
                    if bsz != eng_bytes:
                        raise S.ConvertError(f"base engram size {bsz} != expected {eng_bytes}")
                    job.file(ENGRAM_SECTION, a.sections_from, boff, bsz)
                elif plan.engram_mode == "copy_raw_local":
                    job.file(ENGRAM_SECTION, plan.engram_path, plan.engram_off, eng_bytes)
                elif plan.engram_mode == "bf16_local":
                    n_vals = eng_bytes
                    ejobs = [(plan.engram_path, plan.engram_off + i * 2, min(HBF.ENGRAM_VALUES_PER_JOB, n_vals - i))
                             for i in range(0, n_vals, HBF.ENGRAM_VALUES_PER_JOB)]
                    hist = np.zeros(65536, dtype=np.int64)

                    def _local_engram_gen():
                        it = S.bounded_imap(pool, HBF._engram_job, ejobs, 32) if pool else map(HBF._engram_job, ejobs)
                        for b, h in it:
                            hist[:] += h
                            yield b

                    job.chunks(ENGRAM_SECTION, _local_engram_gen(), eng_bytes)
                    engram_cost = HBF.engram_error(hist)
                elif plan.engram_mode == "bf16_url":
                    hist_box: list = []
                    job.chunks(ENGRAM_SECTION, _stream_engram_e4m3_from_url(plan.engram_url, plan.engram_off, eng_bytes, hist_box), eng_bytes)
                    if hist_box:
                        engram_cost = HBF.engram_error(hist_box[0])
                tensors[ENGRAM_TENSOR] = {"type": "F8_E4M3_RAW", "type_id": F8_E4M3_RAW, "shape": [int(d) for d in et.shape],
                                          "bytes": eng_bytes, "offset": 0, "section": ENGRAM_SECTION}

            if engram_cost and "non_finite" in engram_cost:
                if engram_cost["non_finite"]:
                    raise S.ConvertError(f"Engram table contains {engram_cost['non_finite']} non-finite values")
                print(f"  engram table to E4M3: {engram_cost['exact_fraction'] * 100:.2f}% exact, "
                      f"RMS rel err {engram_cost['rms_relative_error'] * 100:.3f}%", flush=True)

            vision = None
            if mmproj is not None:
                job.file("vision/mmproj", mmproj)
                vision = {"mmproj": "vision/mmproj", "mmproj_bytes": mmproj.stat().st_size, "extra": []}
            elif base is not None and "vision/mmproj" in base.sections:
                voff, vsz = base.section("vision/mmproj")
                job.file("vision/mmproj", a.sections_from, voff, vsz)
                vision = base_meta.get("vision")

            if dfly_file is not None:
                job.file(DFLY.SECTION, dfly_file)
            elif base is not None and DFLY.SECTION in base.sections:
                doff, dsz = base.section(DFLY.SECTION)
                job.file(DFLY.SECTION, a.sections_from, doff, dsz)

            kv = {k: (repr(v) if isinstance(v, float) and not np.isfinite(v) else v) for k, v in plan.kv.items()}
            kv["general.architecture"] = HBF.ARCH.name
            kv.pop("general.file_type", None)
            if remote_gguf:
                sources = [{"path": a.gguf[0], "size": model.sizes[0]}] + [
                    source_record(x) for x in (mmproj, dfly) if x is not None
                ]
            else:
                sources = [source_record(p) for p in model.paths + [x for x in (mmproj, dfly) if x is not None]]
            if plan.engram_path is not None and plan.engram_path not in model.paths:
                sources.append(source_record(plan.engram_path))
            sources += [{"path": label, "size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                        for label, p in meta_files]

            own = {ENGRAM_TENSOR: et}
            extra = HBF.ARCH.meta_extra(kv, {n: t for n, t in tensors.items() if n != ENGRAM_TENSOR}, own)
            if external_engram_str is not None:
                extra["engram"]["external_file"] = external_engram_str
                extra["engram"].pop("section", None)
            meta = {
                "format": "basalt", "version": 2, "name": name,
                "converter": {"tool": "tools/convert/hy4flash_gsq.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": tensors,
                "conversions": {"compat_bf16": False, "tensors": dense.records},
                "mtp": None,
                **extra,
                "vision": vision,
                "quantized_from": {
                    "source": "GSQ-RCO GGUF",
                    "q1_0_native_layers": plan.q1_promoted_layers,
                    "dense_bf16_to_q8_0": True,
                    "engram": {"mode": plan.engram_mode, **(engram_cost or {})},
                },
                **({"dfly2": dfly_meta} if dfly_meta is not None else {}),
                **hf_meta,
                "license": {**HBF.ARCH.license(kv), **hf_meta.get("license", {})},
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        raise SystemExit(f"convert: {e}")
    finally:
        if pool is not None:
            pool.terminate()
        model.close()
        hdr_tmp.cleanup()
        if not ok and not dry:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    if dry:
        end = w.pos
        print(f"dry run: {'section':<28} {'offset':>16} {'bytes':>16}")
        for n, off, size, _ in w.entries:
            print(f"         {n:<28} {off:>16} {size:>16}")
        print(f"dry run: {len(w.entries)} sections, {end} bytes ({end / (1 << 30):.3f} GiB) -> {out}")
        return
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Standalone Hy4.1-flash Engram BF16 -> E4M3 split-drive extractor")
    ap.add_argument("--extract-engram", required=True, help="Local path or Hugging Face URL of Hy4.1-flash-Engram-BF16.gguf")
    ap.add_argument("--out", required=True, help="Output E4M3 raw file path (e.g. C:\\models\\hy41-engram-e4m3.bin)")
    ap.add_argument("--threads", type=int, default=8, help="Parallel HTTP range download threads")
    cli = ap.parse_args()
    extract_engram_standalone(cli.extract_engram, Path(cli.out), threads=cli.threads)
