#!/usr/bin/env python3
"""Extract the 59.01 GiB F8_E4M3 Engram table for Hy4.1-flash onto a fast NVMe drive.

Streams ONLY the `engram` section (63,360,574,464 bytes) via parallel HTTP Range from
`florian862-art/Hy4.1-flash-STQ-Basalt` — no 131 GB full pack download required.

Usage:
    python extract_engram.py --out C:/models/hy41-engram-e4m3.bin
    python extract_engram.py --out /mnt/nvme/hy41-engram-e4m3.bin --workers 12
"""
from __future__ import annotations

import argparse
import concurrent.futures
import struct
import time
import urllib.request
from pathlib import Path

SOURCE_URL = (
    "https://huggingface.co/florian862-art/Hy4.1-flash-STQ-Basalt/resolve/main/"
    "Hy4.1-Flash-STQ-3.000bpw-exp.basalt"
)
HEADER_BYTES = 1 << 20
HEADER = struct.Struct("<8sIIQ32sQ")
ENTRY = struct.Struct("<64sQQ32sI12s")
CHUNK = 16 << 20


def http_range(url: str, start: int, length: int, retries: int = 8) -> bytes:
    end = start + length - 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "nest-engram-fetch/1.0"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != length:
                raise IOError(f"short range read: {len(data)} != {length}")
            return data
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(min(2.0 * (attempt + 1), 15.0))
    raise RuntimeError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract 59.01 GiB Hy4.1-flash E4M3 Engram table via HTTP Range")
    ap.add_argument("--out", type=Path, required=True, help="Destination path (put on fast Gen4/Gen5 NVMe SSD)")
    ap.add_argument("--url", type=str, default=SOURCE_URL)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    hdr = http_range(args.url, 0, HEADER_BYTES)
    magic, _ver, nsec, _fb, *_ = HEADER.unpack_from(hdr, 0)
    assert magic == b"BASALT\0\0", f"bad magic: {magic!r}"
    engram_off = engram_sz = 0
    for i in range(nsec):
        raw_name, off, sz, *_ = ENTRY.unpack_from(hdr, HEADER.size + i * ENTRY.size)
        if raw_name.split(b"\0", 1)[0].decode() == "engram":
            engram_off, engram_sz = off, sz
            break
    if not engram_sz:
        raise SystemExit("engram section not found in remote .basalt header")

    if args.out.exists() and args.out.stat().st_size == engram_sz:
        print(f"Already exists with exact size ({engram_sz/(1<<30):.2f} GiB): {args.out}")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".bin.tmp")
    resume = tmp.stat().st_size if tmp.exists() else 0
    resume = (resume // CHUNK) * CHUNK
    print(f"Streaming Engram ({engram_sz/(1<<30):.2f} GiB, resume={resume/(1<<30):.2f} GiB) -> {args.out}", flush=True)

    chunks = []
    pos = resume
    while pos < engram_sz:
        sz = min(CHUNK, engram_sz - pos)
        chunks.append((engram_off + pos, sz))
        pos += sz

    t0 = time.time()
    done = resume
    last_log = t0
    mode = "r+b" if resume > 0 else "wb"
    with open(tmp, mode) as f, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        f.seek(resume)
        f.truncate(resume)
        futs: list[concurrent.futures.Future[bytes] | None] = []
        nxt = 0
        prefetch = args.workers * 2
        while nxt < min(prefetch, len(chunks)):
            futs.append(ex.submit(http_range, args.url, chunks[nxt][0], chunks[nxt][1]))
            nxt += 1
        idx = 0
        while idx < len(chunks):
            fut = futs[idx]
            assert fut is not None
            data = fut.result()
            futs[idx] = None
            if nxt < len(chunks):
                futs.append(ex.submit(http_range, args.url, chunks[nxt][0], chunks[nxt][1]))
                nxt += 1
            f.write(data)
            done += len(data)
            now = time.time()
            if now - last_log >= 5.0 or done == engram_sz:
                mb_s = ((done - resume) / 1e6) / max(1e-3, now - t0)
                eta = (engram_sz - done) / max(1.0, (done - resume) / max(1e-3, now - t0))
                print(f"  {100.0*done/engram_sz:5.1f}% ({done/(1<<30):.2f}/{engram_sz/(1<<30):.2f} GiB, {mb_s:.1f} MB/s, ETA {eta/60:.1f}m)", flush=True)
                last_log = now
            idx += 1

    if args.out.exists():
        args.out.unlink()
    tmp.rename(args.out)
    print(f"DONE -> {args.out} ({engram_sz/(1<<30):.2f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
