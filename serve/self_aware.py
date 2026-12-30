"""Built-in Nest-LLM runtime self-awareness system prompt & local system prompt loader.

Gives locally served models accurate, static, KV-cache-safe awareness of:
  - Their exact served model alias and weight pack name
  - The real host hardware they run on (OS, GPU(s) + VRAM, system RAM)
  - Their runtime capabilities (max context, KV format, concurrency slots, text/image/video modalities)
  - How to cleanly yield the GPU to another local task and automatically reload/wake on the next turn
    using Nest-LLM's real HTTP control endpoints (OS-accurate for Windows and Linux).

Enabled by default for real engines (disabled automatically on MockEngine unless `NEST_SELF_AWARE=1`).
Disable for strict benchmark harnesses via `NEST_SELF_AWARE=0` (or `off`/`false`/`no`).
Custom overrides via `NEST_SYSTEM_PROMPT` / `NEST_SYSTEM_PROMPT_FILE` (or legacy `BASALT_SYSTEM_PROMPT*`)
remain supported and expand `{model}`, `{pack}`, `{pid}`, `{api_url}`, `{ctrl_url}`, `{gpu}`, `{ram}`,
`{ctx}`, `{modalities}`, and `{os}`.
"""
from __future__ import annotations

import ctypes
import os
import platform
import sys
from pathlib import Path

from serve.engine import suspend as engine_suspend

_ENV_OFF = frozenset({"0", "false", "off", "no", "disable", "disabled"})
_ENV_ON = frozenset({"1", "true", "on", "yes", "enable", "enabled"})

_PROMPT_FILE_CACHE: tuple[str, int, int, str] | None = None
_HOST_RAM_CACHE: str | None = None
_GPU_DESC_CACHE: dict[tuple[int, ...], str] = {}
_OS_DESC_CACHE: str | None = None


def self_aware_enabled(svc) -> bool:
    """Return True when Nest-LLM's built-in runtime self-awareness block should be injected."""
    raw = os.environ.get("NEST_SELF_AWARE")
    if raw is None:
        raw = os.environ.get("BASALT_SELF_AWARE")
    if raw is not None and raw.strip():
        v = raw.strip().lower()
        if v in _ENV_OFF:
            return False
        if v in _ENV_ON:
            return True
    # Avoid perturbing mock-engine unit tests unless explicitly opted in.
    eng = getattr(svc, "engine", None)
    if eng is not None and (getattr(eng, "mock", False) or type(eng).__name__ == "MockEngine"):
        return False
    return True


def _os_description() -> str:
    global _OS_DESC_CACHE
    if _OS_DESC_CACHE is not None:
        return _OS_DESC_CACHE
    try:
        sys_name = platform.system()
        if sys_name == "Windows":
            rel = platform.release()
            ver = platform.version()
            build = int(ver.split(".")[-1]) if ver and ver.split(".")[-1].isdigit() else 0
            if rel == "10" and build >= 22000:
                rel = "11"
            _OS_DESC_CACHE = f"Windows {rel}".strip()
        elif sys_name == "Linux":
            _OS_DESC_CACHE = "Linux"
        elif sys_name == "Darwin":
            _OS_DESC_CACHE = "macOS"
        else:
            _OS_DESC_CACHE = sys_name or sys.platform
    except Exception:
        _OS_DESC_CACHE = sys.platform
    return _OS_DESC_CACHE


def _total_ram_gib() -> float | None:
    """Static physical host RAM in GiB (queried once; never dynamic free RAM so KV cache stays intact)."""
    if sys.platform == "win32":
        try:
            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MemStatusEx()
            ms.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return ms.ullTotalPhys / float(1 << 30)
        except Exception:
            pass
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kib = int(line.split()[1])
                    return kib / float(1 << 20)
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().total / float(1 << 30)
    except Exception:
        return None


def _ram_description() -> str:
    global _HOST_RAM_CACHE
    if _HOST_RAM_CACHE is None:
        gib = _total_ram_gib()
        _HOST_RAM_CACHE = f"{gib:.0f} GiB RAM" if gib and gib > 0 else "local host RAM"
    return _HOST_RAM_CACHE


def _gpu_description(gpu_indices: tuple[int, ...]) -> str:
    if gpu_indices in _GPU_DESC_CACHE:
        return _GPU_DESC_CACHE[gpu_indices]
    names: list[str] = []
    try:
        from serve.util.telemetry import _Nvml
        for idx in gpu_indices:
            nv = _Nvml(idx)
            if not nv.ok():
                continue
            name_buf = ctypes.create_string_buffer(128)
            gname = f"GPU {idx}"
            get_name = getattr(nv.lib, "nvmlDeviceGetName", None)
            if get_name is not None and get_name(nv.dev, name_buf, len(name_buf)) == 0:
                decoded = name_buf.value.decode("utf-8", errors="replace").strip()
                if decoded:
                    gname = decoded
            m = nv.Mem()
            get_mem = getattr(nv.lib, "nvmlDeviceGetMemoryInfo", None)
            if get_mem is not None and get_mem(nv.dev, ctypes.byref(m)) == 0 and m.total > 0:
                vram_gib = m.total / float(1 << 30)
                names.append(f"{gname} ({vram_gib:.1f} GiB VRAM)")
            else:
                names.append(gname)
    except Exception:
        names = []
    desc = ", ".join(names) if names else (f"GPU {','.join(map(str, gpu_indices))}" if gpu_indices else "local GPU")
    _GPU_DESC_CACHE[gpu_indices] = desc
    return desc


def _runtime_facts(svc) -> dict[str, str]:
    model = (
        getattr(svc, "model", None)
        or getattr(svc, "name", None)
        or getattr(getattr(svc, "engine", None), "model_name", None)
        or "local-nest-llm"
    )
    model_path = getattr(getattr(svc, "engine", None), "model_path", None)
    pack_file = ""
    if isinstance(model_path, str) and model_path.strip():
        pack_file = model_path.replace("\\", "/").rsplit("/", 1)[-1]

    eng = getattr(svc, "engine", None)
    n_ctx = int(
        (getattr(eng, "max_context", 0) or 0)
        or (getattr(eng, "known_ctx", 0) or 0)
        or (getattr(eng, "configured_ctx", 0) or 0)
    )
    card = getattr(svc, "card", None) or {}
    kv = str(card.get("kv") or "").strip()
    slots = int(card.get("slots") or getattr(eng, "batch", 0) or 1)

    gpu_raw = getattr(svc, "gpu_indices", None)
    if gpu_raw:
        gpu_indices = tuple(int(i) for i in gpu_raw)
    else:
        gpu_indices = (int(getattr(svc, "gpu_index", 0) or 0),)

    vision_on = getattr(svc, "vision", None) is not None
    video_fn = getattr(svc, "video_on", None)
    try:
        video_on = bool(video_fn()) if callable(video_fn) else bool(card.get("video"))
    except Exception:
        video_on = bool(card.get("video"))
    mods = ["text"]
    if vision_on:
        mods.append("image")
        if video_on:
            mods.append("video")

    api_url = (getattr(svc, "api_base_url", None) or "http://127.0.0.1:8080").rstrip("/")
    ctrl_url = (getattr(svc, "control_base_url", None) or api_url).rstrip("/")
    has_key = bool(getattr(svc, "api_key", ""))

    return {
        "model": str(model),
        "pack": pack_file,
        "os": _os_description(),
        "gpu": _gpu_description(gpu_indices),
        "ram": _ram_description(),
        "ctx": f"{n_ctx:,}" if n_ctx > 0 else "unknown",
        "kv": kv,
        "slots": str(max(1, slots)),
        "modalities": ", ".join(mods),
        "api_url": api_url,
        "ctrl_url": ctrl_url,
        "has_key": "1" if has_key else "0",
        "suspend": "1" if engine_suspend.available() else "0",
        "pid": str(os.getpid()),
    }


def _build_default_notice(facts: dict[str, str]) -> str:
    pack_note = (
        f" (pack `{facts['pack']}`)"
        if facts["pack"] and facts["pack"] != facts["model"]
        else ""
    )
    kv_part = f", KV `{facts['kv']}`" if facts["kv"] else ""
    slots_n = int(facts["slots"])
    slots_part = f", {slots_n} concurrent slot{'s' if slots_n != 1 else ''}"

    ctrl = facts["ctrl_url"]
    api = facts["api_url"]
    auth_note = " Include `Authorization: Bearer <API_KEY>` when auth is enabled." if facts["has_key"] == "1" else ""

    yield_lines = []
    if facts["suspend"] == "1":
        yield_lines.append(
            f"- Fast sleep to RAM (keeps KV/experts, auto-wakes next turn): "
            f"`POST {ctrl}/sleep` `{{\"model\":\"{facts['model']}\"}}` (or `{{}}` until `POST {ctrl}/wake` `{{}}`)."
        )
    yield_lines.append(
        f"- Unload GPU (`0 MiB` VRAM; auto-reloads next turn or `POST {ctrl}/v1/load` `{{}}`): "
        f"`POST {ctrl}/v1/unload` `{{}}`."
    )
    yield_lines.append(
        f"- Partial VRAM yield: `POST {ctrl}/v1/vram` `{{\"reserve_mib\":<MiB>|null}}` | Status: `GET {api}/v1/models`."
    )

    return (
        "[Nest-LLM Local Runtime]\n"
        f"You are `{facts['model']}`{pack_note}, running locally via Nest-LLM at `{api}` (not a cloud API). "
        f"Host: {facts['os']} | {facts['gpu']} | {facts['ram']} | ctx {facts['ctx']}{kv_part}{slots_part} | "
        f"modalities: {facts['modalities']}.\n"
        "Your weights share this GPU/RAM. To free the GPU for a heavy local job, call these inside a tool call "
        "between turns (with `Content-Type: application/json`; `409` if busy — NEVER kill the Nest-LLM server process):\n"
        + "\n".join(yield_lines)
        + auth_note
    )


def _load_custom_prompt_text() -> str:
    global _PROMPT_FILE_CACHE
    path = (
        os.environ.get("NEST_SYSTEM_PROMPT_FILE")
        or os.environ.get("BASALT_SYSTEM_PROMPT_FILE")
        or ""
    ).strip()
    if path:
        try:
            st = os.stat(path)
            if _PROMPT_FILE_CACHE and _PROMPT_FILE_CACHE[:3] == (path, st.st_mtime_ns, st.st_size):
                return _PROMPT_FILE_CACHE[3]
            text = Path(path).read_text(encoding="utf-8", errors="replace").strip()
            _PROMPT_FILE_CACHE = (path, st.st_mtime_ns, st.st_size, text)
            return text
        except OSError:
            pass
    return (
        os.environ.get("NEST_SYSTEM_PROMPT")
        or os.environ.get("BASALT_SYSTEM_PROMPT")
        or ""
    ).strip()


def _expand_placeholders(text: str, facts: dict[str, str]) -> str:
    out = text
    for key, val in facts.items():
        out = out.replace("{" + key + "}", val)
    return out


def build_local_system_prompt(svc) -> str:
    """Build the deterministic, static local-runtime system prompt for `svc` (empty if disabled & no custom prompt)."""
    auto_on = self_aware_enabled(svc)
    custom = _load_custom_prompt_text()
    if not auto_on and not custom:
        return ""

    facts = _runtime_facts(svc)
    parts: list[str] = []

    if auto_on:
        cache_key = (
            facts["model"], facts["pack"], facts["os"], facts["gpu"], facts["ram"],
            facts["ctx"], facts["kv"], facts["slots"], facts["modalities"],
            facts["api_url"], facts["ctrl_url"], facts["has_key"], facts["suspend"],
        )
        cached = getattr(svc, "_nest_self_aware_cache", None)
        if cached is not None and cached[0] == cache_key:
            parts.append(cached[1])
        else:
            rendered = _build_default_notice(facts)
            try:
                svc._nest_self_aware_cache = (cache_key, rendered)
            except Exception:
                pass
            parts.append(rendered)

    if custom:
        parts.append(_expand_placeholders(custom, facts))

    return "\n\n".join(p for p in parts if p)


def inject_local_system_prompt(messages, svc):
    """Attach the Nest-LLM local-runtime notice once per request without mutating caller lists/dicts."""
    extra = build_local_system_prompt(svc)
    if not extra or not isinstance(messages, list) or not messages:
        return messages
    marker = extra.splitlines()[0].strip()
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer"):
            continue
        c = m.get("content")
        if isinstance(c, str) and (extra in c or (marker and marker in c)):
            return messages
        if isinstance(c, list):
            joined = "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict))
            if extra in joined or (marker and marker in joined):
                return messages
    out = list(messages)
    if out and isinstance(out[0], dict) and out[0].get("role") in ("system", "developer"):
        first = dict(out[0])
        c = first.get("content")
        if isinstance(c, str):
            first["content"] = f"{c}\n\n{extra}" if c.strip() else extra
        elif isinstance(c, list):
            first["content"] = [*c, {"type": "text", "text": f"\n\n{extra}"}]
        else:
            first["content"] = extra
        out[0] = first
        return out
    return [{"role": "system", "content": extra}, *out]
