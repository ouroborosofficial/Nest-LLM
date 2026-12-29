"""--dfly FILE --into PACK.basalt: the DFly2 drafter joins a hy4flash pack as the `dfly` section.

FILE holds the drafter's BF16 tensors (`model.dfly_layers.*`, 87 for DFly2 or 91 for DFly2.1) in the last shard of
Hy4-flash or Hy4.1-flash, or an extracted side file. It is stored whole; meta.dfly2 records where each tensor
lies (offsets from the start of the section), the drafter's settings and the shapes the engine checks. With
--hf-dir the matching BF16 shard's config supplies DFly2.1's head settings (DFly2 has none: the pack's own config
describes it). The target's meta.hf_config stays intact.
Like --dspark: no other section moves, and --roll-back restores the pack bit for bit.
"""
from __future__ import annotations

import json
import math
import struct
import tempfile
from pathlib import Path

import numpy as np

PREFIX = "model.dfly_layers."
SECTION = "dfly"
GGUF_MAGIC = b"GGUF"

_DFLY_GGUF_LAYER_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_q_a.weight": "self_attn.q_a_proj.weight",
    "attn_q_a_norm.weight": "self_attn.q_a_layernorm.weight",
    "attn_q_b.weight": "self_attn.q_b_proj.weight",
    "attn_kv_a_mqa.weight": "self_attn.kv_a_proj_with_mqa.weight",
    "attn_kv_a_norm.weight": "self_attn.kv_a_layernorm.weight",
    "attn_gate.weight": "self_attn.linear_gate.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "post_attention_norm.weight": "self_attn.post_proj_norm.weight",
    "attn_sinks.weight": "self_attn.learnable_sink_param",
}

_DFLY_GGUF_GLOBAL_MAP = {
    "output_norm.weight": "final_norm.weight",
    "dfly_fusion_eh.weight": "mtp_fusion.eh_proj.weight",
    "dfly_fusion_enorm.weight": "mtp_fusion.enorm.weight",
    "dfly_fusion_hnorm.weight": "mtp_fusion.hnorm.weight",
    "dfly_fusion_gate.weight": "mtp_fusion.gate",
    "dfly_fusion_gate1.weight": "mtp_fusion.gate1",
    "dfly_fusion_gate2.weight": "mtp_fusion.gate2",
    "dfly_confidence.weight": "confidence_head.proj.weight",
    "dfly_confidence.bias": "confidence_head.proj.bias",
    "dfly_correction_scale.weight": "logit_correction.slot_scale",
    "dfly_correction_out.weight": "logit_correction.out_proj.weight",
}


def is_gguf(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(4) == GGUF_MAGIC


def _f32_to_bf16_bytes(raw: bytes) -> bytes:
    """IEEE-754 round-to-nearest-even F32 -> BF16."""
    u = np.frombuffer(raw, dtype="<u4")
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + bias) >> np.uint32(16)).astype("<u2").tobytes()


def gguf_to_safetensors(src: Path, dst: Path) -> Path:
    """Convert a standalone DFly2/DFly2.1 BF16 GGUF (general.architecture=hy_v4_next_dfly) into the exact BF16
    safetensors layout (model.dfly_layers.*) that dfly_record() and src/models/hy4flash/dfly.cpp expect."""
    from gguf_reader import GGUFFile

    g = GGUFFile(src)
    arch = g.metadata.get("general.architecture")
    if arch != "hy_v4_next_dfly":
        die(f"{src}: GGUF architecture is {arch!r}, expected 'hy_v4_next_dfly'")
    logit = bool(g.metadata.get("hy_v4_next_dfly.logit_correction_rank")) or \
        g.metadata.get("hy_v4_next_dfly.mtp_fusion") == "fuse012"
    corr_prefix = "logit_correction." if logit else "hidden_correction."
    corr_map = {
        "dfly_correction_gate.weight": corr_prefix + "gate_proj.weight",
        "dfly_correction_up.weight": corr_prefix + "up_proj.weight",
        "dfly_correction_down.weight": corr_prefix + "down_proj.weight",
        "dfly_correction_hnorm.weight": corr_prefix + "hidden_norm.weight",
        "dfly_correction_enorm.weight": corr_prefix + "embed_norm.weight",
    }
    by_name = {t.name: t for t in g.tensors}
    layers = int(g.metadata.get("hy_v4_next_dfly.block_count") or 0)
    if layers <= 0:
        die(f"{src}: missing hy_v4_next_dfly.block_count")

    def read_bf16(t) -> bytes:
        nb = t.expected_bytes()
        if nb is None:
            die(f"{src}: {t.name} has unsupported type {t.type_name}")
        with src.open("rb") as fh:
            fh.seek(g.data_start + t.offset)
            raw = fh.read(nb)
        if len(raw) != nb:
            die(f"{src}: short read for {t.name}")
        if t.type_name == "BF16":
            return raw
        if t.type_name == "F32":
            return _f32_to_bf16_bytes(raw)
        die(f"{src}: {t.name} is {t.type_name}; DFly GGUF must carry BF16/F32 tensors (use dfly-Hy4.1-flash-BF16.gguf)")

    out_tensors: list[tuple[str, list[int], bytes]] = []
    for i in range(layers):
        for g_suf, st_suf in _DFLY_GGUF_LAYER_MAP.items():
            gname = f"blk.{i}.{g_suf}"
            if gname not in by_name:
                die(f"{src}: missing {gname}")
            t = by_name[gname]
            # GGUF shape is innermost-first [in, out]; safetensors/PyTorch is [out, in]
            shape = list(reversed([int(d) for d in t.shape]))
            out_tensors.append((f"{PREFIX}{i}.{st_suf}", shape, read_bf16(t)))
        # Merge GGUF split attn_k_b [192, 512, H] + attn_v_b [512, 256, H] -> self_attn.kv_b_proj.weight [H*448, 512]
        tk = by_name.get(f"blk.{i}.attn_k_b.weight")
        tv = by_name.get(f"blk.{i}.attn_v_b.weight")
        if tk is None or tv is None:
            die(f"{src}: layer {i} lacks attn_k_b.weight or attn_v_b.weight")
        k_dims = [int(d) for d in tk.shape]  # [192, 512, H]
        v_dims = [int(d) for d in tv.shape]  # [512, 256, H]
        if len(k_dims) != 3 or len(v_dims) != 3 or k_dims[0] != 192 or k_dims[1] != 512 or \
                v_dims[0] != 512 or v_dims[1] != 256 or k_dims[2] != v_dims[2]:
            die(f"{src}: layer {i} unexpected attn_k_b {k_dims} / attn_v_b {v_dims}")
        heads = k_dims[2]
        k_arr = np.frombuffer(read_bf16(tk), dtype="<u2").reshape(heads, 512, 192).transpose(0, 2, 1)
        v_arr = np.frombuffer(read_bf16(tv), dtype="<u2").reshape(heads, 256, 512)
        kv_b = np.ascontiguousarray(np.concatenate([k_arr, v_arr], axis=1)).reshape(heads * 448, 512)
        out_tensors.append((f"{PREFIX}{i}.self_attn.kv_b_proj.weight", [heads * 448, 512], kv_b.tobytes()))

    for gname, st_name in {**_DFLY_GGUF_GLOBAL_MAP, **corr_map}.items():
        if gname not in by_name:
            if not logit and gname in ("dfly_fusion_gate1.weight", "dfly_fusion_gate2.weight",
                                       "dfly_correction_scale.weight", "dfly_correction_out.weight"):
                continue
            die(f"{src}: missing {gname}")
        t = by_name[gname]
        shape = list(reversed([int(d) for d in t.shape]))
        out_tensors.append((f"{PREFIX}{st_name}", shape, read_bf16(t)))

    header = {}
    off = 0
    for name, shape, data in out_tensors:
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    head_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(head_bytes)) % 8
    head_bytes += b" " * pad
    with dst.open("wb") as out:
        out.write(struct.pack("<Q", len(head_bytes)))
        out.write(head_bytes)
        for _, _, data in out_tensors:
            out.write(data)
    return dst


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def read_header(path: Path) -> tuple[dict, int]:
    """The safetensors header (without __metadata__) and the file offset where the tensor data starts."""
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            die(f"{path}: not a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n > 64 << 20 or 8 + n > size:
            die(f"{path}: truncated or not a safetensors file")
        try:
            head = json.loads(f.read(n))
        except ValueError:
            die(f"{path}: not a safetensors file")
    if not isinstance(head, dict):
        die(f"{path}: not a safetensors file")
    head.pop("__metadata__", None)
    end = 0
    for k, v in head.items():
        if not isinstance(v, dict) or "data_offsets" not in v or len(v["data_offsets"]) != 2:
            die(f"{path}: {k} has a bad safetensors header entry")
        lo, hi = v["data_offsets"]
        if not isinstance(lo, int) or not isinstance(hi, int) or not 0 <= lo <= hi:
            die(f"{path}: {k} has bad data offsets {lo}..{hi}")
        end = max(end, hi)
    if 8 + n + end > size:
        die(f"{path}: truncated, its header covers {8 + n + end} bytes but the file has {size}")
    return head, 8 + n


def wanted(layers: int, logit: bool = False) -> set[str]:
    """The drafter's tensor names, without the model.dfly_layers. prefix."""
    names = {f"{i}.{s}" for i in range(layers) for s in (
        "input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
        "mlp.down_proj.weight", "self_attn.q_a_proj.weight", "self_attn.q_a_layernorm.weight", "self_attn.q_b_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_a_layernorm.weight", "self_attn.kv_b_proj.weight",
        "self_attn.linear_gate.weight", "self_attn.o_proj.weight", "self_attn.post_proj_norm.weight",
        "self_attn.learnable_sink_param")}
    names |= {"final_norm.weight", "mtp_fusion.eh_proj.weight", "mtp_fusion.enorm.weight", "mtp_fusion.hnorm.weight",
              "mtp_fusion.gate", "confidence_head.proj.weight", "confidence_head.proj.bias"}
    prefix = "logit_correction." if logit else "hidden_correction."
    names.update(prefix + key + ".weight" for key in ("gate_proj", "up_proj", "down_proj", "hidden_norm", "embed_norm"))
    if logit:
        names |= {"mtp_fusion.gate1", "mtp_fusion.gate2", "logit_correction.out_proj.weight", "logit_correction.slot_scale"}
    return names


def settings(config: dict) -> dict:
    """The config's text settings with the dfly_* keys, which the released config.json keeps at its top level."""
    text = {**config.get("text_config", {}), **config}
    if text.get("dfly_use_mtp_fuse012") is True:
        text.setdefault("dfly_mtp_fusion", "fuse012")
    return text


def is_dfly21(text: dict) -> bool:
    return bool(text.get("dfly_enable_logit_correction") or text.get("dfly_mtp_fusion") == "fuse012")


def dfly_record(path: Path, hf_config: dict | None) -> dict:
    """meta.dfly2 for the file: what the engine loads by, from the file's header and the checkpoint's config."""
    text = settings(hf_config or {})
    for k in ("dfly_num_hidden_layers", "dfly_mask_token_id", "dfly_target_kv_layers", "dfly_target_index_layer"):
        if text.get(k) is None:
            die(f"the pack's meta.hf_config has no {k}: the pack was made without --hf-dir, or not from Hy4-flash")
    layers = int(text["dfly_num_hidden_layers"])
    logit = is_dfly21(text)
    if logit:
        # As in vLLM, an omitted confidence input flag can be inferred from the
        # projection width. The shape check below requires hidden + rank (3200).
        text.setdefault("dfly_enable_hidden_correction", False)
        text.setdefault("dfly_confidence_head_with_lc", True)
        required = {
            "dfly_mtp_fusion": "fuse012", "dfly_enable_hidden_correction": False, "dfly_enable_logit_correction": True,
            "dfly_sample_from_anchor": True, "dfly_confidence_head_with_lc": True, "dfly_has_own_lm_head": False,
            "dfly_num_hidden_layers": 5, "dfly_block_size": 8, "dfly_logit_correction_num_slots": 7,
            "dfly_logit_correction_rank": 128, "dfly_logit_correction_intermediate_size": 3072,
            "hidden_size": 3072, "vocab_size": 120832, "dfly_attn_causal": True, "dfly_enable_ihc": False,
        }
        for key, value in required.items():
            if type(text.get(key)) is not type(value) or text[key] != value:
                die(f"DFly2.1 requires {key}={value!r}; convert without --dfly for a target-only pack")
    elif text.get("dfly_mtp_fusion", "slot0") != "slot0" or text.get("dfly_enable_hidden_correction", True) is not True:
        die("the engine requires DFly2 slot0 fusion with hidden correction")
    head, base = read_header(path)
    tensors = {}
    for name, t in head.items():
        if not name.startswith(PREFIX):
            continue
        if t["dtype"] != "BF16":
            die(f"{path}: {name} is {t['dtype']}; the engine reads the drafter's BF16 tensors")
        lo, hi = t["data_offsets"]
        shape = t["shape"]
        if hi - lo != math.prod(shape) * 2:
            die(f"{path}: {name} has {hi - lo} bytes, expected {math.prod(shape) * 2} for BF16 {shape}")
        tensors[name[len(PREFIX):]] = {"dtype": "BF16", "shape": shape, "offset": base + lo, "bytes": hi - lo}
    if not tensors:
        die(f"{path} holds no {PREFIX}* tensors")
    want = wanted(layers, logit)
    if missing := sorted(want - tensors.keys()):
        if logit and "logit_correction.gate_proj.weight" in missing and "hidden_correction.gate_proj.weight" in tensors:
            die(f"{path}: DFly2.1 config but hidden_correction in a DFly2 shard; check the checkpoint and config.json")
        if not logit and "hidden_correction.gate_proj.weight" in missing and "logit_correction.gate_proj.weight" in tensors:
            die(f"{path}: DFly2 config but logit_correction in a DFly2.1 shard; check the checkpoint and config.json")
        die(f"{path} lacks drafter tensors: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
    if logit:
        for name, shape in {
            "mtp_fusion.gate1": [3072], "mtp_fusion.gate2": [3072], "logit_correction.slot_scale": [7],
            "logit_correction.down_proj.weight": [128, 3072], "logit_correction.out_proj.weight": [120832, 128],
            "confidence_head.proj.weight": [1, 3200],
        }.items():
            if tensors[name]["shape"] != shape:
                die(f"{path}: DFly2.1 expects {name} of shape {shape}")
    window = text.get("dfly_context_local_window")
    return {
        "section": SECTION, "format": "safetensors", "bytes": path.stat().st_size, "layers": layers,
        **({"logit_correction_rank": text["dfly_logit_correction_rank"], "vocab_size": text["vocab_size"]} if logit else {}),
        "mask_token_id": int(text["dfly_mask_token_id"]),
        "target_kv_layers": [int(x) for x in text["dfly_target_kv_layers"]],
        "target_index_layers": [int(x) for x in text["dfly_target_index_layer"]],
        "target_index_topk": int(text.get("dfly_target_index_topk") or 2048),
        "context_local_window": int(window) if window else 0,
        "tensors": {k: v for k, v in tensors.items() if k in want},
    }


def shared_head_config(path: Path, target: dict) -> dict | None:
    """An INT4 target may describe its own FP8 drafter head. Check the BF16 donor before using its shared head.
    None when donor and target are both the original DFly2, whose settings the target's config holds."""
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        die(f"{path}: {e}")
    for config in (cfg, target):
        if not isinstance(config, dict) or not isinstance(config.get("text_config", {}), dict):
            die("DFly2.1 needs a target and donor config with text settings")
    donor, base = settings(cfg), settings(target)
    if not is_dfly21(donor) and not is_dfly21(base):
        return None
    if donor.get("dfly_enable_logit_correction") is not True or donor.get("dfly_has_own_lm_head") is not False:
        die(f"{path}: --dfly --into with --hf-dir needs the shared-head DFly2.1 checkpoint")
    keys = {k for k in donor.keys() | base.keys() if k.startswith("dfly_")}
    keys -= {"dfly_has_own_lm_head", "dfly_lm_head_provenance"}
    for key in sorted(keys | {"hidden_size", "vocab_size", "tie_word_embeddings"}):
        if type(donor.get(key)) is not type(base.get(key)) or donor.get(key) != base.get(key):
            die(f"{path}: drafter and target disagree on {key}")
    return cfg


def add_dfly(a, source_record=None) -> None:
    """--dfly with --into: the drafter joins a pack that exists, whose other sections stay where and as they are."""
    from model_file import ModelFile, append_section
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    src = Path(a.dfly)
    if not src.is_file():
        die(f"missing input: {src}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "hy4flash":
        die(f"{pack} is no hy4flash pack")
    if SECTION in m.names() or meta.get("dfly2"):
        die(f"{pack} has a drafter already")
    config = meta.get("hf_config")
    if getattr(a, "hf_dir", None):
        path = Path(a.hf_dir) / "config.json"
        if donor := shared_head_config(path, config):
            config = donor
            if source_record is not None:
                meta.setdefault("sources", []).append({**source_record(path), "path": "dfly/config.json"})
    with tempfile.TemporaryDirectory() as tmp:
        attach_src = src
        if is_gguf(src):
            print(f"converting DFly GGUF {src.name} -> safetensors ...", flush=True)
            attach_src = gguf_to_safetensors(src, Path(tmp) / "dfly.safetensors")
        meta["dfly2"] = dfly_record(attach_src, config)
        if source_record is not None:
            meta.setdefault("sources", []).append(source_record(src))
        try:
            append_section(str(pack), SECTION, str(attach_src), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
        except (ValueError, FileExistsError) as e:
            die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
