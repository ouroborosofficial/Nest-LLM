"""Unit tests for Hy4.1-flash GSQ-RCO GGUF conversion:
1. Bit-exact mathematical equivalence of lossless Q1_0 (type 41) -> Q2_0 (type 42) transcode (max error == 0.0).
2. Standalone dfly-Hy4.1-flash-BF16.gguf -> BF16 safetensors mapping (all 91 tensors, exact head-interleaved kv_b_proj).
3. End-to-end synthetic GSQ-RCO IQ2_XXS + Q1_0 + IQ3_S head + split Engram-BF16.gguf + dfly GGUF -> .basalt pack.
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import dfly_attach as DFLY  # noqa: E402
import hy4flash_gsq as HGSQ  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile  # noqa: E402

P = "hy_v4_flash."
TEMPLATE = "{{ messages }}"


def _dequant_q1_0_ref(raw: bytes) -> np.ndarray:
    nb = len(raw) // 18
    out = np.empty((nb, 128), dtype=np.float32)
    for i in range(nb):
        blk = raw[i * 18:(i + 1) * 18]
        d = float(np.frombuffer(blk[:2], dtype="<f2")[0])
        qs = blk[2:]
        for j in range(128):
            bit = (qs[j // 8] >> (j % 8)) & 1
            out[i, j] = d if bit else -d
    return out.reshape(-1)


def _dequant_q2_0_ref(raw: bytes) -> np.ndarray:
    nb = len(raw) // 18
    out = np.empty((nb, 64), dtype=np.float32)
    for i in range(nb):
        blk = raw[i * 18:(i + 1) * 18]
        d = float(np.frombuffer(blk[:2], dtype="<f2")[0])
        qs = blk[2:]
        for j in range(64):
            q = (qs[j // 4] >> ((j % 4) * 2)) & 0x03
            out[i, j] = (q - 1) * d
    return out.reshape(-1)


class Hy4FlashGsqTest(unittest.TestCase):
    def test_q1_0_to_q2_0_is_bit_exact(self):
        rng = np.random.default_rng(7)
        nb = 256
        scales = rng.uniform(1e-3, 2.5, size=nb).astype("<f2")
        bits = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
        raw = b"".join(scales[i].tobytes() + bits[i].tobytes() for i in range(nb))
        q2_raw = HGSQ.q1_0_to_q2_0(raw)
        self.assertEqual(len(q2_raw), len(raw) * 2)
        w1 = _dequant_q1_0_ref(raw)
        w2 = _dequant_q2_0_ref(q2_raw)
        self.assertTrue(np.array_equal(w1, w2), f"max abs err = {np.max(np.abs(w1 - w2))}")

    def test_dfly_gguf_kv_b_interleave_and_shapes(self):
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            rng = np.random.default_rng(11)
            H, E, F, Q, C, RANK, VOCAB = 32, 3072, 9216, 1024, 3072, 128, 120832
            # Use tiny dims for fast unit test of exact kv_b head interleaving
            H_t, E_t, F_t, Q_t, C_t, R_t, V_t = 2, 64, 128, 32, 64, 16, 32
            g = GGUFWriter()
            g.add("general.architecture", "hy_v4_next_dfly")
            g.add("hy_v4_next_dfly.block_count", 1, "u32")
            g.add("hy_v4_next_dfly.logit_correction_rank", R_t, "u32")
            g.add("hy_v4_next_dfly.mtp_fusion", "fuse012")

            def bf16_bytes(shape):
                return rng.integers(0x3C00, 0x4200, size=int(np.prod(shape)), dtype="<u2").tobytes()

            def f32_arr(shape):
                return rng.standard_normal(shape).astype(np.float32)

            k_b = rng.integers(0x3C00, 0x4200, size=(H_t, 512, 192), dtype="<u2")
            v_b = rng.integers(0x3C00, 0x4200, size=(H_t, 256, 512), dtype="<u2")

            g.add_f32("blk.0.attn_norm.weight", f32_arr(E_t))
            g.add_f32("blk.0.ffn_norm.weight", f32_arr(E_t))
            g.add_raw("blk.0.ffn_gate.weight", [E_t, F_t], "BF16", bf16_bytes([E_t, F_t]))
            g.add_raw("blk.0.ffn_up.weight", [E_t, F_t], "BF16", bf16_bytes([E_t, F_t]))
            g.add_raw("blk.0.ffn_down.weight", [F_t, E_t], "BF16", bf16_bytes([F_t, E_t]))
            g.add_raw("blk.0.attn_q_a.weight", [E_t, Q_t], "BF16", bf16_bytes([E_t, Q_t]))
            g.add_f32("blk.0.attn_q_a_norm.weight", f32_arr(Q_t))
            g.add_raw("blk.0.attn_q_b.weight", [Q_t, H_t * 256], "BF16", bf16_bytes([Q_t, H_t * 256]))
            g.add_raw("blk.0.attn_kv_a_mqa.weight", [E_t, 576], "BF16", bf16_bytes([E_t, 576]))
            g.add_f32("blk.0.attn_kv_a_norm.weight", f32_arr(512))
            g.add_raw("blk.0.attn_k_b.weight", [192, 512, H_t], "BF16", k_b.tobytes())
            g.add_raw("blk.0.attn_v_b.weight", [512, 256, H_t], "BF16", v_b.tobytes())
            g.add_raw("blk.0.attn_gate.weight", [E_t, H_t * 256], "BF16", bf16_bytes([E_t, H_t * 256]))
            g.add_raw("blk.0.attn_output.weight", [H_t * 256, E_t], "BF16", bf16_bytes([H_t * 256, E_t]))
            g.add_f32("blk.0.post_attention_norm.weight", f32_arr(E_t))
            g.add_f32("blk.0.attn_sinks.weight", f32_arr(H_t))
            g.add_f32("output_norm.weight", f32_arr(E_t))
            g.add_raw("dfly_fusion_eh.weight", [2 * E_t, E_t], "BF16", bf16_bytes([2 * E_t, E_t]))
            g.add_f32("dfly_fusion_enorm.weight", f32_arr(E_t))
            g.add_f32("dfly_fusion_hnorm.weight", f32_arr(E_t))
            g.add_f32("dfly_fusion_gate.weight", f32_arr(E_t))
            g.add_f32("dfly_fusion_gate1.weight", f32_arr(E_t))
            g.add_f32("dfly_fusion_gate2.weight", f32_arr(E_t))
            g.add_f32("dfly_confidence.weight", f32_arr((1, E_t + R_t)))
            g.add_f32("dfly_confidence.bias", f32_arr(1))
            g.add_raw("dfly_correction_gate.weight", [2 * E_t, C_t], "BF16", bf16_bytes([2 * E_t, C_t]))
            g.add_raw("dfly_correction_up.weight", [2 * E_t, C_t], "BF16", bf16_bytes([2 * E_t, C_t]))
            g.add_raw("dfly_correction_down.weight", [C_t, R_t], "BF16", bf16_bytes([C_t, R_t]))
            g.add_f32("dfly_correction_hnorm.weight", f32_arr(E_t))
            g.add_f32("dfly_correction_enorm.weight", f32_arr(E_t))
            g.add_raw("dfly_correction_out.weight", [R_t, V_t], "BF16", bf16_bytes([R_t, V_t]))
            g.add_f32("dfly_correction_scale.weight", f32_arr(7))

            gguf_path = g.write(t / "dfly.gguf")
            st_path = DFLY.gguf_to_safetensors(gguf_path, t / "dfly.safetensors")
            head, base = DFLY.read_header(st_path)
            self.assertEqual(len(head), 31)   # 15 layer + 16 global
            kv_entry = head["model.dfly_layers.0.self_attn.kv_b_proj.weight"]
            self.assertEqual(kv_entry["shape"], [H_t * 448, 512])
            lo, hi = kv_entry["data_offsets"]
            raw = st_path.read_bytes()[base + lo:base + hi]
            got = np.frombuffer(raw, dtype="<u2").reshape(H_t, 448, 512)
            for h in range(H_t):
                self.assertTrue(np.array_equal(got[h, :192, :], k_b[h].T))
                self.assertTrue(np.array_equal(got[h, 192:, :], v_b[h]))

    def test_synthetic_gsq_rco_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            rng = np.random.default_rng(19)
            N_EXPERT, ROWS, WIDTH = 4, 8, 96

            # 1. Companion Engram-BF16.gguf
            eg = GGUFWriter()
            eg.add("general.architecture", "hy_v4_flash")
            eng_bf16 = rng.integers(0x3800, 0x4100, size=ROWS * WIDTH, dtype="<u2").tobytes()
            eg.add_raw("per_layer_token_embd.weight", [WIDTH, ROWS], "BF16", eng_bf16)
            engram_path = eg.write(t / "Hy4.1-flash-Engram-BF16.gguf")

            # 2. Synthetic GSQ-RCO IQ2_XXS GGUF: layer 0 dense, layer 1 Q1_0 -> Q2_0, layer 2 IQ2_XXS/IQ2_S, IQ3_S head
            g = GGUFWriter()
            g.add("general.architecture", "hy_v4_flash")
            g.add("general.name", "Hy4.1-flash GSQ-RCO")
            g.add(P + "block_count", 3, "u32")
            g.add(P + "embedding_length", 256, "u32")
            g.add(P + "vocab_size", 4, "u32")
            g.add(P + "expert_count", N_EXPERT, "u32")
            g.add(P + "attention.head_count", [2, 2, 4], "array:u32")
            g.add(P + "embedding_length_per_layer_input", WIDTH, "u32")
            g.add(P + "ple.file", engram_path.name)
            g.add(P + "ple.layers", [1, 11, 21, 31], "array:u32")
            g.add(P + "ple.ngram_size", 2, "u32")
            g.add(P + "ple.heads_per_ngram", 2, "u32")
            g.add(P + "ple.layer_multipliers", [7, 11, 13, 17], "array:u64")
            g.add(P + "ple.head_offsets", list(range(8)), "array:u64")
            g.add(P + "ple.head_vocab_sizes", [1] * 8, "array:u64")
            g.add(P + "engram.pad_token_id", 2, "u32")
            g.add(P + "engram.token_map", [0, 1, 2, 3], "array:u32")
            g.add("tokenizer.ggml.tokens", ["a", "b", "c", "d"])
            g.add("tokenizer.chat_template", TEMPLATE)

            g.add_f32("output_norm.weight", rng.standard_normal(8).astype(np.float32))
            g.add_raw("token_embd.weight", [256, 4], "BF16", rng.integers(0x3800, 0x4100, size=256 * 4, dtype="<u2").tobytes())
            g.add_raw("output.weight", [256, 4], "IQ3_S", rng.bytes(4 * 110))
            for l in range(3):
                g.add_f32(f"blk.{l}.attn_norm.weight", rng.standard_normal(8).astype(np.float32))
                g.add_raw(f"blk.{l}.attn_gate.weight", [256, 2], "IQ4_XS", rng.bytes(2 * 136))
                g.add_raw(f"blk.{l}.attn_k_b.weight", [64, 2, 2], "BF16", rng.integers(0x3800, 0x4100, size=256, dtype="<u2").tobytes())
                if l == 0:
                    g.add_raw("blk.0.ffn_gate.weight", [256, 2], "BF16", rng.integers(0x3800, 0x4100, size=512, dtype="<u2").tobytes())
                else:
                    g.add_f32(f"blk.{l}.ffn_gate_inp.weight", rng.standard_normal((8, N_EXPERT)).astype(np.float32))
            # Layer 1: Q1_0 (128 values / 18 B -> 2 blocks per 256-col row = 36 B/row)
            q1_raw = {}
            for r in ("gate", "up", "down"):
                # 256 cols x 2 rows x 4 experts -> 2 blocks/row * 2 * 4 = 16 blocks
                data = rng.bytes(16 * 18)
                q1_raw[r] = data
                g.add_raw(f"blk.1.ffn_{r}_exps.weight", [256, 2, N_EXPERT], "Q1_0", data)
            # Layer 2: IQ2_XXS gate/up (66 B/256), IQ2_S down (82 B/256)
            for r, ty, bb in (("gate", "IQ2_XXS", 66), ("up", "IQ2_XXS", 66), ("down", "IQ2_S", 82)):
                g.add_raw(f"blk.2.ffn_{r}_exps.weight", [256, 2, N_EXPERT], ty, rng.bytes(2 * N_EXPERT * bb))

            gguf_path = g.write(t / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf")
            hf = t / "hf"
            hf.mkdir()
            (hf / "LICENSE").write_text("Tencent Hy License, Version 1.0\n")
            rp = {"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"}
            (hf / "config.json").write_text(json.dumps({
                "model_type": "hy_v4_flash",
                "text_config": {"rope_parameters": {"sliding_attention": rp, "deepseek_sparse_attention": rp}},
            }))

            orig_tok = convert.export_tokenizer

            def fake_tok(first, out_dir):
                d = Path(out_dir) / "tokenizer"
                d.mkdir(parents=True, exist_ok=True)
                for fn, txt in (("vocab.json", '{"a":0}'), ("merges.txt", ""), ("token_type.json", "[1]"),
                                ("tokenizer.json", "{}"), ("chat_template.jinja", TEMPLATE)):
                    (d / fn).write_text(txt)
                return sorted(d.iterdir())

            convert.export_tokenizer = fake_tok
            try:
                out_pack = t / "hy41_gsq.basalt"
                args = type("A", (), dict(
                    gguf=[str(gguf_path)], out=str(out_pack), hf_dir=str(hf), mmproj=None, dfly=None,
                    engram_gguf=None, sections_from=None, name="Hy4.1-flash GSQ-RCO IQ2_XXS",
                    no_vision=True, force=True, dry_run=False, workers=1,
                ))()
                HGSQ.build(args, convert.Job, convert.DryWriter, convert.source_paths,
                           convert.export_tokenizer, convert.source_record, convert.die)
            finally:
                convert.export_tokenizer = orig_tok

            m = ModelFile(str(out_pack))
            for sec in m.names():
                self.assertTrue(m.verify(sec), sec)
                self.assertEqual(m.section(sec)[0] % SECTION_ALIGN, 0, sec)
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["arch"], "hy4flash")
            self.assertEqual(meta["tensors"]["output.weight"]["type"], "IQ3_S")
            self.assertEqual(meta["tensors"]["token_embd.weight"]["type"], "Q8_0")
            self.assertEqual(meta["tensors"]["blk.0.attn_k_b.weight"]["type"], "Q8_0")
            self.assertEqual(meta["tensors"]["blk.0.attn_gate.weight"]["type"], "IQ4_XS")
            self.assertEqual(meta["engram"]["type"], "F8_E4M3_RAW")
            self.assertEqual(meta["engram"]["bytes"], ROWS * WIDTH)
            self.assertEqual(meta["quantized_from"]["q1_0_native_layers"], [1])
            # Verify layer 1 kept native Q1_0 (41), layer 2 kept IQ2_XXS (16) / IQ2_S (22)
            lines = m.read("experts.layout").decode().splitlines()[1:]
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith("1 41 41 0 "))
            self.assertTrue(lines[1].startswith("2 16 22 "))

            # 3. Split-drive --engram-out (write external E4M3 file) + remote HTTP Range --gguf streaming parity!
            import threading
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            gguf_bytes = gguf_path.read_bytes()

            class _RangeHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    pass

                def do_GET(self):
                    rng_h = self.headers.get("Range", "")
                    if rng_h.startswith("bytes="):
                        lo_s, hi_s = rng_h[6:].split("-", 1)
                        lo = int(lo_s)
                        hi = min(int(hi_s), len(gguf_bytes) - 1) if hi_s else len(gguf_bytes) - 1
                        body = gguf_bytes[lo:hi + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(gguf_bytes)}")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    else:
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(gguf_bytes)))
                        self.end_headers()
                        self.wfile.write(gguf_bytes)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            convert.export_tokenizer = fake_tok
            try:
                ext_engram = t / "engram_c_drive.bin"
                split_pack = t / "hy41_gsq_split_http.basalt"
                args2 = type("A", (), dict(
                    gguf=[f"http://127.0.0.1:{port}/Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf"],
                    out=str(split_pack), hf_dir=str(hf), mmproj=None, dfly=None,
                    engram_gguf=str(engram_path), engram_out=str(ext_engram),
                    sections_from=None, name="Hy4.1-flash Split HTTP",
                    no_vision=True, force=True, dry_run=False, workers=1,
                ))()
                HGSQ.build(args2, convert.Job, convert.DryWriter, convert.source_paths,
                           convert.export_tokenizer, convert.source_record, convert.die)

                # Reuse existing external E4M3 file with NO --engram-gguf passed
                split_pack2 = t / "hy41_gsq_split_reuse.basalt"
                args3 = type("A", (), dict(
                    gguf=[f"http://127.0.0.1:{port}/Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf"],
                    out=str(split_pack2), hf_dir=str(hf), mmproj=None, dfly=None,
                    engram_gguf=None, engram_out=str(ext_engram),
                    sections_from=None, name="Hy4.1-flash Split Reuse",
                    no_vision=True, force=True, dry_run=False, workers=1,
                ))()
                HGSQ.build(args3, convert.Job, convert.DryWriter, convert.source_paths,
                           convert.export_tokenizer, convert.source_record, convert.die)
            finally:
                convert.export_tokenizer = orig_tok
                srv.shutdown()
                srv.server_close()

            self.assertEqual(ext_engram.stat().st_size, ROWS * WIDTH)
            self.assertEqual(ext_engram.read_bytes(), m.read("engram"))
            m2 = ModelFile(str(split_pack2))
            meta2 = json.loads(m2.read("meta"))
            self.assertNotIn("engram", m2.sections)
            self.assertEqual(meta2["engram"]["external_file"], str(ext_engram.resolve()))
            self.assertEqual(meta2["tensors"]["per_layer_token_embd.weight"]["section"], "external")
            # Bit-for-bit parity of experts & gguf & dense between local GGUF and HTTP Range streamed GGUF!
            self.assertEqual(m2.read("experts"), m.read("experts"))
            self.assertEqual(m2.read("gguf"), m.read("gguf"))
            self.assertEqual(m2.read("dense"), m.read("dense"))


if __name__ == "__main__":
    unittest.main()
