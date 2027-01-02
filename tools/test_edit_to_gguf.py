"""The three published forms of a projection edit become steps on the right outputs, and refuse what is not one."""
import json
import pathlib
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import edit_to_gguf  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

MISTRAL = {"arch": "mistral5", "gguf_kv": {"mistral5.layer_pattern": "M-M*E"}}
Q = np.eye(32, 2, dtype=np.float32)


def steps(path: pathlib.Path) -> dict[str, np.ndarray]:
    f = GGUFFile(path)
    raw = path.read_bytes()
    out = {}
    for t in f.tensors:
        at = f.data_start + t.offset
        out[t.name] = np.frombuffer(raw[at:at + 4 * int(np.prod(t.shape))], "<f4").reshape(t.shape[::-1])
    return out


def change(got: dict[str, np.ndarray], name: str) -> np.ndarray:
    return got[f"{name}.output.lora_b"] @ got[f"{name}.output.lora_a"]


def test_npz_with_blocks(tmp_path):
    np.savez(tmp_path / "e.npz", Q=Q[:, :1], blocks=[0, 1, 2], kinds=["ffn", "mix", "ffn"], scales=np.float32([0.5, 0, 1.5]))
    assert edit_to_gguf.convert(tmp_path / "e.npz", MISTRAL, tmp_path / "e.gguf") == 3
    got = steps(tmp_path / "e.gguf")
    assert {n.split(".output")[0] for n in got} == {"blk.0.ffn_down", "blk.2.ffn_down_shexp", "blk.2.ffn_latent_up"}
    np.testing.assert_allclose(change(got, "blk.2.ffn_latent_up"), -1.5 * Q[:, :1] @ Q[:, :1].T)


def test_npz_with_a_row_a_layer(tmp_path):
    np.savez(tmp_path / "e.npz", Q=Q, scales=np.float32([[0.5, 0], [0, 2]]))
    deepseek = {"arch": "deepseek41", "gguf_kv": {"deepseek41.block_count": 2}}
    assert edit_to_gguf.convert(tmp_path / "e.npz", deepseek, tmp_path / "e.gguf") == 2
    got = steps(tmp_path / "e.gguf")
    np.testing.assert_allclose(change(got, "blk.0.attn_output_b"), -0.5 * Q @ Q.T)
    np.testing.assert_allclose(change(got, "blk.1.ffn_down_shexp"), -2 * Q @ Q.T)


def test_safetensors_by_layer(tmp_path):
    parts = {"B.1": Q, "s.1": np.float32([1, 2])}
    head, body = {}, b""
    for name, a in parts.items():
        head[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [len(body), len(body) + a.nbytes]}
        body += a.tobytes()
    text = json.dumps(head).encode()
    (tmp_path / "e.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + body)
    assert edit_to_gguf.convert(tmp_path / "e.safetensors", MISTRAL, tmp_path / "e.gguf") == 1   # layer 1 is a mixer alone
    np.testing.assert_allclose(change(steps(tmp_path / "e.gguf"), "blk.1.attn_output"), -Q @ np.diag([1, 2]) @ Q.T)


def test_museglimmer_and_sandwich_norm_gains(tmp_path):
    muse = {"arch": "museglimmer", "gguf_kv": {"museglimmer.block_count": 2}}
    np.savez(tmp_path / "plain.npz", Q=Q, scales=np.float32([[0.5, 0], [0, 1.25]]))
    assert edit_to_gguf.convert(tmp_path / "plain.npz", muse, tmp_path / "plain.gguf") == 2
    got = steps(tmp_path / "plain.gguf")
    assert GGUFFile(tmp_path / "plain.gguf").metadata["general.architecture"] == "museglimmer"
    np.testing.assert_allclose(change(got, "blk.0.attn_output"), -0.5 * Q @ Q.T)
    np.testing.assert_allclose(change(got, "blk.1.ffn_down"), -1.25 * Q @ Q.T)

    rng = np.random.default_rng(7)
    q_rot, _ = np.linalg.qr(rng.standard_normal((32, 2)))
    q_rot = q_rot.astype(np.float32)
    gains = rng.uniform(0.5, 2.5, size=(2, 2, 32))
    scales = np.float32([[0.9, 1.1], [0.0, 1.4]])
    np.savez(tmp_path / "g.npz", Q=q_rot, G=gains, comps=np.array(["attn", "mlp"]), scales=scales)
    assert edit_to_gguf.convert(tmp_path / "g.npz", muse, tmp_path / "g.gguf") == 3
    got_g = steps(tmp_path / "g.gguf")
    assert {n.split(".output")[0] for n in got_g} == {"blk.0.attn_output", "blk.0.ffn_down", "blk.1.ffn_down"}
    for layer, comp, tensor, s in ((0, 0, "blk.0.attn_output", 0.9), (0, 1, "blk.0.ffn_down", 1.1), (1, 1, "blk.1.ffn_down", 1.4)):
        p, _ = np.linalg.qr(gains[layer, comp, :, None] * q_rot.astype(np.float64), mode="reduced")
        p = p.astype(np.float32)
        np.testing.assert_allclose(change(got_g, tensor), -s * p @ p.T, atol=1e-5)
        assert not np.allclose(change(got_g, tensor), -s * q_rot @ q_rot.T, atol=1e-2)


def test_hy4flash_local_basis_and_three_components(tmp_path):
    hy = {"arch": "hy4flash", "geometry": {"block_count": 3, "leading_dense_block_count": 1}}
    rng = np.random.default_rng(11)
    q_local = np.stack([np.linalg.qr(rng.standard_normal((32, 2)))[0] for _ in range(3)]).astype(np.float32)
    gains = rng.uniform(0.5, 2.5, size=(3, 3, 32)).astype(np.float32)
    scales = np.float32([[0.0, 0.4, 0.0], [0.8, 0.3, 1.1], [0.0, 0.5, 0.0]])
    np.savez(tmp_path / "hy.npz", Q=q_local, G=gains, comps=np.array(["attn", "mlp", "rup"]), scales=scales)
    assert edit_to_gguf.convert(tmp_path / "hy.npz", hy, tmp_path / "hy.gguf") == 5
    got = steps(tmp_path / "hy.gguf")
    assert GGUFFile(tmp_path / "hy.gguf").metadata["general.architecture"] == "hy4flash"
    expected = (
        (0, 1, "blk.0.ffn_down", 0.4),
        (1, 0, "blk.1.attn_output", 0.8),
        (1, 1, "blk.1.ffn_down_shexp", 0.3),
        (1, 2, "blk.1.ffn_routed_up", 1.1),
        (2, 1, "blk.2.ffn_down_shexp", 0.5),
    )
    assert {n.split(".output")[0] for n in got} == {t for _, _, t, _ in expected}
    for layer, comp, tensor, s in expected:
        p, _ = np.linalg.qr(gains[layer, comp, :, None] * q_local[layer].astype(np.float64), mode="reduced")
        p = p.astype(np.float32)
        np.testing.assert_allclose(change(got, tensor), -s * p @ p.T, atol=1e-5)

    np.savez(tmp_path / "bad_rup.npz", Q=q_local, G=gains, comps=np.array(["attn", "mlp", "rup"]),
             scales=np.float32([[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    with pytest.raises(SystemExit, match="has no 'rup' writer"):
        edit_to_gguf.convert(tmp_path / "bad_rup.npz", hy, tmp_path / "e.gguf")

    bad_q = q_local.copy()
    bad_q[1] += 1.0
    np.savez(tmp_path / "bad_q_local.npz", Q=bad_q, G=gains, comps=np.array(["attn", "mlp", "rup"]), scales=scales)
    with pytest.raises(SystemExit, match="layer 1 directions are not orthonormal"):
        edit_to_gguf.convert(tmp_path / "bad_q_local.npz", hy, tmp_path / "e.gguf")


def test_refusals(tmp_path):
    np.savez(tmp_path / "skew.npz", Q=Q + 1, blocks=[0], kinds=["ffn"], scales=np.float32([1]))
    with pytest.raises(SystemExit, match="not orthonormal"):
        edit_to_gguf.convert(tmp_path / "skew.npz", MISTRAL, tmp_path / "e.gguf")
    np.savez(tmp_path / "far.npz", Q=Q, blocks=[3], kinds=["ffn"], scales=np.float32([1]))
    with pytest.raises(SystemExit, match="layer 3"):
        edit_to_gguf.convert(tmp_path / "far.npz", MISTRAL, tmp_path / "e.gguf")
    with pytest.raises(SystemExit, match="takes no such edit"):
        edit_to_gguf.convert(tmp_path / "far.npz", {"arch": "ernie55"}, tmp_path / "e.gguf")
    muse = {"arch": "museglimmer", "gguf_kv": {"museglimmer.block_count": 2}}
    gains = np.ones((2, 2, 32), dtype=np.float64)
    np.savez(tmp_path / "bad_comps.npz", Q=Q, G=gains, comps=np.array(["mlp", "attn"]), scales=np.ones((2, 2), dtype=np.float32))
    with pytest.raises(SystemExit, match="comps"):
        edit_to_gguf.convert(tmp_path / "bad_comps.npz", muse, tmp_path / "e.gguf")
    np.savez(tmp_path / "bad_g.npz", Q=Q, G=np.ones((2, 2, 16)), scales=np.ones((2, 2), dtype=np.float32))
    with pytest.raises(SystemExit, match="G has shape"):
        edit_to_gguf.convert(tmp_path / "bad_g.npz", muse, tmp_path / "e.gguf")
    zero_g = gains.copy()
    zero_g[0, 0, :] = 0.0
    np.savez(tmp_path / "zero_g.npz", Q=Q, G=zero_g, scales=np.ones((2, 2), dtype=np.float32))
    with pytest.raises(SystemExit, match="rank-deficient"):
        edit_to_gguf.convert(tmp_path / "zero_g.npz", muse, tmp_path / "e.gguf")
    np.savez(tmp_path / "skew_g.npz", Q=Q + 1, G=gains, scales=np.ones((2, 2), dtype=np.float32))
    with pytest.raises(SystemExit, match="not orthonormal"):
        edit_to_gguf.convert(tmp_path / "skew_g.npz", muse, tmp_path / "e.gguf")
