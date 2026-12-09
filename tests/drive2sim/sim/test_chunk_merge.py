"""Test gộp PLY của các chunk: ghép hệ toạ độ, xoay SH, chia đoạn chồng."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

# Cần numpy (chunk_merge cũng import numpy ngay đầu file); .venv nhẹ không có thì bỏ qua.
np = pytest.importorskip("numpy")

from drive2sim.sim import chunk_merge as cm  # noqa: E402


def _rotation(yaw: float, pitch: float = 0.0) -> np.ndarray:
    c, s, d, t = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, d, -t], [0, t, d]]
    )


def _scene(frames: tuple[int, int], to_local: np.ndarray) -> cm.ChunkScene:
    """Chunk đi dọc trục x, một Gaussian cạnh mỗi khung."""
    names = ["x", "y", "z", "opacity", *(f"rot_{i}" for i in range(4))]
    names += [f"f_rest_{i}" for i in range(45)]
    index = np.arange(frames[0], frames[1] + 1)
    world = np.stack([index, np.full(len(index), 2.0), 0.0 * index, 0.0 * index + 1], axis=1)
    data = np.zeros(len(index), dtype=[(n, "<f4") for n in names])
    for i, axis in enumerate("xyz"):
        data[axis] = (world @ to_local.T)[:, i]
    data["rot_0"] = 1
    poses = np.tile(np.eye(4), (len(index), 1, 1))
    poses[:, 0, 3] = index
    c2w = (to_local @ poses).reshape(-1, 16).tolist()
    camera = {"name": "image_00", "c2w": c2w, "K": [[1.0] * 9] * len(index)}
    return cm.ChunkScene(frames, ["ply", "end_header"], data, {"cameras": [camera]})


def test_merge_restores_one_world_without_duplicates() -> None:
    local = np.eye(4)
    local[:3, :3] = _rotation(0.7)
    local[:3, 3] = [-5, 3, 1]
    _, data, cameras, info = cm.merge_chunks([_scene((6, 15), local), _scene((0, 9), np.eye(4))])
    np.testing.assert_allclose(np.sort(data["x"]), np.arange(16), atol=1e-4)
    np.testing.assert_allclose(data["y"], 2, atol=1e-4)
    assert len(cameras["cameras"][0]["c2w"]) == len(cameras["cameras"][0]["K"]) == 16
    assert max(info["pose_error_m"]) < 1e-6


def test_sh_colour_follows_rotation() -> None:
    rng = np.random.default_rng(1)
    rotation = _rotation(0.9, 0.4)
    d = rng.normal(size=(20, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    data = np.zeros(1, dtype=[(f"f_rest_{i}", "<f8") for i in range(45)])
    for name in data.dtype.names:
        data[name] = rng.normal()
    before = np.array(data[0].tolist()).reshape(3, 15)
    cm.rotate_sh(data, rotation)
    after = np.array(data[0].tolist()).reshape(3, 15)
    np.testing.assert_allclose(
        np.concatenate(cm._sh_basis(d @ rotation.T), axis=1) @ after.T,
        np.concatenate(cm._sh_basis(d), axis=1) @ before.T,
        atol=1e-10,
    )


def test_chunks_without_common_frames_are_rejected() -> None:
    with pytest.raises(ValueError, match="khung chung"):
        cm.merge_chunks([_scene((0, 4), np.eye(4)), _scene((6, 9), np.eye(4))])


def test_merge_group_reuses_result_until_a_chunk_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folders = []
    chunks = []
    for index, frames in enumerate([(0, 9), (6, 15)]):
        scene, folder = _scene(frames, np.eye(4)), tmp_path / f"c{index}"
        folder.mkdir()
        header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(scene.data)}"]
        header += [f"property float {name}" for name in scene.data.dtype.names] + ["end_header"]
        cm.ply.write_ply(folder / cm.PLY_FILE, header, scene.data)
        (folder / cm.CAMERAS_FILE).write_text(json.dumps(scene.cameras))
        folders.append(folder)
        chunks.append(
            {
                "index": index,
                "frame_range": frames,
                "owned": frames,
                "split_id": "s",
                "run_id": "r",
            }
        )
    group = cm.ChunkGroup(
        group_id="g", scene_id="s", base_split_id="b", length=10, overlap=4, chunks=chunks
    )
    workdir = SimpleNamespace(root=tmp_path)
    monkeypatch.setattr(cm, "chunk_sources", lambda *_: folders)
    out = cm.merge_group(workdir, group)
    assert len(cm.ply.read_ply(out / cm.PLY_FILE)[1]) == 16
    first = (out / cm.INFO_FILE).stat().st_mtime_ns
    cm.merge_group(workdir, group)
    assert (out / cm.INFO_FILE).stat().st_mtime_ns == first
    before = (out / cm.INFO_FILE).read_text()
    os.utime(folders[0] / cm.PLY_FILE, (1, 1))
    cm.merge_group(workdir, group)
    # So nội dung, không so mtime: hai lần ghi trong cùng nhịp đồng hồ của nhân có thể cùng mtime
    # (test từng lỗi ngẫu nhiên trên máy lab). merge.json ghi mtime của PLY nguồn nên phải đổi.
    assert (out / cm.INFO_FILE).read_text() != before
    monkeypatch.setattr(cm, "chunk_sources", lambda *_: None)
    with pytest.raises(ValueError, match="chưa xuất xong"):
        cm.merge_group(workdir, group)
