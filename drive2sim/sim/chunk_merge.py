"""Gộp ``scene.ply`` của các chunk một cảnh dài thành một cảnh nền tĩnh (cần numpy, không cần GPU).

Mỗi chunk là một run riêng, hệ ``world`` lấy gốc ở khung đầu của chunk. File này chứa:
- ``chunk_transform``: hệ của một chunk → hệ của chunk đầu, từ pose camera ở các khung chung.
- ``sh_rotation``, ``rotate_sh``: xoay hệ số SH bậc 1–3 (``f_rest_*``) theo phép đổi hệ.
- ``nearest_frame``: khung có camera gần mỗi Gaussian nhất, để chia Gaussian cho từng chunk.
- ``merge_chunks``: gộp PLY và ``cameras.json``.
- ``chunk_sources``, ``merge_group``: gộp một nhóm chunk của workdir, ghi ra
  ``chunk_groups/<group_id>/``; dùng lại bản đã gộp nếu không chunk nào xuất lại.

Mỗi Gaussian chỉ được giữ nếu khung gần nó nhất thuộc đoạn chunk của nó sở hữu
(``drive2sim.engine.chunked.owner_ranges``), nên đoạn chồng không có hai lớp Gaussian. Kết quả
không có xe, người, bầu trời; màu không được chỉnh ở chỗ nối.
"""

import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from drive2sim.engine.chunk_group import GROUP_DIR, ChunkGroup
from drive2sim.engine.chunked import owner_ranges
from drive2sim.engine.workdir import Workdir, WorkdirError
from drive2sim.external.nurec import ply

MAX_POSE_ERROR_M = 0.1
PLY_FILE, CAMERAS_FILE, INFO_FILE = "scene.ply", "cameras.json", "merge.json"
_LOCK = threading.Lock()  # hai yêu cầu cùng lúc không ghi đè file tạm của nhau


@dataclass(frozen=True)
class ChunkScene:
    """Một chunk cần gộp.

    Attributes:
        frame_range: Đoạn khung trong cảnh, tính cả hai đầu.
        header: Header của ``scene.ply``.
        data: Gaussian của ``scene.ply``.
        cameras: Nội dung ``cameras.json``, pose theo khung tính từ khung đầu của chunk.
    """

    frame_range: tuple[int, int]
    header: list[str]
    data: np.ndarray
    cameras: dict


def _poses(cameras: dict, name: str) -> np.ndarray:
    """Pose camera → world ``[N, 4, 4]`` của camera ``name``."""
    camera = next(c for c in cameras["cameras"] if c["name"] == name)
    return np.asarray(camera["c2w"], dtype=np.float64).reshape(-1, 4, 4)


def chunk_transform(previous: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, float]:
    """Biến đổi cứng hệ ``current`` → hệ ``previous`` từ pose cùng camera ở cùng các khung.

    Xoay lấy trung bình trên mọi khung chung, tịnh tiến khớp tâm camera.

    Returns:
        ``(ma trận 4×4, sai số vị trí camera lớn nhất, mét)``.

    Raises:
        ValueError: Không có khung chung, hoặc sai số trên ``MAX_POSE_ERROR_M``.
    """
    if len(previous) == 0 or len(previous) != len(current):
        raise ValueError("hai chunk kề nhau phải có khung chung để ghép")
    relative = previous[:, :3, :3] @ current[:, :3, :3].transpose(0, 2, 1)
    u, _, vt = np.linalg.svd(relative.sum(axis=0))
    transform = np.eye(4)
    transform[:3, :3] = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    moved = current[:, :3, 3] @ transform[:3, :3].T
    transform[:3, 3] = (previous[:, :3, 3] - moved).mean(axis=0)
    error = np.linalg.norm(moved + transform[:3, 3] - previous[:, :3, 3], axis=1).max()
    if error > MAX_POSE_ERROR_M:
        raise ValueError(f"pose camera của hai chunk lệch nhau tới {error:.2f} m")
    return transform, float(error)


def _sh_basis(d: np.ndarray) -> list[np.ndarray]:
    """Hàm cơ sở SH bậc 1, 2, 3 theo thứ tự và dấu của 3DGS gốc (``eval_sh``), ``[N, 2l+1]``."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    c1 = 0.4886025119029199
    c2 = (1.0925484305920792, 0.31539156525252005, 0.5462742152960396)
    c3 = (0.5900435899266435, 2.890611442640554, 0.4570457994644658)
    c3 += (0.3731763325901154, 1.445305721320277)
    xx, yy, zz = x * x, y * y, z * z
    return [
        np.stack([-c1 * y, c1 * z, -c1 * x], axis=1),
        np.stack(
            [c2[0] * x * y, -c2[0] * y * z, c2[1] * (2 * zz - xx - yy)]
            + [-c2[0] * x * z, c2[2] * (xx - yy)],
            axis=1,
        ),
        np.stack(
            [
                -c3[0] * y * (3 * xx - yy),
                c3[1] * x * y * z,
                -c3[2] * y * (4 * zz - xx - yy),
                c3[3] * z * (2 * zz - 3 * xx - 3 * yy),
                -c3[2] * x * (4 * zz - xx - yy),
                c3[4] * z * (xx - yy),
                -c3[0] * x * (xx - 3 * yy),
            ],
            axis=1,
        ),
    ]


def sh_rotation(rotation: np.ndarray) -> list[np.ndarray]:
    """Ma trận xoay hệ số SH bậc 1, 2, 3: màu theo ``R d`` sau khi xoay bằng màu theo ``d``."""
    directions = np.random.default_rng(0).normal(size=(64, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    before, after = _sh_basis(directions), _sh_basis(directions @ rotation.T)
    return [np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(after, before)]


def rotate_sh(data: np.ndarray, rotation: np.ndarray) -> None:
    """Xoay ``f_rest_*`` (xếp theo kênh màu) của ``data`` tại chỗ."""
    names = [name for name in data.dtype.names or () if name.startswith("f_rest_")]
    per_channel = len(names) // 3
    if len(names) % 3 or per_channel not in (0, 3, 8, 15):
        raise ValueError(f"số cột f_rest_* lạ: {len(names)}")
    for channel in range(3):
        start = channel * per_channel
        for degree, matrix in enumerate(sh_rotation(rotation), start=1):
            size = 2 * degree + 1
            if degree**2 - 1 >= per_channel:
                break
            columns = [f"f_rest_{start + degree**2 - 1 + i}" for i in range(size)]
            values = np.stack([data[c] for c in columns], axis=1) @ matrix.T
            for i, column in enumerate(columns):
                data[column] = values[:, i]


def _move(data: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Đổi hệ vị trí, hướng và SH của Gaussian."""
    names = data.dtype.names or ()
    out = data.copy()
    base = [name for name in names if not name.startswith("f_rest_")]
    moved = ply.transform_ply(data[base], transform)
    for name in base:
        out[name] = moved[name]
    rotate_sh(out, transform[:3, :3])
    return out


def nearest_frame(points: np.ndarray, centers: np.ndarray, batch: int = 50_000) -> np.ndarray:
    """Chỉ số tâm camera gần nhất của mỗi điểm."""
    found = [
        np.linalg.norm(points[i : i + batch, None] - centers[None], axis=2).argmin(axis=1)
        for i in range(0, len(points), batch)
    ]
    return np.concatenate(found) if found else np.zeros(0, dtype=int)


def merge_chunks(chunks: Sequence[ChunkScene]) -> tuple[list[str], np.ndarray, dict, dict]:
    """Gộp các chunk (xếp theo khung đầu) về hệ ``world`` của chunk đầu.

    Returns:
        ``(header, Gaussian, cameras.json, thông tin gộp)``.

    Raises:
        ValueError: Ít hơn hai chunk, không có khung chung, pose không khớp hoặc khác cột PLY.
    """
    if len(chunks) < 2:
        raise ValueError("cần ít nhất hai chunk")
    chunks = sorted(chunks, key=lambda chunk: chunk.frame_range[0])
    if any(chunk.data.dtype != chunks[0].data.dtype for chunk in chunks):
        raise ValueError("scene.ply của các chunk khác cột nhau")
    names = [camera["name"] for camera in chunks[0].cameras["cameras"]]
    transforms, errors = [np.eye(4)], []
    for before, after in zip(chunks, chunks[1:]):
        start, end = after.frame_range[0], before.frame_range[1]
        offset, count = start - before.frame_range[0], max(0, end - start + 1)
        step, error = chunk_transform(
            _poses(before.cameras, names[0])[offset : offset + count],
            _poses(after.cameras, names[0])[:count],
        )
        transforms.append(transforms[-1] @ step)
        errors.append(error)

    owned = owner_ranges([chunk.frame_range for chunk in chunks])
    merged_cameras = [{**camera, "c2w": [], "K": []} for camera in chunks[0].cameras["cameras"]]
    for chunk, transform, (low, high) in zip(chunks, transforms, owned):
        part = slice(low - chunk.frame_range[0], high - chunk.frame_range[0] + 1)
        for camera in merged_cameras:
            poses = transform @ _poses(chunk.cameras, camera["name"])[part]
            camera["c2w"] += [[round(float(v), 6) for v in p.ravel()] for p in poses]
            source = next(c for c in chunk.cameras["cameras"] if c["name"] == camera["name"])
            camera["K"] += source["K"][part]
    cameras = {**chunks[0].cameras, "cameras": merged_cameras}

    centers = _poses(cameras, names[0])[:, :3, 3]
    first = owned[0][0]
    parts = []
    for chunk, transform, (low, high) in zip(chunks, transforms, owned):
        moved = _move(chunk.data, transform)
        points = np.stack([moved["x"], moved["y"], moved["z"]], axis=1)
        frame = nearest_frame(points, centers) + first
        parts.append(moved[(frame >= low) & (frame <= high)])
    info = {
        "owned_frames": [list(item) for item in owned],
        "pose_error_m": errors,
        "gaussians_in": [len(chunk.data) for chunk in chunks],
        "gaussians_kept": [len(part) for part in parts],
        "chunk_to_world": [transform.tolist() for transform in transforms],
    }
    return chunks[0].header, np.concatenate(parts), cameras, info


def chunk_sources(workdir: Workdir, group: ChunkGroup) -> Optional[list[Path]]:
    """Thư mục ``export.ply_world`` của từng chunk; ``None`` nếu một chunk chưa xuất xong."""
    folders = []
    for chunk in group.chunks:
        try:
            run_dir = workdir.find_run(chunk.run_id or "")
        except WorkdirError:
            return None
        folder = run_dir / "d2s" / "stages" / "export.ply_world"
        if not all((folder / name).is_file() for name in ("done", PLY_FILE, CAMERAS_FILE)):
            return None
        folders.append(folder)
    return folders if len(folders) > 1 else None


def merge_group(workdir: Workdir, group: ChunkGroup) -> Path:
    """Gộp các chunk của nhóm, trả thư mục chứa ``scene.ply``, ``cameras.json``, ``merge.json``.

    Raises:
        ValueError: Một chunk chưa có ``scene.ply``, hoặc các chunk không ghép được.
    """
    folders = chunk_sources(workdir, group)
    if folders is None:
        raise ValueError("chưa gộp được: có chunk chưa xuất xong scene.ply")
    out = workdir.root / GROUP_DIR / group.group_id
    sources = [
        [chunk.run_id, (folder / PLY_FILE).stat().st_mtime_ns]
        for chunk, folder in zip(group.chunks, folders)
    ]
    with _LOCK:
        info_path = out / INFO_FILE  # ghi sau cùng: có file này là bản gộp đã đủ
        if info_path.is_file() and json.loads(info_path.read_text())["sources"] == sources:
            return out
        header, data, cameras, info = merge_chunks(
            [
                ChunkScene(
                    chunk.frame_range,
                    *ply.read_ply(folder / PLY_FILE),
                    json.loads((folder / CAMERAS_FILE).read_text()),
                )
                for chunk, folder in zip(group.chunks, folders)
            ]
        )
        out.mkdir(parents=True, exist_ok=True)
        info_path.unlink(missing_ok=True)
        ply.write_ply(out / PLY_FILE, header, data)
        (out / CAMERAS_FILE).write_text(json.dumps(cameras))
        info_path.write_text(json.dumps({"sources": sources, **info}, indent=2))
    return out
