"""Gói xem trước tối thiểu để kiểm chỉnh actor (L3) mà không cần NumPy hay file Gaussian thật.

``write_edit_package`` ghi ``preview.json``, ``actor_poses.json``, ``human_poses.json`` và
(tuỳ chọn) ``boxes.json`` của gói 0.3; ``blank_edit`` dựng một ``ActorEdit`` rỗng khớp gói.
"""

import json
from pathlib import Path
from typing import Optional


def translation(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> list[float]:
    """Ma trận 4×4 theo hàng chỉ có phần dời."""
    return [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z, 0.0, 0.0, 0.0, 1.0]


def write_edit_package(package: Path, boxes: bool = False) -> Path:
    """Ghi gói 4 khung: 2 xe, 1 người, 1 actor chỉ có hộp.

    ``rigid_0000`` có mặt khung 0, 1, 3 (vắng khung 2); ``rigid_0001`` chỉ khung 2–3;
    ``smpl_0000`` khung 1–3; ``deformable_0000`` chỉ có hộp (khung 0–1 trong ``boxes.json``).

    Args:
        package: Thư mục đích (tạo mới).
        boxes: Ghi thêm ``boxes.json`` như gói 0.3.

    Returns:
        ``package``.
    """
    package.mkdir(parents=True)
    t = translation
    preview = {
        "schema_version": "d2s-preview/0.3" if boxes else "d2s-preview/0.2",
        "source_run": "runs/example",
        "sh_degree": 0,
        "splat_format": "spz",
        "rigid_actors": ["rigid_0000", "rigid_0001"],
        "humans": ["smpl_0000"],
        "box_only_actors": ["deformable_0000"],
    }
    actor_poses = {
        "track_ids": ["rigid_0000", "rigid_0001"],
        "T_object_world": [[t(0), None], [t(1), None], [None, t(5)], [t(3), t(6)]],
    }
    human_poses = {
        "track_ids": ["smpl_0000"],
        "T_object_world": [[None], [t(0, 1)], [t(0, 2)], [t(0, 3)]],
    }
    data = {
        "preview.json": preview,
        "actor_poses.json": actor_poses,
        "human_poses.json": human_poses,
    }
    if boxes:
        preview["boxes"] = "boxes.json"
        data["boxes.json"] = {
            "boxes": [
                {
                    "track_id": "RigidNodes_0",
                    "node": "RigidNodes",
                    "size": [4.0, 2.0, 1.5],
                    "T_object_world": [r[0] for r in actor_poses["T_object_world"]],
                },
                {
                    "track_id": "DeformableNodes_0",
                    "node": "DeformableNodes",
                    "size": [0.5, 0.5, 1.8],
                    "T_object_world": [t(9), t(9), None, None],
                },
            ]
        }
    for name, value in data.items():
        (package / name).write_text(json.dumps(value), encoding="utf-8")
    (package / "done").touch()
    return package


def blank_edit(fingerprint: str, actors: Optional[dict] = None) -> dict:
    """``edit.json`` dạng dict khớp gói của ``write_edit_package``."""
    return {
        "schema_version": "d2s-actoredit/0.1",
        "package": {
            "fingerprint": fingerprint,
            "track_ids": ["rigid_0000", "rigid_0001", "smpl_0000", "deformable_0000"],
        },
        "actors": actors or {},
    }
