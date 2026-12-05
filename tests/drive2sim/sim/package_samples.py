"""Tạo metadata package tối thiểu để kiểm hợp đồng mà không cần NumPy hoặc GPU.

``write_package`` ghi camera, timeline và một file Gaussian giả không rỗng. Chỉ dùng cho test
kiểm metadata/bộ chọn nguồn; test nạp Gaussian dùng fixture SPZ thật của reader riêng.
"""

import json
from pathlib import Path


def write_package(package: Path, schema: str = "d2s-preview/0.3") -> Path:
    """Ghi gói có hai khung và một camera pinhole cho test metadata.

    Args:
        package: Thư mục đích.
        schema: Phiên bản cần kiểm tra tương thích.

    Returns:
        Thư mục vừa ghi; binary giả không dùng để render.
    """
    package.mkdir(parents=True)
    pose = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    intrinsic = [100, 0, 32, 0, 100, 24, 0, 0, 1]
    camera = {
        "name": "front",
        "model": "opencv_pinhole",
        "width": 64,
        "height": 48,
        "c2w": [pose, pose],
        "K": [intrinsic, intrinsic],
    }
    data = {
        "preview.json": {
            "schema_version": schema,
            "source_run": "runs/example",
            "sh_degree": 0,
            "splat_format": "spz",
            "render_mode": "default",
            "near_plane": 0.1,
            "far_plane": 1e10,
            "antialiased": False,
            "timeline": "timeline.json",
        },
        "cameras.json": {"cameras": [camera]},
        "timeline.json": {"timestamps_us": [100, 300]},
        "actor_poses.json": {"track_ids": [], "T_object_world": []},
    }
    for name, value in data.items():
        (package / name).write_text(json.dumps(value), encoding="utf-8")
    (package / "background.spz").write_bytes(b"metadata-test-only")
    (package / "done").touch()
    return package
