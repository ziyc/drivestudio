"""Stage ``export.nurec_ply``: PLY của Instant NuRec đổi sang hệ ``world`` của DriveStudio.

PLY của NuRec nằm trong hệ world của clip NCore; model DriveStudio của cùng cảnh nằm trong hệ
``world`` của loader KITTI (Velodyne ở khung đầu của split). Phép đổi lấy từ pose của cùng một
camera trong clip và trong cảnh (``ply.ncore_to_world``). Stage đổi vị trí và hướng Gaussian (PLY
của NuRec không có SH bậc cao nên màu không phải xoay), ghi ``scene.ply`` với dòng ``comment`` trục
lên như ``export.ply_world`` và ``scene.json`` mô tả file, để trang Xem 3D, So sánh và
``d2s export`` dùng như PLY của approach khác. ``cameras.json`` (pose, K của camera pinhole trong
split) để trang Xem 3D mở ở góc camera gốc.

File này chứa ``scene_camera_poses``, ``scene_cameras`` và ``ExportNurecPlyStage``.
"""

import json
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel

from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import NoParams, Scene, Stage, StageContext
from drive2sim.external import nurec
from drive2sim.stages.commands import CAMERAS_FILE, LOG_FILE, run_logged
from drive2sim.stages.eval.ncore import clip_test_indices
from drive2sim.stages.export.ply_world import PLY_FILE
from drive2sim.stages.prep.ncore import CLIP_FILE
from drive2sim.stages.train.nurec import MERGED_PLY

UP_COMMENT = "comment drive2sim up=+z frame=drivestudio_world units=m"
VIEWS_FILE = "views.npz"  # pose camera của clip; xoá khi xong


def scene_camera_poses(scene: Scene, camera_id: str, first: int, frames: list[int]):  # noqa: ANN201
    """Pose camera → world của cảnh (gốc ở ego của khung ``first``), như loader KITTI.

    Returns:
        Mảng ``[len(frames), 4, 4]``, trục camera OpenCV.
    """
    import numpy as np

    index = [camera.camera_id for camera in scene.manifest.cameras].index(camera_id)

    def ego(frame: int) -> np.ndarray:
        return np.loadtxt(scene.root / "ego_pose" / f"{frame:03d}.txt").reshape(4, 4)

    camera = np.loadtxt(scene.root / "extrinsics" / f"{index}.txt").reshape(4, 4)
    to_world = np.linalg.inv(ego(first))
    return np.stack([to_world @ ego(frame) @ camera for frame in frames])


def scene_cameras(scene: Scene, camera_ids: list[str], first: int, last: int) -> dict:
    """Nội dung ``cameras.json`` (như ``train.py`` ghi) của các camera pinhole trong split."""
    import numpy as np

    frames = list(range(first, last + 1))
    cameras = []
    for index, camera in enumerate(scene.manifest.cameras):
        if camera.camera_id not in camera_ids or camera.model != "opencv_pinhole":
            continue
        fx, fy, cx, cy = np.loadtxt(scene.root / "intrinsics" / f"{index}.txt").ravel()[:4]
        k = [round(float(v), 4) for v in (fx, 0, cx, 0, fy, cy, 0, 0, 1)]
        poses = scene_camera_poses(scene, camera.camera_id, first, frames).reshape(-1, 16)
        cameras.append(
            {
                "name": camera.camera_id,
                "width": camera.resolution[0],
                "height": camera.resolution[1],
                "c2w": [[round(float(v), 6) for v in row] for row in poses],
                "K": [k] * len(frames),
            }
        )
    return {
        "frame": "drivestudio_world",
        "convention": "opencv",
        "units": "metres",
        "cameras": cameras,
    }


@register_stage("export.nurec_ply")
class ExportNurecPlyStage(Stage):
    """Đổi PLY của Instant NuRec sang hệ ``world`` của cảnh."""

    version: ClassVar[str] = "0.3.0"  # 0.2.0: chỉ cột chuẩn 3DGS; 0.3.0: đổi hệ theo pose của clip
    cacheable: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {
        "model": "model",
        "clip": "ncore_clip",
        "scene": "scene",
        "split": "split",
    }
    outputs: ClassVar[dict[str, str]] = {"ply": "export_ply"}
    Params: ClassVar[type[BaseModel]] = NoParams

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Đọc ``scene_nurec.ply``, đổi hệ theo pose camera của clip, ghi ``scene.ply``.

        Returns:
            ``{"ply": <thư mục stage>/scene.ply}``.

        Raises:
            RuntimeError: Clip không có camera hay khung nào của split.
            ValueError: Pose camera của clip và của cảnh không khớp nhau.
        """
        from drive2sim.external.nurec import ply

        first, last = ctx.split.frame_range
        transform = self.clip_to_world(ctx, inputs["clip"], first, last)
        header, data = ply.read_ply(inputs["model"] / MERGED_PLY)
        header, data = ply.viewer_ply(header, data)
        moved = ply.transform_ply(data, transform)
        header = [line for line in header if not line.startswith("comment drive2sim")]
        header.insert(header.index("end_header"), UP_COMMENT)
        target = ctx.output_dir / PLY_FILE
        ply.write_ply(target, header, moved)
        (ctx.output_dir / "scene.json").write_text(
            json.dumps(
                {
                    "source": str(inputs["model"] / MERGED_PLY),
                    "frame": "drivestudio world frame (KITTI-360: Velodyne at the split's first "
                    "frame), from the NCore clip world by matching camera poses",
                    "up_axis": "+z",
                    "units": "metres",
                    "layout": "Instant NuRec PLY: xyz, f_dc (SH0 only), opacity, scale, rot(wxyz)",
                    "ncore_to_world": transform.tolist(),
                    "num_gaussians_written": int(len(moved)),
                    "file_size_mb": round(target.stat().st_size / 2**20, 1),
                },
                indent=2,
            )
            + "\n"
        )
        (ctx.output_dir / CAMERAS_FILE).write_text(
            json.dumps(scene_cameras(ctx.scene, ctx.split.cameras, first, last))
        )
        return {"ply": target}

    def clip_to_world(self, ctx: StageContext, clip_dir: Path, first: int, last: int):  # noqa: ANN201
        """Phép đổi world của clip → world của cảnh, từ khung đầu, giữa và cuối có trong clip."""
        import numpy as np

        from drive2sim.external.nurec import ply

        clip = json.loads((clip_dir / CLIP_FILE).read_text(encoding="utf-8"))
        camera = next((c for c in ctx.split.cameras if c in clip["sensors"]), None)
        frame_of = {
            found[0]: frame
            for frame in range(first, last + 1)
            if (found := clip_test_indices(clip, [frame]))
        }
        if camera is None or not frame_of:
            raise RuntimeError("clip NCore không có camera hay khung nào của split")
        known = sorted(frame_of)
        picked = sorted({known[0], known[len(known) // 2], known[-1]})
        views = ctx.output_dir / VIEWS_FILE
        run_logged(
            [
                str(nurec.nurec_python()), "-u", str(nurec.TOOLS_DIR / "ncore_eval_export.py"),
                str(clip_dir / clip["clip"]), "--out", str(views),
                "--frame-indices", ",".join(map(str, picked)),
                "--cameras", clip["sensors"][camera],
            ],
            ctx.output_dir / LOG_FILE,
            should_stop=ctx.should_stop,
        )  # fmt: skip
        with np.load(views, allow_pickle=True) as data:
            in_clip = np.linalg.inv(data["viewmat"].astype(np.float64))
            frames = [frame_of[int(i)] for i in data["frame"]]
        views.unlink()
        return ply.ncore_to_world(in_clip, scene_camera_poses(ctx.scene, camera, first, frames))
