"""Sinh hình học G2 từ depth metric cho cảnh camera có calibration và pose.

``InitDepthStage`` chạy model trong worker riêng, giữ depth theo camera và điểm màu trong hệ
world chuẩn. Trainer đọc điểm này để khởi tạo nền và actor, không tạo file LiDAR giả.
Xem CONTRACTS mục 5.4 và ARCHITECTURE mục 2.24.
"""

import json
from pathlib import Path
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, JobResult, JobSpec, Manifest, Split
from drive2sim.core.sensors import CanonicalSensorReader
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.external.depth import depth_python, worker_environment
from drive2sim.external.depth.backends import BACKENDS
from drive2sim.stages.commands import run_logged


class InitDepthParams(BaseModel):
    """Tham số suy depth và giới hạn số điểm lưu trong artifact G2.

    Attributes:
        backend: Checkpoint metric hoặc backend fixture ``fake``.
        device: Thiết bị của worker.
        output_max_side: Cạnh dài tối đa của depth đã lưu.
        point_stride: Bước lấy mẫu pixel để giới hạn bộ nhớ điểm.
        max_depth: Bỏ điểm xa hơn giới hạn mét này.
        focal_scale: Hệ số bổ sung chỉnh scale, mặc định giữ metric model.
        fake_value: Depth hằng cho fixture, không dùng khi suy model thật.
    """

    model_config = ConfigDict(extra="forbid")
    backend: Literal["da2_metric_outdoor_small", "fake"] = "da2_metric_outdoor_small"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    output_max_side: int = Field(default=640, ge=16, le=4096)
    point_stride: int = Field(default=8, ge=1)
    max_depth: float = Field(default=80.0, gt=0)
    focal_scale: float = Field(default=1.0, gt=0)
    fake_value: float = Field(default=10.0, gt=0)


def backproject_depth(depth: object, camera: object, stride: int = 1) -> tuple:
    """Đưa depth optical-z về điểm world, trả điểm và toạ độ pixel nguồn.

    Args:
        depth: Mảng depth mét H×W, có thể nhỏ hơn ảnh gốc.
        camera: ``CameraFrame`` pinhole từ bộ đọc cảm biến chuẩn.
        stride: Bước lấy mẫu pixel.

    Returns:
        Bộ ba điểm world N×3, chỉ số hàng và cột, sau khi bỏ depth không hợp lệ.

    Raises:
        ValueError: Nếu camera không phải pinhole hoặc nội tham số thiếu.
    """
    import numpy as np

    if camera.model not in ("opencv_pinhole", "ideal_pinhole"):
        raise ValueError("init.depth metric hiện chỉ hỗ trợ camera pinhole")
    intrinsics = camera.intrinsics
    if isinstance(intrinsics, dict):
        fx, fy, cx, cy = [float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy")]
        distortion = intrinsics.get("distortion", [])
    else:
        fx, fy, cx, cy = intrinsics[:4]
        distortion = intrinsics[4:]
    height, width = depth.shape
    rows, columns = np.mgrid[0:height:stride, 0:width:stride]
    z = depth[rows, columns]
    valid = np.isfinite(z) & (z > 0)
    rows, columns, z = rows[valid], columns[valid], z[valid]
    pixels = np.stack(
        (
            (columns + 0.5) * camera.size_wh[0] / width - 0.5,
            (rows + 0.5) * camera.size_wh[1] / height - 0.5,
        ),
        axis=-1,
    )
    if distortion and any(distortion):
        import cv2

        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        normalized = cv2.undistortPoints(
            pixels[:, None].astype(float), matrix, np.asarray(distortion, dtype=float)
        )[:, 0]
    else:
        normalized = (pixels - [cx, cy]) / [fx, fy]
    points = np.column_stack((normalized * z[:, None], z))
    pose = np.asarray(camera.T_cam_world)
    return points @ pose[:3, :3].T + pose[:3, 3], rows, columns


@register_stage("init.depth")
class InitDepthStage(Stage):
    """Chạy depth model rồi ghi artifact điểm và depth metric dùng chung giữa các run."""

    version: ClassVar[str] = "0.1.0"
    cacheable: ClassVar[bool] = True
    split_content_key: ClassVar[bool] = True
    inputs: ClassVar[dict[str, str]] = {"scene": "scene", "split": "split"}
    outputs: ClassVar[dict[str, str]] = {"depth": "points_init"}
    Params: ClassVar[type[BaseModel]] = InitDepthParams

    @classmethod
    def unavailable_reason(
        cls, manifest: Manifest, split: Optional[Split] = None
    ) -> Optional[str]:
        """Khoá model metric khi split chọn camera ngoài miền pinhole đã hỗ trợ.

        Studio có thể hỏi trước khi chọn split; lúc đó chưa áp điều kiện theo camera,
        theo CONTRACTS mục 4.2 và 10.5.

        Args:
            manifest: Manifest của cảnh cần kiểm tra.
            split: Split đã chọn; ``None`` khi chưa chọn split.

        Returns:
            Lý do không hỗ trợ camera đã chọn, hoặc ``None`` khi chưa có điều kiện chặn.
        """
        if split is None:
            return None
        if any(
            manifest.camera(name).model not in ("ideal_pinhole", "opencv_pinhole")
            for name in split.cameras
        ):
            return "init.depth metric hiện cần camera pinhole; chưa đo model trên ảnh mắt cá"
        return None

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Chạy worker và hợp nhất điểm chỉ từ ảnh train để tránh rò rỉ ảnh đánh giá.

        Args:
            ctx: Cảnh, split, workdir và thư mục artifact.
            inputs: Cảnh và split đã nối bởi engine.
            params: Tham số ``InitDepthParams``.

        Returns:
            Artifact ``depth`` gồm ``points_init.npz``, ``depth_prior/`` và metadata.

        Raises:
            ValueError: Nếu worker trả sai job hoặc không có điểm hợp lệ.
        """
        import numpy as np
        from PIL import Image

        assert isinstance(params, InitDepthParams)
        reader = CanonicalSensorReader(ctx.scene.root, ctx.scene.manifest)
        cameras = [reader.read_camera(frame, name) for frame, name in ctx.split.train]
        items = [
            {
                "key": f"{cam.frame_idx:03d}_{cam.camera_idx}",
                "image": str(cam.image_path.absolute()),
            }
            for cam in cameras
        ]
        root, out = ctx.workdir.absolute(), ctx.output_dir.absolute()
        relative = out.relative_to(root).as_posix()
        job = JobSpec(
            schema_version=SCHEMA_VERSIONS["job"],
            job_id=f"{ctx.run_id}/init.depth",
            kind="stage",
            stage_id="init.depth",
            params={**params.model_dump(), "items": items},
            inputs={},
            output_dir=relative,
            env="depth",
        )
        files.dump(job, out / "job.json")
        result_path = out / "result.json"
        result_path.unlink(missing_ok=True)
        run_logged(
            [
                str(depth_python()),
                "-m",
                "drive2sim.external.depth.worker",
                "--job",
                str(out / "job.json"),
                "--result",
                str(result_path),
            ],
            out / "worker.log",
            should_stop=ctx.should_stop,
            env={"D2S_WORKDIR": str(root), **worker_environment()},
        )
        result = files.load(result_path, JobResult)
        if (
            result.job_id != job.job_id
            or result.status != "succeeded"
            or result.outputs != {"depth": relative}
        ):
            raise ValueError("worker depth chưa trả đúng kết quả của job")
        ctx.report_peak_vram(result.peak_vram_mb)
        target = out / "depth_prior"
        target.mkdir()
        points, colors, frames = [], [], []
        poses = {}
        for cam, item in zip(cameras, items):
            depth = np.load(out / "depth_raw" / f"{item['key']}.npy").astype(np.float32)
            depth *= params.focal_scale
            depth[(~np.isfinite(depth)) | (depth <= 0) | (depth > params.max_depth)] = 0
            np.save(target / f"{item['key']}.npy", depth)
            xyz, rows, columns = backproject_depth(depth, cam, params.point_stride)
            image = np.asarray(
                Image.open(cam.image_path)
                .convert("RGB")
                .resize((depth.shape[1], depth.shape[0]), Image.BILINEAR)
            )
            points.append(xyz.astype(np.float32))
            colors.append(image[rows, columns].astype(np.float32) / 255)
            frames.append(np.full(len(xyz), cam.frame_idx, dtype=np.int32))
            poses[item["key"]] = cam.T_cam_world
        if not points or sum(map(len, points)) == 0:
            raise ValueError("init.depth không sinh được điểm hợp lệ")
        np.savez_compressed(
            out / "points_init.npz",
            points=np.concatenate(points),
            colors=np.concatenate(colors),
            frame_indices=np.concatenate(frames),
        )
        metadata = {
            "backend": params.backend,
            "model_id": BACKENDS[params.backend].model_id,
            "coordinate_system": "canonical_world",
            "depth_convention": "optical_z_m",
            "camera_poses": poses,
            "focal_scale": params.focal_scale,
            "training_pairs_only": True,
        }
        (out / "depth_index.json").write_text(json.dumps(metadata), encoding="utf-8")
        return {"depth": out}
