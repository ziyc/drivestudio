"""``DriveStudioRenderer``: cài đặt ``Renderer`` L2 cho các approach dòng DriveStudio.

File này chứa:
- ``DriveStudioRenderer``: nạp trainer DriveStudio qua ``model_files.prepare`` và
  ``frame_server.load``, dựng ``cam_infos`` / ``image_infos`` qua
  ``PixelSource.prepare_virtual_camera`` + ``novel_view_frame``, rồi gọi
  ``trainer(image_infos=..., camera_infos=..., novel_view=True)``.

Chỉ chạy trong môi trường chính có PyTorch và gsplat-geer; không import ``studio/``.
Xem ARCHITECTURE mục 2.15, 2.20, 4.8 và CONTRACTS mục 8.
"""

import copy
import json
import os
import threading
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml

from drive2sim.core import files
from drive2sim.core.schema import Manifest, RunRecord
from drive2sim.engine.run import D2S_DIR, RUN_FILE
from drive2sim.engine.workdir import Workdir
from drive2sim.paths import SMPL_MODEL_ENV, find_smpl_model
from drive2sim.recon.tools import frame_server
from drive2sim.sim.model_files import prepare
from drive2sim.sim.renderer import (
    CONTRACTS_MODEL,
    DRIVESTUDIO_MODEL,
    SUPPORTED_MODELS,
    ActorState,
    CameraSpec,
    mid_pose,
    nearest_frame,
    scene_timeline,
)


def _extract_k(intrinsics: dict[str, Any]) -> Optional[np.ndarray]:
    """Dựng ma trận K 3×3 nếu ``intrinsics`` có đủ ``fx, fy, cx, cy``."""
    if all(k in intrinsics for k in ("fx", "fy", "cx", "cy")):
        return np.array(
            [
                [float(intrinsics["fx"]), 0.0, float(intrinsics["cx"])],
                [0.0, float(intrinsics["fy"]), float(intrinsics["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    return None


def _extract_radial(intrinsics: dict[str, Any]) -> Optional[list[float]]:
    """Lấy 4 hệ số ``k1..k4`` cho camera mắt cá OpenCV, nếu có."""
    if "radial_coeffs" in intrinsics and intrinsics["radial_coeffs"] is not None:
        return [float(v) for v in intrinsics["radial_coeffs"]]
    if any(k in intrinsics for k in ("k1", "k2", "k3", "k4")):
        return [float(intrinsics.get(k, 0.0)) for k in ("k1", "k2", "k3", "k4")]
    return None


def _extract_ftheta(intrinsics: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Lấy dict calib F-theta từ ``CameraSpec.intrinsics``."""
    if "ftheta_parameters" in intrinsics and intrinsics["ftheta_parameters"] is not None:
        return dict(intrinsics["ftheta_parameters"])
    if "reference_poly" in intrinsics:
        return dict(intrinsics)
    return None


class DriveStudioRenderer:
    """Renderer L2 bọc ``trainer.forward(..., novel_view=True)`` của DriveStudio.

    Dùng cùng đường render với đánh giá (``eval``) và video novel gốc (``render_novel_views``),
    giữ nguyên mọi node (nền, xe, người SMPL, vật biến dạng), bầu trời và ``AffineTransform``.

    Attributes:
        world_frame: Luôn là ``"drivestudio_world"`` (hệ world gốc của run, như ``cameras.json``).
        timeline_us: Mốc thời gian (µs) của từng khung trong run, tăng dần.
        synthetic_timeline: ``True`` nếu cảnh chưa có ``timestamps.txt`` nên dùng mốc giả nội bộ.
        render_mode: Chế độ rasterizer của run (``default``, ``ut`` hoặc ``geer``).
        warnings: Các cảnh báo phát sinh trong quá trình render (ví dụ rolling shutter trên 3DGS).
    """

    world_frame: str = "drivestudio_world"

    def __init__(
        self,
        run_dir: Path,
        workdir: Workdir,
        device: str = "cuda",
        _loaded: Optional[tuple[object, object, int, object, Manifest, int]] = None,
    ) -> None:
        """Nạp checkpoint, dataset ở chế độ viewer và bảng ánh xạ camera.

        Args:
            run_dir: Thư mục run.
            workdir: Thư mục làm việc.
            device: Thiết bị chạy model (mặc định ``"cuda"``).
            _loaded: Tham số nội bộ dùng trong test để truyền sẵn
                ``(trainer, dataset, num_frames, device, manifest, start_timestep)`` mà không cần
                nạp checkpoint thật.
        """
        self.run_dir = Path(run_dir)
        self.workdir = workdir
        self._lock = threading.Lock()
        self._warned_rolling_shutter = False
        self.warnings: list[str] = []
        self._prepared_cache: dict[tuple[object, ...], dict[str, Any]] = {}

        if _loaded is not None:
            self.trainer, self.dataset, self.num_frames, self.device, manifest, start_timestep = (
                _loaded
            )
            scene_dir = workdir.scene_dir(manifest.scene_id)
        else:
            if SMPL_MODEL_ENV not in os.environ:
                smpl_model = find_smpl_model(workdir.root)
                if smpl_model is not None:
                    os.environ[SMPL_MODEL_ENV] = str(smpl_model)
            record = files.load(self.run_dir / D2S_DIR / RUN_FILE, RunRecord)
            manifest = workdir.load_scene(record.scene_id).manifest
            scene_dir = workdir.scene_dir(record.scene_id)
            ckpt, cfg_path, _ = prepare(workdir, self.run_dir)
            cfg_dict = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            start_timestep = int(cfg_dict.get("data", {}).get("start_timestep", 0))
            self.trainer, self.dataset, self.num_frames, self.device = frame_server.load(
                str(ckpt), str(cfg_path)
            )

        if (
            device
            and torch.device(device).type == "cpu"
            and torch.device(self.device).type == "cuda"
        ):
            raise ValueError(
                "DriveStudioRenderer (L2) cần GPU CUDA; model đang nạp trên CUDA, "
                "không chạy được với device='cpu'"
            )

        self.trainer.set_eval()
        self.render_mode: str = str(self.trainer.render_cfg.get("render_mode", "default"))
        self.timeline_us, self.synthetic_timeline = scene_timeline(
            scene_dir, start_timestep, self.num_frames
        )

        # Ánh xạ camera_id (trong manifest) -> khoá trong pixel_source.camera_data.
        self._manifest_cameras = {cam.camera_id: cam for cam in manifest.cameras}
        self._camera_index: dict[str, int] = {}
        camera_data = self.dataset.pixel_source.camera_data
        for idx, cam in enumerate(manifest.cameras):
            if idx in camera_data:
                self._camera_index[cam.camera_id] = idx
        if not self._camera_index:
            for idx in self.dataset.pixel_source.camera_list:
                name = getattr(camera_data[idx], "cam_name", str(idx))
                self._camera_index[str(name)] = idx
        first_idx = self.dataset.pixel_source.camera_list[0]
        self._default_camera_id = next(
            (cid for cid, idx in self._camera_index.items() if idx == first_idx),
            next(iter(self._camera_index)),
        )

    @property
    def camera_ids(self) -> list[str]:
        """Danh sách ``camera_id`` của các camera có trong run theo thứ tự nạp."""
        return list(self._camera_index.keys())

    def camera(self, camera_id: str) -> CameraSpec:
        """Trả ``CameraSpec`` của một camera đã train, đúng kích thước và calib lúc train.

        Args:
            camera_id: Định danh camera trong manifest, ví dụ ``"CAM_FRONT"``.

        Returns:
            ``CameraSpec`` ở độ phân giải và mô hình ống kính mà trainer đã dùng.

        Raises:
            KeyError: Nếu ``camera_id`` không nằm trong split của run.
        """
        if camera_id not in self._camera_index:
            raise KeyError(
                f"run không có camera {camera_id!r}; các camera có: {', '.join(self.camera_ids)}"
            )
        cam_idx = self._camera_index[camera_id]
        cam_data = self.dataset.pixel_source.camera_data[cam_idx]
        ds_model = getattr(cam_data, "camera_model", "pinhole")
        model = CONTRACTS_MODEL.get(ds_model, "opencv_pinhole")
        K = cam_data.intrinsics[0].detach().cpu().numpy()
        intrinsics: dict[str, Any] = {
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
        }
        if model == "opencv_fisheye":
            radial = getattr(cam_data, "radial_coeffs", None)
            coeffs = radial.detach().cpu().tolist() if radial is not None else [0.0, 0.0, 0.0, 0.0]
            for key, value in zip(("k1", "k2", "k3", "k4"), coeffs):
                intrinsics[key] = float(value)
            max_angle = getattr(cam_data, "max_angle", None)
            if max_angle is not None:
                intrinsics["max_angle"] = float(max_angle)
        elif model == "ftheta":
            ftheta = getattr(cam_data, "ftheta_parameters", None)
            if ftheta is not None:
                intrinsics["ftheta_parameters"] = copy.deepcopy(ftheta)
        manifest_cam = self._manifest_cameras.get(camera_id)
        shutter = manifest_cam.shutter if manifest_cam is not None else "GLOBAL"
        return CameraSpec(
            model=model,
            width=int(cam_data.WIDTH),
            height=int(cam_data.HEIGHT),
            intrinsics=intrinsics,
            shutter=shutter,
            source_camera_id=camera_id,
        )

    def _prepared_camera(self, camera: CameraSpec, source_cam_idx: int) -> dict[str, Any]:
        """Dựng (và nhớ cache) dữ liệu camera ảo ``prepare_virtual_camera``."""
        ds_model = DRIVESTUDIO_MODEL[camera.model]
        intr = camera.intrinsics or {}
        fov = intr.get("fov_deg")
        K = _extract_k(intr) if fov is None else None
        radial = _extract_radial(intr) if ds_model == "fisheye" else None
        ftheta = _extract_ftheta(intr) if ds_model == "ftheta" else None
        max_angle = intr.get("max_angle") if ds_model == "fisheye" else None

        cache_key = (
            source_cam_idx,
            ds_model,
            int(camera.width),
            int(camera.height),
            None if fov is None else float(fov),
            None if K is None else tuple(float(x) for x in K.reshape(-1)),
            None if radial is None else tuple(radial),
            None if ftheta is None else json.dumps(ftheta, sort_keys=True),
            None if max_angle is None else float(max_angle),
        )
        cached = self._prepared_cache.get(cache_key)
        if cached is not None:
            return cached
        prepared = self.dataset.pixel_source.prepare_virtual_camera(
            dataset_type=getattr(self.dataset, "type", None),
            camera_model=ds_model,
            camera_id=source_cam_idx,
            height=int(camera.height),
            width=int(camera.width),
            fov=fov,
            radial_coeffs=radial,
            ftheta_parameters=ftheta,
            render_mode=self.render_mode,
            intrinsics=K,
            fisheye_max_angle=max_angle,
        )
        self._prepared_cache[cache_key] = prepared
        return prepared

    def render(
        self,
        camera: CameraSpec,
        T_camera_world_start: object,
        T_camera_world_end: object,
        timestamp_us: int,
        actors: Optional[list[ActorState]] = None,
        outputs: tuple[str, ...] = ("rgb",),
    ) -> dict[str, np.ndarray]:
        """Render một khung từ pose camera bất kỳ bằng đường ``trainer.forward(novel_view=True)``.

        Args:
            camera: Thông số camera ảo (mô hình, kích thước, nội tham số, shutter, camera nguồn).
            T_camera_world_start: Ma trận 4×4 camera → world đầu phơi sáng (hệ
                ``drivestudio_world``).
            T_camera_world_end: Ma trận 4×4 cuối phơi sáng (chỉ có tác dụng khi rolling shutter).
            timestamp_us: Mốc thời gian cần render, micro giây (đổi sang khung gần nhất).
            actors: Chưa hỗ trợ ở L2; khác ``None`` sẽ ném ``NotImplementedError``.
            outputs: Các đầu ra cần lấy, gồm ``"rgb"``, ``"depth"`` và/hoặc ``"alpha"``.

        Returns:
            Dict chứa ``rgb`` (``uint8[H, W, 3]``), ``depth`` (``float32[H, W]``, mét) và/hoặc
            ``alpha`` (``float32[H, W]`` trong ``[0, 1]``: độ phủ của Gaussian, trước khi cộng
            trời; ``0`` ở tia không hợp lệ của ống kính).

        Raises:
            NotImplementedError: Nếu ``actors`` khác ``None``.
            ValueError: Nếu mô hình camera không tương thích với renderer của run, yêu cầu đầu ra
                không hỗ trợ, hoặc yêu cầu ``depth`` khi renderer không trả độ sâu.
        """
        if actors is not None:
            raise NotImplementedError("DriveStudioRenderer mức L2 chưa hỗ trợ chỉnh actors (L3)")
        if camera.model not in SUPPORTED_MODELS:
            supported = ", ".join(SUPPORTED_MODELS)
            raise ValueError(f"mô hình camera không hỗ trợ: {camera.model!r}; hỗ trợ: {supported}")
        if self.render_mode == "default" and camera.model != "opencv_pinhole":
            raise ValueError(
                f"renderer 3DGS (default) chỉ vẽ được opencv_pinhole, không vẽ được "
                f"{camera.model} (cần 3DGUT hoặc 3DGEER; xem ARCHITECTURE mục 2.15)"
            )
        unknown_outputs = [name for name in outputs if name not in ("rgb", "depth", "alpha")]
        if unknown_outputs:
            raise ValueError(f"đầu ra không hỗ trợ: {', '.join(unknown_outputs)}")

        source_cam_id = camera.source_camera_id or self._default_camera_id
        if source_cam_id not in self._camera_index:
            cams = ", ".join(self.camera_ids)
            raise ValueError(f"camera nguồn {source_cam_id!r} không có trong run; có: {cams}")
        source_cam_idx = self._camera_index[source_cam_id]
        frame = nearest_frame(self.timeline_us, int(timestamp_us))

        pose_start = np.asarray(T_camera_world_start, dtype=np.float32).reshape(4, 4)
        pose_end = np.asarray(T_camera_world_end, dtype=np.float32).reshape(4, 4)

        use_rs = camera.shutter != "GLOBAL"
        pose_end_for_cam: Optional[np.ndarray] = None
        shutter_for_cam = "GLOBAL"
        if use_rs and self.render_mode == "default":
            pose_for_frame = np.asarray(mid_pose(pose_start, pose_end), dtype=np.float32)
            if not self._warned_rolling_shutter:
                msg = (
                    "renderer 3DGS không hỗ trợ rolling shutter; đang dùng pose giữa "
                    "(mid_pose) thay cho camera_to_world_end"
                )
                warnings.warn(msg, UserWarning, stacklevel=2)
                self.warnings.append(msg)
                self._warned_rolling_shutter = True
        elif use_rs:
            pose_for_frame = pose_start
            pose_end_for_cam = pose_end
            shutter_for_cam = camera.shutter
        else:
            pose_for_frame = pose_start

        with self._lock, torch.no_grad():
            prepared = self._prepared_camera(camera, source_cam_idx)
            normed_time = float(self.trainer.normalized_timestamps[frame])
            frame_data = self.dataset.pixel_source.novel_view_frame(
                pose_for_frame, frame, prepared, normed_time=normed_time
            )
            cam_infos = frame_data["cam_infos"]
            image_infos = frame_data["image_infos"]
            for group in (cam_infos, image_infos):
                for key, value in group.items():
                    if isinstance(value, torch.Tensor):
                        group[key] = value.to(self.device, non_blocking=True)
            if pose_end_for_cam is not None:
                cam_infos["camera_to_world_end"] = torch.from_numpy(pose_end_for_cam).to(
                    self.device
                )
                cam_infos["shutter_type"] = shutter_for_cam

            raw = self.trainer(image_infos=image_infos, camera_infos=cam_infos, novel_view=True)

            result: dict[str, np.ndarray] = {}
            if "rgb" in outputs:
                rgb = raw["rgb"].detach().cpu().numpy().clip(min=1e-6, max=1.0 - 1e-6)
                if "egocar_masks" in image_infos:
                    mask = image_infos["egocar_masks"].detach().cpu().numpy()[..., None]
                    rgb = rgb * (1.0 - mask)
                # Giữ đúng cách làm tròn (rgb * 255).astype(np.uint8) của render_novel_views
                result["rgb"] = (rgb * 255).astype(np.uint8)
            if "depth" in outputs:
                depth_tensor = raw.get("depth")
                if depth_tensor is None:
                    raise ValueError(
                        f"renderer {self.render_mode!r} của run này không trả độ sâu (depth)"
                    )
                depth = depth_tensor.detach().cpu().numpy()
                if depth.ndim == 3 and depth.shape[-1] == 1:
                    depth = depth[..., 0]
                result["depth"] = depth.astype(np.float32)
            if "alpha" in outputs:
                alpha_tensor = raw.get("opacity")
                if alpha_tensor is None:
                    raise ValueError(
                        f"renderer {self.render_mode!r} của run này không trả độ phủ (alpha)"
                    )
                alpha = alpha_tensor.detach().cpu().numpy()
                if alpha.ndim == 3 and alpha.shape[-1] == 1:
                    alpha = alpha[..., 0]
                if "egocar_masks" in image_infos:
                    alpha = alpha * (1.0 - image_infos["egocar_masks"].detach().cpu().numpy())
                result["alpha"] = np.clip(alpha, 0.0, 1.0).astype(np.float32)
            return result
