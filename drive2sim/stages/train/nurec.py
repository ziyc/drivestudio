"""Stage ``train.nurec``: dựng cảnh bằng Instant NuRec (feed-forward, không train theo cảnh).

Chạy ``run_inference.py`` của Instant NuRec trong môi trường riêng (``drive2sim/external/nurec``)
trên clip NCore của ``prep.ncore``, như ``ReconstructionManager`` của Fisheye Fusion Lab: chạy
trong thư mục mã nguồn NuRec, ``INSTANT_NUREC_FULL_PT`` trỏ tới checkpoint, Hugging Face ở chế độ
offline, ghép các đoạn (``--merge``) thành một PLY. Kết quả là thư mục ``model`` có ``nurec/``
(đầu ra gốc: PLY, sky, ảnh xem trước nếu bật), ``scene_nurec.ply`` (PLY đã ghép, hệ world của
clip NCore) và ``train_stats.json`` (thời gian dựng, số Gaussian).

Ba model phát hành: ``pa-multiview`` (nhiều camera, cả camera mắt cá đã resample),
``pa-front`` (một camera trước), ``pq-front`` (đường; NuRec cố định nó vào camera
``camera_front_wide_120fov`` mà clip KITTI-360 không có, nên approach chưa cho chọn). Camera ngữ
cảnh truyền bằng ``--camera-id`` theo thứ tự chuẩn của NuRec (``context_cameras``).

File này chứa:
- ``TrainNurecParams``: tham số.
- ``build_command``, ``nurec_env``: câu lệnh và biến môi trường (tách riêng để test).
- ``TrainNurecStage``: stage đăng ký với engine.
"""

import json
import math
import os
import shutil
import time
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from drive2sim.core.schema import Manifest, Split
from drive2sim.engine import machine
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.external import nurec
from drive2sim.stages.commands import LOG_FILE, run_logged
from drive2sim.stages.prep.ncore import CLIP_FILE

MERGED_PLY = "scene_nurec.ply"
# PLY ngay trước vòng Fixer của train.nurec_refine; eval.ncore chấm cả bản này (so trước/sau Fixer)
BEFORE_FIXER_PLY = "scene_nurec.before_fixer.ply"
FRAMES_PER_CHUNK = 18  # n_frames_per_sample của các model phát hành (instant_nurec/pretrained.py)
# NuRec cắt clip thành đoạn dài max_frame_gap (0,75 s) × FRAMES_PER_CHUNK = 13,5 s
# (instant_nurec/datasets/samplers.py), tính theo thời gian chứ không theo số khung.
CHUNK_SECONDS = 13.5
# NuRec dựng và ghép mỗi lượt 8 đoạn (predict_batch_size mặc định); ghép cả clip 29 đoạn một lượt
# thì hết VRAM 48 GB. tools/nurec_predict.py tách đầu ra mỗi lượt thành <clip>_partNN.ply.
BATCH_CHUNKS = 8
PREDICT_TOOL = "nurec_predict.py"
RECTIFY_TOOL = "rectify_ncore_camera.py"
RECTIFIED_DIR = "rectified_clip"
FRAME_RATE_HZ = 10.0  # chỉ số khung KITTI-360 đếm ở 10 Hz (ROSA lấy mỗi 5 khung)
MAX_CHUNKS = 64  # clip KITTI-360 dài nhất (~8 phút ở 2 Hz) cần khoảng 55 đoạn
STATS_FILE = "train_stats.json"
CONTEXT_FRAMES_FILE = "context_frames.json"
RAW_DIR = "nurec"
UNLIMITED = 0  # n_gaussians = 0: không giới hạn (bỏ voxel hoá)
NO_VOXELIZE = "--no-voxelize"  # cờ của tools/nurec_predict.py
MIN_GAUSSIANS = 100000


class TrainNurecParams(BaseModel):
    """Tham số của ``train.nurec`` (khớp ràng buộc của Fisheye Fusion Lab).

    Attributes:
        model: Model phát hành dùng để dựng.
        n_gaussians: Số Gaussian sau khi ghép, cho mỗi lượt ``BATCH_CHUNKS`` đoạn (clip dài
            dựng nhiều lượt nên tổng nhiều hơn). ``0`` là không giới hạn: vẫn ghép các đoạn nhưng
            bỏ bước voxel hoá, giữ mọi Gaussian model dự đoán (PLY lớn hơn nhiều).
        max_chunks: Số đoạn thời gian ghép lại; ``0`` (mặc định) là tự tính để phủ hết clip:
            mỗi đoạn NuRec dài ``CHUNK_SECONDS`` giây, tối đa ``MAX_CHUNKS`` đoạn.
        include_dynamic: Dựng cả vật chuyển động (chỉ model ``pa-*``).
        render_preview: Ghi thêm ảnh render xem trước (cần gsplat, nvdiffrast trong môi trường
            NuRec).
        rectify_front: Rectify ``image_00`` (pinhole) về camera F-theta 120° mà ``pa-front`` đã
            học (``camera_front_wide_120fov``) rồi mới đưa cho NuRec suy luận, như
            ``docs/camera_rectification.md`` của NVIDIA khuyên. Chỉ ảnh context đổi: refine và
            eval vẫn đọc clip gốc. Phần ngoài trường nhìn của ``image_00`` (khoảng 55 % ảnh đích)
            được inpaint và đánh dấu trong mask ego. Bật mặc định từ 0.5.0 (KITTI-360 0003, 107
            khung test: 18,34 → 21,64 dB); split không có ``image_00`` thì bỏ qua và ghi log.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["pa-multiview", "pa-front", "pq-front"] = "pa-multiview"
    n_gaussians: int = Field(default=500000, ge=0, le=8000000)
    max_chunks: int = Field(default=0, ge=0, le=MAX_CHUNKS)
    include_dynamic: bool = False
    render_preview: bool = False
    rectify_front: bool = True

    @field_validator("n_gaussians")
    @classmethod
    def _limit_or_unlimited(cls, value: int) -> int:
        """``0`` (không giới hạn) hoặc từ ``MIN_GAUSSIANS`` trở lên."""
        if value != UNLIMITED and value < MIN_GAUSSIANS:
            raise ValueError(
                f"n_gaussians phải là 0 (không giới hạn) hoặc ít nhất {MIN_GAUSSIANS}"
            )
        return value


# Vai trò camera ngữ cảnh theo thứ tự chuẩn của NuRec (trước, chéo trái, chéo phải) → camera
# KITTI-360; camera mắt cá đã resample về camera chéo 120° của NVIDIA (prep.ncore, rectify120).
CONTEXT_ROLES = ("image_00", "image_02", "image_03")


def context_cameras(sensors: dict[str, str], model: str) -> list[str]:
    """Tên sensor NCore của camera ngữ cảnh cho ``--camera-id``, theo thứ tự chuẩn của NuRec.

    ``pa-multiview`` nhận 1, 3 hoặc 5 camera (trước, chéo trái, chéo phải...), ``pa-front`` một
    camera trước. ``pq-front`` bị NuRec cố định vào camera ``camera_front_wide_120fov`` mà clip
    KITTI-360 không có.

    Args:
        sensors: ``camera_id`` → tên sensor NCore (``clip.json`` của ``prep.ncore``).
        model: Model NuRec.

    Raises:
        ValueError: Thiếu camera trước, hoặc model ``pq-front``.
    """
    if model == "pq-front":
        raise ValueError(
            "pq-front bị Instant NuRec cố định vào camera_front_wide_120fov, clip KITTI-360 "
            "không có camera đó; chọn pa-multiview hoặc pa-front"
        )
    if "image_00" not in sensors:
        raise ValueError("Instant NuRec cần camera trước image_00 trong split")
    if model == "pa-multiview" and all(role in sensors for role in CONTEXT_ROLES):
        return [sensors[role] for role in CONTEXT_ROLES]
    return [sensors["image_00"]]


def chunks_for(params: TrainNurecParams, frame_ids: list[int]) -> int:
    """Số đoạn thời gian: ``params.max_chunks``, hoặc khi là 0 thì vừa đủ phủ cả clip.

    Args:
        params: Tham số.
        frame_ids: Chỉ số khung KITTI-360 (10 Hz) của clip.
    """
    if params.max_chunks:
        return params.max_chunks
    span = (max(frame_ids) - min(frame_ids)) / FRAME_RATE_HZ if frame_ids else 0.0
    return max(1, min(MAX_CHUNKS, math.ceil(span / CHUNK_SECONDS - 1e-9)))


def build_rectify_command(clip: Path, output_dir: Path, sensor: str) -> list[str]:
    """Câu lệnh rectify một camera của clip về camera F-theta 120° của NVIDIA.

    Args:
        clip: File JSON của clip NCore gốc.
        output_dir: Thư mục ghi clip đã rectify (cùng tên file JSON).
        sensor: Tên sensor NCore của camera cần rectify (camera ``image_00``).
    """
    return [
        str(nurec.nurec_python()), "-u", str(nurec.TOOLS_DIR / RECTIFY_TOOL),
        "--clip", str(clip), "--out-dir", str(output_dir), "--camera", sensor,
    ]  # fmt: skip


def build_command(
    params: TrainNurecParams, clip: Path, output_dir: Path, cameras: list[str]
) -> list[str]:
    """Câu lệnh chạy NuRec bằng Python của venv NuRec.

    Chạy ``tools/nurec_predict.py``, bọc ``run_inference.py`` để các lượt không ghi đè nhau.

    Args:
        params: Tham số.
        clip: File JSON của clip NCore.
        output_dir: Thư mục đầu ra gốc của NuRec.
        cameras: Camera ngữ cảnh (``context_cameras``).

    Raises:
        ValueError: ``include_dynamic`` với ``pq-front``.
    """
    if params.include_dynamic and params.model == "pq-front":
        raise ValueError("include_dynamic chỉ dùng với model pa-front hoặc pa-multiview")
    command = [
        str(nurec.nurec_python()), "-u", str(nurec.TOOLS_DIR / PREDICT_TOOL),
        "--model", params.model, "--ncore-path", str(clip), "--output-dir", str(output_dir),
        "--merge", "--max-chunks", str(params.max_chunks or 1),
    ]  # fmt: skip
    if params.n_gaussians == UNLIMITED:
        command.append(NO_VOXELIZE)
    else:
        command += ["--n-gaussians", str(params.n_gaussians)]
    if params.include_dynamic:
        command.append("--include-dynamic")
    if params.render_preview:
        command.append("--render-preview")
    for camera in cameras:
        command += ["--camera-id", camera]
    return command


def context_frame_timestamps(
    clip_frame_ids: list[int],
    scene_frame_ids: list[int],
    train_pairs: Iterable[tuple[int, str]],
    sensors: dict[str, str],
) -> dict[str, list[int]]:
    """Đổi các cặp ảnh train thành timestamp context cho bộ lấy mẫu NuRec.

    Converter đặt mốc thời gian ở khung gốc đầu tiên của clip, với nhịp KITTI-360 10 Hz.
    Giữ mốc này để ảnh, pose và kết quả đánh giá cùng hệ thời gian; chỉ giới hạn ảnh context.

    Args:
        clip_frame_ids: Số hiệu khung gốc thực sự có trong clip NCore.
        scene_frame_ids: Số hiệu khung gốc, theo thứ tự khung của toàn cảnh chuẩn.
        train_pairs: Các cặp chỉ số khung cảnh và camera thuộc ``split.train``.
        sensors: Camera context được chọn và tên sensor tương ứng trong NCore.

    Returns:
        Timestamp micro giây được phép chọn cho từng sensor, theo thứ tự tăng dần.

    Raises:
        ValueError: Nếu clip rỗng hoặc một sensor context không còn ảnh train trong clip.
    """
    if not clip_frame_ids:
        raise ValueError("clip NuRec không có khung để chọn context")
    available = set(clip_frame_ids)
    origin = clip_frame_ids[0]
    selected: dict[str, set[int]] = {sensor: set() for sensor in sensors.values()}
    for frame, camera in train_pairs:
        if camera not in sensors:
            continue
        raw_frame = scene_frame_ids[frame]
        if raw_frame in available:
            selected[sensors[camera]].add(round((raw_frame - origin) * 1_000_000 / FRAME_RATE_HZ))
    if any(not frames for frames in selected.values()):
        raise ValueError("camera context NuRec không có ảnh train trong clip; kiểm tra split")
    return {sensor: sorted(frames) for sensor, frames in selected.items()}


def nurec_env(checkpoint: Path) -> dict[str, str]:
    """Biến môi trường cho ``run_inference.py`` (như Fisheye Fusion Lab).

    ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` như stage train, eval khác: bước gộp
    Gaussian (voxelize lớp tĩnh) xin một khối lớn liền; trên GPU dùng chung, vài GB bị giữ mà
    phân mảnh là đủ hết bộ nhớ. Biến đã đặt ở môi trường ngoài thì giữ nguyên.

    Máy nhiều GPU mà chưa đặt ``CUDA_VISIBLE_DEVICES``: chạy trên GPU còn trống nhiều nhất
    (``machine.freest_gpu``), vì GPU 0 thường đã có job khác.
    """
    python_bin = str(nurec.nurec_python().parent)
    env = {
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        ),
        "INSTANT_NUREC_FULL_PT": str(checkpoint),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MAX_JOBS": "2",
        "VIRTUAL_ENV": str(nurec.nurec_python().parent.parent),
        "PATH": python_bin + os.pathsep + os.environ.get("PATH", ""),
    }
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu = machine.freest_gpu()
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def _part_plies(raw_dir: Path) -> list[Path]:
    """PLY Gaussian của từng lượt (``*_partNN.ply``, bỏ file ``.sky.*``), theo thứ tự lượt."""
    plies = [
        p
        for p in raw_dir.rglob("*_part*.ply")
        if ".sky" not in p.name and ".render" not in p.name and p.stat().st_size
    ]
    return sorted(plies, key=lambda p: p.name)


def _merged_ply(raw_dir: Path) -> Path:
    """PLY Gaussian lớn nhất trong đầu ra (bỏ file ``.sky.*``); dùng khi không có file phần."""
    plies = [p for p in raw_dir.rglob("*.ply") if ".sky" not in p.name and p.stat().st_size]
    if not plies:
        raise RuntimeError("Instant NuRec xong nhưng không ghi PLY nào")
    return max(plies, key=lambda p: p.stat().st_size)


def combine_parts(parts: list[Path], target: Path) -> None:
    """Nối Gaussian của các lượt (cùng hệ world của clip, cùng thuộc tính) thành một PLY."""
    import numpy as np

    from drive2sim.external.nurec import ply

    header, first = ply.read_ply(parts[0])
    data = [first]
    for path in parts[1:]:
        other_header, other = ply.read_ply(path)
        if other.dtype != first.dtype:
            raise RuntimeError(f"{path.name}: thuộc tính khác {parts[0].name}, không ghép được")
        data.append(other)
    ply.write_ply(target, header, np.concatenate(data))


def _vertex_count(ply: Path) -> int:
    with ply.open("rb") as stream:
        for _ in range(200):
            line = stream.readline().decode("ascii", "replace").strip()
            if line.startswith("element vertex"):
                return int(line.split()[2])
            if line == "end_header":
                break
    return 0


@register_stage("train.nurec")
class TrainNurecStage(Stage):
    """Dựng cảnh từ clip NCore bằng Instant NuRec."""

    # 0.5.0: rectify_front bật mặc định
    version: ClassVar[str] = "0.5.0"
    cacheable: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"clip": "ncore_clip"}
    outputs: ClassVar[dict[str, str]] = {"model": "model"}
    Params: ClassVar[type[BaseModel]] = TrainNurecParams

    @classmethod
    def unavailable_reason(
        cls, manifest: Manifest, split: Optional[Split] = None
    ) -> Optional[str]:
        """Báo sớm khi camera tham chiếu NuRec bị dành riêng cho đánh giá."""
        if split is not None and "image_00" in split.test_only_cameras:
            return "NuRec cần image_00 làm context; camera này đang được chọn chỉ test"
        return None

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Chạy Instant NuRec, chép PLY đã ghép thành ``scene_nurec.ply``.

        Context chỉ dùng các cặp ảnh train có mặt trong clip, còn clip đầy đủ vẫn dành
        cho đánh giá. Timestamp được lưu trong thư mục model để có thể kiểm tra đầu vào.

        Args:
            ctx: Ngữ cảnh chứa cảnh chuẩn, split và thư mục ghi kết quả của stage.
            inputs: Artifact ``clip`` do ``prep.ncore`` tạo.
            params: Tham số mô hình NuRec và cách ghép Gaussian.

        Returns:
            ``{"model": <thư mục stage>}``.

        Raises:
            RuntimeError: Thiếu checkpoint hoặc NuRec không ghi PLY.
            ValueError: Camera context không có ảnh train hợp lệ trong clip.
        """
        assert isinstance(params, TrainNurecParams)
        checkpoint = nurec.checkpoint_path(params.model)
        if not checkpoint.is_file():
            raise RuntimeError(
                f"chưa có checkpoint {params.model} ({checkpoint}): bash envs/install_nurec.sh "
                f"--models {params.model} hoặc nút cài trên trang Chạy mới"
            )
        record = json.loads((inputs["clip"] / CLIP_FILE).read_text(encoding="utf-8"))
        clip = inputs["clip"] / record["clip"]
        cameras = context_cameras(
            {c: s for c, s in record["sensors"].items() if c not in ctx.split.test_only_cameras},
            params.model,
        )
        scene_frame_ids = [
            int(line) for line in (ctx.scene.root / "frame_ids.txt").read_text().split()
        ]
        allowed_frames = context_frame_timestamps(
            record["frame_ids"],
            scene_frame_ids,
            ctx.split.train,
            {camera: sensor for camera, sensor in record["sensors"].items() if sensor in cameras},
        )
        context_path = ctx.output_dir / CONTEXT_FRAMES_FILE
        context_path.write_text(json.dumps(allowed_frames, indent=2) + "\n", encoding="utf-8")
        chunks = chunks_for(params, record["frame_ids"])
        params = params.model_copy(update={"max_chunks": chunks})
        raw_dir = ctx.output_dir / RAW_DIR
        shutil.rmtree(raw_dir, ignore_errors=True)  # bỏ phần của lần chạy trước (chạy tiếp)
        raw_dir.mkdir(parents=True, exist_ok=True)
        ctx.progress(0.0, f"Instant NuRec {params.model}, {chunks} đoạn")
        front = record["sensors"].get("image_00")
        if params.rectify_front and (front is None or front not in cameras):
            # mặc định bật: split không có camera trước thì không có gì để rectify
            ctx.progress(0.0, "bỏ rectify_front: split không có image_00 làm camera context")
            params = params.model_copy(update={"rectify_front": False})
        if params.rectify_front:
            rectified = ctx.output_dir / RECTIFIED_DIR
            shutil.rmtree(rectified, ignore_errors=True)
            ctx.progress(0.0, "rectify image_00 về camera F-theta 120°")
            run_logged(
                build_rectify_command(clip, rectified, front),
                ctx.output_dir / LOG_FILE,
                cwd=nurec.nurec_dir(),
                should_stop=ctx.should_stop,
            )
            clip = rectified / clip.name  # chỉ bước suy luận đọc clip đã rectify
        began = time.monotonic()
        command = build_command(params, clip, raw_dir, cameras)
        command += ["--context-frames", str(context_path.resolve())]
        run_logged(
            command,
            ctx.output_dir / LOG_FILE,
            cwd=nurec.nurec_dir(),
            should_stop=ctx.should_stop,
            env=nurec_env(checkpoint),
        )
        elapsed = time.monotonic() - began
        target = ctx.output_dir / MERGED_PLY
        parts = _part_plies(raw_dir)
        if parts:
            combine_parts(parts, target)
            source = parts[0].parent
        else:
            merged = _merged_ply(raw_dir)
            target.write_bytes(merged.read_bytes())
            source = merged
        stats = {
            "train_time_s": round(elapsed, 1),
            "num_gaussians": _vertex_count(target),
            "num_iters": 0,
            "model": params.model,
            "context_cameras": cameras,
            "context_frames_per_camera": {
                sensor: len(frames) for sensor, frames in allowed_frames.items()
            },
            "max_chunks": chunks,
            "rectify_front": params.rectify_front,
            "parts": len(parts) or 1,
            "source_ply": str(source.relative_to(ctx.output_dir)),
        }
        (ctx.output_dir / STATS_FILE).write_text(json.dumps(stats, indent=2) + "\n")
        ctx.progress(1.0, f"{stats['num_gaussians']:,} Gaussian")
        return {"model": ctx.output_dir}
