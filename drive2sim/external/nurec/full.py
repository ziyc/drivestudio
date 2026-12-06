"""NuRec của NVIDIA (tối ưu đầy đủ, github.com/NVIDIA/NuRec) cho phương pháp Hybrid.

Khác Instant NuRec (feed-forward, ``train.nurec``): NuRec train Gaussian theo cảnh, khởi tạo từ PLY
gộp của Instant NuRec (luồng chính thức trong docs.nvidia.com/nurec, mục "Reconstruct an AV Scene
with NuRec"). NuRec chạy trong Docker image ``nurec_dev:local`` dựng từ mã nguồn nhánh
``release/26.10`` (``envs/install_nurec_full.sh``); mọi lệnh đi qua ``tools/nurec_dev.sh``, bản
script của hàm ``nurec_dev`` trong tài liệu NVIDIA, có thêm các thư mục cần gắn vào container.

Nơi cài: biến ``D2S_NUREC_FULL_DIR``, mặc định ``~/.cache/drive2sim/nurec``.

File này chứa:
- ``BRANCH``, ``IMAGE``, ``DEPS_IMAGE``, ``TRAIN_CONFIG``: bản NuRec và cấu hình train dùng.
- ``nurec_full_dir``, ``dev_command``: đường dẫn bản cài, lệnh chạy trong container.
- ``aux_command``, ``train_command``, ``val_command``, ``render_command``: lệnh của từng bước
  theo tài liệu NVIDIA (khoá cấu hình chép nguyên văn).
- ``environment_problems``: những gì còn thiếu để chạy (mã nguồn, Docker, image).

Chưa chạy thật lần nào (cần GPU > 24 GB): các lệnh theo tài liệu, xem
``docs/experiments/remote_validation_runbook.md`` mục E.
"""

import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from drive2sim.external.nurec import TOOLS_DIR

NUREC_FULL_DIR_ENV = "D2S_NUREC_FULL_DIR"
REPO_URL = "https://github.com/NVIDIA/NuRec.git"
BRANCH = "release/26.10"
IMAGE = "nurec_dev:local"
DEPS_IMAGE = "ghcr.io/nvidia/nurec/nurec_dev_deps:26.10"
# Preset AV của NVIDIA; đã chọn bộ khởi tạo Instant NuRec cho lớp nền.
TRAIN_CONFIG = "configs/apps/prod/Hyperion-8.1/car2sim_6cam.yaml"
DEV_SCRIPT = TOOLS_DIR / "nurec_dev.sh"


def nurec_full_dir() -> Path:
    """Thư mục mã nguồn NuRec (``D2S_NUREC_FULL_DIR`` hoặc ``~/.cache/drive2sim/nurec``)."""
    default = Path.home() / ".cache" / "drive2sim" / "nurec"
    return Path(os.environ.get(NUREC_FULL_DIR_ENV, default)).expanduser()


def _ids(values: Sequence[str]) -> str:
    """Danh sách cho Hydra, không có dấu cách (tài liệu NVIDIA yêu cầu)."""
    return "[" + ",".join(values) + "]"


def dev_command(args: Sequence[str], mounts: Sequence[Path] = ()) -> list[str]:
    """Lệnh chạy ``args`` trong container NuRec, gắn thêm ``mounts`` (cùng đường dẫn).

    ``mounts`` truyền qua biến ``NUREC_MOUNTS`` (``run_logged`` không đổi môi trường), nên lệnh
    đi qua ``env``.
    """
    mount_list = ":".join(str(Path(m).resolve()) for m in mounts)
    return [
        "env",
        f"NUREC_SRC={nurec_full_dir()}",
        f"NUREC_MOUNTS={mount_list}",
        "bash",
        str(DEV_SCRIPT),
        *args,
    ]


def aux_command(manifest: Path, out_dir: Path, cameras: Sequence[str]) -> list[str]:
    """Sinh dữ liệu phụ (segmentation, LiDAR theo camera) mà NuRec cần cạnh clip NCore."""
    args = [
        "bazelisk", "run", "//apps:nurec_tools", "--", "ncore-aux-data",
        f"--dataset-path={manifest}", f"--output-dir={out_dir}",
        *[f"--camera-id={c}" for c in cameras],
        "--store-meta", "--no-seg-logits", "--lidar-seg-camvis",
    ]  # fmt: skip
    return dev_command(args, [manifest.parent, out_dir])


def train_command(
    manifest: Path,
    out_dir: Path,
    cameras: Sequence[str],
    lidars: Sequence[str],
    init_ply: Path,
    max_epochs: int,
    val_cameras: Sequence[str] = (),
) -> list[str]:
    """Train NuRec, lớp nền khởi tạo từ ``init_ply`` (PLY gộp của Instant NuRec)."""
    args = [
        "bazelisk", "run", "//:run", "--",
        "mode=train", f"out_dir={out_dir}", f"--config-name={TRAIN_CONFIG}",
        f"dataset.path={manifest}", f"dataset.camera_ids={_ids(cameras)}",
        f"dataset.lidar_ids={_ids(lidars)}", "dataset.aux_data=True",
        f"+model.layers.background.initialization.path={init_ply}",
        f"trainer.max_epochs={max_epochs}",
    ]  # fmt: skip
    if val_cameras:
        args.append(f"dataset.val_camera_ids={_ids(val_cameras)}")
    return dev_command(args, [manifest.parent, out_dir, init_ply.parent])


def val_command(run_dir: Path, out_dir: Path) -> list[str]:
    """Chấm run đã train (``mode=val``): ghi ``val/metrics.yaml`` với ``test/psnr``."""
    args = [
        "bazelisk", "run", "//:run", "--",
        f"--config-name={run_dir / 'config' / 'parsed.yaml'}", "mode=val",
        f"resume={run_dir / 'checkpoints' / 'last.ckpt'}", f"out_dir={out_dir}",
    ]  # fmt: skip
    return dev_command(args, [run_dir, out_dir])


def render_command(
    usdz: Path, out_dir: Path, cameras: Sequence[str], frame_step: int, image_scale: float
) -> list[str]:
    """Render ảnh và video từ ``last.usdz`` (lệnh ``render`` của NuRec)."""
    args = [
        "bazelisk", "run", "//:run", "--", "render",
        "--artifact-path", str(usdz), "--output-dir", str(out_dir),
        "--frame-step", str(frame_step), "--image-scale", str(image_scale),
        *[a for c in cameras for a in ("--camera-id", c)],
        "--image-format", "png", "--frame-naming", "frame-end-timestamp",
        "--replicate-training-views", "--export-video",
    ]  # fmt: skip
    return dev_command(args, [usdz.parent, out_dir])


def environment_problems() -> list[str]:
    """Những gì còn thiếu để chạy NuRec trên máy này; rỗng là đủ."""
    problems = []
    repo = nurec_full_dir()
    if not (repo / "deps" / "docker").is_dir():
        problems.append(f"chưa có mã nguồn NuRec ở {repo} (bash envs/install_nurec_full.sh)")
    if shutil.which("docker") is None:
        problems.append("chưa cài Docker (cần 23.0.1+, Buildx, NVIDIA Container Toolkit)")
        return problems
    found = subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True, check=False
    ).returncode
    if found != 0:
        problems.append(f"chưa build image {IMAGE} (bash envs/install_nurec_full.sh)")
    return problems
