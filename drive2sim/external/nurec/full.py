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
- ``holdout``, ``holdout_overrides``, ``metric_overrides``: giữ khung test của split khỏi train và
  chấm đúng các khung đó, bật SSIM, LPIPS (khoá đọc từ mã nguồn NuRec, xem dưới).
- ``aux_command``, ``train_command``, ``val_command``, ``render_command``: lệnh của từng bước
  theo tài liệu NVIDIA (khoá cấu hình chép nguyên văn).

Chấm trên khung chưa thấy: preset ``car2sim_6cam`` chấm cứ 3 khung một trên chính khung đã train
và tắt SSIM, LPIPS (``configs/system/gaussians.yaml``). Mã nguồn NuRec có sampler ``holdout``
(``nurec/datasets/samplers/holdout.py``: loại ``exclude_frames_start::exclude_every_n_frames``
khỏi train), NVIDIA dùng nó trong ``configs/experimental/simuli/pandaset_nvs.yaml``.
``holdout_overrides`` làm như vậy với đúng khung test của split: loại khỏi train, ``val`` chấm
đúng các khung đó, ở độ phân giải gốc (``n_val_image_subsample=1``). Sampler ``coverage`` mặc định
đòi phần chọn camera cũng là ``coverage``, nên phần chọn camera đổi sang ``uniform`` như
``holdout.yaml`` của NVIDIA.
- ``environment_problems``: những gì còn thiếu để chạy (mã nguồn, Docker, image).

Chưa chạy thật lần nào (cần GPU > 24 GB): các lệnh theo tài liệu và mã nguồn, xem
``docs/experiments/remote_validation_runbook.md`` mục E.
"""

import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from drive2sim.external.nurec import TOOLS_DIR

NUREC_FULL_DIR_ENV = "D2S_NUREC_FULL_DIR"
REPO_URL = "https://github.com/NVIDIA/NuRec.git"
BRANCH = "release/26.10"
IMAGE = "nurec_dev:local"
# Hỏi Docker daemon có trả lời không; daemon treo thì coi như không dùng được.
DOCKER_PROBE_TIMEOUT_S = 10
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


class HoldoutError(ValueError):
    """Khung test của split không cách đều trong clip: sampler holdout không biểu diễn được."""


def holdout(test_indices: Sequence[int], num_frames: int) -> tuple[int, int]:
    """``(start, step)`` sao cho khung test là ``range(start, num_frames, step)`` của clip.

    Raises:
        HoldoutError: Khung test không cách đều, hoặc thiếu khung nào trong dãy đó.
    """
    indices = sorted(set(test_indices))
    if len(indices) < 2:
        raise HoldoutError(f"cần ít nhất 2 khung test trong clip, có {len(indices)}")
    start, step = indices[0], indices[1] - indices[0]
    if indices != list(range(start, num_frames, step)):
        raise HoldoutError(
            "khung test của split không cách đều trong clip NCore: dùng split every_nth_frame:N "
            "có đoạn khung liền nhau"
        )
    return start, step


def holdout_overrides(start: int, step: int) -> list[str]:
    """Khoá Hydra: loại khung ``start::step`` khỏi train, ``val`` chấm đúng các khung đó."""
    sampler = "++dataset.samplers.batch_sampler"
    return [
        f"{sampler}.camera_sensor_sampler.name=uniform",
        f"{sampler}.camera_frame_sampler.name=holdout",
        f"{sampler}.camera_frame_sampler.exclude_frames_start={start}",
        f"{sampler}.camera_frame_sampler.exclude_every_n_frames={step}",
        f"{sampler}.camera_frame_sampler.include_frames_start=null",
        f"{sampler}.camera_frame_sampler.include_every_n_frames=null",
        f"++dataset.val_camera_frame_start={start}",
        f"++dataset.val_camera_frame_step={step}",
        "++dataset.n_val_image_subsample=1",
    ]


def metric_overrides() -> list[str]:
    """Bật SSIM, LPIPS khi chấm (preset tắt, chỉ tính PSNR)."""
    return ["++system.test.metrics.ssim.enabled=true", "++system.test.metrics.lpips.enabled=true"]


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
    extra: Sequence[str] = (),
) -> list[str]:
    """Train NuRec, lớp nền khởi tạo từ ``init_ply`` (PLY gộp của Instant NuRec).

    ``extra``: khoá Hydra thêm, ví dụ ``holdout_overrides`` và ``metric_overrides``.
    """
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
    args.extend(extra)
    return dev_command(args, [manifest.parent, out_dir, init_ply.parent])


def val_command(run_dir: Path, out_dir: Path) -> list[str]:
    """Chấm run đã train (``mode=val``): ghi ``val/metrics.yaml``.

    Có ``test/psnr``, ``test/ssim``, ``test/lpips``. Holdout nằm sẵn trong ``parsed.yaml`` của lần
    train; SSIM, LPIPS bật lại cho chắc.
    """
    args = [
        "bazelisk", "run", "//:run", "--",
        f"--config-name={run_dir / 'config' / 'parsed.yaml'}", "mode=val",
        f"resume={run_dir / 'checkpoints' / 'last.ckpt'}", f"out_dir={out_dir}",
        *metric_overrides(),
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


def docker_problem() -> Optional[str]:
    """Lý do không dùng được Docker trên máy này; ``None`` là dùng được.

    Hỏi phiên bản của Docker daemon (``docker version``): có lệnh ``docker`` mà tài khoản không
    thuộc nhóm ``docker`` thì daemon từ chối (``permission denied`` trên
    ``/var/run/docker.sock``). Trước đây trường hợp này chỉ hiện thành "chưa build image", và nút
    cài chạy tới bước build mới lỗi; thêm nhóm cần quyền admin nên phải nói rõ.

    Returns:
        Câu tiếng Việt nói thiếu gì và cách sửa, hoặc ``None``.
    """
    if shutil.which("docker") is None:
        return "chưa cài Docker (cần 23.0.1+, Buildx, NVIDIA Container Toolkit)"
    try:
        probe = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=DOCKER_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"không hỏi được Docker daemon: {error}"
    if probe.returncode == 0:
        return None
    if "permission denied" in probe.stderr.lower():
        return (
            "tài khoản này không có quyền dùng Docker (chưa thuộc nhóm docker): admin chạy "
            "sudo usermod -aG docker $USER, rồi đăng nhập lại"
        )
    return f"Docker daemon không chạy hoặc lỗi: {probe.stderr.strip()[-300:]}"


def environment_problems() -> list[str]:
    """Những gì còn thiếu để chạy NuRec trên máy này; rỗng là đủ."""
    problems = []
    repo = nurec_full_dir()
    if not (repo / "deps" / "docker").is_dir():
        problems.append(f"chưa có mã nguồn NuRec ở {repo} (bash envs/install_nurec_full.sh)")
    docker = docker_problem()
    if docker:
        problems.append(docker)
        return problems
    found = subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True, check=False
    ).returncode
    if found != 0:
        problems.append(f"chưa build image {IMAGE} (bash envs/install_nurec_full.sh)")
    return problems
