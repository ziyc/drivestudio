"""NuRec của NVIDIA (tối ưu đầy đủ, github.com/NVIDIA/NuRec) cho phương pháp Hybrid.

Khác Instant NuRec (feed-forward, ``train.nurec``): NuRec train Gaussian theo cảnh, khởi tạo từ PLY
gộp của Instant NuRec (luồng chính thức trong docs.nvidia.com/nurec, mục "Reconstruct an AV Scene
with NuRec"). NuRec chạy trong container dựng từ mã nguồn nhánh ``release/26.10``
(``envs/install_nurec_full.sh``): Docker image ``nurec_dev:local`` như tài liệu NVIDIA, hoặc file
Apptainer ``nurec_dev.sif`` khi tài khoản không dùng được Docker (máy dùng chung không có sudo,
ARCHITECTURE mục 2.23). Mọi lệnh đi qua ``tools/nurec_dev.sh``, bản script của hàm ``nurec_dev``
trong tài liệu NVIDIA, có thêm các thư mục cần gắn vào container và nhánh Apptainer.

Nơi cài: biến ``D2S_NUREC_FULL_DIR``, mặc định ``~/.cache/drive2sim/nurec``; phần Apptainer (file
``.sif``, thư viện NVENC, Apptainer cài không cần root) ở thư mục cạnh đó, đuôi ``-apptainer``.

File này chứa:
- ``BRANCH``, ``IMAGE``, ``DEPS_IMAGE``, ``TRAIN_CONFIG``: bản NuRec và cấu hình train dùng.
- ``nurec_full_dir``, ``apptainer_dir``, ``apptainer_binary``, ``container_runtime``,
  ``dev_command``: đường dẫn bản cài, chọn Docker hay Apptainer, lệnh chạy trong container.
- ``model_free_lidar_overrides``: khoá Hydra cho clip có LiDAR mà không có thông số cấu tạo LiDAR.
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
- ``docker_problem``, ``apptainer_problem``, ``environment_problems``: những gì còn thiếu để
  chạy (mã nguồn, Docker hoặc Apptainer, image).

Đã chạy tay bằng Apptainer trên máy lab (RTX 6000 Ada 48 GB, 08/12/2026): dữ liệu phụ, train
30.000 bước (14 phút), xuất USDZ, ``mode=val`` trên KITTI-360 0002; nhánh Docker chưa chạy thật.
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
# Cùng preset nhưng dùng tia LiDAR đo được thay cho lưới của mô hình cảm biến: cho clip có LiDAR
# mà không có thông số cấu tạo LiDAR (converter KITTI-360 không ghi); với car2sim_6cam NuRec báo
# "lidar model parameters are mandatory".
TRAIN_CONFIG_MODEL_FREE_LIDAR = (
    "configs/apps/prod/Hyperion-8.1/car2sim_6cam_unstructured_lidar.yaml"
)
DEV_SCRIPT = TOOLS_DIR / "nurec_dev.sh"
SIF_NAME = "nurec_dev.sif"
NVENC_DIR = "nvenc"
DOCKER = "docker"
APPTAINER = "apptainer"
USERNS_LIMIT = Path("/proc/sys/user/max_user_namespaces")


def nurec_full_dir() -> Path:
    """Thư mục mã nguồn NuRec (``D2S_NUREC_FULL_DIR`` hoặc ``~/.cache/drive2sim/nurec``)."""
    default = Path.home() / ".cache" / "drive2sim" / "nurec"
    return Path(os.environ.get(NUREC_FULL_DIR_ENV, default)).expanduser()


def apptainer_dir() -> Path:
    """Thư mục phần Apptainer: ``<nurec_full_dir>-apptainer`` (``nurec_dev.sif``, ``nvenc/``)."""
    source = nurec_full_dir()
    return source.with_name(source.name + "-apptainer")


def apptainer_binary() -> Optional[Path]:
    """Tìm lệnh ``apptainer`` trên PATH, hoặc bản không cần root do bộ cài NuRec đặt."""
    found = shutil.which(APPTAINER)
    if found:
        return Path(found)
    local = apptainer_dir() / "apptainer" / "bin" / APPTAINER
    return local if local.is_file() else None


def container_runtime() -> Optional[str]:
    """Chọn nơi chạy NuRec: ``docker`` nếu dùng được và đã có image, sau đó ``apptainer``.

    Docker đi trước vì là đường chính trong tài liệu NVIDIA. Apptainer dùng khi tài khoản không
    vào được Docker daemon (không thuộc nhóm ``docker``, không có sudo) mà đã có file ``.sif``.

    Returns:
        ``"docker"``, ``"apptainer"``, hoặc ``None`` khi chưa dùng được cái nào.
    """
    if docker_problem() is None and _docker_image_exists():
        return DOCKER
    if apptainer_binary() is not None and (apptainer_dir() / SIF_NAME).is_file():
        return APPTAINER
    return None


def _docker_image_exists() -> bool:
    """Kiểm image ``nurec_dev:local`` đã build chưa (chỉ gọi khi Docker daemon trả lời)."""
    found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)
    return found.returncode == 0


def _ids(values: Sequence[str]) -> str:
    """Danh sách cho Hydra, không có dấu cách (tài liệu NVIDIA yêu cầu)."""
    return "[" + ",".join(values) + "]"


def dev_command(args: Sequence[str], mounts: Sequence[Path] = ()) -> list[str]:
    """Tạo lệnh chạy ``args`` trong container NuRec, gắn thêm ``mounts`` (cùng đường dẫn).

    Biến môi trường truyền qua ``env`` vì ``run_logged`` không đổi môi trường: ``NUREC_MOUNTS``
    (các thư mục, cách nhau bởi ``:``), ``NUREC_RUNTIME`` (``container_runtime``; chưa dùng được
    cái nào thì để ``docker`` cho lỗi Docker hiện như trước), ``NUREC_SIF``, ``NUREC_APPTAINER``,
    ``NUREC_NVENC`` cho nhánh Apptainer.

    Args:
        args: Lệnh chạy trong container, ví dụ ``["bazelisk", "run", "//:run", "--", ...]``.
        mounts: Thư mục cần thấy bên trong container; đường dẫn được resolve.

    Returns:
        Tham số cho ``subprocess``: ``["env", "NUREC_SRC=...", ..., "bash", "<nurec_dev.sh>",
        *args]``.
    """
    mount_list = ":".join(str(Path(m).resolve()) for m in mounts)
    binary = apptainer_binary()
    return [
        "env",
        f"NUREC_SRC={nurec_full_dir()}",
        f"NUREC_MOUNTS={mount_list}",
        f"NUREC_RUNTIME={container_runtime() or DOCKER}",
        f"NUREC_SIF={apptainer_dir() / SIF_NAME}",
        f"NUREC_APPTAINER={binary or APPTAINER}",
        f"NUREC_NVENC={apptainer_dir() / NVENC_DIR}",
        "bash",
        str(DEV_SCRIPT),
        *args,
    ]


def _clip_mounts(manifest: Path) -> list[Path]:
    """Liệt kê thư mục của manifest và nơi các liên kết trong đó trỏ tới (cache ``prep.ncore``).

    ``train.nurec_full`` liên kết clip vào ``data/`` của stage; container chỉ đọc được đích của
    liên kết khi thư mục đích cũng được gắn vào.
    """
    folders = {manifest.parent.resolve()}
    if manifest.parent.is_dir():
        folders.update(item.resolve().parent for item in manifest.parent.iterdir())
    return sorted(folders)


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


def model_free_lidar_overrides(fov_vert_deg: tuple[float, float]) -> list[str]:
    """Tạo khoá Hydra đi kèm ``TRAIN_CONFIG_MODEL_FREE_LIDAR`` cho LiDAR không có mô hình cảm biến.

    Preset tia đo được cần góc nhìn dọc của LiDAR khi không có mô hình cảm biến
    (``dataset.lidar_unstructured_fov_vert_deg``). Mẫu bắn tia (``firing_patterns``) ghi vào USDZ
    cần cả các tia không phản hồi; clip chỉ có điểm phản hồi nên phải tắt, như preset
    ``car2sim_lidarfree`` của NVIDIA. Mẫu này chỉ dùng khi mô phỏng lại LiDAR, ảnh camera không
    cần.

    Args:
        fov_vert_deg: Góc nhìn dọc ``(thấp, cao)`` của LiDAR, đơn vị độ.

    Returns:
        Hai khoá ``++dataset.lidar_unstructured_fov_vert_deg=[lo,hi]`` và
        ``++checkpoint.artifact.firing_patterns.enabled=false``.
    """
    low, high = fov_vert_deg
    return [
        f"++dataset.lidar_unstructured_fov_vert_deg=[{low},{high}]",
        "++checkpoint.artifact.firing_patterns.enabled=false",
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
    return dev_command(args, [*_clip_mounts(manifest), out_dir])


def train_command(
    manifest: Path,
    out_dir: Path,
    cameras: Sequence[str],
    lidars: Sequence[str],
    init_ply: Path,
    max_epochs: int,
    val_cameras: Sequence[str] = (),
    extra: Sequence[str] = (),
    config: str = TRAIN_CONFIG,
) -> list[str]:
    """Tạo lệnh train NuRec, lớp nền khởi tạo từ ``init_ply`` (PLY gộp của Instant NuRec).

    Args:
        manifest: Manifest của clip NCore (đã liên kết vào ``data/`` của stage).
        out_dir: Thư mục NuRec ghi run (``outputs/``).
        cameras: Camera train, tên sensor trong clip.
        lidars: LiDAR train; rỗng là không dùng LiDAR.
        init_ply: PLY gộp của Instant NuRec.
        max_epochs: Số epoch (preset: 1 epoch = 30.000 mẫu).
        val_cameras: Camera chấm; rỗng là theo preset (camera trước của xe NVIDIA).
        extra: Khoá Hydra thêm, ví dụ ``holdout_overrides``, ``metric_overrides``.
        config: Preset, ``TRAIN_CONFIG`` hoặc ``TRAIN_CONFIG_MODEL_FREE_LIDAR``.

    Returns:
        Lệnh qua ``dev_command``.
    """
    args = [
        "bazelisk", "run", "//:run", "--",
        "mode=train", f"out_dir={out_dir}", f"--config-name={config}",
        f"dataset.path={manifest}", f"dataset.camera_ids={_ids(cameras)}",
        f"dataset.lidar_ids={_ids(lidars)}", "dataset.aux_data=True",
        f"+model.layers.background.initialization.path={init_ply}",
        f"trainer.max_epochs={max_epochs}",
    ]  # fmt: skip
    if val_cameras:
        args.append(f"dataset.val_camera_ids={_ids(val_cameras)}")
    args.extend(extra)
    return dev_command(args, [*_clip_mounts(manifest), out_dir, init_ply.parent])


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


def apptainer_problem() -> Optional[str]:
    """Trả lý do không chạy được Apptainer không cần root trên máy này; ``None`` là chạy được.

    Có lệnh ``apptainer`` thì coi là chạy được. Chưa có thì ``install_nurec_full.sh`` tự cài bản
    không cần root; bản này cần user namespace không đặc quyền của nhân Linux
    (``/proc/sys/user/max_user_namespaces`` lớn hơn 0).

    Returns:
        Câu tiếng Việt nói thiếu gì, hoặc ``None``.
    """
    if apptainer_binary() is not None:
        return None
    try:
        allowed = int(USERNS_LIMIT.read_text().strip()) > 0
    except (OSError, ValueError):
        allowed = False
    if not allowed:
        return (
            "nhân Linux tắt user namespace không đặc quyền nên không cài được Apptainer "
            "không cần root"
        )
    return None


def environment_problems() -> list[str]:
    """Liệt kê những gì còn thiếu để chạy NuRec trên máy này; rỗng là đủ.

    Đủ khi có mã nguồn và một trong hai: Docker dùng được và đã build ``nurec_dev:local``, hoặc
    Apptainer có file ``nurec_dev.sif``. Thiếu cả hai thì nói lý do của Docker và cách cài bằng
    Apptainer.

    Returns:
        Danh sách câu tiếng Việt, rỗng là đủ.
    """
    problems = []
    repo = nurec_full_dir()
    if not (repo / "deps" / "docker").is_dir():
        problems.append(f"chưa có mã nguồn NuRec ở {repo} (bash envs/install_nurec_full.sh)")
    if container_runtime() is not None:
        return problems
    problems.append(docker_problem() or f"chưa build image {IMAGE}")
    problems.append(
        f"chưa có {apptainer_dir() / SIF_NAME} (bash envs/install_nurec_full.sh dựng bằng "
        "Apptainer khi không dùng được Docker)"
    )
    return problems
