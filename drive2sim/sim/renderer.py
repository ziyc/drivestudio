"""Interface ``Renderer`` mức L2 và các tiện ích thời gian, pose dùng chung (CONTRACTS mục 8).

File này chứa:
- ``CameraSpec``, ``ActorState``: thông số camera ảo và trạng thái actor truyền cho ``Renderer``.
- ``Renderer``: giao thức mà mọi renderer L2 cài đặt (``world_frame``, ``timeline_us``,
  ``camera()``, ``render()``).
- ``RendererUnavailableError``: lỗi khi codebase chưa có renderer hoặc approach chưa đạt L2.
- ``nearest_frame``, ``scene_timeline``: ánh xạ ``timestamp_us`` sang chỉ số khung và đọc dòng
  thời gian từ ``timestamps.txt`` (thuần Python, không cần numpy/torch).
- ``mid_pose``: nội suy giữa hai pose (tịnh tiến tuyến tính, quay slerp) cho 3DGS khi camera có
  rolling shutter.
- ``require_l2``, ``load_renderer``: kiểm tra mức năng lực theo file approach hiện tại và nạp lớp
  renderer tương ứng theo ``codebase``.

Không import ``torch`` hay ``numpy`` ở cấp module để CLI, Studio và test ở ``.venv`` nhẹ dùng được.
Xem ARCHITECTURE mục 2.20, 4.8 và CONTRACTS mục 8.
"""

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Optional, Protocol

from drive2sim.core import files
from drive2sim.core.schema import RunRecord
from drive2sim.engine.approaches import load_approach
from drive2sim.engine.run import D2S_DIR, RUN_FILE
from drive2sim.engine.workdir import Workdir

SUPPORTED_MODELS: tuple[str, ...] = ("opencv_pinhole", "opencv_fisheye", "ftheta")
DRIVESTUDIO_MODEL: dict[str, str] = {
    "opencv_pinhole": "pinhole",
    "opencv_fisheye": "fisheye",
    "ftheta": "ftheta",
}
CONTRACTS_MODEL: dict[str, str] = {v: k for k, v in DRIVESTUDIO_MODEL.items()}
SYNTHETIC_STEP_US = 100_000
L2_LEVELS: tuple[str, ...] = ("L2", "L3", "L4")
RENDERERS: dict[str, str] = {
    "drivestudio": "drive2sim.sim.drivestudio_renderer:DriveStudioRenderer",
}


class RendererUnavailableError(RuntimeError):
    """Không dùng được ``Renderer`` L2: codebase chưa cài đặt hoặc approach mới ở mức L1."""


@dataclass
class CameraSpec:
    """Thông số một camera để render (CONTRACTS mục 8).

    Attributes:
        model: Mô hình ống kính: ``opencv_pinhole``, ``opencv_fisheye`` hoặc ``ftheta``.
        width: Chiều rộng ảnh, pixel.
        height: Chiều cao ảnh, pixel.
        intrinsics: Dict nội tham số: ``fx, fy, cx, cy``; mắt cá thêm ``k1..k4`` (hoặc
            ``radial_coeffs``); F-theta chứa calib F-theta (``ftheta_parameters``).
        shutter: Loại shutter (``GLOBAL``, ``ROLLING_TOP_TO_BOTTOM``...), như manifest.
        source_camera_id: Camera của cảnh để lấy ma trận chỉnh màu và bầu trời; ``None`` là camera
            đầu của split.
    """

    model: str
    width: int
    height: int
    intrinsics: dict[str, Any]
    shutter: str = "GLOBAL"
    source_camera_id: Optional[str] = None


@dataclass
class ActorState:
    """Trạng thái một actor ở một thời điểm (CONTRACTS mục 8; dùng từ mức L3).

    Attributes:
        track_id: Định danh actor.
        T_object_world_start: Ma trận 4×4 của actor đầu phơi sáng.
        T_object_world_end: Ma trận 4×4 của actor cuối phơi sáng.
        visible: ``False`` để ẩn actor.
    """

    track_id: str
    T_object_world_start: Any
    T_object_world_end: Any
    visible: bool = True


class Renderer(Protocol):
    """Giao thức render L2 cho một run đã dựng (CONTRACTS mục 8)."""

    world_frame: str
    timeline_us: list[int]
    synthetic_timeline: bool

    def camera(self, camera_id: str) -> CameraSpec:
        """Trả thông số camera đã train (đúng kích thước đã train)."""

    def render(
        self,
        camera: CameraSpec,
        T_camera_world_start: object,
        T_camera_world_end: object,
        timestamp_us: int,
        actors: Optional[list[ActorState]] = None,
        outputs: tuple[str, ...] = ("rgb",),
    ) -> dict[str, Any]:
        """Vẽ ảnh từ pose camera bất kỳ; ``rgb`` là ``uint8[H,W,3]``."""


def nearest_frame(timeline_us: Sequence[int], timestamp_us: int) -> int:
    """Tìm chỉ số khung có mốc thời gian gần ``timestamp_us`` nhất.

    Khi ``timestamp_us`` nằm ngoài hai đầu dòng thời gian, trả ``0`` hoặc ``len - 1``. Khi nằm
    đúng chính giữa hai khung, chọn khung đứng trước để ổn định.

    Args:
        timeline_us: Mốc thời gian tăng dần của từng khung, micro giây.
        timestamp_us: Mốc thời gian cần tra, micro giây.

    Returns:
        Chỉ số khung trong ``0 .. len(timeline_us) - 1``.

    Raises:
        ValueError: Nếu ``timeline_us`` rỗng.
    """
    if not timeline_us:
        raise ValueError("timeline_us không được rỗng")
    pos = bisect_left(timeline_us, timestamp_us)
    if pos <= 0:
        return 0
    if pos >= len(timeline_us):
        return len(timeline_us) - 1
    before = timeline_us[pos - 1]
    after = timeline_us[pos]
    return pos - 1 if (timestamp_us - before) <= (after - timestamp_us) else pos


def scene_timeline(scene_dir: Path, start: int, num_frames: int) -> tuple[list[int], bool]:
    """Đọc dòng thời gian cho đoạn khung của run từ ``timestamps.txt`` của cảnh.

    Cảnh chưa có ``timestamps.txt`` dùng mốc giả 10 Hz ``[i * 100000]`` chỉ ở bên trong và trả
    ``synthetic = True`` (ARCHITECTURE mục 2.20, CONTRACTS mục 8).

    Args:
        scene_dir: Thư mục cảnh ``data/<scene_id>/``.
        start: Chỉ số khung đầu của run trong cảnh (``data.start_timestep``).
        num_frames: Số khung của run.

    Returns:
        ``(timeline_us, synthetic)``: danh sách đúng ``num_frames`` mốc (micro giây) và cờ mốc giả.

    Raises:
        ValueError: Nếu ``num_frames < 0``, ``start < 0``, hoặc ``timestamps.txt`` tồn tại nhưng
            hỏng hoặc không đủ khung cho đoạn ``[start, start + num_frames)``.
    """
    if start < 0 or num_frames < 0:
        raise ValueError(f"đoạn khung không hợp lệ: start={start}, num_frames={num_frames}")
    path = Path(scene_dir) / "timestamps.txt"
    if not path.is_file():
        return [i * SYNTHETIC_STEP_US for i in range(num_frames)], True
    raw_lines = [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    try:
        all_stamps = [int(line) for line in raw_lines]
    except ValueError as error:
        raise ValueError(f"{path} chứa dòng không phải số nguyên: {error}") from None
    end = start + num_frames
    if end > len(all_stamps):
        raise ValueError(
            f"{path} chỉ có {len(all_stamps)} mốc, không đủ cho đoạn [{start}, {end})"
        )
    return all_stamps[start:end], False


def mid_pose(a: object, b: object) -> object:
    """Nội suy giữa hai ma trận pose 4×4 SE(3): tịnh tiến tuyến tính, quay slerp ở ``t = 0.5``.

    Dùng cho renderer 3DGS (chỉ nhận một pose duy nhất) khi camera có rolling shutter.

    Args:
        a: Ma trận pose đầu 4×4.
        b: Ma trận pose cuối 4×4.

    Returns:
        Ma trận 4×4 ``float64`` ở giữa ``a`` và ``b``.
    """
    import numpy as np

    from drive2sim.core.pose import matrix_to_quat, quat_to_matrix

    ma = np.asarray(a, dtype=np.float64)
    mb = np.asarray(b, dtype=np.float64)
    qa = np.array(matrix_to_quat(ma[:3, :3]), dtype=np.float64)
    qb = np.array(matrix_to_quat(mb[:3, :3]), dtype=np.float64)
    qa /= np.linalg.norm(qa) or 1.0
    qb /= np.linalg.norm(qb) or 1.0
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.999999:
        qm = qa + qb
    else:
        theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
        sin_theta = float(np.sin(theta))
        weight = float(np.sin(0.5 * theta)) / sin_theta
        qm = weight * qa + weight * qb
    norm = float(np.linalg.norm(qm))
    qm = qm / norm if norm > 1e-12 else qa

    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = quat_to_matrix(float(qm[0]), float(qm[1]), float(qm[2]), float(qm[3]))
    result[:3, 3] = 0.5 * (ma[:3, 3] + mb[:3, 3])
    return result


def require_l2(approach_id: str, approaches_dir: Optional[Path] = None) -> None:
    """Kiểm tra approach hiện tại đã đạt tối thiểu mức L2 chưa.

    Đọc từ file approach hiện tại (không đọc ``run.json``) để các run cũ train lúc approach còn ở
    L1 vẫn render được khi approach lên L2 (CONTRACTS mục 8, ARCHITECTURE mục 2.20).

    Args:
        approach_id: Định danh approach, ví dụ ``"omnire"``.
        approaches_dir: Thư mục file approach (mặc định của package; truyền trong test).

    Raises:
        RendererUnavailableError: Nếu approach hiện ở mức dưới L2.
    """
    approach = load_approach(approach_id, directory=approaches_dir)
    if approach.level not in L2_LEVELS:
        raise RendererUnavailableError(
            f"approach {approach_id!r} mới đạt {approach.level}, cần tối thiểu L2 để render "
            "từ pose camera tự do"
        )


def _import_string(dotted: str) -> object:
    """Nạp đối tượng theo chuỗi ``module.path:ClassName``."""
    module_name, attr_name = dotted.split(":", 1)
    return getattr(import_module(module_name), attr_name)


def load_renderer(
    run_dir: Path,
    workdir: Workdir,
    device: str = "cuda",
    approaches_dir: Optional[Path] = None,
) -> Renderer:
    """Nạp ``Renderer`` L2 tương ứng với codebase của run.

    Args:
        run_dir: Thư mục run.
        workdir: Thư mục làm việc.
        device: Thiết bị chạy model, mặc định ``"cuda"``.
        approaches_dir: Thư mục file approach (tuỳ chọn, dùng trong test).

    Returns:
        Đối tượng cài đặt giao thức ``Renderer``.

    Raises:
        RendererUnavailableError: Nếu approach chưa đạt L2 hoặc codebase chưa có renderer L2.
    """
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    approach_id = record.approach.approach_id
    require_l2(approach_id, approaches_dir=approaches_dir)
    codebase = load_approach(approach_id, directory=approaches_dir).codebase
    target = RENDERERS.get(codebase)
    if target is None:
        raise RendererUnavailableError(
            f"codebase {codebase!r} của approach {approach_id!r} chưa có Renderer L2"
        )
    renderer_cls = _import_string(target)
    return renderer_cls(run_dir, workdir, device=device)
