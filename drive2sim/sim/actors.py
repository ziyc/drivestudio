"""Actor của gói xem trước và phép chỉnh actor theo phiên bản (L3), không cần numpy.

Trang Xem 3D, API Studio và ``PackageScene`` cùng dùng một mô hình chỉnh sửa (``edit.json``,
schema ``ActorEdit`` trong ``core/schema.py``): mỗi actor có ``state`` (``visible``, ``hidden``,
``deleted``) và danh sách điểm mốc ``keys = [{frame, T}]``. Ở mỗi mốc có delta world
``D_k = T_k · R_k⁻¹`` (``R_k`` là pose ghi trong gói ở khung đó); khung ``f`` bất kỳ lấy pose mới
``P_f = D(f) · R_f`` với ``D(f)`` là delta của mốc gần nhất (trước mốc đầu, sau mốc cuối) hoặc
nội suy giữa hai mốc (tịnh tiến tuyến tính, quay slerp quaternion). ``R_f = None`` (actor vắng)
thì vẫn ``None``. Bản TypeScript cùng thuật toán ở
``studio/frontend/src/viewer/actorEdit.ts``; ca kiểm chung
``tests/drive2sim/fixtures/actor_edit_cases.json`` chạy ở cả pytest và ``npm test``.

File này chứa:
- Toán ma trận 4×4 theo hàng (16 số) và quaternion ``wxyz``: ``multiply``, ``inverse_rigid``,
  ``quat_from_matrix``, ``matrix_from_quat``, ``slerp``, ``blend_delta``.
- ``edit_track``: áp chỉnh sửa của một actor lên pose từng khung của nó.
- ``apply_actor_edit``: áp ``edit.json`` lên ``actor_poses.json`` hoặc ``human_poses.json``.
- ``package_fingerprint``: vân tay của gói (SHA-256 của các file pose và metadata).
- ``list_actors``: liệt kê actor của gói (loại node, khoảng khung có mặt, có Gaussian hay chỉ
  hộp), đọc nhãn và kích thước từ ``boxes.json`` khi gói 0.3 có.
- ``validate_edit``: kiểm một phiên bản với gói (track lạ, mốc ở khung vắng, mốc cho actor chỉ có
  hộp), ``missing_tracks``: track của phiên bản không còn trong gói.
- ``edit_summary``, ``edit_file_fingerprint``.

Chạy được trong ``.venv`` nhẹ của Studio (chỉ thư viện chuẩn và pydantic).
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Union

from drive2sim.core.schema import ActorEdit, ActorEditEntry, ActorEditSummary

Matrix = list[float]  # 4x4 theo hàng, 16 số
Quat = tuple[float, float, float, float]  # w, x, y, z

PREVIEW_FILE = "preview.json"
ACTOR_POSES_FILE = "actor_poses.json"
HUMAN_POSES_FILE = "human_poses.json"
BOXES_FILE = "boxes.json"
# Thứ tự file góp vào vân tay của gói; file không có thì bỏ qua.
FINGERPRINT_FILES = (PREVIEW_FILE, ACTOR_POSES_FILE, HUMAN_POSES_FILE, BOXES_FILE)
# Tiền tố track id trong gói → node của DriveStudio (``export_preview``).
NODE_BY_PREFIX = {
    "rigid": "RigidNodes",
    "bezier": "BezierNodes",
    "smpl": "SMPLNodes",
    "deformable": "DeformableNodes",
}
# Ngưỡng dot của hai quaternion coi như trùng hướng: nội suy tuyến tính rồi chuẩn hoá thay vì
# slerp (tránh chia cho sin gần 0). Bản TypeScript dùng cùng ngưỡng.
SLERP_LINEAR_DOT = 0.9995

EntryLike = Union[ActorEditEntry, Mapping[str, Any]]


# ---------------------------------------------------------------- toán ma trận và quaternion


def multiply(a: Sequence[float], b: Sequence[float]) -> Matrix:
    """Tích ``a · b`` của hai ma trận 4×4 theo hàng."""
    return [sum(a[r * 4 + k] * b[k * 4 + c] for k in range(4)) for r in range(4) for c in range(4)]


def inverse_rigid(m: Sequence[float]) -> Matrix:
    """Nghịch đảo của phép biến đổi cứng: ``[Rᵀ, −Rᵀ t]``.

    Pose trong gói là xoay + dời (float32 nên chỉ gần trực chuẩn); dùng chuyển vị như mọi chỗ
    khác của tool để hai bản Python và TypeScript cho cùng số.
    """
    r = [[m[i * 4 + j] for j in range(3)] for i in range(3)]
    t = [m[3], m[7], m[11]]
    out = [0.0] * 16
    for i in range(3):
        for j in range(3):
            out[i * 4 + j] = r[j][i]
        out[i * 4 + 3] = -sum(r[k][i] * t[k] for k in range(3))
    out[15] = 1.0
    return out


def quat_from_matrix(m: Sequence[float]) -> Quat:
    """Quaternion ``wxyz`` (``w ≥ 0``) của phần xoay 3×3 của ma trận 4×4 theo hàng (Shepperd)."""
    m00, m01, m02 = m[0], m[1], m[2]
    m10, m11, m12 = m[4], m[5], m[6]
    m20, m21, m22 = m[8], m[9], m[10]
    trace = m00 + m11 + m22
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        q = (0.25 / s, (m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s)
    elif m00 > m11 and m00 > m22:
        s = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        q = ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    elif m11 > m22:
        s = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        q = ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
        q = ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
    norm = math.sqrt(sum(v * v for v in q))
    sign = -1.0 if q[0] < 0 else 1.0
    return (q[0] * sign / norm, q[1] * sign / norm, q[2] * sign / norm, q[3] * sign / norm)


def matrix_from_quat(q: Sequence[float], t: Sequence[float]) -> Matrix:
    """Ma trận 4×4 theo hàng từ quaternion ``wxyz`` (đã chuẩn hoá) và phần dời ``t``."""
    w, x, y, z = q
    return [
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        t[0],
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        t[1],
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
        t[2],
        0.0,
        0.0,
        0.0,
        1.0,
    ]


def slerp(a: Sequence[float], b: Sequence[float], alpha: float) -> Quat:
    """Nội suy cầu hai quaternion ``wxyz`` theo đường ngắn nhất, ``alpha`` 0 là ``a``."""
    dot = sum(x * y for x, y in zip(a, b))
    if dot < 0:
        b = [-v for v in b]
        dot = -dot
    if dot > SLERP_LINEAR_DOT:
        q = [x + (y - x) * alpha for x, y in zip(a, b)]
    else:
        theta = math.acos(min(1.0, dot))
        sin_theta = math.sin(theta)
        wa = math.sin((1 - alpha) * theta) / sin_theta
        wb = math.sin(alpha * theta) / sin_theta
        q = [wa * x + wb * y for x, y in zip(a, b)]
    norm = math.sqrt(sum(v * v for v in q))
    return (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)


def blend_delta(a: Sequence[float], b: Sequence[float], alpha: float) -> Matrix:
    """Delta nằm giữa hai delta: phần dời tuyến tính, phần xoay slerp; ``alpha`` 0 là ``a``."""
    if alpha <= 0:
        return list(a)
    if alpha >= 1:
        return list(b)
    q = slerp(quat_from_matrix(a), quat_from_matrix(b), alpha)
    t = [a[i] + (b[i] - a[i]) * alpha for i in (3, 7, 11)]
    return matrix_from_quat(q, t)


# ---------------------------------------------------------------- áp chỉnh sửa


def _entry(entry: EntryLike) -> ActorEditEntry:
    return entry if isinstance(entry, ActorEditEntry) else ActorEditEntry.model_validate(entry)


def edit_track(
    entry: EntryLike, poses: Sequence[Optional[Sequence[float]]]
) -> list[Optional[Matrix]]:
    """Pose từng khung của một actor sau khi áp chỉnh sửa của nó.

    Args:
        entry: Chỉnh sửa của actor (``ActorEditEntry`` hoặc dict cùng dạng).
        poses: Pose vật → world ghi trong gói theo khung (16 số theo hàng, ``None`` khi vắng).

    Returns:
        Pose mới theo khung; ``None`` ở khung vắng, và ở mọi khung nếu actor ``hidden`` hoặc
        ``deleted``.

    Raises:
        ValueError: Nếu một mốc ở ngoài dải khung hoặc ở khung actor vắng mặt.
    """
    entry = _entry(entry)
    if entry.state != "visible":
        return [None] * len(poses)
    if not entry.keys:
        return [None if pose is None else list(pose) for pose in poses]
    frames: list[int] = []
    deltas: list[Matrix] = []
    for key in entry.keys:
        if key.frame >= len(poses) or poses[key.frame] is None:
            raise ValueError(f"key at frame {key.frame}: actor is absent in that frame")
        frames.append(key.frame)
        deltas.append(multiply(key.T, inverse_rigid(poses[key.frame])))
    out: list[Optional[Matrix]] = []
    segment = 0
    for f, pose in enumerate(poses):
        if pose is None:
            out.append(None)
            continue
        if f <= frames[0]:
            delta = deltas[0]
        elif f >= frames[-1]:
            delta = deltas[-1]
        else:
            while frames[segment + 1] < f:
                segment += 1
            alpha = (f - frames[segment]) / (frames[segment + 1] - frames[segment])
            delta = blend_delta(deltas[segment], deltas[segment + 1], alpha)
        out.append(multiply(delta, pose))
    return out


def apply_actor_edit(
    edit: Union[ActorEdit, Mapping[str, Any]], recorded: Mapping[str, Any]
) -> dict:
    """Áp một phiên bản lên file pose của gói (``actor_poses.json`` hoặc ``human_poses.json``).

    Với người SMPL, pose trong ``human_poses.json`` là ma trận dời (cộng sau khi uốn, như
    ``place_skinned``); pose mới ``D · T`` vì vậy xoay người quanh gốc của người rồi dời.

    Args:
        edit: Phiên bản (``ActorEdit`` hoặc dict cùng dạng).
        recorded: ``{"track_ids": [N], "T_object_world": [F][N] 16 số | null}``.

    Returns:
        Dict cùng dạng ``recorded`` với pose đã chỉnh; actor không có trong ``edit.actors``
        giữ nguyên, actor ``hidden``/``deleted`` thành ``null`` ở mọi khung.

    Raises:
        ValueError: Nếu một mốc ở khung actor vắng mặt.
    """
    actors = edit.actors if isinstance(edit, ActorEdit) else ActorEdit.model_validate(edit).actors
    track_ids = list(recorded["track_ids"])
    table = [list(row) for row in recorded["T_object_world"]]
    for index, track_id in enumerate(track_ids):
        entry = actors.get(track_id)
        if entry is None:
            continue
        column = edit_track(entry, [row[index] for row in table])
        for row, pose in zip(table, column):
            row[index] = pose
    return {"track_ids": track_ids, "T_object_world": table}


# ---------------------------------------------------------------- gói và phiên bản


def package_fingerprint(package: Union[str, Path]) -> str:
    """Vân tay của gói: SHA-256 của các file pose và metadata.

    Gồm ``preview.json``, ``actor_poses.json``, ``human_poses.json``, ``boxes.json`` (file nào
    không có thì bỏ qua).

    Mỗi file góp ``tên + NUL + nội dung + NUL`` theo thứ tự trên, nên đổi tên hay chuyển nội dung
    giữa hai file cũng đổi vân tay.

    Returns:
        ``sha256:<64 hex>``.
    """
    package = Path(package)
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        path = package / name
        if path.is_file():
            digest.update(name.encode() + b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def edit_file_fingerprint(data: bytes) -> str:
    """Vân tay ``sha256:<hex>`` của nội dung file ``edit.json`` đúng như đã ghi."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _read_json(path: Path) -> Optional[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _node_of(track_id: str) -> str:
    prefix = track_id.rsplit("_", 1)[0]
    return NODE_BY_PREFIX.get(prefix, prefix)


def box_track_to_package(track_id: str) -> Optional[str]:
    """Đổi tên track trong ``boxes.json`` (``<node>_<k>``) sang tên trong gói (``<loại>_<k:04d>``).

    ``boxes.json`` đặt tên như ``run_tracks`` (``RigidNodes_3``), gói đặt ``rigid_0003``,
    ``smpl_0003``, ``deformable_0003`` (``export_preview``); cả hai từ instance thứ ``k``.

    Returns:
        Tên trong gói, ``None`` nếu không nhận ra node.
    """
    node, _, index = track_id.rpartition("_")
    prefix = next((p for p, n in NODE_BY_PREFIX.items() if n == node), None)
    if prefix is None or not index.isdigit():
        return None
    return f"{prefix}_{int(index):04d}"


def _presence(poses: Optional[dict], track_id: str) -> tuple[Optional[list[int]], int]:
    """Khoảng khung ``[đầu, cuối]`` có mặt và số khung có mặt của một track trong file pose."""
    if not poses or track_id not in poses["track_ids"]:
        return None, 0
    index = poses["track_ids"].index(track_id)
    present = [f for f, row in enumerate(poses["T_object_world"]) if row[index] is not None]
    return ([present[0], present[-1]] if present else None), len(present)


def load_package(package: Union[str, Path]) -> dict:
    """Đọc phần gói mà chỉnh actor cần: ``preview.json``, hai file pose, ``boxes.json``.

    Returns:
        ``{"preview", "actor_poses", "human_poses", "boxes", "num_frames"}``; file thiếu là
        ``None`` (``boxes`` là dict ``track_id`` của gói → mục box).

    Raises:
        FileNotFoundError: Nếu không có ``preview.json``.
    """
    package = Path(package)
    preview = _read_json(package / PREVIEW_FILE)
    if preview is None:
        raise FileNotFoundError(f"không có {PREVIEW_FILE} trong {package}")
    actor_poses = _read_json(package / ACTOR_POSES_FILE)
    human_poses = _read_json(package / HUMAN_POSES_FILE)
    boxes_raw = _read_json(package / BOXES_FILE)
    boxes: dict[str, dict] = {}
    for box in (boxes_raw or {}).get("boxes", []):
        name = box_track_to_package(str(box.get("track_id", "")))
        if name:
            boxes[name] = box
    num_frames = max(
        len((actor_poses or {}).get("T_object_world", [])),
        len((human_poses or {}).get("T_object_world", [])),
        max((len(box.get("T_object_world") or []) for box in boxes.values()), default=0),
    )
    return {
        "preview": preview,
        "actor_poses": actor_poses,
        "human_poses": human_poses,
        "boxes": boxes,
        "num_frames": num_frames,
    }


def list_actors(package: Union[str, Path, dict]) -> list[dict]:
    """Liệt kê actor của gói theo thứ tự xe, người, actor chỉ có hộp.

    Args:
        package: Thư mục gói, hoặc kết quả ``load_package``.

    Returns:
        Mỗi actor ``{"track_id", "kind" ("rigid" | "human" | "box_only"), "node", "label",
        "size", "frames", "present_frames", "has_gaussians", "editable"}``. ``label``, ``size``
        lấy từ ``boxes.json`` (gói 0.3), ``None`` ở gói 0.2. ``frames`` là ``[đầu, cuối]`` khung có
        mặt, ``None`` nếu không biết (actor chỉ có hộp của gói 0.2). ``editable``: nhận điểm mốc
        quỹ đạo (actor chỉ có hộp chỉ nhận ``state``).
    """
    data = package if isinstance(package, dict) else load_package(package)
    preview = data["preview"]
    boxes = data["boxes"]
    items: list[dict] = []
    groups = (
        ("rigid", preview.get("rigid_actors", []), data["actor_poses"]),
        ("human", preview.get("humans", []), data["human_poses"]),
        ("box_only", preview.get("box_only_actors", []), None),
    )
    for kind, track_ids, poses in groups:
        for track_id in track_ids:
            box = boxes.get(track_id)
            frames, present = _presence(poses, track_id)
            if poses is None and box is not None:
                present_frames = [
                    f for f, pose in enumerate(box.get("T_object_world") or []) if pose is not None
                ]
                frames = [present_frames[0], present_frames[-1]] if present_frames else None
                present = len(present_frames)
            items.append(
                {
                    "track_id": track_id,
                    "kind": kind,
                    "node": _node_of(track_id),
                    "label": box.get("node") if box else None,
                    "size": box.get("size") if box else None,
                    "frames": frames,
                    "present_frames": present,
                    "has_gaussians": kind != "box_only",
                    "editable": kind != "box_only",
                }
            )
    return items


def missing_tracks(edit: ActorEdit, package: Union[str, Path, dict]) -> list[str]:
    """``track_id`` có trong ``edit.actors`` mà gói hiện tại không còn (gói đã xuất lại)."""
    data = package if isinstance(package, dict) else load_package(package)
    known = {item["track_id"] for item in list_actors(data)}
    return sorted(track for track in edit.actors if track not in known)


def validate_edit(edit: ActorEdit, package: Union[str, Path, dict]) -> list[str]:
    """Kiểm một phiên bản với gói; trả danh sách lỗi (rỗng là hợp lệ).

    Lỗi: ``track_id`` không có trong gói; actor chỉ có hộp mà có ``keys``; mốc ở ngoài dải khung
    hoặc ở khung actor vắng mặt. Không kiểm vân tay (việc của nơi gọi: API trả ``409``).
    """
    data = package if isinstance(package, dict) else load_package(package)
    actors = {item["track_id"]: item for item in list_actors(data)}
    pose_files = {"rigid": data["actor_poses"], "human": data["human_poses"]}
    problems: list[str] = []
    for track_id, entry in edit.actors.items():
        actor = actors.get(track_id)
        if actor is None:
            problems.append(f"{track_id}: không có trong gói")
            continue
        if not entry.keys:
            continue
        if not actor["editable"]:
            problems.append(
                f"{track_id}: actor chỉ có hộp, chỉ đổi được trạng thái (không có keys)"
            )
            continue
        poses = pose_files[actor["kind"]]
        index = poses["track_ids"].index(track_id) if poses else -1
        table = poses["T_object_world"] if poses else []
        for key in entry.keys:
            if key.frame >= len(table) or index < 0 or table[key.frame][index] is None:
                problems.append(f"{track_id}: mốc ở khung {key.frame} nhưng actor vắng mặt")
    return problems


def edit_summary(edit: ActorEdit) -> ActorEditSummary:
    """Số actor ẩn, xoá, dời của một phiên bản."""
    entries = list(edit.actors.values())
    return ActorEditSummary(
        hidden=sum(entry.state == "hidden" for entry in entries),
        deleted=sum(entry.state == "deleted" for entry in entries),
        moved=sum(entry.state == "visible" and bool(entry.keys) for entry in entries),
    )
