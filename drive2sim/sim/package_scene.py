"""Cảnh cho server ``sensorsim`` đọc từ gói xem trước (``export.preview``), không cần DriveStudio.

Đường ``--run`` nạp cả run DriveStudio (dataset, trainer) để render; đường này chỉ đọc các file
của gói (CONTRACTS mục 7) và vẽ lại đúng chuỗi của trainer dòng DriveStudio
(``MultiTrainer.forward``): Gaussian nền, xe đặt theo pose của khung, người uốn bằng 4 xương mỗi
Gaussian rồi dời theo vị trí của khung, một lần ``gsplat.rasterization`` với màu SH tính theo hướng
nhìn như ``spherical_harmonics`` của node (kẹp ``[0, 1]``), cộng trời
``rgb + sky × (1 − alpha)`` (cubemap ``sky_cube.jpg``), rồi nhân ma trận chỉnh màu của ảnh
(khung, camera) trong ``color_affine.bin``. Thiết kế: ``docs/drive2sim/SIM_PACKAGE.md``.

Dòng thời gian lấy từ quỹ đạo rig trong ``scene.usdz`` (mỗi khung của run một pose, cùng thứ tự
khung với ``actor_poses.json``); gói 0.3 có ``timeline.json`` thì số khung phải khớp. Nền PVG
(gói 0.3, ``background_motion: pvg``) được dời và làm mờ theo thời gian của khung bằng công thức
của ``PeriodicVibrationGaussians`` (``pvg_background``). Chưa làm: vật biến dạng
(``box_only_actors``), nền DeformableGS, chuyển động không cứng của BezierGS (đã bị gói bỏ),
camera F-theta.

``PackageScene(..., edit=...)`` áp một phiên bản chỉnh actor (L3, ``edit.json``,
``sim/actors.py``): bỏ xe, người ``hidden``/``deleted`` và đặt xe, người theo pose mới
``D(f) · R_f``. Vật động của BezierGS trong gói là xe cứng (``actors/bezier_<k>``) nên nhận chỉnh
sửa như xe.

Chạy trong Python của CARLA (``~/venvs/carla``: torch, gsplat của môi trường chính). Các hàm toán
(đặt xe, uốn người, tra cubemap, tia camera) chỉ cần torch, test được trên CPU.
"""

import json
import logging
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from drive2sim.core.schema import ActorEdit, Preview
from drive2sim.recon.tools.spz import read_spz
from drive2sim.sim import actors as actor_edits
from drive2sim.sim import carla_scene
from drive2sim.sim.package_validation import validate_package

log = logging.getLogger("drive2sim.package_scene")

PREVIEW_FILE = "preview.json"
# PVG bỏ Gaussian có hệ số sống exp(−(t−τ)²/(2β²)) không lớn hơn ngưỡng này (get_gaussians)
PVG_MARGINAL_MIN = 0.05
# Log độ lệch pose xe CARLA gửi so với bản ghi sau mỗi chừng này lần (một xe thường chỉ có mặt
# vài giây: 4 camera × 30 khung/s × 2 s ≈ 240 lần)
OBJECT_LOG_EVERY = 100
SKIN_BONES = 4
DEFAULT_NEAR_PLANE = 0.1
DEFAULT_FAR_PLANE = 1e10
NUM_BONES = 24
# EnvLight.to_opengl của DriveStudio: hướng world → hướng tra cubemap OpenGL
TO_OPENGL = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))


@dataclass
class Splats:
    """Gaussian đã kích hoạt; ``sh`` là hệ số SH ``[N, K, 3]``, hệ số bậc 0 đứng đầu."""

    means: "object"
    quats: "object"  # wxyz, đã chuẩn hoá
    scales: "object"
    opacities: "object"
    sh: "object"


def pad_sh(splats: Splats, coefficients: int) -> Splats:
    """Thêm hệ số SH bằng 0 cho đủ ``coefficients``; hệ số 0 nghĩa là vẽ đúng bậc thấp hơn.

    Các phần của gói có thể khác bậc SH (người SMPL bậc 1, nền bậc 3, run ngắn chưa bật hết bậc),
    mà server ghép mọi Gaussian vào một lần ``spherical_harmonics``.
    """
    import torch

    missing = coefficients - splats.sh.shape[1]
    if missing <= 0:
        return splats
    zeros = torch.zeros(
        (splats.sh.shape[0], missing, 3), dtype=splats.sh.dtype, device=splats.sh.device
    )
    return Splats(
        splats.means,
        splats.quats,
        splats.scales,
        splats.opacities,
        torch.cat([splats.sh, zeros], dim=1),
    )


def load_splats(path: Path, device: str) -> Splats:
    """Đọc một file ``.spz`` của gói thành ``Splats``."""
    import torch

    g = read_spz(str(path))
    n = len(g["means"])
    coeffs = g["f_rest"].shape[1] // 3
    rest = g["f_rest"].reshape(n, 3, coeffs).transpose(0, 2, 1)  # thứ tự INRIA → (N, hệ số, kênh)
    sh = np.concatenate([g["f_dc"][:, None, :], rest], axis=1)

    def tensor(a: np.ndarray) -> "object":
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)

    return Splats(
        means=tensor(g["means"]),
        quats=torch.nn.functional.normalize(tensor(g["quats"]), dim=-1),
        scales=torch.exp(tensor(g["scales"])),
        opacities=torch.sigmoid(tensor(g["opac"][:, 0])),
        sh=tensor(sh),
    )


def quat_multiply(a: "object", b: "object") -> "object":
    """Tích quaternion ``a ⊗ b`` (wxyz), broadcast theo chiều đầu, như ``quat_mult``."""
    import torch

    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def matrix_to_quat(m: "object") -> "object":
    """Quaternion wxyz của ma trận quay ``[..., 3, 3]`` (chiếu về ma trận quay gần nhất trước)."""
    import torch

    u, _, vt = torch.linalg.svd(m)
    d = torch.sign(torch.det(u @ vt))
    u = torch.cat([u[..., :2], u[..., 2:] * d[..., None, None]], dim=-1)
    r = u @ vt
    trace = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    candidates = torch.stack(
        [
            torch.stack(
                [1 + trace, r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0],
                 r[..., 1, 0] - r[..., 0, 1]], -1),
            torch.stack(
                [r[..., 2, 1] - r[..., 1, 2], 1 + r[..., 0, 0] - r[..., 1, 1] - r[..., 2, 2],
                 r[..., 0, 1] + r[..., 1, 0], r[..., 0, 2] + r[..., 2, 0]], -1),
            torch.stack(
                [r[..., 0, 2] - r[..., 2, 0], r[..., 0, 1] + r[..., 1, 0],
                 1 - r[..., 0, 0] + r[..., 1, 1] - r[..., 2, 2], r[..., 1, 2] + r[..., 2, 1]], -1),
            torch.stack(
                [r[..., 1, 0] - r[..., 0, 1], r[..., 0, 2] + r[..., 2, 0],
                 r[..., 1, 2] + r[..., 2, 1], 1 - r[..., 0, 0] - r[..., 1, 1] + r[..., 2, 2]], -1),
        ],
        dim=-2,
    )  # fmt: skip
    diag = torch.stack(
        [trace, r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]], dim=-1
    )  # chọn công thức có mẫu số lớn nhất cho ổn định số
    best = diag.argmax(-1)
    q = torch.gather(candidates, -2, best[..., None, None].expand(*best.shape, 1, 4))[..., 0, :]
    q = torch.nn.functional.normalize(q, dim=-1)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def place_rigid(splats: Splats, object_to_world: np.ndarray) -> tuple["object", "object"]:
    """Vị trí và hướng world của Gaussian một xe, như ``RigidNodes.transform_means/quats``."""
    import torch

    t = torch.as_tensor(object_to_world, dtype=torch.float32, device=splats.means.device)
    means = splats.means @ t[:3, :3].T + t[:3, 3]
    q = matrix_to_quat(t[:3, :3])
    return means, quat_multiply(q[None], splats.quats)


def place_skinned(
    splats: Splats, skin: np.ndarray, bones: np.ndarray, offset: np.ndarray
) -> tuple["object", "object"]:
    """Uốn Gaussian một người: blend 4 xương (``.skin``) rồi cộng vị trí của khung.

    Args:
        splats: Gaussian của người ở dáng gốc (hệ của người).
        skin: uint16 ``[N, 4]``, mỗi số ``trọng số 8 bit | (xương << 8)`` (CONTRACTS mục 7).
        bones: float32 ``[24, 12]`` của khung: 3 cột phần xoay rồi phần dời.
        offset: Ma trận 4x4 của khung (``human_poses.json``: chỉ dời, cộng sau khi uốn như
            ``instances_trans``). Phiên bản chỉnh actor (``edit``) có thể thêm phần xoay: khi đó
            người được xoay quanh gốc của người rồi dời.
    """
    import torch

    device = splats.means.device
    raw = torch.as_tensor(skin.astype(np.int64), device=device)
    weights = (raw & 0xFF).float() / 255.0  # [N, 4]
    index = raw >> 8
    b = torch.as_tensor(bones, dtype=torch.float32, device=device).reshape(NUM_BONES, 4, 3)
    mats = torch.cat([b[:, :3].transpose(1, 2), b[:, 3:].transpose(1, 2)], dim=2)  # [24, 3, 4]
    blended = (weights[..., None, None] * mats[index]).sum(1)  # [N, 3, 4] như einsum W·A
    means = (blended[:, :, :3] @ splats.means[..., None])[..., 0] + blended[:, :, 3]
    quats = quat_multiply(matrix_to_quat(blended[:, :, :3]), splats.quats)
    offset = np.asarray(offset, dtype=np.float64).reshape(4, 4)
    if not np.array_equal(offset[:3, :3], np.eye(3)):
        rotation = torch.as_tensor(offset[:3, :3], dtype=torch.float32, device=device)
        means = means @ rotation.T
        quats = quat_multiply(matrix_to_quat(rotation)[None], quats)
    means = means + torch.as_tensor(offset, dtype=torch.float32, device=device)[:3, 3]
    return means, quats


def cube_lookup(atlas: "object", dirs: "object") -> "object":
    """Màu trời theo hướng world ``dirs [..., 3]`` từ atlas 3 cột × 2 hàng (``sky_cube.jpg``).

    Như ``EnvLight.forward``: đổi hướng bằng ``to_opengl`` rồi tra cubemap theo bảng chọn mặt
    OpenGL (mặt +x, -x, +y, -y, +z, -z), lọc tuyến tính trong từng mặt (không nối mép giữa các mặt
    như nvdiffrast).
    """
    import torch

    shape = dirs.shape[:-1]
    d = dirs.reshape(-1, 3) @ torch.tensor(TO_OPENGL, device=dirs.device).T
    x, y, z = d.unbind(-1)
    ax, ay, az = x.abs(), y.abs(), z.abs()
    face = torch.where(
        (ax >= ay) & (ax >= az),
        torch.where(x >= 0, 0, 1),
        torch.where(ay >= az, torch.where(y >= 0, 2, 3), torch.where(z >= 0, 4, 5)),
    )
    ma = torch.stack([ax, ax, ay, ay, az, az], -1).gather(1, face[:, None])[:, 0].clamp_min(1e-12)
    sc = torch.stack([-z, z, x, x, x, -x], -1).gather(1, face[:, None])[:, 0]
    tc = torch.stack([-y, -y, z, -z, -y, -y], -1).gather(1, face[:, None])[:, 0]
    s, t = sc / ma, tc / ma  # [-1, 1]
    size = atlas.shape[0] // 2
    faces = torch.stack(
        [atlas[(i // 3) * size : (i // 3 + 1) * size, (i % 3) * size : (i % 3 + 1) * size]
         for i in range(6)]
    ).permute(0, 3, 1, 2)  # [6, 3, R, R]  # fmt: skip
    out = torch.zeros(len(d), 3, device=dirs.device)
    for i in range(6):
        sel = face == i
        if sel.any():
            grid = torch.stack([s[sel], t[sel]], -1)[None, None]  # [1, 1, M, 2]: x = cột (s)
            sample = torch.nn.functional.grid_sample(
                faces[i : i + 1], grid, mode="bilinear", padding_mode="border", align_corners=False
            )
            out[sel] = sample[0, :, 0].T
    return out.reshape(*shape, 3)


def camera_rays(
    k: np.ndarray, radial: np.ndarray, model: str, width: int, height: int, device: str
) -> tuple["object", "object"]:
    """Tia đơn vị hệ camera ``[H, W, 3]`` và mask pixel hợp lệ ``[H, W]`` của ống kính.

    Dùng ``camera_model_rays`` như camera ảo của renderer gốc (``prepare_virtual_camera``): tâm
    pixel ``+0,5``; fisheye chỉ hợp lệ dưới 90° lệch trục (giới hạn của 3DGUT). Pixel không hợp lệ
    renderer gốc để đen.
    """
    import torch

    from drive2sim.recon.utils.geometry import camera_model_rays

    kt = torch.as_tensor(np.asarray(k, dtype=np.float32), device=device)
    coeffs = [float(c) for c in np.asarray(radial).reshape(-1)] if model == "fisheye" else None
    return camera_model_rays(int(height), int(width), kt, model, coeffs)


def nearest_frame(timeline_us: list[int], timestamp_us: Optional[int]) -> int:
    """Khung có mốc gần ``timestamp_us`` nhất (không nội suy, CONTRACTS mục 8); None: khung đầu."""
    if timestamp_us is None or not timeline_us:
        return 0
    return int(np.abs(np.asarray(timeline_us, dtype=np.int64) - int(timestamp_us)).argmin())


def actor_id_for_track(track_id: str) -> Optional[str]:
    """Đổi tên track trong ``scene.usdz`` sang tên xe trong gói, ``None`` nếu không phải xe.

    ``scene.usdz`` đặt tên track ``<node>_<k>`` như ``run_tracks`` của đường ``--run`` (ví dụ
    ``RigidNodes_1``), còn gói đặt tên xe ``rigid_<k:04d>`` (``export_preview._poses``); cả hai lấy
    từ instance thứ ``k`` của ``RigidNodes``. CARLA gửi pose theo tên track của usdz.

    Args:
        track_id: Tên track, ví dụ ``RigidNodes_1``.

    Returns:
        Tên xe trong gói, ví dụ ``rigid_0001``; ``None`` với track khác (người, vật biến dạng).
    """
    node, _, index = track_id.rpartition("_")
    if node == "RigidNodes" and index.isdigit():
        return f"rigid_{int(index):04d}"
    return None


def pvg_background(splats: Splats, temporal: dict, frame: int) -> Splats:
    """Đặt nền PVG ở khung ``frame``: dời vị trí, giảm độ mờ, bỏ Gaussian đã "chết".

    Tính như ``PeriodicVibrationGaussians.get_gaussians`` khi không train (không làm mượn thời
    gian): ``t = frame · time_interval``, ``a = 2π / T``, vị trí ``μ + v · sin((t − τ) · a) / a``,
    hệ số sống ``m = exp(−(t − τ)² / (2β²))``, độ mờ ``o · m``, chỉ giữ Gaussian có
    ``m > 0,05``. Màu SH giữ nguyên; server tính hướng nhìn từ vị trí mới như DriveStudio.

    Args:
        splats: Nền đọc từ ``background.spz`` (độ mờ đã qua sigmoid).
        temporal: Tensor ``taus [N]``, ``betas [N]`` (đã ``exp``), ``velocity [N, 3]`` cùng thứ tự
            với ``splats``, và số ``cycle_length`` (T), ``time_interval``.
        frame: Chỉ số khung của run, từ 0.

    Returns:
        ``Splats`` của nền ở khung đó, chỉ gồm các Gaussian còn sống.
    """
    import torch

    t = frame * float(temporal["time_interval"])
    a = 2 * np.pi / float(temporal["cycle_length"])
    dt = t - temporal["taus"]
    means = splats.means + temporal["velocity"] * (torch.sin(dt * a) / a)[:, None]
    marginal = torch.exp(-0.5 * dt**2 / temporal["betas"] ** 2)
    keep = marginal > PVG_MARGINAL_MIN
    return Splats(
        means[keep],
        splats.quats[keep],
        splats.scales[keep],
        (splats.opacities * marginal)[keep],
        splats.sh[keep],
    )


def _load_temporal(path: Path, count: int, device: str) -> dict:
    """Đọc ``temporal/background.npz`` của gói thành tensor; kiểm số Gaussian khớp nền.

    Raises:
        ValueError: Nếu số Gaussian trong file khác số Gaussian của ``background.spz``.
    """
    import torch

    with np.load(path) as raw:
        temporal = {
            key: torch.as_tensor(raw[key], dtype=torch.float32, device=device)
            for key in ("taus", "betas", "velocity")
        }
        temporal["cycle_length"] = float(raw["cycle_length"])
        temporal["time_interval"] = float(raw["time_interval"])
    if len(temporal["taus"]) != count:
        raise ValueError(
            f"{path.name} có {len(temporal['taus'])} Gaussian, nền có {count}: xuất lại gói"
        )
    return temporal


def _pose(rows: Optional[list]) -> Optional[np.ndarray]:
    return None if rows is None else np.asarray(rows, dtype=np.float64).reshape(4, 4)


class PackageScene:
    """Cảnh cho server ``sensorsim``: ống kính, quỹ đạo từ ``scene.usdz``, Gaussian từ gói.

    Cùng giao diện với ``sensorsim.Scene`` và ``carla_drivestudio.RendererScene``.
    """

    def __init__(
        self,
        usdz: Path,
        package: Path,
        device: str = "cuda",
        edit: Optional[ActorEdit] = None,
        *,
        preview_only: bool = False,
        render_settings: Optional[dict[str, object]] = None,
    ) -> None:
        """Kiểm hợp đồng gói rồi nạp dữ liệu cảnh trên thiết bị render.

        Args:
            usdz: File cảnh có camera và quỹ đạo rig của cùng run.
            package: Gói đã xuất; metadata phải hợp lệ trước khi nạp Gaussian.
            device: Thiết bị Torch, mặc định CUDA; test toán dùng CPU.
            edit: Phiên bản chỉnh actor (``edit.json``) áp lên xe và người; ``None`` là đúng
                bản ghi của gói.
            preview_only: Chỉ vẽ phần đã xuất cho video L3, không chứng nhận gói mô phỏng.
            render_settings: Thông số render gốc đã đọc từ config của run cho gói cũ; chỉ dùng
                khi ``preview_only`` là True, không đoán renderer hoặc mặt cắt.

        Raises:
            ValueError: Nếu gói thiếu năng lực, sai cấu trúc, timeline khác USDZ, hoặc phiên
                bản có mốc ở khung actor vắng mặt.
        """
        import torch

        validated = validate_package(package, preview_only=preview_only)
        if render_settings:
            if not preview_only:
                raise ValueError("chỉ video xem trước được bổ sung thông số render của run")
            validated = Preview.model_validate({**validated.model_dump(), **render_settings})
        began = time.monotonic()
        with zipfile.ZipFile(usdz) as z:
            cameras = json.loads(z.read(carla_scene.CAMERAS_FILE))
            self.trajectories = json.loads(z.read("rig_trajectories.json"))
            self.info = json.loads(z.read("data_info.json"))
        self.scene_id = self.info["sequence_id"]
        self.cameras: dict[str, dict] = cameras["cameras"]
        self.timeline_us = [
            int(t) for t in self.trajectories["rig_trajectories"][0]["T_rig_world_timestamps_us"]
        ]
        self.device = device
        package = Path(package)
        self.preview = validated.model_dump()
        if self.preview.get("splat_format", "ply") != "spz":
            raise ValueError("gói 0.1 (PLY) chưa hỗ trợ: xuất lại bằng d2s export preview")
        # bậc SH lấy từ file Gaussian (sau khi đưa mọi phần về cùng số hệ số), không từ preview
        self.antialiased = bool(self.preview.get("antialiased", False))
        # 3DGS (default), 3DGUT (ut), 3DGEER (geer) như lúc train; gói 0.2 chưa ghi: default
        self.render_mode = str(self.preview.get("render_mode", "default"))
        # mặt cắt gần, xa của render_cfg (mọi config DriveStudio: 0,1 m và 1e10); gsplat mặc định
        # 0,01 m làm lệch ảnh fisheye khoảng 5 dB so với renderer gốc (đo ở run d8df)
        self.near_plane = float(self.preview.get("near_plane", DEFAULT_NEAR_PLANE))
        self.far_plane = float(self.preview.get("far_plane", DEFAULT_FAR_PLANE))

        self.background = load_splats(package / "background.spz", device)
        self.background_temporal: Optional[dict] = None
        if self.preview.get("background_motion", "static") == "pvg":
            self.background_temporal = _load_temporal(
                package / self.preview["temporal"]["background"],
                len(self.background.means),
                device,
            )
        self.actors: dict[str, Splats] = {
            name: load_splats(package / "actors" / f"{name}.spz", device)
            for name in self.preview.get("rigid_actors", [])
        }
        poses_path = package / "actor_poses.json"
        poses = (
            json.loads(poses_path.read_text())
            if poses_path.exists()
            else {"track_ids": [], "T_object_world": []}
        )
        self.actor_poses = {
            name: [_pose(frame[k]) for frame in poses["T_object_world"]]
            for k, name in enumerate(poses["track_ids"])
        }
        self.humans: dict[str, tuple[Splats, np.ndarray]] = {}
        self.human_poses: dict[str, list] = {}
        self.human_bones: Optional[np.ndarray] = None
        if self.preview.get("humans"):
            hp = json.loads((package / "human_poses.json").read_text())
            bones = np.fromfile(package / "human_bones.bin", dtype="<f4")
            frames = len(hp["T_object_world"])
            self.human_bones = bones.reshape(frames, len(hp["track_ids"]), NUM_BONES, 12)
            for k, name in enumerate(hp["track_ids"]):
                self.human_poses[name] = [_pose(frame[k]) for frame in hp["T_object_world"]]
            for name in self.preview["humans"]:
                skin = np.fromfile(package / "humans" / f"{name}.skin", dtype="<u2")
                splats = load_splats(package / "humans" / f"{name}.spz", device)
                self.humans[name] = (splats, skin.reshape(-1, SKIN_BONES))
            self.human_index = {name: k for k, name in enumerate(hp["track_ids"])}
        if edit is not None:
            self._apply_edit(edit, package)

        self.sky = None
        if self.preview.get("sky_raw"):
            # trời float không kẹp như EnvLight (gói 0.3 mới): JPEG kẹp [0, 1] lệch run nhiều
            with np.load(package / self.preview["sky_raw"]) as raw:
                atlas = raw["atlas"].astype(np.float32)
            self.sky = torch.as_tensor(atlas, device=device)
        elif self.preview.get("sky"):
            from PIL import Image

            atlas = np.array(Image.open(package / self.preview["sky"]).convert("RGB"))
            self.sky = torch.as_tensor(atlas, dtype=torch.float32, device=device) / 255.0
        self.camera_order: list[str] = []
        if (package / "cameras.json").is_file():
            self.camera_order = [
                c["name"] for c in json.loads((package / "cameras.json").read_text())["cameras"]
            ]
        self.color_affine = None
        if self.preview.get("color_affine") and self.camera_order:
            raw = np.fromfile(package / self.preview["color_affine"], dtype="<f4")
            self.color_affine = raw.reshape(-1, len(self.camera_order), 3, 4)

        # Ghép mọi phần vào một lần spherical_harmonics: đưa về cùng số hệ số (bậc cao nhất),
        # hệ số thêm bằng 0 nên phần bậc thấp vẫn vẽ đúng bậc của nó (người SMPL bậc 1).
        coefficients = max(
            [self.background.sh.shape[1]]
            + [s.sh.shape[1] for s in self.actors.values()]
            + [s.sh.shape[1] for s, _ in self.humans.values()]
        )
        self.background = pad_sh(self.background, coefficients)
        self.actors = {name: pad_sh(s, coefficients) for name, s in self.actors.items()}
        self.humans = {
            name: (pad_sh(s, coefficients), skin) for name, (s, skin) in self.humans.items()
        }
        self.sh_degree = int(round(coefficients**0.5)) - 1
        frames = len(next(iter(self.actor_poses.values()), [])) or len(self.timeline_us)
        if self.preview.get("timeline"):
            stamps = json.loads((package / self.preview["timeline"]).read_text())
            frames = len(stamps["timestamps_us"])
            if stamps["timestamps_us"] != self.timeline_us:
                raise ValueError("timeline của gói và USDZ phải từ cùng một run")
        if frames != len(self.timeline_us):
            raise ValueError(
                f"gói có {frames} khung nhưng quỹ đạo trong {usdz.name} có "
                f"{len(self.timeline_us)} mốc: usdz và gói phải từ cùng một run"
            )
        count = len(self.background.means) + sum(len(s.means) for s in self.actors.values())
        log.info(
            "nạp gói %s: %d Gaussian, nền %s, %d xe, %d người, trời %s, chỉnh màu %s trong %.1f s",
            package,
            count,
            self.preview.get("background_motion", "static"),
            len(self.actors),
            len(self.humans),
            "có" if self.sky is not None else "không",
            "có" if self.color_affine is not None else "không",
            time.monotonic() - began,
        )
        self.lock = threading.Lock()
        self._rays: dict[tuple, object] = {}
        # số lần, tổng, lớn nhất (m), tổng vector lệch trong hệ xe
        self._object_offsets = [0, 0.0, 0.0, np.zeros(3)]

    def _apply_edit(self, edit: ActorEdit, package: Path) -> None:
        """Áp phiên bản chỉnh actor lên pose xe, người đã nạp; bỏ actor ``hidden``/``deleted``.

        Gói đã xuất lại (vân tay khác) thì chỉ áp cho track còn trong gói và log rõ track mất,
        không âm thầm bỏ qua.
        """
        current = actor_edits.package_fingerprint(package)
        if edit.package.fingerprint != current:
            missing = sorted(
                t for t in edit.actors if t not in self.actors and t not in self.humans
            )
            log.warning(
                "phiên bản chỉnh actor dựa vào gói khác (%s, gói hiện tại %s); "
                "track không còn: %s",
                edit.package.fingerprint,
                current,
                ", ".join(missing) or "không có",
            )
        groups = ((self.actors, self.actor_poses), (self.humans, self.human_poses))
        for parts, table in groups:
            for name, entry in edit.actors.items():
                if name not in parts:
                    continue
                if entry.state != "visible":
                    del parts[name]
                    table.pop(name, None)
                    continue
                recorded = [None if p is None else p.reshape(-1).tolist() for p in table[name]]
                table[name] = [_pose(p) for p in actor_edits.edit_track(entry, recorded)]
        log.info("áp phiên bản chỉnh actor: %d actor", len(edit.actors))

    def intrinsics(
        self, camera: dict, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """K, hệ số méo và mô hình của camera, co theo độ phân giải được hỏi."""
        native_w, native_h = camera["resolution"]
        k = np.array(camera["K"], dtype=np.float32)
        k[0] *= width / native_w
        k[1] *= height / native_h
        return k, np.array(camera["radial"], dtype=np.float32), camera["model"]

    # sensorsim chỉ truyền ``objects`` cho cảnh có cờ này (đường --run, --ply chưa hỗ trợ)
    accepts_objects = True

    def gaussians_at(
        self,
        frame: int,
        objects: Optional[dict[str, np.ndarray]] = None,
        timestamp_us: Optional[int] = None,
    ) -> Splats:
        """Lấy mọi Gaussian ở khung ``frame``: nền, xe có mặt, người có mặt.

        Args:
            frame: Chỉ số khung của run.
            objects: Pose (vật → world, 4×4) của xe do CARLA gửi trong ``dynamic_objects``, theo
                tên track của ``scene.usdz`` (``RigidNodes_<k>``) hoặc tên xe của gói. Xe có
                trong đây được đặt ở pose này kể cả khi bản ghi không có xe ở khung đó (CARLA
                đang giữ actor); xe không có thì theo ``actor_poses.json``.
            timestamp_us: Thời điểm CARLA hỏi; chỉ dùng để đo độ lệch pose
                (``_note_object_offset``).

        Returns:
            ``Splats`` ghép của cả cảnh.
        """
        import torch

        if objects:
            objects = {actor_id_for_track(key) or key: pose for key, pose in objects.items()}
        background = self.background
        if self.background_temporal is not None:
            background = pvg_background(background, self.background_temporal, frame)
        parts = [background]
        for name, splats in self.actors.items():
            recorded = self.actor_poses.get(name, [None])[frame]
            pose = objects.get(name) if objects and name in objects else recorded
            if objects and name in objects and recorded is not None:
                self._note_object_offset(pose, self._recorded_position(name, timestamp_us, frame))
            if pose is None:
                continue
            means, quats = place_rigid(splats, pose)
            parts.append(Splats(means, quats, splats.scales, splats.opacities, splats.sh))
        for name, (splats, skin) in self.humans.items():
            offset = self.human_poses[name][frame]
            if offset is None:
                continue
            bones = self.human_bones[frame, self.human_index[name]]
            means, quats = place_skinned(splats, skin, bones, offset)
            parts.append(Splats(means, quats, splats.scales, splats.opacities, splats.sh))
        if len(parts) == 1:
            return background
        return Splats(*(torch.cat([getattr(p, f) for p in parts]) for f in Splats.__annotations__))

    def _recorded_position(self, name: str, timestamp_us: Optional[int], frame: int) -> np.ndarray:
        """Vị trí xe trong bản ghi ở ``timestamp_us``, nội suy tuyến tính giữa hai khung kề.

        CARLA nội suy track theo thời gian mô phỏng, còn bản ghi chỉ có ở các khung của run (ví dụ
        cách nhau 0,5 s ở KITTI-360: xe 13 m/s đi 6,5 m mỗi khung), nên so với khung gần nhất sẽ
        thấy lệch tới nửa quãng đi giữa hai khung dù CARLA đổi pose đúng.
        """
        poses, stamps = self.actor_poses[name], self.timeline_us
        here = np.asarray(poses[frame])[:3, 3]
        if timestamp_us is None:
            return here
        other = frame + 1 if timestamp_us > stamps[frame] else frame - 1
        if not 0 <= other < len(stamps) or poses[other] is None:
            return here
        weight = (timestamp_us - stamps[frame]) / (stamps[other] - stamps[frame])
        return here + weight * (np.asarray(poses[other])[:3, 3] - here)

    def _note_object_offset(self, given: np.ndarray, recorded: np.ndarray) -> None:
        """Cộng độ lệch giữa vị trí xe CARLA gửi và bản ghi; log trung bình, lớn nhất định kỳ.

        Khi CARLA phát lại theo bản ghi, độ lệch (so với bản ghi đã nội suy theo thời gian) cho
        biết đường đổi pose (offset blueprint, xe bị kéo xuống mặt đường) có làm xe dời không.
        """
        given = np.asarray(given)
        delta = given[:3, 3] - np.asarray(recorded)
        offset = float(np.linalg.norm(delta))
        stats = self._object_offsets
        stats[0] += 1
        stats[1] += offset
        stats[2] = max(stats[2], offset)
        stats[3] = stats[3] + given[:3, :3].T @ delta  # trong hệ xe: x tới, y trái, z lên
        if stats[0] % OBJECT_LOG_EVERY == 0:
            mean_local = stats[3] / stats[0]
            log.info(
                "pose xe từ CARLA lệch bản ghi: trung bình %.3f m, lớn nhất %.3f m (%d lần); "
                "lệch trung bình trong hệ xe x=%.3f y=%.3f z=%.3f m",
                stats[1] / stats[0],
                stats[2],
                stats[0],
                *mean_local,
            )

    def render(
        self,
        world_from_camera: np.ndarray,
        k: np.ndarray,
        radial: np.ndarray,
        model: str,
        width: int,
        height: int,
        timestamp_us: Optional[int] = None,
        camera_id: Optional[str] = None,
        objects: Optional[dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """Ảnh RGB uint8 (H, W, 3) ở khung gần ``timestamp_us`` nhất.

        ``objects``: pose xe CARLA gửi theo ``track_id`` (xem ``gaussians_at``).
        """
        import torch
        from gsplat import rasterization, spherical_harmonics

        frame = nearest_frame(self.timeline_us, timestamp_us)
        c2w = torch.as_tensor(world_from_camera, dtype=torch.float32, device=self.device)
        with self.lock, torch.no_grad():
            g = self.gaussians_at(frame, objects, timestamp_us)
            dirs = torch.nn.functional.normalize(g.means - c2w[:3, 3], dim=-1)
            colors = (spherical_harmonics(self.sh_degree, dirs, g.sh) + 0.5).clamp(0.0, 1.0)
            extra: dict = {}
            if model == "fisheye" or self.render_mode in ("ut", "geer"):
                # như camera_rasterization_kwargs: fisheye cần UT/GEER; model train bằng UT/GEER
                # thì vẽ cả pinhole bằng đường đó
                extra.update(with_ut=self.render_mode != "geer", with_eval3d=True)
                if self.render_mode == "geer":
                    extra["with_geer"] = True
            if model == "fisheye":
                extra.update(
                    camera_model="fisheye",
                    radial_coeffs=torch.as_tensor(radial, device=self.device)[None],
                )
            rgb, alpha, _ = rasterization(
                g.means,
                g.quats,
                g.scales,
                g.opacities,
                colors,
                torch.linalg.inv(c2w)[None],
                torch.as_tensor(k, dtype=torch.float32, device=self.device)[None],
                int(width),
                int(height),
                render_mode="RGB",
                packed=False,
                near_plane=self.near_plane,
                far_plane=self.far_plane,
                rasterize_mode="antialiased" if self.antialiased else "classic",
                **extra,
            )
            rgb, alpha = rgb[0].clamp(max=1.0), alpha[0]
            key = (tuple(np.asarray(k).reshape(-1)), tuple(np.asarray(radial)), model,
                   int(width), int(height))  # fmt: skip
            rays_valid = self._rays.get(key)
            if rays_valid is None:
                rays_valid = camera_rays(k, radial, model, int(width), int(height), self.device)
                self._rays[key] = rays_valid
            rays, valid = rays_valid
            if self.sky is not None:
                sky = cube_lookup(self.sky, rays @ c2w[:3, :3].T)
                rgb = rgb + sky * (1.0 - alpha)
            if self.color_affine is not None:
                cam = self.camera_order.index(camera_id) if camera_id in self.camera_order else 0
                a = torch.as_tensor(
                    self.color_affine[min(frame, len(self.color_affine) - 1), cam],
                    dtype=torch.float32,
                    device=self.device,
                )
                rgb = rgb @ a[:, :3].T + a[:, 3]
            rgb = torch.where(valid[..., None], rgb, torch.zeros_like(rgb))
            return (rgb.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
