"""Xuất gói xem trước cho Spark từ checkpoint DriveStudio (CONTRACTS mục 7).

Khác ``export_ply.py`` (gộp mọi thứ vào một ``scene.ply`` ở một khung), gói này tách phần tĩnh
và phần động, để trình duyệt tự đặt phần động theo khung (CONTRACTS mục 7):
- ``background.spz``: Gaussian của nền tĩnh, hệ world (SPZ: nhỏ hơn PLY khoảng 11 lần);
- ``actors/<track_id>.spz``: Gaussian của từng xe (``RigidNodes``) trong hệ của xe;
- ``actor_poses.json``: pose của từng xe theo khung;
- vật động của BezierGS (``BezierNodes``) cũng ghi như xe (``actors/bezier_<k>.spz`` và pose theo
  khung), với pose cứng khớp từ vị trí Gaussian ở từng khung (``bezier_export.actor_tracks``).
  Phần chuyển động không cứng của từng Gaussian bị mất; sai số lớn nhất in ra log và gói ghi
  ``bezier_nonrigid_motion`` trong ``omitted``;
- ``humans/<track_id>.spz`` và ``.skin``: Gaussian của từng người (``SMPLNodes``) ở dáng gốc, và
  4 xương ảnh hưởng nhất của mỗi Gaussian kèm trọng số;
- ``human_bones.bin``, ``human_poses.json``: ma trận 24 xương và vị trí của từng người theo khung;
  trình duyệt uốn người bằng ``SplatSkinning`` của Spark (cộng có trọng số chuyển động các xương,
  như ``SMPLNodes.transform_means_and_quats``);
- ``sky_cube.jpg``: cubemap trời (``EnvLight``), 6 mặt xếp 3 cột × 2 hàng, kẹp ``[0, 1]`` cho
  trình duyệt; ``sky_cube.npz``: cùng cubemap ở float16, không kẹp, cho server sensorsim;
- ``color_affine.bin``: ma trận chỉnh màu 3×4 của từng ảnh (camera, khung) (``AffineTransform``);
- ``timeline.json``: mốc thời gian (micro giây) của từng khung, đọc từ ``timestamps.txt`` của cảnh
  (``--scene_dir``); cảnh chỉ có mốc giả 10 Hz thì không ghi;
- ``boxes.json``: box của mọi vật có pose theo khung (xe ``RigidNodes``, người ``SMPLNodes``,
  vật biến dạng ``DeformableNodes``): kích thước và pose box từng khung, để dựng ``scene.usdz``
  cho CARLA từ gói (``drive2sim/sim/carla_package.py``) như ``run_tracks`` của đường ``--run``;
- ``temporal/background.npz``: tham số thời gian của nền PVG (``PeriodicVibrationGaussians``),
  theo đúng thứ tự Gaussian trong ``background.spz``, để server sensorsim tính lại nền ở từng khung;
- ``preview.json``: gói có gì và thiếu gì, cùng cách vẽ của model (``render_mode``,
  ``near_plane``, ``far_plane`` từ ``config.yaml`` của run).

Vật biến dạng (``DeformableNodes``) chưa có Gaussian trong gói, chỉ được liệt kê trong
``box_only_actors``: chuyển động của chúng do một mạng nơ-ron tính, trình duyệt không chạy lại.
Nền của DeformableGS cũng do mạng nơ-ron dời theo thời gian; gói chỉ có nền ở vị trí gốc và ghi
``background_deformation`` trong ``omitted`` (docs/drive2sim/SIM_PACKAGE.md mục 2).
Màu theo góc nhìn (SH bậc cao) của xe giữ trong hệ của xe; viewer xoay cả đối tượng nên không cần
xoay SH.

    python -m drive2sim.recon.tools.export_preview --ckpt <log_dir>/checkpoint_final.pth \\
        --out <dir> --source_run runs/<scene>/<approach>/<run_id> [--scene_dir data/<scene>]

Chưa chạy thật: cần checkpoint thật và PyTorch.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

from drive2sim.recon.tools import bezier_export
from drive2sim.recon.tools.export_ply import (
    CAMERAS_FILE,
    gaussians_from_state,
    quat_to_mat,
    up_axis_from_cameras,
)
from drive2sim.recon.tools.spz import write_spz
from drive2sim.sim.renderer import scene_timeline

SCHEMA_VERSION = "d2s-preview/0.3"
SKY_FILE = "sky_cube.jpg"
SKY_RAW_FILE = "sky_cube.npz"
TIMELINE_FILE = "timeline.json"
BOXES_FILE = "boxes.json"
# Node vật có box và pose theo khung (instances_*), như NODE_LABELS của sim/carla_drivestudio.py
BOX_NODES = ("RigidNodes", "SMPLNodes", "DeformableNodes")
TEMPORAL_BACKGROUND_FILE = "temporal/background.npz"
# Giá trị mặc định của ``render`` trong config DriveStudio (mọi config trong drive2sim/configs).
DEFAULT_RENDER_MODE = "default"
DEFAULT_NEAR_PLANE = 0.1
DEFAULT_FAR_PLANE = 1e10
AFFINE_FILE = "color_affine.bin"
NUM_BONES = 24  # khớp của SMPL
SKIN_BONES = 4  # Spark giữ tối đa 4 xương mỗi Gaussian


def _filter(gaussians: dict, keep: torch.Tensor) -> dict:
    """Giữ các Gaussian có ``keep`` đúng."""
    return {key: value[keep] for key, value in gaussians.items()}


def _visible(gaussians: dict, min_opacity: float) -> torch.Tensor:
    """Gaussian có độ mờ đục lớn hơn ``min_opacity`` (opacity lưu dạng logit)."""
    return torch.sigmoid(gaussians["opac"][:, 0]) > min_opacity


def _poses(state: dict) -> tuple[list[str], list[list]]:
    """Pose của từng xe theo khung.

    Returns:
        ``(track_ids, poses)`` với ``poses[f][k]`` là ma trận 4x4 (16 số, theo hàng) đưa điểm từ
        hệ của xe ``k`` sang world ở khung ``f``, hoặc ``None`` khi xe không có mặt.
    """
    quats = torch.nn.functional.normalize(state["instances_quats"].float(), dim=-1)  # (F,K,4)
    trans = state["instances_trans"].float()  # (F,K,3)
    present = state["instances_fv"].bool()  # (F,K)
    num_frames, num_actors = present.shape
    matrices = torch.eye(4).repeat(num_frames, num_actors, 1, 1)
    matrices[..., :3, :3] = quat_to_mat(quats)
    matrices[..., :3, 3] = trans
    poses = [
        [matrices[f, k].reshape(-1).tolist() if present[f, k] else None for k in range(num_actors)]
        for f in range(num_frames)
    ]
    return [f"rigid_{k:04d}" for k in range(num_actors)], poses


def _export_bezier(
    state: dict, out: str, min_opacity: float
) -> tuple[list[str], list[str], list[list]]:
    """Ghi vật động BezierGS thành vật cứng: ``actors/bezier_<k>.spz`` trong hệ vật và pose.

    Args:
        state: State của node ``BezierNodes`` trong checkpoint.
        out: Thư mục gói.
        min_opacity: Ngưỡng opacity khi lọc Gaussian và khi khớp pose.

    Returns:
        ``(actors, track_ids, poses)``: ``actors`` là các vật có file Gaussian; ``track_ids`` mọi
        vật của node, cùng thứ tự với cột của ``poses[f]`` (như ``_poses``).
    """
    arrays = {key: value.detach().cpu().numpy() for key, value in state.items()}
    tracks = bezier_export.actor_tracks(arrays, min_opacity)
    local = dict(state, _means=torch.from_numpy(tracks.local_means).float())
    gaussians = gaussians_from_state(local)
    owner = state["point_ids"][:, 0].long()
    actors = []
    for index, track_id in enumerate(tracks.track_ids):
        keep = (owner == index) & _visible(gaussians, min_opacity)
        if keep.any():
            write_spz(_filter(gaussians, keep), os.path.join(out, "actors", f"{track_id}.spz"))
            actors.append(track_id)
    if tracks.rigid_residual:
        print(
            "BezierNodes: sai số pose cứng lớn nhất "
            f"{max(tracks.rigid_residual):.3f} m (RMS theo opacity, qua mọi khung và vật)"
        )
    return actors, tracks.track_ids, tracks.poses


def _merge_poses(poses: list[list], extra: list[list]) -> list[list]:
    """Ghép cột pose của hai nhóm vật theo từng khung.

    Raises:
        ValueError: Nếu hai nhóm có số khung khác nhau.
    """
    if not poses:
        return extra
    if len(poses) != len(extra):
        raise ValueError(f"số khung khác nhau giữa các node: {len(poses)} và {len(extra)}")
    return [row + more for row, more in zip(poses, extra)]


def _human_weights(state: dict) -> torch.Tensor:
    """Trọng số bám xương (H, 6890, 24) của từng Gaussian người ở dáng gốc.

    Như ``SMPLTemplate.forward``: có ``voxel_deformer`` thì lấy mẫu lưới trọng số tại vị trí gốc
    (``VoxelDeformer.forward``), không thì dùng trọng số SMPL ``template.W``. Vị trí gốc không đổi
    sau khi train nên trọng số tính một lần.
    """
    num_humans = state["instances_fv"].shape[1]
    means = state["_means"].float().reshape(num_humans, -1, 3)
    prefix = "template.voxel_deformer."
    if prefix + "lbs_voxel_base" not in state:
        return state["template.W"].float()
    grid = state[prefix + "lbs_voxel_base"].float()
    if prefix + "voxel_w_correction" in state:
        grid = grid + state[prefix + "voxel_w_correction"].float()
    x = (means - state[prefix + "offset"].float()) / state[prefix + "scale"].float()
    x[..., -1] = x[..., -1] * state[prefix + "ratio"].float()  # short_dim_dhw = 0 (trục d là z)
    weights = torch.nn.functional.grid_sample(
        grid, x[:, :, None, None], align_corners=True, mode="bilinear", padding_mode="border"
    )
    return weights.squeeze(-1).squeeze(-1).permute(0, 2, 1)[..., :NUM_BONES]


def _skin(weights: torch.Tensor) -> np.ndarray:
    """Gói trọng số (N, 24) thành dữ liệu skin của Spark: 4 số uint16 mỗi Gaussian.

    Mỗi số là ``trọng số 8 bit | (chỉ số xương << 8)``, đúng như ``SplatSkinning.setSplatBones``.
    Giữ 4 xương có trọng số lớn nhất rồi nhân để tổng bằng tổng gốc: trọng số của OmniRe không
    chuẩn hoá (tổng 0,83–1,21 ở run ``f8a6``), nên giữ tổng thì vị trí lệch ít nhất.
    """
    values, bones = weights.topk(SKIN_BONES, dim=1)
    values = values.clamp(min=0)
    kept = values.sum(1, keepdim=True).clamp(min=1e-8)
    values = (values * weights.sum(1, keepdim=True) / kept).clamp(0, 1)
    packed = torch.round(values * 255).to(torch.int64) | (bones.to(torch.int64) << 8)
    return packed.numpy().astype("<u2")


def _bones(state: dict) -> torch.Tensor:
    """Ma trận 24 xương (F, H, 24, 4, 4) của từng người theo khung, hệ gốc của người.

    Như ``SMPLTemplate.forward``: góc khớp (quaternion của cả người rồi 23 khớp) qua
    ``batch_rigid_transform`` của smplx, nhân ``A0_inv`` để dáng gốc là ma trận đơn vị. Chỉ cần
    các tensor trong checkpoint, không cần file mô hình SMPL.
    """
    from smplx.lbs import batch_rigid_transform

    theta = torch.cat([state["instances_quats"], state["smpl_qauts"]], dim=2).float()
    frames, humans = theta.shape[:2]
    rot = quat_to_mat(torch.nn.functional.normalize(theta, dim=-1)).reshape(
        frames * humans, NUM_BONES, 3, 3
    )
    joints = state["template.J_canonical"].float()[None].expand(frames, -1, -1, -1)
    parents = state["template._template_layer.parents"].long()
    _, transforms = batch_rigid_transform(rot, joints.reshape(-1, NUM_BONES, 3), parents)
    transforms = transforms.reshape(frames, humans, NUM_BONES, 4, 4)
    return transforms @ state["template.A0_inv"].float()[None]


def _export_humans(state: dict, out: str, min_opacity: float) -> tuple[list[str], list[str]]:
    """Ghi Gaussian, skin, xương và vị trí của từng người; trả (mọi track_id, track_id có file).

    ``human_bones.bin``: float32 little-endian (F, H, 24, 12), mỗi xương là 3 cột của phần xoay
    rồi phần dời, đúng thứ tự ``SplatSkinning.boneData`` của Spark. ``human_poses.json``:
    ``{"track_ids", "T_object_world": [F][H] ma trận 4x4 dời (16 số theo hàng) | null}``; vị trí
    cộng sau khi uốn, như ``instances_trans`` của OmniRe.
    """
    os.makedirs(os.path.join(out, "humans"), exist_ok=True)
    gaussians = gaussians_from_state(state)
    num_humans = state["instances_fv"].shape[1]
    owner = state["points_ids"][:, 0].long()
    weights = _human_weights(state).reshape(-1, NUM_BONES)
    track_ids = [f"smpl_{k:04d}" for k in range(num_humans)]
    written = []
    for index, track_id in enumerate(track_ids):
        keep = (owner == index) & _visible(gaussians, min_opacity)
        if not keep.any():
            continue
        write_spz(_filter(gaussians, keep), os.path.join(out, "humans", f"{track_id}.spz"))
        _skin(weights[keep]).tofile(os.path.join(out, "humans", f"{track_id}.skin"))
        written.append(track_id)
    bones = _bones(state)
    columns = torch.cat(
        [bones[..., :3, :3].transpose(-1, -2).reshape(*bones.shape[:3], 9), bones[..., :3, 3]],
        dim=-1,
    )
    columns.numpy().astype("<f4").tofile(os.path.join(out, "human_bones.bin"))
    present = state["instances_fv"].bool()
    trans = state["instances_trans"].float()
    poses = [
        [
            [1, 0, 0, t[0], 0, 1, 0, t[1], 0, 0, 1, t[2], 0, 0, 0, 1] if present[f, k] else None
            for k, t in enumerate(trans[f].tolist())
        ]
        for f in range(present.shape[0])
    ]
    with open(os.path.join(out, "human_poses.json"), "w") as file:
        json.dump({"track_ids": track_ids, "T_object_world": poses}, file)
    return track_ids, written


def _export_sky(state: dict, out: str) -> tuple[str, str]:
    """Ghi cubemap trời (``EnvLight.base``, 6 mặt) thành ảnh 3 cột × 2 hàng: JPEG và float16.

    Mặt ``i`` (thứ tự OpenGL +x, -x, +y, -y, +z, -z) ở cột ``i % 3``, hàng ``i // 3``; trong mỗi
    mặt, hàng ảnh là toạ độ ``t``, cột là ``s`` của bảng chọn mặt OpenGL, đúng như
    ``nvdiffrast.texture(boundary_mode="cube")`` (đã so khớp 100% điểm với nvdiffrast). Hướng tra
    là ``EnvLight.to_opengl @ hướng nhìn world``.

    ``EnvLight`` trả giá trị không kẹp (``base`` của run thật từ khoảng −6 đến 6), trainer chỉ kẹp
    sau khi ghép và chỉnh màu. JPEG 8 bit kẹp ``[0, 1]`` đủ cho trang Xem 3D nhưng làm ảnh server
    lệch run nhiều (PVG ``f348``: 30 dB so với 49 dB, SIM_PACKAGE mục 6.3), nên ghi thêm bản
    float16 không kẹp (sai số dưới 0,002; nén ``npz``: 13–32 MB với cubemap 1024).

    Returns:
        ``(SKY_FILE, SKY_RAW_FILE)``.
    """
    from PIL import Image

    faces = state["base"].float()  # (6, R, R, 3), màu như ảnh train, chưa kẹp
    rows = [torch.cat(list(faces[r * 3 : r * 3 + 3]), dim=1) for r in range(2)]
    atlas = torch.cat(rows, dim=0)
    preview = (atlas.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    Image.fromarray(preview).save(os.path.join(out, SKY_FILE), quality=92)
    np.savez_compressed(os.path.join(out, SKY_RAW_FILE), atlas=atlas.numpy().astype(np.float16))
    return SKY_FILE, SKY_RAW_FILE


def _export_color_affine(state: dict, out: str, num_frames: int, num_cameras: int) -> str:
    """Ghi ma trận chỉnh màu (``AffineTransform``) của mọi ảnh train: ``color_affine.bin``.

    float32 little-endian (F khung, C camera, 12): ma trận 3×4 theo hàng, ``rgb' = A·rgb + b``
    (đã cộng ma trận đơn vị như ``AffineTransform.forward``). Ảnh ``(khung f, camera c)`` có chỉ số
    ``f × C + c`` như ``unique_img_idx`` của loader, ``c`` theo thứ tự camera của ``cameras.json``.
    """
    embedding = state["embedding.weight"].float()
    hidden = torch.relu(embedding @ state["decoder.0.weight"].float().T + state["decoder.0.bias"])
    affine = (hidden @ state["decoder.2.weight"].float().T + state["decoder.2.bias"]).reshape(
        -1, 3, 4
    )
    affine[:, :, :3] += torch.eye(3)
    affine = affine[: num_frames * num_cameras].reshape(num_frames, num_cameras, 12)
    affine.numpy().astype("<f4").tofile(os.path.join(out, AFFINE_FILE))
    return AFFINE_FILE


def _load_config(ckpt: str) -> dict:
    """Đọc ``config.yaml`` của run cạnh checkpoint; trả ``{}`` nếu không có file."""
    path = os.path.join(os.path.dirname(ckpt), "config.yaml")
    if not os.path.isfile(path):
        return {}
    with open(path) as file:
        return yaml.safe_load(file) or {}


def _export_boxes(models: dict, config: dict, out: str) -> Optional[str]:
    """Ghi ``boxes.json``: box và pose box từng khung của mọi vật có ``instances_*``.

    Lấy đúng các tensor mà ``run_tracks`` của ``sim/carla_drivestudio.py`` đọc từ model đã nạp
    (``instances_trans``, ``instances_quats`` wxyz, ``instances_fv``, ``instances_size``), nên
    ``scene.usdz`` dựng từ gói có cùng xe, người như dựng từ run. Loại node lấy từ ``type`` trong
    ``config.yaml`` (thiếu thì tên node), vì nhãn CARLA tuỳ loại node.

    Args:
        models: ``checkpoint["models"]``.
        config: Nội dung ``config.yaml`` của run.
        out: Thư mục gói.

    Returns:
        ``BOXES_FILE`` nếu có ít nhất một node vật, ``None`` nếu không.
    """
    boxes = []
    model_config = config.get("model") or {}
    for name, state in models.items():
        node = str((model_config.get(name) or {}).get("type", name)).rsplit(".", 1)[-1]
        needed = ("instances_trans", "instances_quats", "instances_fv", "instances_size")
        if node not in BOX_NODES or not all(key in state for key in needed):
            continue
        present = state["instances_fv"].bool()
        # SMPLNodes lưu quat gốc dạng (khung, người, 1, 4) (recon/models/nodes/smpl.py), node xe
        # dạng (khung, vật, 4): đưa cả hai về (khung, vật, 4).
        quats = state["instances_quats"].float().reshape(*present.shape, 4)
        quats = torch.nn.functional.normalize(quats, dim=-1)
        trans = state["instances_trans"].float()
        sizes = state["instances_size"].float()
        matrices = torch.eye(4).repeat(*present.shape, 1, 1)
        matrices[..., :3, :3] = quat_to_mat(quats)
        matrices[..., :3, 3] = trans
        for k in range(present.shape[1]):
            frames = [
                matrices[f, k].reshape(-1).tolist() if present[f, k] else None
                for f in range(present.shape[0])
            ]
            boxes.append(
                {
                    "track_id": f"{name}_{k}",  # như run_tracks: <tên node>_<chỉ số>
                    "node": node,
                    "size": [float(v) for v in sizes[k]],
                    "T_object_world": frames,
                }
            )
    if not boxes:
        return None
    with open(os.path.join(out, BOXES_FILE), "w") as file:
        json.dump({"boxes": boxes}, file)
    return BOXES_FILE


def _limit_sh_to_active_degree(models: dict, config: dict, step: Optional[int]) -> dict:
    """Cắt SH của mọi node về đúng bậc model dùng khi vẽ ở bước của checkpoint.

    Node DriveStudio vẽ màu bằng SH bậc ``min(step // ctrl.sh_degree_interval, sh_degree)``
    (``vanilla.py``, ``pvg.py``, ``rigid.py``, ``smpl.py``...: ``get_gaussians``), không phải bậc
    của tensor ``_features_rest``. Run ngắn có thể chưa bật hết bậc: PVG ``interval`` 2000, run
    nhanh 3000 bước vẽ bậc 1; gói ghi bậc 3 thì màu lệch (đo ở run PVG ``f348``: 33–34 dB so với
    run ngay cả khi không lượng tử). Cắt ở đây để mọi file của gói khớp ảnh của run.

    Args:
        models: ``checkpoint["models"]``; sửa tại chỗ ``_features_rest`` của các node có SH.
        config: Nội dung ``config.yaml`` của run. ``sh_degree_interval`` của node lấy như
            ``BasicTrainer.update_gaussian_cfg``: ``model.<node>.ctrl`` nếu có, không thì
            ``trainer.gaussian_ctrl_general_cfg``.
        step: Bước train lưu trong checkpoint; ``None`` thì không cắt.

    Returns:
        ``{node: bậc SH còn lại}`` của các node đã xét, để in ra log.
    """
    degrees: dict = {}
    model_config = config.get("model") or {}
    general = (config.get("trainer") or {}).get("gaussian_ctrl_general_cfg") or {}
    for node, state in models.items():
        rest = state.get("_features_rest") if isinstance(state, dict) else None
        if rest is None or rest.ndim != 3:
            continue
        full = int(round((rest.shape[1] + 1) ** 0.5)) - 1
        node_ctrl = (model_config.get(node) or {}).get("ctrl") or {}
        interval = node_ctrl.get("sh_degree_interval", general.get("sh_degree_interval"))
        degree = full if step is None or not interval else min(int(step) // int(interval), full)
        state["_features_rest"] = rest[:, : (degree + 1) ** 2 - 1]
        degrees[node] = degree
    return degrees


def _render_settings(config: dict) -> dict:
    """Lấy cách vẽ của model trong ``config.yaml``: chống răng cưa, kiểu rasterize, mặt cắt.

    Đọc ``trainer.render`` (``render_cfg`` của trainer), không phải ``render`` ở gốc file (cấu hình
    quay video). Bản trước 0.3 đọc nhầm ``render.antialiased`` ở gốc nên luôn ghi ``false``.

    Server sensorsim cần đúng các giá trị này để ảnh từ gói khớp ảnh của run: mặt cắt gần 0,01 m
    (mặc định gsplat) thay cho 0,1 m của config làm lệch ảnh mắt cá khoảng 5 dB (SIM_PACKAGE mục
    6.1). ``render_mode`` là ``default``, ``ut`` (3DGUT) hoặc ``geer`` (3DGEER).

    Args:
        config: Nội dung ``config.yaml`` của run (có thể rỗng).

    Returns:
        ``{"antialiased", "render_mode", "near_plane", "far_plane"}``; thiếu thì lấy mặc định của
        DriveStudio.
    """
    render = (config.get("trainer") or {}).get("render") or {}
    return {
        "antialiased": bool(render.get("antialiased", False)),
        "render_mode": str(render.get("render_mode", DEFAULT_RENDER_MODE)),
        "near_plane": float(render.get("near_plane", DEFAULT_NEAR_PLANE)),
        "far_plane": float(render.get("far_plane", DEFAULT_FAR_PLANE)),
    }


def _export_timeline(config: dict, scene_dir: str, num_frames: int, out: str) -> Optional[str]:
    """Ghi ``timeline.json`` (mốc micro giây của từng khung run) nếu cảnh có mốc thật.

    Mốc lấy giống renderer L2 (``scene_timeline`` với ``data.start_timestep`` của run), nên khung
    ``i`` của gói ứng với đúng mốc mà Studio và server dùng (CONTRACTS mục 8). Cảnh không có
    ``timestamps.txt`` chỉ có mốc giả 10 Hz: không ghi file, như mục 8.1.

    Args:
        config: Nội dung ``config.yaml`` của run.
        scene_dir: Thư mục ``data/<cảnh>/``; rỗng là không biết cảnh, không ghi.
        num_frames: Số khung của run.
        out: Thư mục gói.

    Returns:
        ``TIMELINE_FILE`` nếu đã ghi, ``None`` nếu không.
    """
    if not scene_dir or num_frames <= 0:
        return None
    start = int((config.get("data") or {}).get("start_timestep", 0))
    stamps, synthetic = scene_timeline(Path(scene_dir), start, num_frames)
    if synthetic:
        return None
    with open(os.path.join(out, TIMELINE_FILE), "w") as file:
        json.dump({"timestamps_us": stamps}, file)
    return TIMELINE_FILE


def _export_pvg_background(state: dict, keep: torch.Tensor, config: dict, out: str) -> str:
    """Ghi tham số thời gian của nền PVG cho đúng các Gaussian trong ``background.spz``.

    PVG dời mỗi Gaussian theo thời gian ``t``: ``vị trí = μ + v·sin(2π(t−τ)/T)/(2π/T)``,
    ``độ mờ = o·exp(−(t−τ)²/(2β²))``, bỏ Gaussian có ``exp(−(t−τ)²/(2β²)) ≤ 0,05``
    (``PeriodicVibrationGaussians.get_gaussians``). Trainer đặt ``normalized_timestamps =
    linspace(0, 1, F)`` và ``t = normalized · time_interval · (F − 1)``, nên khung ``i`` có
    ``t = i · time_interval``; file ghi ``time_interval`` để server tính lại.

    Args:
        state: ``state_dict`` của node ``Background`` (có ``_taus``, ``_betas``, ``_velocity``).
        keep: Mặt nạ Gaussian đã ghi vào ``background.spz`` (cùng thứ tự).
        config: Nội dung ``config.yaml`` của run, lấy ``cycle_length`` và ``time_interval``.
        out: Thư mục gói.

    Returns:
        ``TEMPORAL_BACKGROUND_FILE``.

    Raises:
        KeyError: Nếu ``config.yaml`` thiếu ``model.Background.ctrl.cycle_length`` hoặc
            ``time_interval``: không đoán, vì sai chu kỳ thì nền đặt sai chỗ.
    """
    ctrl = config["model"]["Background"]["ctrl"]
    path = os.path.join(out, TEMPORAL_BACKGROUND_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(
        path,
        taus=state["_taus"].float()[keep, 0].numpy(),
        betas=torch.exp(state["_betas"].float()[keep, 0]).numpy(),
        velocity=state["_velocity"].float()[keep].numpy(),
        cycle_length=np.float32(ctrl["cycle_length"]),
        time_interval=np.float32(ctrl["time_interval"]),
    )
    return TEMPORAL_BACKGROUND_FILE


def main() -> None:
    """Đọc checkpoint, ghi gói xem trước vào ``--out``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source_run", required=True)
    parser.add_argument("--min_opacity", type=float, default=0.005)
    parser.add_argument("--scene_dir", default="", help="data/<cảnh>/, để đọc timestamps.txt")
    args = parser.parse_args()
    os.makedirs(os.path.join(args.out, "actors"), exist_ok=True)
    # Checkpoint do chính stage train của tool ghi ra, không phải file của bên thứ ba.
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    models = checkpoint["models"]
    print("các node trong checkpoint:", list(models))

    config = _load_config(args.ckpt)
    degrees = _limit_sh_to_active_degree(models, config, checkpoint.get("step"))
    print("bậc SH model vẽ ở bước", checkpoint.get("step"), ":", degrees)
    up = up_axis_from_cameras(os.path.join(os.path.dirname(args.ckpt), CAMERAS_FILE))
    background = gaussians_from_state(models["Background"])
    background_keep = _visible(background, args.min_opacity)
    write_spz(_filter(background, background_keep), os.path.join(args.out, "background.spz"))
    background_motion, temporal = "static", {}
    if "_taus" in models["Background"]:
        temporal["background"] = _export_pvg_background(
            models["Background"], background_keep, config, args.out
        )
        background_motion = "pvg"
    sh_degree = int(round((background["f_rest"].shape[1] // 3 + 1) ** 0.5)) - 1

    rigid_actors: list[str] = []
    track_ids: list[str] = []
    poses: list[list] = []
    # drive2sim: cảnh không có box (PVG, DeformableGS) có node RigidNodes rỗng, không có Gaussian
    if "RigidNodes" in models and "_means" in models["RigidNodes"]:
        state = models["RigidNodes"]
        gaussians = gaussians_from_state(state)
        owner = state["points_ids"][:, 0].long()
        track_ids, poses = _poses(state)
        for index, track_id in enumerate(track_ids):
            keep = (owner == index) & _visible(gaussians, args.min_opacity)
            if keep.any():
                write_spz(
                    _filter(gaussians, keep),
                    os.path.join(args.out, "actors", f"{track_id}.spz"),
                )
                rigid_actors.append(track_id)

    bezier = models.get("BezierNodes", {})
    has_bezier = "_control_points" in bezier and bezier["_control_points"].shape[0] > 0
    if has_bezier:
        actors, bezier_ids, bezier_poses = _export_bezier(bezier, args.out, args.min_opacity)
        rigid_actors += actors
        track_ids += bezier_ids
        poses = _merge_poses(poses, bezier_poses)

    humans: list[str] = []
    if "SMPLNodes" in models:
        _, humans = _export_humans(models["SMPLNodes"], args.out, args.min_opacity)
    sky, sky_raw = (
        _export_sky(models["Sky"], args.out) if "base" in models.get("Sky", {}) else (None, None)
    )
    affine = None
    cams: list[dict] = []
    cameras_path = os.path.join(os.path.dirname(args.ckpt), CAMERAS_FILE)
    if os.path.isfile(cameras_path):
        with open(cameras_path) as file:
            cams = json.load(file)["cameras"]
    num_frames = len(cams[0]["c2w"]) if cams else len(poses)
    if "embedding.weight" in models.get("Affine", {}) and cams:
        affine = _export_color_affine(models["Affine"], args.out, num_frames, len(cams))
    timeline = _export_timeline(config, args.scene_dir, num_frames, args.out)
    boxes = _export_boxes(models, config, args.out)

    box_only: list[str] = []
    omitted = ["fisheye"] + ([] if sky else ["sky"]) + ([] if affine else ["per_camera_color"])
    if "DeformableNodes" in models:
        count = models["DeformableNodes"]["instances_fv"].shape[1]
        box_only += [f"deformable_{k:04d}" for k in range(count)]
        omitted.append("DeformableNodes")
    if has_bezier:
        omitted.append("bezier_nonrigid_motion")
    if any(key.startswith("deform_network.") for key in models["Background"]):
        omitted.append("background_deformation")  # DeformableGS: nền chỉ ở vị trí gốc

    with open(os.path.join(args.out, "actor_poses.json"), "w") as file:
        json.dump({"track_ids": track_ids, "T_object_world": poses}, file)
    preview = {
        "schema_version": SCHEMA_VERSION,
        "source_run": args.source_run,
        "sh_degree": sh_degree,
        "splat_format": "spz",
        "up_axis": up,
        **_render_settings(config),
        "timeline": timeline,
        "boxes": boxes,
        "background_motion": background_motion,
        "temporal": temporal,
        "rigid_actors": rigid_actors,
        "humans": humans,
        "sky": sky,
        "sky_raw": sky_raw,
        "color_affine": affine,
        "box_only_actors": box_only,
        "omitted": omitted,
    }
    with open(os.path.join(args.out, "preview.json"), "w") as file:
        json.dump(preview, file, indent=2)
    print(json.dumps(preview, indent=2))


if __name__ == "__main__":
    main()
