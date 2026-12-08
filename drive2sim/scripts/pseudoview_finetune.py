"""Fine-tune ngắn một run OmniRe bằng ảnh chase đã được Fixer vá (pseudo view), rồi đo.

File này chứa:
- ``select_training_frames``: bỏ khung test khỏi danh sách khung dùng làm pseudo view.
- ``cmd_prep``: dựng pose chase, render ảnh chase của model gốc (đầu vào Fixer), ghi mặt nạ giám
  sát và đo model gốc (biến thể ``base``, chỉ đo).
- ``cmd_fixer``: vá ``pseudo/render`` bằng Fixer (venv Fixer) vào ``pseudo/fixer``.
- ``cmd_finetune``: với mỗi biến thể (``control``: fine-tune không thêm gì để tách ảnh hưởng của
  việc train thêm; ``fixer``: thêm loss L1 trên ảnh chase đã vá) fine-tune từ checkpoint rồi đo.
- ``main``: dòng lệnh ``python -m drive2sim.scripts.pseudoview_finetune {prep,fixer,finetune}``.

Đây là bản của ``dir345.py`` (notebook 19, KITTI-360) cho cảnh bất kỳ của DriveStudio, dùng ở
Q5 của ``docs/experiments/overnight_rerun_vast.md`` trên Waymo 83. Khác ``dir345.py``: bỏ biến thể
``roadflat`` và ``difix``; camera trước chọn theo tên trong ``cameras.json`` (không cố định chỉ
số 0); checkpoint và đường dẫn dữ liệu lấy qua ``model_files.prepare`` như ``render.novel``; ảnh vá
dùng ``external.fixer.fixer_command``. Topology Gaussian giữ nguyên (không densify), nên chỗ trống
thật (không có Gaussian) không được lấp, chỉ chỗ mỏng và nhoè được sửa; Adam bắt đầu lại từ đầu.

Đo trên mỗi biến thể: PSNR, SSIM, LPIPS khung test thật; trên chase khung lẻ (cùng rig, không train
trên đó) và chase rig chưa thấy (lùi 12 m, nâng 24°, dời phải 1,5 m): tỉ lệ mặt đất trống, mỏng và
độ sắc |Laplace| trên mặt đất (ảo giác cũng làm độ sắc tăng, nên phải xem ảnh ``zoom_alt.jpg``).
Kết quả: ``<out>/eval/<biến thể>/result.json``, ``<out>/summary.json``, ``<out>/zoom_alt.jpg``.

Chạy trong môi trường chính (PyTorch, gsplat) trên GPU; các import nặng đặt trong hàm để
``--help`` chạy được ở môi trường nhẹ.
"""

import argparse
import json
import math
import subprocess
import time
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import numpy as np
    import torch

CHASE_SIZE = (1024, 576)
"""Cỡ ảnh chase (rộng, cao) làm việc của Fixer."""
TRAIN_SIZE = (512, 288)
"""Cỡ ảnh pseudo view khi fine-tune (rộng, cao)."""
ALT_DISTANCE_M = 12.0
ALT_ELEVATION_DEG = 24.0
ALT_SHIFT_RIGHT_M = 1.5
"""Rig chưa thấy: dùng để đo, không dùng khi train."""
SNAP_FRACTIONS = (0.2, 0.5, 0.8)
"""Vị trí (theo tỉ lệ độ dài quỹ đạo) của các khung lưu ảnh chụp."""
VARIANTS: dict[str, Optional[str]] = {"control": None, "fixer": "fixer"}
"""Biến thể fine-tune → thư mục ảnh đích trong ``pseudo/`` (``None``: không có pseudo view)."""


def select_training_frames(frames: Sequence[int], test_frames: Collection[int]) -> list[int]:
    """Bỏ khung test khỏi danh sách khung dùng làm pseudo view.

    Ở khung test, ``RigidNodes`` nội suy pose bằng ``interpolate_quats`` sửa tại chỗ tensor nên
    backward lỗi; khung test cũng không được dùng để train.

    Args:
        frames: Chỉ số khung của các pseudo view.
        test_frames: Chỉ số khung test của split.

    Returns:
        Các khung không phải khung test, giữ thứ tự gốc.
    """
    test = {int(t) for t in test_frames}
    return [int(f) for f in frames if int(f) not in test]


def to_u8(image: "np.ndarray") -> "np.ndarray":
    """Đổi ảnh float [0, 1] sang uint8."""
    import numpy as np

    return np.clip(np.round(image * 255), 0, 255).astype(np.uint8)


def ground_sharpness(rgb: "np.ndarray", ground: "np.ndarray") -> float:
    """Trung bình |Laplace| của ảnh xám trên mặt đất (càng nhoè càng nhỏ).

    Args:
        rgb: Ảnh ``float[H, W, 3]`` trong [0, 1].
        ground: Mặt nạ mặt đất ``bool[H, W]``.

    Returns:
        Độ sắc; ``nan`` nếu mặt nạ rỗng.
    """
    import numpy as np

    gray = rgb.mean(-1)
    lap = np.abs(
        4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    )
    mask = ground[1:-1, 1:-1]
    return float(lap[mask].mean()) if mask.any() else float("nan")


class Scene:
    """Model và dữ liệu của một run đã nạp, kèm camera trước và hàm render camera ảo.

    Lớp này giữ trainer đã nạp checkpoint, dataset ở chế độ train, nội dung ``cameras.json`` và
    chỉ số camera trước; ``prepared`` và ``render`` dựng camera pinhole ảo như
    ``DriveStudioRenderer`` (``prepare_virtual_camera`` + ``novel_view_frame``).

    Attributes:
        trainer: Trainer DriveStudio đã nạp ``checkpoint_final.pth``.
        dataset: ``DrivingDataset`` của cảnh.
        cameras: Nội dung ``cameras.json`` của run.
        camera_index: Chỉ số của camera trước trong ``cameras.json`` và ``pixel_source``.
    """

    def __init__(self, train_dir: Path, workdir: Path, camera: Optional[str]) -> None:
        """Nạp run ở ``train_dir`` (thư mục stage ``train.drivestudio`` trong ``runs/``).

        Args:
            train_dir: ``runs/<cảnh>/<approach>/<run_id>/d2s/stages/train.drivestudio``.
            workdir: Thư mục làm việc chứa ``data/``, ``cache/``, ``runs/``.
            camera: Tên camera trước trong ``cameras.json``; ``None`` lấy camera đầu tiên.

        Raises:
            ValueError: Nếu không thấy camera hoặc camera không có trong dataset.
        """
        import torch
        from omegaconf import OmegaConf

        from drive2sim.engine.workdir import Workdir
        from drive2sim.recon.data.driving_dataset import DrivingDataset
        from drive2sim.recon.tools.frame_server import scene_aabb_for
        from drive2sim.recon.utils.misc import import_str
        from drive2sim.sim.model_files import prepare

        run_dir = train_dir.parents[2]  # <run>/d2s/stages/train.drivestudio → <run>
        checkpoint, config_path, _ = prepare(Workdir(workdir), run_dir)
        cfg = OmegaConf.load(config_path)
        cfg.data.preload_device = "cpu"
        self.dataset = DrivingDataset(data_cfg=cfg.data)
        self.cameras = json.loads((train_dir / "cameras.json").read_text(encoding="utf-8"))
        names = [cam["name"] for cam in self.cameras["cameras"]]
        wanted = camera if camera is not None else names[0]
        if wanted not in names:
            raise ValueError(f"camera {wanted!r} không có trong cameras.json: {names}")
        self.camera_index = names.index(wanted)
        if self.camera_index not in self.dataset.pixel_source.camera_list:
            raise ValueError(f"camera {wanted!r} không nằm trong split của run")
        self.cfg = cfg
        self.checkpoint = checkpoint
        self.trainer = import_str(cfg.trainer.type)(
            **cfg.trainer,
            num_timesteps=self.dataset.num_img_timesteps,
            model_config=cfg.model,
            num_train_images=len(self.dataset.train_image_set),
            num_full_images=len(self.dataset.full_image_set),
            test_set_indices=self.dataset.test_timesteps,
            scene_aabb=scene_aabb_for(str(checkpoint), self.dataset),
            device=torch.device("cuda"),
        )
        self.trainer.resume_from_checkpoint(ckpt_path=str(checkpoint), load_only_model=True)
        self._cache: dict[tuple, dict] = {}

    def prepared(self, size: tuple[int, int], vfov_deg: float) -> dict:
        """Dựng (và nhớ) dữ liệu camera pinhole ảo cỡ ``size`` có góc nhìn dọc ``vfov_deg``.

        Args:
            size: ``(rộng, cao)`` của ảnh.
            vfov_deg: Góc nhìn dọc, độ.

        Returns:
            Dict của ``prepare_virtual_camera`` (``K``, tia pixel, ...).
        """
        from drive2sim.sim import chase
        from drive2sim.sim.drivestudio_renderer import DRIVESTUDIO_MODEL

        width, height = size
        key = (width, height, vfov_deg)
        if key not in self._cache:
            fov = round(chase.horizontal_fov(vfov_deg, width, height), 3)
            self._cache[key] = self.dataset.pixel_source.prepare_virtual_camera(
                dataset_type=getattr(self.dataset, "type", None),
                camera_model=DRIVESTUDIO_MODEL["opencv_pinhole"],
                camera_id=self.camera_index,
                height=height,
                width=width,
                fov=fov,
                radial_coeffs=None,
                ftheta_parameters=None,
                render_mode=str(self.trainer.render_cfg.get("render_mode", "default")),
                intrinsics=None,
                fisheye_max_angle=None,
            )
        return self._cache[key]

    def forward(self, pose: "np.ndarray", frame: int, prepared: dict) -> dict:
        """Chạy trainer ở một pose, giữ đồ thị autograd (dùng khi train).

        Args:
            pose: ``T_camera_world`` 4×4 của camera ảo.
            frame: Khung thời gian của cảnh.
            prepared: Kết quả của ``prepared``.

        Returns:
            Đầu ra của trainer (``rgb``, ``opacity``, ...).
        """
        normed = float(self.trainer.normalized_timestamps[frame])
        data = self.dataset.pixel_source.novel_view_frame(
            pose, frame, prepared, normed_time=normed
        )
        for group in (data["cam_infos"], data["image_infos"]):
            for key, value in group.items():
                if hasattr(value, "cuda"):
                    group[key] = value.cuda(non_blocking=True)
        return self.trainer(
            image_infos=data["image_infos"], camera_infos=data["cam_infos"], novel_view=True
        )

    def render(self, pose: "np.ndarray", frame: int, prepared: dict) -> dict[str, "np.ndarray"]:
        """Render một pose không giữ gradient.

        Returns:
            ``{"rgb": float[H, W, 3], "alpha": float[H, W], "depth": float[H, W]}``; thiếu
            ``alpha`` hoặc ``depth`` nếu trainer không trả.
        """
        import torch

        with torch.no_grad():
            out = self.forward(pose, frame, prepared)
            result = {"rgb": out["rgb"].clamp(0, 1).cpu().numpy()}
            if "opacity" in out:
                result["alpha"] = out["opacity"][..., 0].clamp(0, 1).cpu().numpy()
            if "depth" in out:
                result["depth"] = out["depth"][..., 0].cpu().numpy()
        return result


# ------------------------------------------------------------------------ quỹ đạo, mặt đường
def estimate_road(scene: Scene, up: "np.ndarray") -> tuple["np.ndarray", bool]:
    """Ước độ cao mặt đường dưới camera trước ở mọi khung (như ``render_video.estimate_road``).

    Args:
        scene: Cảnh đã nạp.
        up: Vectơ hướng lên của world.

    Returns:
        ``(độ cao mặt đường theo khung, True nếu là giá trị giả định)``.
    """
    import numpy as np

    from drive2sim.sim import chase
    from drive2sim.sim.drivestudio_renderer import DRIVESTUDIO_MODEL

    cam = scene.cameras["cameras"][scene.camera_index]
    poses = [np.asarray(p, dtype=np.float64).reshape(4, 4) for p in cam["c2w"]]
    positions = np.stack([p[:3, 3] for p in poses])
    width = min(cam["width"], 320)
    height = max(1, round(cam["height"] * width / cam["width"]))
    intrinsics = np.asarray(cam["K"][0], dtype=np.float64).reshape(3, 3).copy()
    intrinsics[0] *= width / cam["width"]
    intrinsics[1] *= height / cam["height"]
    prepared = scene.dataset.pixel_source.prepare_virtual_camera(
        dataset_type=getattr(scene.dataset, "type", None),
        camera_model=DRIVESTUDIO_MODEL["opencv_pinhole"],
        camera_id=scene.camera_index,
        height=height,
        width=width,
        fov=None,
        radial_coeffs=None,
        ftheta_parameters=None,
        render_mode=str(scene.trainer.render_cfg.get("render_mode", "default")),
        intrinsics=intrinsics.astype(np.float32),
        fisheye_max_angle=None,
    )
    samples = {}
    for index in range(0, len(poses), max(1, len(poses) // 20)):
        out = scene.render(poses[index], index, prepared)
        if "depth" not in out:
            return chase.road_heights(positions, {}, up)
        samples[index] = chase.ground_points(out["depth"], intrinsics, poses[index])
    return chase.road_heights(positions, samples, up)


def chase_sets(scene: Scene, road: "np.ndarray", up: "np.ndarray", hz: float) -> dict:
    """Dựng ba bộ pose chase từ quỹ đạo camera trước.

    Ba bộ: ``pseudo`` (khung chẵn, rig gốc, dùng để train), ``chase_odd`` (khung lẻ, rig gốc, để
    đo) và ``chase_alt`` (mọi khung, rig chưa thấy, để đo).

    Args:
        scene: Cảnh đã nạp.
        road: Độ cao mặt đường theo khung.
        up: Vectơ hướng lên.
        hz: Tần số khung của cảnh (Hz), để tính tốc độ xe.

    Returns:
        ``{tên bộ: [(khung, pose 4×4), ...]}``.
    """
    import numpy as np

    from drive2sim.sim import chase
    from drive2sim.sim import trajectory as traj_mod

    name = scene.cameras["cameras"][scene.camera_index]["name"]
    source = traj_mod.build(scene.cameras, name, range(len(road)), traj_mod.Offset())
    ground = np.asarray([road[f] for f, _ in source])
    base = chase.chase_poses(source, ground, up, hz)
    alt_rig = chase.ChaseRig(distance_m=ALT_DISTANCE_M, elevation_deg=ALT_ELEVATION_DEG)
    alt = []
    for frame, pose in chase.chase_poses(source, ground, up, hz, rig=alt_rig):
        moved = np.array(pose)
        moved[:3, 3] += moved[:3, 0] * ALT_SHIFT_RIGHT_M
        alt.append((frame, moved))
    return {
        "pseudo": [(f, p) for f, p in base if f % 2 == 0],
        "chase_odd": [(f, p) for f, p in base if f % 2 == 1],
        "chase_alt": alt,
    }


def save_sets(path: Path, sets: dict) -> None:
    """Ghi các bộ pose ra JSON."""
    import numpy as np

    payload = {
        key: [[int(f), np.asarray(p).reshape(-1).tolist()] for f, p in value]
        for key, value in sets.items()
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_sets(path: Path) -> dict:
    """Đọc các bộ pose do ``save_sets`` ghi."""
    import numpy as np

    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        key: [(int(f), np.asarray(p, dtype=np.float64).reshape(4, 4)) for f, p in value]
        for key, value in raw.items()
    }


# --------------------------------------------------------------------------------------- đo
def evaluate(
    name: str,
    scene: Scene,
    sets: dict,
    road: "np.ndarray",
    up: "np.ndarray",
    out_root: Path,
    skip_test: bool,
) -> dict:
    """Đo một model: khung test thật, chase khung lẻ (rig gốc) và chase rig chưa thấy.

    Args:
        name: Tên biến thể (``base``, ``control``, ``fixer``).
        scene: Cảnh với trainer ở trạng thái cần đo.
        sets: Bộ pose từ ``chase_sets``.
        road: Độ cao mặt đường theo khung.
        up: Vectơ hướng lên.
        out_root: Thư mục kết quả (ghi ``eval/<name>/``).
        skip_test: Bỏ đo PSNR trên ảnh test.

    Returns:
        Dict kết quả, cũng ghi vào ``eval/<name>/result.json``.
    """
    import imageio.v2 as imageio
    import numpy as np
    import torch

    from drive2sim.recon.rendering.videos import render_images
    from drive2sim.sim import chase
    from drive2sim.sim import coverage as cov

    out = out_root / "eval" / name
    out.mkdir(parents=True, exist_ok=True)
    scene.trainer.set_eval()
    result: dict = {"name": name}
    started = time.time()
    if not skip_test:
        with torch.no_grad():
            metrics = render_images(
                trainer=scene.trainer,
                dataset=scene.dataset.test_image_set,
                compute_metrics=True,
                retain_images=False,
            )
        keys = ("psnr", "ssim", "lpips", "masked_psnr")
        result["test"] = {k: float(metrics[k]) for k in keys if k in metrics}
    prepared = scene.prepared(CHASE_SIZE, chase.ChaseRig().vfov_deg)
    intrinsics = prepared["K"].detach().cpu().numpy().astype(np.float64)
    for set_name in ("chase_odd", "chase_alt"):
        poses = sets[set_name]
        snaps = {poses[int(f * (len(poses) - 1))][0] for f in SNAP_FRACTIONS}
        rows, sharp = [], []
        writer = imageio.get_writer(
            str(out / f"{set_name}.mp4"),
            fps=10,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
        )
        for frame, pose in poses:
            rendered = scene.render(pose, frame, prepared)
            ground = cov.ground_mask(
                pose, intrinsics, CHASE_SIZE[0], CHASE_SIZE[1], float(road[frame]), up
            )
            rows.append(cov.frame_coverage(rendered["alpha"], ground))
            sharp.append(ground_sharpness(rendered["rgb"], ground))
            rgb8 = to_u8(rendered["rgb"])
            writer.append_data(rgb8)
            if frame in snaps:
                imageio.imwrite(out / f"{set_name}_{frame:03d}.png", rgb8)
        writer.close()
        columns = sorted({k for row in rows for k in row})
        result[set_name] = {
            k: float(np.nanmean([row.get(k, np.nan) for row in rows])) for k in columns
        }
        result[set_name]["ground_sharpness"] = float(np.nanmean(sharp))
    result["eval_s"] = round(time.time() - started, 1)
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result), flush=True)
    return result


def make_zoom(out_root: Path) -> None:
    """Ghép ``zoom_alt.jpg`` để so các biến thể bằng mắt.

    Lấy nửa dưới ảnh chase rig chưa thấy; mỗi hàng một khung, mỗi cột một biến thể có ảnh chụp
    (``base``, ``control``, ``fixer``).

    Args:
        out_root: Thư mục kết quả.
    """
    import imageio.v2 as imageio
    import numpy as np

    columns = []
    for name in ("base", "control", "fixer"):
        snaps = sorted((out_root / "eval" / name).glob("chase_alt_*.png"))
        if snaps:
            columns.append([imageio.imread(p)[CHASE_SIZE[1] // 2 :] for p in snaps])
    if not columns:
        return
    rows = min(len(c) for c in columns)
    grid = np.concatenate(
        [np.concatenate([column[i] for column in columns], axis=1) for i in range(rows)], axis=0
    )
    imageio.imwrite(out_root / "zoom_alt.jpg", grid, quality=90)


# ------------------------------------------------------------------------------------ prep
def cmd_prep(args: argparse.Namespace) -> None:
    """Dựng pose chase, render ảnh chase của model gốc, ghi mặt nạ giám sát, đo ``base``."""
    import imageio.v2 as imageio

    from drive2sim.sim import chase
    from drive2sim.sim import coverage as cov

    out = Path(args.out)
    scene = Scene(Path(args.run), Path(args.workdir), args.camera)
    scene.trainer.set_eval()
    up = chase.up_axis(scene.cameras)
    road, assumed = estimate_road(scene, up)
    sets = chase_sets(scene, road, up, args.hz)
    out.mkdir(parents=True, exist_ok=True)
    save_sets(out / "poses.json", sets)
    meta = {
        "up": up.tolist(),
        "road": road.tolist(),
        "road_assumed": bool(assumed),
        "hz": args.hz,
        "camera_index": scene.camera_index,
    }
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(
        f"up={meta['up']} road assumed={assumed}; pseudo views: {len(sets['pseudo'])}", flush=True
    )

    prepared = scene.prepared(CHASE_SIZE, chase.ChaseRig().vfov_deg)
    intrinsics = prepared["K"].detach().cpu().numpy()
    for sub in ("render", "alpha", "mask"):
        (out / "pseudo" / sub).mkdir(parents=True, exist_ok=True)
    for i, (frame, pose) in enumerate(sets["pseudo"]):
        rendered = scene.render(pose, frame, prepared)
        ground = cov.ground_mask(
            pose, intrinsics, CHASE_SIZE[0], CHASE_SIZE[1], float(road[frame]), up
        )
        mask = ground | (rendered["alpha"] < cov.THIN_ALPHA)
        name = f"{frame:05d}.png"
        imageio.imwrite(out / "pseudo" / "render" / name, to_u8(rendered["rgb"]))
        imageio.imwrite(out / "pseudo" / "alpha" / name, to_u8(rendered["alpha"]))
        imageio.imwrite(out / "pseudo" / "mask" / name, mask.astype("uint8") * 255)
        if i % 20 == 0:
            print(f"[prep] pseudo {i + 1}/{len(sets['pseudo'])}", flush=True)
    evaluate("base", scene, sets, road, up, out, args.skip_test)


# ---------------------------------------------------------------------------------- fixer
def cmd_fixer(args: argparse.Namespace) -> None:
    """Vá ``pseudo/render`` bằng Fixer vào ``pseudo/fixer`` (timestep 250 như notebook 19)."""
    from drive2sim.external import fixer

    pseudo = Path(args.out) / "pseudo"
    command = fixer.fixer_command(pseudo / "render", pseudo / "fixer", dtype=args.fixer_dtype)
    subprocess.run(command, check=True)


# ------------------------------------------------------------------------------- finetune
def load_pseudo(
    pseudo_dir: Path, source: str, frames: Sequence[int]
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Đọc ảnh đích (đã vá) và mặt nạ, thu về ``TRAIN_SIZE`` trên GPU.

    Args:
        pseudo_dir: Thư mục ``pseudo/``.
        source: Thư mục ảnh đích trong ``pseudo/`` (``fixer``).
        frames: Các khung cần đọc.

    Returns:
        ``(ảnh float[N, H, W, 3], mặt nạ bool[N, H, W])``.
    """
    import imageio.v2 as imageio
    import torch
    from torch.nn import functional

    targets, masks = [], []
    size = (TRAIN_SIZE[1], TRAIN_SIZE[0])
    for frame in frames:
        name = f"{frame:05d}.png"
        img = torch.from_numpy(imageio.imread(pseudo_dir / source / name)[..., :3]).float() / 255
        img = functional.interpolate(img.permute(2, 0, 1)[None], size=size, mode="area")
        targets.append(img[0].permute(1, 2, 0))
        mask = torch.from_numpy(imageio.imread(pseudo_dir / "mask" / name)).float()[None, None]
        masks.append(functional.interpolate(mask / 255, size=size, mode="area")[0, 0] > 0.5)
    return torch.stack(targets).cuda(), torch.stack(masks).cuda()


def set_learning_rates(trainer: object) -> None:
    """Đặt lr theo lịch ở bước hiện tại (optimizer mới mang lr ban đầu, quá lớn khi fine-tune)."""
    for group in trainer.optimizer.param_groups:
        if group["name"] in trainer.lr_schedulers:
            group["lr"] = trainer.lr_schedulers[group["name"]](trainer.step)


def finetune(name: str, source: Optional[str], args: argparse.Namespace, sets: dict) -> dict:
    """Fine-tune từ checkpoint một biến thể rồi đo.

    Args:
        name: Tên biến thể.
        source: Thư mục ảnh đích trong ``pseudo/`` hoặc ``None`` (biến thể ``control``).
        args: Tham số dòng lệnh (``steps``, ``pseudo_every``, ``w_pseudo``, ...).
        sets: Bộ pose từ ``load_sets``.

    Returns:
        Dict kết quả của ``evaluate`` thêm ``finetune_s``, ``steps``.

    Raises:
        RuntimeError: Nếu loss không hữu hạn.
    """
    import numpy as np
    import torch

    from drive2sim.sim import chase

    out = Path(args.out)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    up = np.asarray(meta["up"])
    road = np.asarray(meta["road"])
    torch.manual_seed(0)
    np.random.seed(0)
    scene = Scene(Path(args.run), Path(args.workdir), args.camera)
    trainer = scene.trainer
    # train.py gọi initialize_optimizer sau khi nạp checkpoint; không có thì chưa có optimizer
    trainer.initialize_optimizer()
    start = int(trainer.step) + 1
    trainer.step = start
    set_learning_rates(trainer)
    pseudo = None
    if source is not None:
        frames = select_training_frames(
            [f for f, _ in sets["pseudo"]],
            np.asarray(scene.dataset.test_timesteps).ravel().tolist(),
        )
        poses = [(f, p) for f, p in sets["pseudo"] if f in set(frames)]
        print(
            f"[{name}] pseudo views: {len(poses)} (bỏ {len(sets['pseudo']) - len(poses)})",
            flush=True,
        )
        targets, masks = load_pseudo(out / "pseudo", source, [f for f, _ in poses])
        prepared = scene.prepared(TRAIN_SIZE, chase.ChaseRig().vfov_deg)
        pseudo = (poses, targets, masks, prepared)
    logs = []
    started = time.time()
    for step in range(start, start + args.steps):
        trainer.set_train()
        trainer.preprocess_per_train_step(step=step)
        trainer.optimizer_zero_grad()
        image_infos, cam_infos = scene.dataset.train_image_set.next(
            trainer._get_downscale_factor()
        )
        for group in (image_infos, cam_infos):
            for key, value in group.items():
                if isinstance(value, torch.Tensor):
                    group[key] = value.cuda(non_blocking=True)
        outputs = trainer(image_infos, cam_infos)
        loss = trainer.compute_losses(
            outputs=outputs, image_infos=image_infos, cam_infos=cam_infos
        )
        # Backward từng lượt forward: lượt forward thứ hai sửa tại chỗ tensor pose của RigidNodes
        # nên không cộng hai loss rồi backward một lần (dir345.py, notebook 19).
        sum(loss.values()).backward()
        if pseudo is not None and step % args.pseudo_every == 0:
            poses, targets, masks, prepared = pseudo
            j = int(np.random.randint(len(poses)))
            frame, pose = poses[j]
            rgb = scene.forward(pose, frame, prepared)["rgb"]
            m = masks[j][..., None].float()
            pseudo_loss = args.w_pseudo * ((rgb - targets[j]).abs() * m).sum() / (m.sum() * 3 + 1)
            pseudo_loss.backward()
            loss["pseudo_l1"] = pseudo_loss
        trainer.optimizer_step()  # như trainer.backward; bỏ postprocess để không densify
        set_learning_rates(trainer)
        if step % 200 == 0 or step == start:
            row = {"step": step, **{k: round(float(v), 5) for k, v in loss.items()}}
            if not all(math.isfinite(v) for k, v in row.items() if k != "step"):
                raise RuntimeError(f"loss không hữu hạn: {row}")
            logs.append(row)
            print(f"[{name}] {row}", flush=True)
    finetune_s = round(time.time() - started, 1)
    variant_dir = out / "variants" / name
    variant_dir.mkdir(parents=True, exist_ok=True)
    (variant_dir / "train_log.json").write_text(json.dumps(logs, indent=1), encoding="utf-8")
    result = evaluate(name, scene, sets, road, up, out, args.skip_test)
    result.update({"finetune_s": finetune_s, "steps": args.steps, "source": source})
    (out / "eval" / name / "result.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8"
    )
    del scene, trainer
    torch.cuda.empty_cache()
    return result


def cmd_finetune(args: argparse.Namespace) -> None:
    """Chạy lần lượt các biến thể ``--variants``; một biến thể lỗi không chặn các biến thể sau."""
    import torch

    out = Path(args.out)
    sets = load_sets(out / "poses.json")
    for name in [v for v in args.variants.split(",") if v]:
        source = VARIANTS[name]
        if source is not None and not (out / "pseudo" / source).is_dir():
            print(f"[{name}] bỏ qua: chưa có pseudo/{source}", flush=True)
            continue
        try:
            finetune(name, source, args, sets)
        except Exception as exc:  # noqa: BLE001 - ghi lỗi rồi chạy biến thể tiếp theo
            import traceback

            traceback.print_exc()
            (out / "eval" / name).mkdir(parents=True, exist_ok=True)
            (out / "eval" / name / "error.txt").write_text(repr(exc), encoding="utf-8")
            torch.cuda.empty_cache()
    summary = {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((out / "eval").glob("*/result.json"))
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    make_zoom(out)


def build_parser() -> argparse.ArgumentParser:
    """Dựng bộ đọc dòng lệnh của ba lệnh con ``prep``, ``fixer``, ``finetune``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", required=True, help="thư mục kết quả")
    common.add_argument("--workdir", default=".", help="thư mục chứa data/, cache/, runs/")
    common.add_argument(
        "--camera", help="tên camera trước trong cameras.json (mặc định camera đầu)"
    )
    common.add_argument("--run", help="thư mục stage train.drivestudio của run")
    common.add_argument("--hz", type=float, default=10.0, help="tần số khung của cảnh")
    common.add_argument("--skip-test", action="store_true", help="bỏ đo PSNR trên ảnh test")
    sub.add_parser("prep", parents=[common], help="dựng pose, ảnh chase, đo model gốc")
    fixer_parser = sub.add_parser("fixer", parents=[common], help="vá ảnh chase bằng Fixer")
    fixer_parser.add_argument("--fixer-dtype", default="auto", help="auto, bf16, fp16, fp32")
    tune = sub.add_parser("finetune", parents=[common], help="fine-tune các biến thể rồi đo")
    tune.add_argument("--variants", default=",".join(VARIANTS), help="control,fixer")
    tune.add_argument("--steps", type=int, default=4000)
    tune.add_argument("--pseudo-every", type=int, default=2)
    tune.add_argument("--w-pseudo", type=float, default=0.5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Chạy một lệnh con.

    Args:
        argv: Đối số dòng lệnh; mặc định lấy từ ``sys.argv``.
    """
    args = build_parser().parse_args(argv)
    if args.command in ("prep", "finetune") and not args.run:
        raise SystemExit("cần --run <thư mục stage train.drivestudio>")
    {"prep": cmd_prep, "fixer": cmd_fixer, "finetune": cmd_finetune}[args.command](args)


if __name__ == "__main__":
    main()
