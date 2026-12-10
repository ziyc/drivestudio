"""Mọi node Gaussian phải dựng lại đủ trạng thái khi train chạy tiếp từ checkpoint (CPU).

Khi chạy tiếp, ``tools/train.py`` không gọi ``create_from_pcd`` mà dựng node mới từ config rồi
``load_state_dict``. Tensor nào ``create_from_pcd`` hay các bước train tạo ra mà không nằm trong
checkpoint sẽ mất: run ``20261130-162332-omnire-1f43`` (PHENIKAA, OmniRe có người) chạy tiếp ở
bước 15000 thì dừng ngay vì ``SMPLNodes`` mất ``nn_ind``.

Test so mọi tensor gắn trên node và các module con (tham số, buffer và cả thuộc tính thường) giữa
node gốc và node nạp lại, theo kết quả chạy chứ không theo tên thuộc tính, nên tensor mới thêm sau
này mà quên lưu cũng bị bắt. Loss điều chuẩn của node nạp lại phải bằng node gốc.
"""

import random
from collections.abc import Callable
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch3d")

from omegaconf import OmegaConf  # noqa: E402

from drive2sim.core.config import load_config  # noqa: E402
from drive2sim.paths import find_smpl_model  # noqa: E402

NUM_FRAMES = 4


def _model_cfg(method: str, key: str, overrides: dict = None) -> "OmegaConf":
    cfg = OmegaConf.create(load_config(f"drive2sim/configs/methods/{method}.yaml"))
    model_cfg = cfg.model[key]
    # như trainers/base.py update_gaussian_cfg: cấu hình chung, lớp nào có thì đè lên
    model_cfg.ctrl = OmegaConf.merge(
        cfg.trainer.gaussian_ctrl_general_cfg, model_cfg.get("ctrl", None) or {}
    )
    model_cfg.optim = OmegaConf.merge(
        cfg.trainer.gaussian_optim_general_cfg, model_cfg.get("optim", None) or {}
    )
    for dotted, value in (overrides or {}).items():
        OmegaConf.update(model_cfg, dotted, value, force_add=True)
    return model_cfg


def _build(cls: type, model_cfg: "OmegaConf", class_name: str) -> "torch.nn.Module":
    """Dựng node giống cách trainer dựng.

    Theo ``trainers/scene_graph.py`` ``_init_models``: dựng trước cả bước khởi tạo lẫn bước nạp
    checkpoint, kể cả đăng ký mốc thời gian chuẩn hoá.
    """
    model = cls(
        **model_cfg,
        class_name=class_name,
        scene_scale=30.0,
        scene_origin=torch.zeros(3),
        num_train_images=12,
        device=torch.device("cpu"),
    )
    if hasattr(model, "register_normalized_timestamps"):
        model.register_normalized_timestamps(torch.linspace(0.0, 1.0, NUM_FRAMES))
    return model


def _rigid_instances(count: int = 3, num_pts: int = 16) -> dict:
    poses = torch.eye(4).repeat(NUM_FRAMES, 1, 1)
    poses[:, 0, 3] = torch.arange(NUM_FRAMES, dtype=torch.float32)
    return {
        i: {
            "class_name": "Car",
            "pts": torch.randn(num_pts, 3),
            "colors": torch.rand(num_pts, 3),
            "poses": poses,
            "size": torch.tensor([4.0, 2.0, 1.5]),
            "frame_info": torch.ones(NUM_FRAMES, dtype=torch.bool),
            "num_pts": num_pts,
        }
        for i in range(count)
    }


def _smpl_instances() -> dict:
    quats = torch.zeros(NUM_FRAMES, 24, 4)
    quats[..., 0] = 1.0
    return {
        0: {
            "class_name": "Pedestrian",
            "smpl_quats": quats,
            "smpl_trans": torch.zeros(NUM_FRAMES, 3),
            "smpl_betas": torch.randn(10) * 0.5,  # khác 0 để lộ trạng thái phụ thuộc dáng người
            "size": torch.tensor([0.6, 0.6, 1.8]),
            "frame_info": torch.ones(NUM_FRAMES, dtype=torch.bool),
            "num_pts": 0,
        }
    }


def _vanilla_init(model: "torch.nn.Module") -> None:
    model.create_from_pcd(torch.randn(64, 3), torch.rand(64, 3))


def _pvg_init(model: "torch.nn.Module") -> None:
    model.create_from_pcd(torch.randn(64, 3), torch.rand(64, 3), torch.rand(64, 1))


def _smpl_model_path() -> Path:
    path = find_smpl_model(Path.cwd())
    if path is None:
        pytest.skip("cần SMPL_NEUTRAL.pkl (smpl_models/ hoặc D2S_SMPL_MODEL)")
    return path


# (tên, method config, khoá model, lớp, ghi đè config, hàm khởi tạo)
CASES: list[tuple[str, str, str, str, dict, Callable]] = [
    (
        "background",
        "omnire",
        "Background",
        "drive2sim.recon.models.gaussians.VanillaGaussians",
        {},
        _vanilla_init,
    ),
    (
        "rigid",
        "omnire",
        "RigidNodes",
        "drive2sim.recon.models.nodes.RigidNodes",
        {},
        lambda m: m.create_from_pcd(_rigid_instances()),
    ),
    (
        "deformable",
        "omnire",
        "DeformableNodes",
        "drive2sim.recon.models.nodes.DeformableNodes",
        {},
        lambda m: m.create_from_pcd(_rigid_instances()),
    ),
    (
        "bezier",
        "beziergs",
        "BezierNodes",
        "drive2sim.recon.models.nodes.BezierNodes",
        {},
        lambda m: m.create_from_pcd(_rigid_instances(num_pts=40)),
    ),
    (
        "smpl",
        "omnire",
        "SMPLNodes",
        "drive2sim.recon.models.nodes.SMPLNodes",
        {},
        lambda m: m.create_from_pcd(_smpl_instances()),
    ),
    (
        # constrain_xyz_offset: tắt trong omnire.yaml nhưng là tuỳ chọn hợp lệ (on_mesh_x)
        "smpl_xyz_offset",
        "omnire",
        "SMPLNodes",
        "drive2sim.recon.models.nodes.SMPLNodes",
        {"ctrl.constrain_xyz_offset": True},
        lambda m: m.create_from_pcd(_smpl_instances()),
    ),
    (
        "pvg",
        "pvg",
        "Background",
        "drive2sim.recon.models.gaussians.PeriodicVibrationGaussians",
        {},
        _pvg_init,
    ),
    (
        "deformablegs",
        "deformablegs",
        "Background",
        "drive2sim.recon.models.gaussians.DeformableGaussians",
        {},
        _vanilla_init,
    ),
]


def _import(dotted: str) -> type:
    module, _, name = dotted.rpartition(".")
    return getattr(__import__(module, fromlist=[name]), name)


# Tensor được phép khác sau khi nạp, kèm lý do. Chỉ thêm khi đã chắc không đoạn code nào đọc nó.
NOT_USED_AFTER_INIT = {
    # VoxelDeformer (models/modules.py) gán self.bbox lúc dựng từ dáng người ban đầu nhưng không
    # chỗ nào đọc lại; khi vẽ chỉ dùng buffer scale, offset (đã nằm trong checkpoint).
    "template.voxel_deformer.bbox",
}


def _same(a: "torch.Tensor", b: "torch.Tensor") -> bool:
    return a.shape == b.shape and torch.allclose(a.float(), b.float(), atol=1e-6, equal_nan=True)


def runtime_tensors(model: "torch.nn.Module") -> dict[str, "torch.Tensor"]:
    """Mọi tensor gắn trên node và module con: tham số, buffer và thuộc tính thường."""
    found: dict[str, torch.Tensor] = {}
    for prefix, module in model.named_modules():
        for name, value in vars(module).items():
            if name in ("_parameters", "_buffers"):
                for sub, tensor in value.items():
                    if tensor is not None:
                        found[f"{prefix}.{sub}".lstrip(".")] = tensor
            elif isinstance(value, torch.Tensor):
                found[f"{prefix}.{name}".lstrip(".")] = value
    return found


# Tensor mà checkpoint cũ (trước bản sửa) không có; nạp checkpoint cũ phải dựng lại được.
LEGACY_MISSING = ("nn_ind", "on_mesh_x")
LEGACY_CASES = [(*case, True) for case in CASES if case[2] == "SMPLNodes"]
ALL_CASES = [(*case, False) for case in CASES] + LEGACY_CASES


@pytest.mark.parametrize(
    ("label", "method", "key", "cls_path", "overrides", "init", "legacy"),
    ALL_CASES,
    ids=[case[0] + ("-legacy_checkpoint" if case[-1] else "") for case in ALL_CASES],
)
def test_node_state_survives_checkpoint_resume(
    label: str,
    method: str,
    key: str,
    cls_path: str,
    overrides: dict,
    init: Callable,
    legacy: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if key == "SMPLNodes":
        pytest.importorskip("smplx")
        import drive2sim.recon.models.nodes.smpl as smpl_module

        monkeypatch.setattr(smpl_module, "SMPL_MODEL_PATH", str(_smpl_model_path()))
    cls = _import(cls_path)
    model_cfg = _model_cfg(method, key, overrides)
    torch.manual_seed(0)
    original = _build(cls, model_cfg, key)
    init(original)
    if hasattr(original, "set_cur_frame"):
        original.set_cur_frame(1)
    expected = runtime_tensors(original)
    checkpoint = {k: v.clone() for k, v in original.state_dict().items()}
    if legacy:
        # checkpoint ghi trước khi các tensor này được lưu (như của run 1f43): phải dựng lại
        for name in LEGACY_MISSING:
            checkpoint.pop(name, None)

    restored = _build(cls, model_cfg, key)
    restored.load_state_dict(checkpoint, strict=True)
    if hasattr(restored, "set_cur_frame"):
        restored.set_cur_frame(1)
    got = runtime_tensors(restored)

    missing = sorted(set(expected) - set(got))
    assert not missing, f"{label}: tensor mất khi chạy tiếp từ checkpoint: {missing}"
    differ = sorted(
        name
        for name, tensor in expected.items()
        if name not in NOT_USED_AFTER_INIT and not _same(tensor, got[name])
    )
    assert not differ, f"{label}: tensor khác sau khi chạy tiếp từ checkpoint: {differ}"

    # Loss điều chuẩn: node gốc tính được (không cần bước vẽ trước) thì node nạp lại cũng phải
    # tính được và ra cùng giá trị. Loss làm mượt theo thời gian chọn khoảng bằng random nên cố
    # định seed trước mỗi lần tính.
    for model in (original, restored):
        model.step = 15000
    random.seed(0)
    try:
        want = original.compute_reg_loss()
    except AttributeError:
        # loss cần kết quả bước vẽ (_gs_cache, cur_radii của DeformableNodes, PVG): node gốc cũng
        # không tính được ngoài vòng train, không liên quan chạy tiếp; phần so trạng thái đã đủ
        return
    random.seed(0)
    have = restored.compute_reg_loss()
    assert set(want) == set(have)
    for name in want:
        assert torch.allclose(want[name], have[name], atol=1e-6), name
