"""Test ``drive2sim.core.config``: đọc config có ``extends`` (CONTRACTS mục 10.5).

Kiểm tra từng quy tắc gộp, các ca lỗi, và việc đọc YAML giống OmegaConf (``1e-15`` là số thực).
Khi môi trường có OmegaConf (môi trường train), so thêm với ``OmegaConf.load`` trên mọi config
có sẵn trong repo.
"""

from pathlib import Path

import pytest

from drive2sim import paths
from drive2sim.core.config import ConfigError, load_config, merge_config


def write(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def test_merge_rules() -> None:
    parent = {"a": {"x": 1, "y": [1, 2]}, "b": 2, "c": 3}
    child = {"a": {"y": [9], "z": 3}, "b": None, "d": {"k": 1}}
    assert merge_config(parent, child) == {"a": {"x": 1, "y": [9], "z": 3}, "c": 3, "d": {"k": 1}}
    assert parent == {"a": {"x": 1, "y": [1, 2]}, "b": 2, "c": 3}  # không sửa đối số


def test_extends_multi_level_and_root_nulls(tmp_path: Path) -> None:
    base = "trainer:\n  lr: 0.1\n  lr_final: null\n  steps: [1, 2]\nseed: 0\n"
    write(tmp_path, "base.yaml", base)
    write(tmp_path, "mid.yaml", "extends: base.yaml\ntrainer:\n  steps: [5]\n")
    leaf_text = "extends: mid.yaml\nseed: null\ntrainer:\n  fastgs:\n    enabled: true\n"
    leaf = write(tmp_path, "leaf.yaml", leaf_text)
    assert load_config(leaf) == {
        "trainer": {"lr": 0.1, "lr_final": None, "steps": [5], "fastgs": {"enabled": True}},
    }
    # file gốc giữ nguyên giá trị null của nó
    assert load_config(tmp_path / "base.yaml")["trainer"]["lr_final"] is None


def test_yaml_parsed_like_omegaconf(tmp_path: Path) -> None:
    data = load_config(write(tmp_path, "a.yaml", "eps: 1e-15\nlr: 1.6e-04\nday: 2026-11-14\n"))
    assert data == {"eps": 1e-15, "lr": 1.6e-04, "day": "2026-11-14"}
    with pytest.raises(ConfigError, match="duplicate"):
        load_config(write(tmp_path, "dup.yaml", "a: 1\na: 2\n"))


@pytest.mark.parametrize(
    "files,match",
    [
        ({"a.yaml": "extends: missing.yaml\n"}, "missing.yaml.*a.yaml"),
        ({"a.yaml": "extends: ../x.yaml\n"}, "cùng thư mục"),
        ({"a.yaml": "extends: b.yaml\n", "b.yaml": "extends: a.yaml\n"}, "vòng"),
        ({"a.yaml": "extends: b.yaml\n", "b.yaml": "x: [1\n"}, "YAML sai.*b.yaml.*a.yaml"),
        ({"a.yaml": "- 1\n- 2\n"}, "mapping"),
    ],
)
def test_errors_name_both_files(tmp_path: Path, files: dict[str, str], match: str) -> None:
    for name, text in files.items():
        write(tmp_path, name, text)
    with pytest.raises(ConfigError, match=match):
        load_config(tmp_path / "a.yaml")


def test_same_as_omegaconf_on_repo_configs() -> None:
    omegaconf = pytest.importorskip("omegaconf")
    for path in sorted(paths.CONFIGS_DIR.rglob("*.yaml")):
        reference = omegaconf.OmegaConf.to_container(omegaconf.OmegaConf.load(path), resolve=False)
        if "extends" in reference:
            continue  # OmegaConf không hiểu extends; file này đã được gộp ở test khác
        assert repr(load_config(path)) == repr(reference), path.name


def _diff_paths(parent: dict, child: dict, prefix: str = "") -> set[str]:
    """Đường dẫn các khoá khác nhau giữa hai config đã gộp (thêm, bớt, đổi giá trị hay kiểu)."""
    out = set()
    for key in set(parent) | set(child):
        path = f"{prefix}{key}"
        a, b = parent.get(key), child.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out |= _diff_paths(a, b, path + ".")
        elif key not in parent or key not in child or a != b or type(a) is not type(b):
            out.add(path)
    return out


FASTGS_BLOCK = {"trainer.fastgs"}
FASTERGS_BLOCK = {"trainer.fastergs"}
GEER_CHANGES = {
    "trainer.render.render_mode",
    "trainer.gaussian_ctrl_general_cfg.refine_interval",
    "trainer.gaussian_ctrl_general_cfg.densify_grad_thresh",
}
# Lịch dài 81k bước của run tối ưu đầy đủ cảnh dài: mọi mốc của lịch 30k nhân 2,7
# (docs/experiments/long_drive_fullopt_vast.md mục 2.1).
LONG_SCHEDULE = {
    "trainer.optim.num_iters": 81000,
    "trainer.gaussian_ctrl_general_cfg.stop_split_at": 40500,
    "trainer.gaussian_ctrl_general_cfg.stop_screen_size_at": 10800,
    "trainer.gaussian_ctrl_general_cfg.reset_alpha_interval": 8100,
    "trainer.gaussian_ctrl_general_cfg.sh_degree_interval": 2700,
    "trainer.gaussian_ctrl_general_cfg.refine_interval": 135,
    "model.RigidNodes.ctrl.stop_split_at": 54000,
    "model.RigidNodes.ctrl.stop_screen_size_at": 81000,
    "model.DeformableNodes.ctrl.stop_split_at": 54000,
    "model.DeformableNodes.ctrl.stop_screen_size_at": 81000,
    "model.DeformableNodes.ctrl.use_deformgs_after": 8100,
    "model.DeformableNodes.reg.out_of_bound_loss.stop_after": 81000,
    "model.SMPLNodes.optim.w_dc_vox.opt_after": 27000,
    "trainer.fastgs.prune_from": 40500,
    "logging.saveckpt_freq": 5000,
    "logging.eval_at": [15000, 40500, 81000],
}
# Biến thể → (file cha, các khoá được phép khác). Thêm biến thể mới thì thêm một dòng ở đây.
VARIANTS = {
    "omnire_nocampose.yaml": ("omnire.yaml", {"model.CamPose"}),
    "omnire_geer.yaml": ("omnire_nocampose.yaml", GEER_CHANGES),
    "omnire_fastgs.yaml": ("omnire_nocampose.yaml", FASTGS_BLOCK),
    "streetgs_nocampose.yaml": ("streetgs.yaml", {"model.CamPose"}),
    "streetgs_ut.yaml": ("streetgs_nocampose.yaml", {"trainer.render.render_mode"}),
    "streetgs_geer.yaml": ("streetgs_nocampose.yaml", GEER_CHANGES),
    "streetgs_fastgs.yaml": ("streetgs_nocampose.yaml", FASTGS_BLOCK),
    "streetgs_geer_fastgs.yaml": ("streetgs_geer.yaml", FASTGS_BLOCK),
    "omnire_fastergs.yaml": ("omnire.yaml", FASTERGS_BLOCK),
    "omnire_fastergs_nocampose.yaml": ("omnire_nocampose.yaml", FASTERGS_BLOCK),
    "omnire_geer_fastergs.yaml": ("omnire_geer.yaml", FASTERGS_BLOCK),
    "omnire_fastgs_fastergs.yaml": ("omnire_fastgs.yaml", FASTERGS_BLOCK),
    "streetgs_fastergs.yaml": ("streetgs.yaml", FASTERGS_BLOCK),
    "streetgs_fastergs_nocampose.yaml": ("streetgs_nocampose.yaml", FASTERGS_BLOCK),
    "streetgs_ut_fastergs.yaml": ("streetgs_ut.yaml", FASTERGS_BLOCK),
    "streetgs_geer_fastergs.yaml": ("streetgs_geer.yaml", FASTERGS_BLOCK),
    "streetgs_fastgs_fastergs.yaml": ("streetgs_fastgs.yaml", FASTERGS_BLOCK),
    "streetgs_geer_fastgs_fastergs.yaml": ("streetgs_geer_fastgs.yaml", FASTERGS_BLOCK),
    "pvg_nocampose.yaml": ("pvg.yaml", {"model.CamPose"}),
    "pvg_ut.yaml": ("pvg_nocampose.yaml", {"trainer.render.render_mode"}),
    "pvg_geer.yaml": ("pvg_nocampose.yaml", GEER_CHANGES),
    "pvg_fastergs.yaml": ("pvg.yaml", FASTERGS_BLOCK),
    "pvg_fastergs_nocampose.yaml": ("pvg_nocampose.yaml", FASTERGS_BLOCK),
    "pvg_ut_fastergs.yaml": ("pvg_ut.yaml", FASTERGS_BLOCK),
    "pvg_geer_fastergs.yaml": ("pvg_geer.yaml", FASTERGS_BLOCK),
    "deformablegs_nocampose.yaml": ("deformablegs.yaml", {"model.CamPose"}),
    "deformablegs_ut.yaml": ("deformablegs_nocampose.yaml", {"trainer.render.render_mode"}),
    "deformablegs_geer.yaml": ("deformablegs_nocampose.yaml", GEER_CHANGES),
    "deformablegs_fastergs.yaml": ("deformablegs.yaml", FASTERGS_BLOCK),
    "deformablegs_fastergs_nocampose.yaml": ("deformablegs_nocampose.yaml", FASTERGS_BLOCK),
    "deformablegs_ut_fastergs.yaml": ("deformablegs_ut.yaml", FASTERGS_BLOCK),
    "deformablegs_geer_fastergs.yaml": ("deformablegs_geer.yaml", FASTERGS_BLOCK),
    "deformablegs_fastgs.yaml": ("deformablegs_nocampose.yaml", FASTGS_BLOCK),
    "deformablegs_fastgs_fastergs.yaml": ("deformablegs_fastgs.yaml", FASTERGS_BLOCK),
    "deformablegs_ut_fastgs.yaml": ("deformablegs_ut.yaml", FASTGS_BLOCK),
    "deformablegs_ut_fastgs_fastergs.yaml": ("deformablegs_ut_fastgs.yaml", FASTERGS_BLOCK),
    "deformablegs_geer_fastgs.yaml": ("deformablegs_geer.yaml", FASTGS_BLOCK),
    "deformablegs_geer_fastgs_fastergs.yaml": ("deformablegs_geer_fastgs.yaml", FASTERGS_BLOCK),
    "omnire_geer_fastgs_long.yaml": ("omnire_geer_fastgs.yaml", set(LONG_SCHEDULE)),
}


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_variant_differs_only_where_declared(variant: str) -> None:
    """Biến thể chỉ khác file cha ở đúng các khoá đã khai, để so sánh hai run là công bằng."""
    parent, allowed = VARIANTS[variant]
    methods = paths.CONFIGS_DIR / "methods"
    child_cfg, parent_cfg = load_config(methods / variant), load_config(methods / parent)
    assert _diff_paths(parent_cfg, child_cfg) == allowed
    assert list(child_cfg["model"]) == [k for k in parent_cfg["model"] if k in child_cfg["model"]]


def _lookup(cfg: dict, dotted: str) -> object:
    for part in dotted.split("."):
        cfg = cfg[part]
    return cfg


def test_long_schedule_sets_every_milestone_to_the_planned_value() -> None:
    cfg = load_config(paths.CONFIGS_DIR / "methods" / "omnire_geer_fastgs_long.yaml")
    for key, expected in LONG_SCHEDULE.items():
        assert _lookup(cfg, key) == expected, key
    # run cũ không đổi: file cha vẫn là lịch 30k
    base = load_config(paths.CONFIGS_DIR / "methods" / "omnire_geer_fastgs.yaml")
    assert _lookup(base, "trainer.optim.num_iters") == 30000
