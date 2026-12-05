"""Chuẩn bị checkpoint, thư mục cảnh ảo và ``config.yaml`` trên máy hiện tại để nạp model.

Tách khỏi ``drive2sim/studio/api/gpu_viewer.py`` để tầng ``sim/`` (``DriveStudioRenderer``) dùng
chung mà không import ``studio/``. ``gpu_viewer.py`` import lại ``prepare`` và giữ bí danh
``GpuViewerError = ModelFilesError``.

File này chứa:
- ``ModelFilesError``: lỗi khi thiếu checkpoint, ``config.yaml`` hoặc file pose/calib của cảnh.
- ``prepare``: tìm ``checkpoint_final.pth``, dựng thư mục cảnh ảo ``d2s/viewer/scene_view`` từ
  cảnh và cache trên máy, và ghi ``config.yaml`` trỏ ``data.data_root`` vào cảnh ảo đó.

Xem ARCHITECTURE mục 2.20, 4.8.
"""

from pathlib import Path

import yaml

from drive2sim.core import files
from drive2sim.core.schema import RunRecord
from drive2sim.engine.registry import produces_artifact
from drive2sim.engine.render_check import CHECKPOINT
from drive2sim.engine.run import D2S_DIR, RUN_FILE
from drive2sim.engine.workdir import KAGGLE_SCENE_FILE, Workdir
from drive2sim.kaggle.scene_files import missing_view_files
from drive2sim.stages.scene_view import build_view
from drive2sim.stages.train.drivestudio import MASK_ENTRIES, SMPL_ENTRY

VIEWER_DIR = "viewer"
CONFIG = "config.yaml"


class ModelFilesError(RuntimeError):
    """Không chuẩn bị được file model/cảnh để nạp trainer DriveStudio."""


def prepare(workdir: Workdir, run_dir: Path) -> tuple[Path, Path, Path]:
    """Tìm checkpoint, dựng cảnh ảo trên máy này và ghi ``config.yaml`` cho viewer / renderer.

    Args:
        workdir: Thư mục làm việc.
        run_dir: Thư mục run.

    Returns:
        ``(checkpoint, config đã trỏ vào cảnh ảo, thư mục viewer)``.

    Raises:
        ModelFilesError: Nếu run không có stage train với ``checkpoint_final.pth`` và
            ``config.yaml``, cảnh trên máy thiếu pose, calib (cảnh ingest trên Kaggle chưa tải
            file nhỏ: ``d2s kaggle scene-files``), hoặc thiếu thư mục cảnh hay mask, SMPL trong
            cache.
    """
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    stages_dir = run_dir / D2S_DIR / "stages"
    train = next(
        (
            stages_dir / s.stage_id
            for s in record.stages
            if s.stage_id.startswith("train.") and (stages_dir / s.stage_id / CHECKPOINT).is_file()
        ),
        None,
    )
    if train is None:
        raise ModelFilesError(f"run {record.run_id} chưa có {CHECKPOINT}")
    if not (train / CONFIG).is_file():
        raise ModelFilesError(f"thư mục {train.name} không có {CONFIG} của DriveStudio")
    extra: dict[str, Path] = {}
    for stage in record.stages:
        if not stage.cache_key:
            continue
        folder = workdir.cache_dir / stage.cache_key
        names = MASK_ENTRIES if stage.stage_id.startswith("prep.masks") else ()
        if produces_artifact([stage.stage_id], "smpl"):
            names = (SMPL_ENTRY,)
        extra.update({name: folder / name for name in names if (folder / name).exists()})
    # Viewer và renderer L2 không đọc ảnh, LiDAR nhưng cần pose, calib của cảnh; cảnh ingest trên
    # Kaggle chỉ có chúng trên máy sau khi tải file nhỏ (kaggle/scene_files.py).
    scene_dir = workdir.scene_dir(record.scene_id)
    missing = missing_view_files(scene_dir)
    if missing:
        hint = (
            "cảnh ingest trên Kaggle nên máy chưa có các file này; tải về bằng: "
            f"d2s kaggle scene-files {record.scene_id}"
            if (scene_dir / KAGGLE_SCENE_FILE).is_file()
            else "ingest lại cảnh"
        )
        raise ModelFilesError(
            f"cảnh {record.scene_id} trên máy thiếu {', '.join(missing)} để vẽ bằng renderer gốc; "
            + hint
        )
    out = run_dir / D2S_DIR / VIEWER_DIR
    out.mkdir(parents=True, exist_ok=True)
    try:
        build_view(
            workdir.scene_dir(record.scene_id),
            out / "scene_view",
            exclude=(*MASK_ENTRIES, SMPL_ENTRY),
            extra=extra,
        )
    except FileNotFoundError as error:
        raise ModelFilesError(f"không dựng được dữ liệu cảnh cho viewer: {error}") from None
    config = yaml.safe_load((train / CONFIG).read_text(encoding="utf-8"))
    config.setdefault("data", {})["data_root"] = str(out / "scene_view")
    (out / CONFIG).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return train / CHECKPOINT, out / CONFIG, out
