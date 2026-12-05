"""Route Studio cho render quỹ đạo mới (L2): ``/api/runs/{run_id}/renders``.

File này chứa:
- ``GET /api/runs/{run_id}/renders``: liệt kê mọi lần render quỹ đạo mới của run, mới nhất trước,
  kèm URL video và file quỹ đạo trong ``/files/``.
- ``POST /api/runs/{run_id}/renders``: kiểm mức L2, giữ chỗ run, kiểm môi trường máy cục bộ,
  đặt lại stage ``render.novel`` với đầy đủ tham số rồi xếp run vào hàng đợi; trả ``202`` kèm
  ``{"render_id"}``.
- ``DELETE /api/runs/{run_id}/renders/{render_id}``: xoá một lần render; trả ``409`` nếu run đang
  chạy.

Xem CONTRACTS mục 8.1, 11.1, 11.3 và ARCHITECTURE mục 2.20.
"""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from drive2sim.core import files, identifiers
from drive2sim.core.schema import RunRecord
from drive2sim.engine.approaches import load_approach
from drive2sim.engine.environment import require_local_environment
from drive2sim.engine.registry import produces_artifact
from drive2sim.engine.resolve import ResolveError
from drive2sim.engine.run import (
    D2S_DIR,
    RUN_FILE,
    require_enabled_approach,
    reset_stage,
    run_is_active,
)
from drive2sim.stages.render.novel import (
    STAGE_ID,
    TRAJECTORY_FILE,
    VIDEO_FILE,
    NovelParams,
    delete_render,
    list_renders,
    require_renderable_run,
    validate_novel_params,
)
from drive2sim.studio.api.state import state_of

router = APIRouter(tags=["renders"])


class CreateRenderBody(BaseModel):
    """Thân của ``POST /api/runs/{run_id}/renders``.

    Attributes:
        name: Nhãn ngắn người dùng đặt cho lần render; có thể để trống.
        params: Tham số của ``render.novel`` (cùng tên trường với ``NovelParams``).
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field("", max_length=80)
    params: dict[str, Any] = Field(default_factory=dict)


def _load(request: Request, run_id: str) -> tuple[Path, RunRecord]:
    """Tìm thư mục run và đọc ``run.json``."""
    run_dir = state_of(request).workdir.find_run(run_id)
    return run_dir, files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)


def _claim(request: Request, run_dir: Path, run_id: str) -> None:
    """Giữ chỗ cho run trước khi sửa nó, hoặc ``409`` nếu run đang chạy, xếp hàng hay tải về."""
    if run_is_active(run_dir) or not state_of(request).queue.claim(run_dir):
        raise HTTPException(409, f"run {run_id} đang chạy, đang xếp hàng hoặc đang tải về")


@router.get("/api/runs/{run_id}/renders")
def get_renders(run_id: str, request: Request) -> dict:
    """Liệt kê các lần render mới nhất trước, kèm URL video và quỹ đạo cho viewer.

    Args:
        run_id: Định danh run cần liệt kê.
        request: Request chứa workdir của Studio.

    Returns:
        Danh sách ``items`` và ``total``; mỗi mục có ``video_url``, ``trajectory_url`` và, khi có
        vòng Fixer, ``fixer_video_url``.
    """
    state = state_of(request)
    run_dir, _ = _load(request, run_id)
    renders = list_renders(run_dir)
    stage_dir = run_dir / D2S_DIR / "stages" / STAGE_ID
    items = []
    for meta in renders:
        video_path = stage_dir / meta.render_id / VIDEO_FILE
        rel = state.workdir.relative(video_path)
        trajectory_path = stage_dir / meta.render_id / TRAJECTORY_FILE
        trajectory_rel = state.workdir.relative(trajectory_path)
        item = {
            **meta.model_dump(mode="json"),
            "video_url": f"/files/{rel}",
            "trajectory_url": f"/files/{trajectory_rel}",
        }
        if meta.fixer is not None:
            fixer_path = stage_dir / meta.render_id / meta.fixer.video
            item["fixer_video_url"] = f"/files/{state.workdir.relative(fixer_path)}"
        items.append(item)
    return {"items": items, "total": len(items)}


@router.post("/api/runs/{run_id}/renders", status_code=202)
def create_render(run_id: str, body: CreateRenderBody, request: Request) -> dict:
    """Tạo một lần render quỹ đạo mới và xếp run vào hàng đợi chạy nền.

    Returns:
        ``{"render_id": ...}`` với mã ``202``.
    """
    state = state_of(request)
    run_dir, record = _load(request, run_id)
    require_enabled_approach(record.approach.approach_id)
    require_renderable_run(run_dir, record)

    render_id = identifiers.make_render_id()
    raw_params = dict(body.params)
    raw_params.pop("render_id", None)
    raw_params.pop("name", None)
    # Kiểm tra trước khi giữ chỗ run để lỗi tham số trả 400 ngay và không sửa run.json.
    try:
        validated = NovelParams(render_id=render_id, name=body.name, **raw_params)
        validate_novel_params(run_dir, record, state.workdir, validated)
    except ValueError as error:
        raise HTTPException(400, f"tham số render không hợp lệ: {error}") from None

    _claim(request, run_dir, run_id)
    try:
        require_local_environment(
            load_approach(record.approach.approach_id).codebase,
            needs_smpl=produces_artifact([s.stage_id for s in record.stages], "smpl"),
            workdir_root=state.workdir.root,
        )
        reset_stage(run_dir, STAGE_ID, state.registry, params=validated.model_dump())
    except (ResolveError, ValueError) as error:
        state.queue.release(run_dir)
        raise HTTPException(400, f"không tạo được lần render cho run {run_id}: {error}") from None
    except BaseException:
        state.queue.release(run_dir)
        raise
    state.queue.submit(run_dir, claimed=True)
    return {"render_id": render_id}


@router.delete("/api/runs/{run_id}/renders/{render_id}")
def remove_render(run_id: str, render_id: str, request: Request) -> dict:
    """Xoá một lần render quỹ đạo mới khỏi run; trả ``409`` nếu run đang chạy."""
    state = state_of(request)
    run_dir, _ = _load(request, run_id)
    _claim(request, run_dir, run_id)
    try:
        removed = delete_render(run_dir, render_id)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from None
    finally:
        state.queue.release(run_dir)
    return {"removed": state.workdir.relative(removed)}
