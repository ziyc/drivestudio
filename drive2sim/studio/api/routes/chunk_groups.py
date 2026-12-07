"""Route ``/api/chunk-groups``: chia split thành chunk chồng nhau và chạy một run cho mỗi chunk.

- ``POST /api/chunk-groups/preview``: các chunk, đoạn sở hữu và tên split sẽ tạo; không ghi gì.
- ``POST /api/chunk-groups``: tạo split và run của từng chunk (cùng approach, preset, cấu hình),
  xếp vào hàng đợi hoặc đẩy lên Kaggle/Colab như ``POST /api/runs``, rồi ghi nhóm.
- ``GET /api/chunk-groups``, ``GET /api/chunk-groups/{group_id}``: nhóm kèm trạng thái từng run.
- ``POST /api/chunk-groups/{group_id}/merge``: gộp ``scene.ply`` các chunk cho trang Xem 3D.
"""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from drive2sim.core import files
from drive2sim.core.schema import RunRecord
from drive2sim.engine import chunk_group, remote
from drive2sim.engine.chunk_group import ChunkError, ChunkGroup
from drive2sim.engine.run import D2S_DIR, RUN_FILE, create_run
from drive2sim.engine.workdir import WorkdirError
from drive2sim.studio.api.routes import colab, kaggle
from drive2sim.studio.api.routes.approaches import plan_from_body
from drive2sim.studio.api.routes.runs import CreateRunBody, _require_local
from drive2sim.studio.api.state import state_of

router = APIRouter(prefix="/api/chunk-groups", tags=["chunk-groups"])


class PreviewBody(BaseModel):
    """Thân của ``POST /api/chunk-groups/preview``.

    Attributes:
        scene_id: Cảnh.
        split_id: Split gốc (chiến lược ``every_nth_frame:N``); chia đoạn khung của nó.
        length: Số khung mỗi chunk.
        overlap: Số khung chồng giữa hai chunk kề nhau.
    """

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    split_id: str
    length: int
    overlap: int


class CreateGroupBody(CreateRunBody):
    """Thân của ``POST /api/chunk-groups``: như ``POST /api/runs`` cộng ``length``, ``overlap``."""

    length: int
    overlap: int


def _plan(request: Request, scene_id: str, split_id: str, length: int, overlap: int) -> ChunkGroup:
    try:
        return chunk_group.plan_group(
            state_of(request).workdir, scene_id, split_id, length, overlap
        )
    except ChunkError as error:
        raise HTTPException(422, str(error)) from None


def _with_status(request: Request, group: ChunkGroup) -> dict:
    """Nhóm kèm ``status`` của run từng chunk (``None`` nếu run đã xoá)."""
    workdir = state_of(request).workdir
    data = group.model_dump(mode="json")
    for chunk in data["chunks"]:
        status = None
        if chunk["run_id"]:
            try:
                path = workdir.find_run(chunk["run_id"]) / D2S_DIR / RUN_FILE
                status = files.load(path, RunRecord).status
            except (WorkdirError, OSError, ValueError):
                status = None
        chunk["status"] = status
    return data


@router.post("/preview")
def preview(body: PreviewBody, request: Request) -> dict:
    """Các chunk sẽ tạo (đoạn khung, đoạn sở hữu, tên split); không ghi gì."""
    return _plan(request, body.scene_id, body.split_id, body.length, body.overlap).model_dump(
        mode="json"
    )


@router.post("", status_code=202)
def create(body: CreateGroupBody, request: Request) -> dict:
    """Tạo split và run cho từng chunk rồi ghi nhóm.

    Kiểm tra plan của mọi chunk trước khi tạo run nào, để cấu hình sai không để lại nhóm dở.

    Returns:
        Nhóm vừa tạo, kèm trạng thái run từng chunk.
    """
    state = state_of(request)
    group = _plan(request, body.scene_id, body.split_id, body.length, body.overlap)
    group.approach_id = body.approach_id
    try:
        chunk_group.ensure_splits(state.workdir, group)
    except ChunkError as error:
        raise HTTPException(422, str(error)) from None
    plans = []
    for chunk in group.chunks:
        chunk_body = body.model_copy(update={"split_id": chunk.split_id})
        plans.append(plan_from_body(state, body.approach_id, chunk_body))
    stage_ids = [stage.stage_id for stage in plans[0][2].stages]
    if body.executor == "local":
        _require_local(request, plans[0][2].approach_id, stage_ids)
    else:
        remote.require_remote_codebase(plans[0][2].approach_id, body.executor.capitalize())
    for chunk, (scene, split, plan) in zip(group.chunks, plans):
        run_dir = create_run(plan, state.workdir, scene, split, executor=body.executor)
        chunk.run_id = run_dir.name
        if body.executor == "kaggle":
            kaggle.submit_push(state, run_dir.name)
        elif body.executor == "colab":
            colab.submit_push(state, run_dir.name)
        else:
            state.queue.submit(run_dir)
    chunk_group.save_group(state.workdir, group)
    return _with_status(request, group)


@router.get("")
def list_all(request: Request, scene_id: str = "") -> dict:
    """Các nhóm chunk (lọc theo ``scene_id``), mới nhất trước.

    Returns:
        ``{"items": [nhóm, ...], "total": n}``.
    """
    groups = chunk_group.list_groups(state_of(request).workdir, scene_id or None)
    items = [_with_status(request, group) for group in groups]
    return {"items": items, "total": len(items)}


@router.get("/{group_id}")
def get(group_id: str, request: Request) -> dict:
    """Một nhóm chunk kèm trạng thái run từng chunk."""
    try:
        group = chunk_group.load_group(state_of(request).workdir, group_id)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from None
    return _with_status(request, group)


@router.post("/{group_id}/merge")
def merge(group_id: str, request: Request) -> dict:
    """Gộp nền tĩnh của các chunk thành một cảnh; đã gộp rồi thì trả ngay.

    Returns:
        ``{"ply": url, "cameras": url}``.
    """
    from drive2sim.sim import chunk_merge

    workdir = state_of(request).workdir
    try:
        folder = chunk_merge.merge_group(workdir, chunk_group.load_group(workdir, group_id))
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from None
    except ValueError as error:
        raise HTTPException(409, str(error)) from None
    base = f"/files/{workdir.relative(folder)}"
    return {
        "ply": f"{base}/{chunk_merge.PLY_FILE}",
        "cameras": f"{base}/{chunk_merge.CAMERAS_FILE}",
    }
