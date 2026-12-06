"""Route Studio cho chỉnh actor trên gói xem trước (L3): actor, phiên bản, nháp.

File này chứa:
- ``GET /api/runs/{run_id}/actors``: actor của gói (``sim/actors.list_actors``) kèm vân tay gói
  và số khung.
- ``GET /api/runs/{run_id}/edits``: mọi phiên bản, mới nhất trước, kèm ``fingerprint_ok`` (dựa
  vào gói hiện tại) và ``parent_missing`` (phiên bản gốc đã bị xoá).
- ``POST /api/runs/{run_id}/edits``: lưu một phiên bản mới (``201``); không có route sửa phiên
  bản đã lưu.
- ``GET/DELETE /api/runs/{run_id}/edits/{edit_id}``: đọc (kèm ``missing_tracks``) hoặc xoá.
- ``GET/PUT/DELETE /api/runs/{run_id}/edits/draft``: nháp tự lưu.

Run chưa có gói xem trước hoặc phiên bản dựa vào gói khác (vân tay lệch): ``409``; phiên bản không
hợp lệ với gói: ``400``; không có phiên bản: ``404``. Lưu, đọc, xoá đi qua
``drive2sim/engine/edits.py`` (dùng chung với ``d2s edit``). Xem
docs/drive2sim/L3_ACTOR_EDIT_PLAN.md mục 3, 4 và CONTRACTS mục 11.3.
"""

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from drive2sim.core.schema import ActorEdit
from drive2sim.engine import edits
from drive2sim.sim import actors
from drive2sim.studio.api.state import state_of

router = APIRouter(tags=["edits"])


class SaveEditBody(BaseModel):
    """Thân của ``POST /api/runs/{run_id}/edits``.

    Attributes:
        name: Nhãn ngắn của phiên bản; có thể để trống.
        parent: Phiên bản gốc (đang tồn tại) khi lưu tiếp, lưu thành bản mới hay nhân bản.
        edit: Nội dung ``edit.json``.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field("", max_length=80)
    parent: Optional[str] = None
    edit: ActorEdit


class DraftBody(BaseModel):
    """Thân của ``PUT /api/runs/{run_id}/edits/draft``.

    Attributes:
        base: Phiên bản đang mở khi bắt đầu chỉnh; ``None`` nếu chỉnh từ gói gốc.
        name: Nhãn định đặt khi lưu.
        edit: Nội dung đang chỉnh.
    """

    model_config = ConfigDict(extra="forbid")

    base: Optional[str] = None
    name: str = Field("", max_length=80)
    edit: ActorEdit


def _run_and_package(request: Request, run_id: str) -> tuple[Path, Path]:
    """Thư mục run và thư mục gói, hoặc ``409`` nếu run chưa có gói."""
    run_dir = state_of(request).workdir.find_run(run_id)
    try:
        return run_dir, edits.require_package(run_dir)
    except edits.EditConflictError as error:
        raise HTTPException(409, str(error)) from None


@router.get("/api/runs/{run_id}/actors")
def get_actors(run_id: str, request: Request) -> dict:
    """Actor của gói xem trước.

    Returns:
        ``{"fingerprint", "schema_version", "num_frames", "items", "total"}``; mỗi mục như
        ``sim/actors.list_actors``.
    """
    _, package = _run_and_package(request, run_id)
    data = actors.load_package(package)
    items = actors.list_actors(data)
    return {
        "fingerprint": actors.package_fingerprint(package),
        "schema_version": data["preview"].get("schema_version"),
        "num_frames": data["num_frames"],
        "items": items,
        "total": len(items),
    }


@router.get("/api/runs/{run_id}/edits")
def get_edits(run_id: str, request: Request) -> dict:
    """Mọi phiên bản của run, mới nhất trước.

    Returns:
        ``{"items", "total", "fingerprint"}``; mỗi mục là ``meta.json`` cộng ``fingerprint_ok``
        và ``parent_missing``.
    """
    run_dir, package = _run_and_package(request, run_id)
    current = actors.package_fingerprint(package)
    metas = edits.list_edits(run_dir)
    ids = {meta.edit_id for meta in metas}
    items = [
        {
            **meta.model_dump(mode="json"),
            "fingerprint_ok": meta.fingerprint == current,
            "parent_missing": meta.parent is not None and meta.parent not in ids,
        }
        for meta in metas
    ]
    return {"items": items, "total": len(items), "fingerprint": current}


@router.post("/api/runs/{run_id}/edits", status_code=201)
def create_edit(run_id: str, body: SaveEditBody, request: Request) -> dict:
    """Lưu một phiên bản mới; trả ``meta.json`` của nó với mã ``201``."""
    run_dir, _ = _run_and_package(request, run_id)
    try:
        meta = edits.save_edit(run_dir, body.edit, name=body.name, parent=body.parent)
    except edits.EditConflictError as error:
        raise HTTPException(409, str(error)) from None
    except edits.EditError as error:
        raise HTTPException(400, str(error)) from None
    return meta.model_dump(mode="json")


# Route nháp khai báo trước ``{edit_id}`` để ``draft`` không bị hiểu là một edit_id.
@router.get("/api/runs/{run_id}/edits/draft")
def get_draft(run_id: str, request: Request) -> dict:
    """Nháp của run.

    Returns:
        ``{"draft": nội dung draft.json | null, "fingerprint_ok": bool | null}``.
    """
    run_dir, package = _run_and_package(request, run_id)
    draft = edits.read_draft(run_dir)
    if draft is None:
        return {"draft": None, "fingerprint_ok": None}
    return {
        "draft": draft.model_dump(mode="json"),
        "fingerprint_ok": draft.edit.package.fingerprint == actors.package_fingerprint(package),
    }


@router.put("/api/runs/{run_id}/edits/draft")
def put_draft(run_id: str, body: DraftBody, request: Request) -> dict:
    """Ghi nháp (thay nháp cũ); ``409`` nếu nháp dựa vào gói khác."""
    run_dir, _ = _run_and_package(request, run_id)
    try:
        draft = edits.write_draft(run_dir, body.edit, base=body.base, name=body.name)
    except edits.EditConflictError as error:
        raise HTTPException(409, str(error)) from None
    except ValueError as error:
        raise HTTPException(400, f"nháp không hợp lệ: {error}") from None
    return {"draft": draft.model_dump(mode="json")}


@router.delete("/api/runs/{run_id}/edits/draft")
def remove_draft(run_id: str, request: Request) -> dict:
    """Xoá nháp; ``{"removed": true}`` nếu đã có nháp."""
    run_dir, _ = _run_and_package(request, run_id)
    return {"removed": edits.delete_draft(run_dir)}


@router.get("/api/runs/{run_id}/edits/{edit_id}")
def get_edit(run_id: str, edit_id: str, request: Request) -> dict:
    """Một phiên bản.

    Returns:
        ``{"meta", "edit", "fingerprint_ok", "missing_tracks"}``; ``missing_tracks`` là track
        của phiên bản mà gói hiện tại không còn (gói đã xuất lại).
    """
    run_dir, package = _run_and_package(request, run_id)
    try:
        meta, edit = edits.load_edit(run_dir, edit_id)
    except edits.EditNotFoundError as error:
        raise HTTPException(404, str(error)) from None
    return {
        "meta": meta.model_dump(mode="json"),
        "edit": edit.model_dump(mode="json"),
        "fingerprint_ok": edit.package.fingerprint == actors.package_fingerprint(package),
        "missing_tracks": actors.missing_tracks(edit, package),
    }


@router.delete("/api/runs/{run_id}/edits/{edit_id}")
def remove_edit(run_id: str, edit_id: str, request: Request) -> dict:
    """Xoá một phiên bản; phiên bản con giữ ``parent`` cũ."""
    run_dir, _ = _run_and_package(request, run_id)
    try:
        edits.delete_edit(run_dir, edit_id)
    except edits.EditNotFoundError as error:
        raise HTTPException(404, str(error)) from None
    return {"removed": edit_id}
