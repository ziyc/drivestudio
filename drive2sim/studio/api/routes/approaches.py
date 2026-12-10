"""Route của nhóm approach: ``/api/approaches/...`` (CONTRACTS mục 11.1; SPEC mục 5 bước 4).

File này chứa:
- ``PlanBody``: thân yêu cầu chung của ``check`` và của ``POST /api/runs``.
- ``plan_from_body``: đọc cảnh, split, approach và lựa chọn rồi gọi ``resolve``, giống
  ``resolve_from_args`` của CLI.
- ``GET /api/approaches``, ``GET /api/approaches/{approach_id}``: đọc file approach.
- ``POST /api/approaches/{approach_id}/check``: kiểm tra trước khi chạy, như ``d2s approach
  check``: trả danh sách stage, stage nào dùng lại cache, và các lựa chọn bị khoá theo từng mục cấu
  hình để giao diện làm mờ kèm lý do.
"""

from typing import Any, Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from drive2sim.core.schema import Approach, OptionValue, Split
from drive2sim.engine.approaches import list_approach_ids, load_approach, require_enabled
from drive2sim.engine.environment import environment_check
from drive2sim.engine.registry import produces_artifact
from drive2sim.engine.resolve import (
    Plan,
    blocked_choices,
    camera_support,
    option_reference,
    resolve,
)
from drive2sim.engine.run import preview_reuse
from drive2sim.engine.stage import Scene
from drive2sim.ingest import ego_masks
from drive2sim.studio.api.state import StudioState, state_of

router = APIRouter(prefix="/api/approaches", tags=["approaches"])


class PlanBody(BaseModel):
    """Lựa chọn của người dùng cho một lần chạy; cùng ý nghĩa với tuỳ chọn của ``d2s run start``.

    Attributes:
        scene_id: Cảnh.
        split_id: Split.
        preset: Preset, nếu có.
        options: Tên mục → lựa chọn, như ``--set <mục>=<giá trị>``.
        stage_params: ``stage_id`` → tham số, như ``--set <stage_id>.<tham số>=<giá trị>``.
        quick: Chạy thử nhanh, như ``--quick``.
    """

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    split_id: str
    preset: Optional[str] = None
    options: dict[str, OptionValue] = {}
    stage_params: dict[str, dict[str, Any]] = {}
    quick: bool = False


def plan_from_body(
    state: StudioState, approach_id: str, body: PlanBody
) -> tuple[Scene, Split, Plan]:
    """Đọc cảnh, split, approach rồi quyết định danh sách stage.

    Args:
        state: Trạng thái của Studio.
        approach_id: Approach.
        body: Lựa chọn của người dùng.

    Returns:
        Bộ ``(cảnh, split, plan)``.

    Raises:
        WorkdirError: Nếu cảnh, split hoặc approach không có.
        ResolveError: Nếu preset, mục cấu hình, giá trị hoặc tham số sai.
        BlockedError: Nếu dữ liệu hoặc tổ hợp lựa chọn không cho chạy.
    """
    scene = state.workdir.load_scene(body.scene_id)
    split = state.workdir.load_split(body.scene_id, body.split_id)
    plan = resolve(
        load_approach(approach_id),
        scene.manifest,
        split,
        preset=body.preset,
        option_values=body.options,
        stage_params=body.stage_params,
        registry=state.registry,
        quick=body.quick,
    )
    return scene, split, plan


def _approach_json(approach: Approach) -> dict:
    """Nội dung file approach, cộng ``camera_support``.

    ``camera_support`` là loại camera của approach, của cấu hình mặc định và của từng preset
    (``resolve.camera_support``).
    """
    return {**approach.model_dump(mode="json"), "camera_support": camera_support(approach)}


@router.get("")
def list_approaches() -> dict:
    """Liệt kê các approach có sẵn.

    Returns:
        ``{"items": [approach, ...], "total": n}``.
    """
    items = [_approach_json(load_approach(a)) for a in list_approach_ids()]
    return {"items": items, "total": len(items)}


@router.get("/{approach_id}")
def get_approach(approach_id: str) -> dict:
    """Trả về nội dung file approach: mục cấu hình, preset, ràng buộc, stage.

    Approach bị tắt (``disabled``) trả ``400``: Studio chỉ đọc chi tiết approach ở trang Chạy mới.
    """
    approach = load_approach(approach_id)
    require_enabled(approach)
    return _approach_json(approach)


@router.get("/{approach_id}/environment")
def environment(approach_id: str, request: Request, stages: Optional[str] = None) -> dict:
    """Máy chạy Studio có đúng môi trường Python mà approach cần để chạy trên máy này không.

    Args:
        approach_id: Approach cần kiểm.
        request: Request, để lấy thư mục làm việc (chỗ tìm file SMPL).
        stages: Stage của run đã giải theo cảnh, split và cấu hình (``stages`` của
            ``POST .../check``), cách nhau bởi dấu phẩy. Có thì file SMPL chỉ cần khi trong đó
            có stage làm ra SMPL, như lúc tạo run; không có thì xét mọi stage approach có thể
            chạy và thiếu SMPL chỉ là ``warn`` (``auto`` bỏ bước SMPL khi split không có người).

    Returns:
        Bảng kiểm tra theo ``environment_check``: ``ok``, ``warn`` (khác phiên bản, kết quả có
        thể lệch; hoặc SMPL có thể cần), ``missing`` (thiếu, run sẽ lỗi), kèm lệnh cài.
    """
    approach = load_approach(approach_id)
    require_enabled(approach)  # bị tắt: không mời cài môi trường riêng của nó
    chosen = [s for s in (stages or "").split(",") if s]
    possible = chosen or _possible_stages(approach)
    return environment_check(
        approach.codebase,
        needs_smpl=produces_artifact(possible, "smpl"),
        workdir_root=state_of(request).workdir.root,
        smpl_optional=not chosen,
        needs_nurec_full="train.nurec_full" in possible,
    )


@router.post("/{approach_id}/check")
def check(approach_id: str, body: PlanBody, request: Request) -> dict:
    """Kiểm tra một approach chạy được trên cảnh và split không, không chạy gì.

    Returns:
        ``{"approach_id", "preset", "quick", "options", "lidar_usage", "stages": [{"stage_id",
        "params", "cache_hit"}], "blocked_choices": {mục: [{"choice", "message"}]},
        "data_warnings": [câu cảnh báo không khoá, ví dụ camera chưa xử lý mask thân xe]}``. Khi bị
        khoá thì trả lỗi ``422`` với các lý do (CONTRACTS mục 11.3).
    """
    state = state_of(request)
    scene, split, plan = plan_from_body(state, approach_id, body)
    reused = preview_reuse(plan, scene, split, state.workdir, state.registry)
    blocked = blocked_choices(
        load_approach(approach_id), scene.manifest, state.registry, split.cameras, split
    )
    return {
        "approach_id": plan.approach_id,
        "preset": plan.preset,
        "quick": plan.quick,
        "options": plan.options,
        "lidar_usage": plan.lidar_usage,
        "stages": [
            {"stage_id": stage.stage_id, "params": stage.params, "cache_hit": hit}
            for stage, hit in zip(plan.stages, reused)
        ],
        "blocked_choices": {
            option: [{"choice": r.choice, "message": r.message} for r in reasons]
            for option, reasons in blocked.items()
        },
        "data_warnings": [
            w for w in (ego_masks.pending_warning(scene.root, scene.manifest, split.cameras),) if w
        ],
    }


def _possible_stages(approach: Approach) -> list[str]:
    """Mọi stage approach có thể chạy: stage cố định và mọi lựa chọn của mục chọn stage."""
    stages = []
    for entry in approach.stages:
        name = option_reference(entry.stage)
        if name is None:
            stages.append(entry.stage)
        else:
            stages.extend(str(choice) for choice in approach.options[name].choices)
    return stages
