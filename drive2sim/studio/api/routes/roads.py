"""Đọc lớp đường có cache cho sơ đồ BEV ở trang Cảnh.

``get_road`` trả ``road.json`` mới nhất đã hoàn tất hoặc null khi chưa dựng đường.
Không chạy stage trong request đọc. Xem CONTRACTS mục 11 và ROAD_DATA.md.
"""

from typing import Optional

from fastapi import APIRouter, Request

from drive2sim.road.store import find_road, load_road
from drive2sim.studio.api.state import state_of

router = APIRouter(prefix="/api/scenes", tags=["scenes"])


@router.get("/{scene_id}/road")
def get_road(scene_id: str, request: Request) -> Optional[dict]:
    """Trả lớp đường của cảnh hiện có, kèm nguồn và số đo chất lượng.

    Args:
        scene_id: Định danh cảnh trong workdir.
        request: Request chứa StudioState.

    Returns:
        Nội dung RoadFile hoặc null nếu cảnh chưa có road artifact.
    """
    workdir = state_of(request).workdir
    workdir.load_scene(scene_id)
    path = find_road(workdir.root, scene_id)
    return load_road(path).model_dump(mode="json") if path else None
