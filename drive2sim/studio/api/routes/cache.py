"""Route quản lý cache: ``/api/cache`` (như ``d2s cache list`` và ``d2s cache gc``).

File này chứa:
- ``GET /api/cache``: các kết quả trong ``cache/`` kèm dung lượng và run nào còn dùng. Kết quả
  được giữ trong bộ nhớ ngắn hạn (``CACHE_TTL_S`` giây) để tránh duyệt lại toàn bộ cây file trên
  ổ cứng lớn mỗi khi có sự kiện SSE; truyền ``refresh=1`` hoặc dọn cache sẽ tính lại ngay.
- ``POST /api/cache/gc``: xoá kết quả không run nào dùng và thư mục ``.partial`` bỏ dở;
  ``dry_run`` để xem trước.
- ``invalidate_cache_listing``: xoá bộ nhớ đệm liệt kê cache của một thư mục làm việc khi run
  hoặc thao tác dọn vừa thay đổi dữ liệu trên đĩa.
"""

import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from drive2sim.engine.housekeeping import cache_entries, gc_cache
from drive2sim.studio.api.state import state_of

router = APIRouter(prefix="/api/cache", tags=["cache"])

CACHE_TTL_S = 20.0
_cache_lock = threading.Lock()
_cache_snapshot: dict[tuple[str, Optional[str]], tuple[float, dict]] = {}


def invalidate_cache_listing(workdir_root: Optional[Path] = None) -> None:
    """Xoá bộ nhớ đệm liệt kê ``/api/cache`` để lần đọc sau tính lại từ đĩa.

    Args:
        workdir_root: Nếu truyền, chỉ xoá mục thuộc thư mục làm việc đó; ``None`` thì xoá hết.
    """
    with _cache_lock:
        if workdir_root is None:
            _cache_snapshot.clear()
            return
        prefix = str(Path(workdir_root).resolve())
        for key in [k for k in _cache_snapshot if k[0] == prefix]:
            _cache_snapshot.pop(key, None)


class GcBody(BaseModel):
    """Thân của ``POST /api/cache/gc``.

    Attributes:
        scene_id: Chỉ dọn cache của cảnh này.
        dry_run: ``True`` thì chỉ trả về danh sách sẽ xoá.
    """

    model_config = ConfigDict(extra="forbid")

    scene_id: Optional[str] = None
    dry_run: bool = False


@router.get("")
def list_cache(request: Request, scene_id: Optional[str] = None, refresh: bool = False) -> dict:
    """Liệt kê cache (có đệm ngắn hạn để tránh quét đĩa lặp lại trên ổ lưu trữ lớn).

    Args:
        request: Request đang xử lý.
        scene_id: Lọc theo một cảnh, nếu có.
        refresh: ``True`` để bỏ qua bộ nhớ đệm và tính lại dung lượng trực tiếp từ đĩa.

    Returns:
        ``{"items": [{"cache_key", "scene_id", "stage_id", "size_bytes", "partial", "stale",
        "used_by"}], "total": n, "size_bytes": tổng}``.
    """
    workdir = state_of(request).workdir
    key = (str(workdir.root.resolve()), scene_id)
    now = time.monotonic()
    if not refresh:
        with _cache_lock:
            cached = _cache_snapshot.get(key)
            if cached is not None and now - cached[0] < CACHE_TTL_S:
                return cached[1]
    items = [asdict(e) for e in cache_entries(workdir, scene_id)]
    payload = {
        "items": items,
        "total": len(items),
        "size_bytes": sum(i["size_bytes"] for i in items),
    }
    with _cache_lock:
        _cache_snapshot[key] = (time.monotonic(), payload)
    return payload


@router.post("/gc")
def collect(body: GcBody, request: Request) -> dict:
    """Dọn cache.

    Returns:
        ``{"removed": [...], "freed_bytes": n, "dry_run": bool}``.
    """
    workdir = state_of(request).workdir
    removed = [asdict(e) for e in gc_cache(workdir, body.scene_id, body.dry_run)]
    if not body.dry_run:
        invalidate_cache_listing(workdir.root)
    return {
        "removed": removed,
        "freed_bytes": sum(e["size_bytes"] for e in removed),
        "dry_run": body.dry_run,
    }
