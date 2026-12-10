"""Nhóm chunk: chia đoạn khung của split thành chunk chồng nhau, mỗi chunk một split và một run.

Một lần dựng cảnh dài theo chunk là nhiều run thường trên các split có ``frame_range`` chồng nhau
(ARCHITECTURE mục 2.17). File này lo phần tạo: Studio chọn split gốc, độ dài chunk và độ chồng,
xem trước các đoạn rồi tạo split và run một lần. Gộp kết quả và đo chỗ nối vẫn do
``engine/chunked.py`` (benchmark) và ``scripts/chunk_seam.py``.

File này chứa:
- ``chunk_ranges``: chia một đoạn khung thành các chunk dài ``length`` khung, chồng ``overlap``.
- ``plan_group``: bản xem trước: các chunk, đoạn sở hữu của từng chunk (nửa đoạn chồng mỗi bên,
  như ``chunked.owner_ranges``) và tên split sẽ tạo.
- ``ensure_splits``: tạo split của từng chunk theo cách chia của split gốc (dùng lại split cùng tên
  nếu nó có đúng đoạn khung).
- ``save_group``, ``list_groups``, ``load_group``: ghi và đọc ``chunk_groups/<group_id>.json``.
- ``chunk_sources``: thư mục ``export.ply_world`` của từng chunk khi mọi chunk đã xuất xong;
  chỉ kiểm file, không cần numpy, nên Studio bản nhẹ gọi được (trang Xem 3D,
  ``GET /api/runs/{run_id}/splats``). Phần gộp PLY ở ``sim/chunk_merge.py``.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict

from drive2sim.core import files
from drive2sim.core.schema import Split
from drive2sim.engine import scenes
from drive2sim.engine.chunked import owner_ranges
from drive2sim.engine.scenes import SplitError
from drive2sim.engine.workdir import Workdir, WorkdirError

GROUP_VERSION = "d2s-chunk-group/0.1"
GROUP_DIR = "chunk_groups"
# File mà ``export.ply_world`` của mỗi chunk ghi; đủ cả hai mới gộp được.
PLY_FILE, CAMERAS_FILE = "scene.ply", "cameras.json"
MIN_LENGTH = 8
MAX_CHUNKS = 32


class ChunkError(ValueError):
    """Tham số chia chunk không dùng được; thông báo nói rõ giá trị hợp lệ."""


class Chunk(BaseModel):
    """Một chunk của nhóm.

    Attributes:
        index: Thứ tự, từ 0.
        frame_range: Đoạn khung của chunk trong cảnh, tính cả hai đầu.
        owned: Đoạn chunk giữ lại khi nối (nửa đoạn chồng mỗi bên).
        split_id: Split của chunk.
        run_id: Run của chunk; ``None`` khi mới xem trước.
    """

    model_config = ConfigDict(extra="forbid")

    index: int
    frame_range: tuple[int, int]
    owned: tuple[int, int]
    split_id: str
    run_id: Optional[str] = None


class ChunkGroup(BaseModel):
    """``chunk_groups/<group_id>.json``: các run của một lần dựng cảnh dài theo chunk."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = GROUP_VERSION
    group_id: str
    scene_id: str
    base_split_id: str
    approach_id: Optional[str] = None
    length: int
    overlap: int
    created_utc: Optional[str] = None
    chunks: list[Chunk]


def chunk_ranges(frame_range: tuple[int, int], length: int, overlap: int) -> list[tuple[int, int]]:
    """Chia ``frame_range`` thành các chunk dài ``length`` khung, kề nhau chồng ``overlap`` khung.

    Chunk cuối ngắn hơn ``length``; nếu nó không dài hơn đoạn chồng (gần như nằm trọn trong chunk
    trước) thì gộp vào chunk trước.

    Raises:
        ChunkError: ``length`` quá ngắn, ``overlap`` không nằm trong ``[1, length)``, hoặc ra quá
            nhiều chunk.
    """
    first, last = frame_range
    if length < MIN_LENGTH:
        raise ChunkError(f"độ dài chunk {length} quá ngắn; cần ít nhất {MIN_LENGTH} khung")
    if not 1 <= overlap < length:
        raise ChunkError(f"độ chồng {overlap} phải từ 1 tới {length - 1} khung")
    if last - first + 1 <= length:
        return [(first, last)]
    step = length - overlap
    ranges: list[tuple[int, int]] = []
    start = first
    while True:
        end = min(start + length - 1, last)
        ranges.append((start, end))
        if end == last:
            break
        start += step
    if len(ranges) > 1 and ranges[-1][1] - ranges[-1][0] + 1 <= overlap:
        ranges.pop()
        ranges[-1] = (ranges[-1][0], last)
    if len(ranges) > MAX_CHUNKS:
        raise ChunkError(f"ra {len(ranges)} chunk, quá {MAX_CHUNKS}; tăng độ dài chunk")
    return ranges


def chunk_split_id(base_split_id: str, index: int, frame_range: tuple[int, int]) -> str:
    """Tên split của một chunk, ví dụ ``every8_c2_144_319``."""
    return f"{base_split_id}_c{index + 1}_{frame_range[0]}_{frame_range[1]}"


def plan_group(
    workdir: Workdir, scene_id: str, base_split_id: str, length: int, overlap: int
) -> ChunkGroup:
    """Bản xem trước của nhóm chunk (chưa ghi gì).

    Raises:
        ChunkError: Split gốc không chia theo ``every_nth_frame`` hoặc tham số chia sai.
        WorkdirError: Cảnh hoặc split chưa có.
    """
    base = workdir.load_split(scene_id, base_split_id)
    if not base.strategy.startswith("every_nth_frame:"):
        raise ChunkError(
            f"split {base_split_id} chia kiểu {base.strategy}; chỉ chia chunk được split "
            "every_nth_frame:N"
        )
    ranges = chunk_ranges(tuple(base.frame_range), length, overlap)
    owned = owner_ranges(ranges)
    chunks = [
        Chunk(
            index=i,
            frame_range=r,
            owned=owned[i],
            split_id=chunk_split_id(base_split_id, i, r),
        )
        for i, r in enumerate(ranges)
    ]
    return ChunkGroup(
        group_id=f"{base_split_id}_{length}_{overlap}",
        scene_id=scene_id,
        base_split_id=base_split_id,
        length=length,
        overlap=overlap,
        chunks=chunks,
    )


def ensure_splits(workdir: Workdir, group: ChunkGroup) -> list[Split]:
    """Tạo split của từng chunk theo chiến lược và camera của split gốc.

    Split cùng tên đã có được dùng lại nếu đúng đoạn khung (tạo nhóm lần hai với cùng tham số).

    Raises:
        ChunkError: Split cùng tên đã có nhưng khác đoạn khung.
    """
    base = workdir.load_split(group.scene_id, group.base_split_id)
    out = []
    for chunk in group.chunks:
        path = workdir.split_path(group.scene_id, chunk.split_id)
        if path.is_file():
            existing = workdir.load_split(group.scene_id, chunk.split_id)
            if tuple(existing.frame_range) != tuple(chunk.frame_range):
                raise ChunkError(f"split {chunk.split_id} đã có với đoạn khung khác; xoá nó trước")
            out.append(existing)
            continue
        try:
            out.append(
                scenes.create_split(
                    workdir,
                    group.scene_id,
                    base.strategy,
                    cameras=base.cameras,
                    frame_range=tuple(chunk.frame_range),
                    split_id=chunk.split_id,
                    test_only_cameras=base.test_only_cameras or None,
                )
            )
        except SplitError as error:
            raise ChunkError(str(error)) from None
    return out


def _group_path(workdir: Workdir, group_id: str) -> Path:
    return workdir.root / GROUP_DIR / f"{group_id}.json"


def save_group(workdir: Workdir, group: ChunkGroup) -> ChunkGroup:
    """Ghi nhóm; ``group_id`` trùng nhóm cũ thì thêm số đếm để không ghi đè."""
    if group.created_utc is None:
        group.created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    base_id, n = group.group_id, 2
    while _group_path(workdir, group.group_id).exists():
        group.group_id = f"{base_id}_{n}"
        n += 1
    path = _group_path(workdir, group.group_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    files.dump(group, path)
    return group


def load_group(workdir: Workdir, group_id: str) -> ChunkGroup:
    """Đọc một nhóm.

    Raises:
        FileNotFoundError: Không có nhóm này.
    """
    path = _group_path(workdir, group_id)
    if not path.is_file():
        raise FileNotFoundError(f"không có nhóm chunk {group_id}")
    return files.load(path, ChunkGroup)


def list_groups(workdir: Workdir, scene_id: Optional[str] = None) -> list[ChunkGroup]:
    """Các nhóm chunk, mới nhất trước; bỏ file hỏng."""
    folder = workdir.root / GROUP_DIR
    groups = []
    for path in folder.glob("*.json") if folder.is_dir() else []:
        try:
            group = files.load(path, ChunkGroup)
        except (OSError, ValueError):
            continue
        if scene_id is None or group.scene_id == scene_id:
            groups.append(group)
    return sorted(groups, key=lambda g: g.created_utc or "", reverse=True)


def chunk_sources(workdir: Workdir, group: ChunkGroup) -> Optional[list[Path]]:
    """Liệt kê thư mục ``export.ply_world`` của từng chunk trong nhóm.

    Dùng để biết nhóm đã gộp được chưa (Studio hiện nút xem cảnh gộp) và để ``merge_group`` lấy
    file. Chỉ kiểm file có mặt nên không cần numpy.

    Args:
        workdir: Thư mục làm việc.
        group: Nhóm chunk.

    Returns:
        Danh sách thư mục theo thứ tự chunk, hoặc ``None`` nếu một chunk chưa có run, chưa xuất
        xong (thiếu ``done``, ``scene.ply`` hoặc ``cameras.json``), hoặc nhóm chỉ có một chunk.
    """
    folders = []
    for chunk in group.chunks:
        try:
            run_dir = workdir.find_run(chunk.run_id or "")
        except WorkdirError:
            return None
        folder = run_dir / "d2s" / "stages" / "export.ply_world"
        if not all((folder / name).is_file() for name in ("done", PLY_FILE, CAMERAS_FILE)):
            return None
        folders.append(folder)
    return folders if len(folders) > 1 else None
