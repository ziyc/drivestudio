"""Route nhận dạng và ingest dữ liệu gốc: ``/api/sources/...``, ``/api/jobs/...``.

Cùng ý nghĩa với ``d2s source inspect`` và ``d2s scene ingest`` (CONTRACTS mục 11.1). Đường dẫn
là đường dẫn trên máy chạy Studio; Studio chỉ nghe ở ``127.0.0.1`` nên đó cũng là máy người dùng.

File này chứa:
- ``GET /api/sources/browse``: duyệt thư mục trên máy chạy Studio (dự phòng khi máy không có giao
  diện đồ hoạ cho ``/api/pick-folder``).
- ``POST /api/sources/inspect``: xem thư mục có dataset gì, phiên bản, chuỗi nào.
- ``POST /api/sources/ingest``: chọn chuỗi (lỗi chọn trả ``400`` ngay), rồi ingest nền; trả
  ``202`` kèm việc.
- ``GET /api/jobs``, ``GET /api/jobs/{job_id}``: trạng thái các việc nền (ingest, Kaggle).
- ``GET /api/sources/uploads``, ``POST /api/sources/uploads``,
  ``POST /api/sources/uploads/{name}/chunk``, ``DELETE /api/sources/uploads/{name}``: tải dữ liệu
  gốc từ máy người dùng lên ``uploads/<tên>/`` qua trình duyệt (``studio/api/uploads.py``).
"""

import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from drive2sim.core import identifiers
from drive2sim.ingest.checklist import CHECKLIST_ROLES
from drive2sim.ingest.detect import SourceReport, inspect_source
from drive2sim.ingest.dispatch import converter_options, custom_options, plan_ingest, run_ingest
from drive2sim.ingest.drivestudio import default_scene_id
from drive2sim.ingest.reports import scene_reports
from drive2sim.studio.api import uploads
from drive2sim.studio.api.state import state_of

router = APIRouter(tags=["sources"])
BROWSE_LIMIT = 500


def _browse_shortcuts(workdir_root: Path) -> list[dict[str, str]]:
    """Danh sách lối tắt thư mục có thật trên máy chạy Studio để nhảy nhanh khi duyệt."""
    candidates = [
        ("workdir", workdir_root),
        ("~", Path.home()),
        ("/data", Path("/data")),
        ("/mnt", Path("/mnt")),
        ("/media", Path("/media")),
        ("/", Path("/")),
    ]
    seen: set[str] = set()
    shortcuts: list[dict[str, str]] = []
    for label, candidate in candidates:
        try:
            if not candidate.is_dir():
                continue
            resolved = str(candidate.resolve())
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        shortcuts.append({"label": label, "path": resolved})
    return shortcuts


def _browse_directory(
    raw_path: Optional[str],
    workdir_root: Path,
    show_hidden: bool = False,
    include_files: bool = False,
) -> dict:
    """Đọc danh sách thư mục con (và file khi yêu cầu) trên máy chạy Studio.

    Args:
        raw_path: Đường dẫn cần duyệt; bỏ trống thì mở thư mục làm việc (hoặc ``~``).
        workdir_root: Thư mục làm việc hiện tại của Studio.
        show_hidden: ``True`` để hiện cả mục bắt đầu bằng dấu chấm.
        include_files: ``True`` để trả thêm danh sách file thường trong ``files`` (dùng khi người
            dùng chọn bổ sung file calib, pose, box 3D, timestamps...).

    Returns:
        Dict gồm ``path``, ``parent``, ``dirs`` (``[{"name", "path"}]``), ``files``,
        ``truncated``, ``shortcuts``.

    Raises:
        FileNotFoundError: Nếu đường dẫn không tồn tại hoặc không phải thư mục.
        PermissionError: Nếu tiến trình Studio không có quyền đọc thư mục đó.
    """
    target = Path(raw_path).expanduser() if raw_path and raw_path.strip() else workdir_root
    if target.is_file():
        target = target.parent
    if not target.is_dir():
        raise FileNotFoundError(f"không tìm thấy thư mục: {target}")
    resolved = target.resolve()
    parent = str(resolved.parent) if resolved.parent != resolved else None
    found_dirs: list[tuple[str, str]] = []
    found_files: list[tuple[str, str]] = []
    with os.scandir(resolved) as entries:
        for entry in entries:
            if not show_hidden and entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    found_dirs.append((entry.name, entry.path))
                elif include_files and entry.is_file():
                    found_files.append((entry.name, entry.path))
            except OSError:
                continue
    found_dirs.sort(key=lambda item: item[0].lower())
    found_files.sort(key=lambda item: item[0].lower())
    truncated = len(found_dirs) > BROWSE_LIMIT or len(found_files) > BROWSE_LIMIT
    dirs = [{"name": name, "path": full} for name, full in found_dirs[:BROWSE_LIMIT]]
    files_list = [{"name": name, "path": full} for name, full in found_files[:BROWSE_LIMIT]]
    return {
        "path": str(resolved),
        "parent": parent,
        "dirs": dirs,
        "files": files_list,
        "truncated": truncated,
        "shortcuts": _browse_shortcuts(workdir_root),
    }


@router.get("/api/sources/browse")
async def browse(
    request: Request,
    path: Optional[str] = None,
    show_hidden: bool = False,
    include_files: bool = False,
) -> dict:
    """Duyệt thư mục trên máy chạy Studio khi không mở được hộp thoại hệ điều hành.

    Args:
        request: Request đang xử lý.
        path: Đường dẫn thư mục cần xem; bỏ trống thì mở thư mục làm việc.
        show_hidden: ``True`` để hiện thư mục/file ẩn bắt đầu bằng dấu chấm.
        include_files: ``True`` để liệt kê thêm file thường trong thư mục.

    Returns:
        ``{"path", "parent", "dirs", "files", "truncated", "shortcuts"}``.
    """
    workdir_root = state_of(request).workdir.root
    try:
        return await run_in_threadpool(
            _browse_directory, path, workdir_root, show_hidden, include_files
        )
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from None
    except PermissionError:
        raise HTTPException(403, f"không có quyền đọc thư mục: {path}") from None


class InspectBody(BaseModel):
    """Thân của ``POST /api/sources/inspect``.

    Attributes:
        path: Thư mục dữ liệu gốc trên máy chạy Studio.
        calib: PHENIKAA: thư mục calib khi nó không nằm cạnh các chuỗi (như ``--calib``).
        role_overrides: Ánh xạ ``vai_trò → đường_dẫn`` cho các file/thư mục người dùng chọn bổ
            sung để hệ thống đọc lại và kiểm định.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    calib: Optional[str] = None
    role_overrides: Optional[dict[str, str]] = None

    @field_validator("role_overrides")
    @classmethod
    def _known_roles(cls, value: Optional[dict[str, str]]) -> Optional[dict[str, str]]:
        """Từ chối vai trò lạ thay vì âm thầm bỏ qua (bảng kiểm chỉ có ``CHECKLIST_ROLES``)."""
        unknown = sorted(set(value or {}) - set(CHECKLIST_ROLES))
        if unknown:
            raise ValueError(
                f"vai trò không hỗ trợ: {', '.join(unknown)}; "
                f"chỉ nhận: {', '.join(CHECKLIST_ROLES)}"
            )
        return value


class IngestBody(InspectBody):
    """Thân của ``POST /api/sources/ingest``; cùng ý nghĩa với ``d2s scene ingest``.

    Attributes:
        source_type: Dataset; bỏ trống thì tự nhận dạng.
        version: Phiên bản hoặc split; bỏ trống khi chỉ có một.
        sequence: Chuỗi; bỏ trống khi chỉ có một.
        scene_id: Định danh cảnh; bỏ trống thì đặt ``<dataset>_<chuỗi>``.
        interpolate_n: nuScenes: số khung nội suy giữa hai keyframe.
        cameras: KITTI-360, PHENIKAA: camera cần ghi; bỏ trống là mặc định của converter.
        start_frame: KITTI-360: số hiệu khung gốc nhỏ nhất được xét.
        num_frames: KITTI-360: số khung tối đa; bỏ trống là cả đoạn liền nhau dài nhất.
    """

    source_type: Optional[str] = None
    version: Optional[str] = None
    sequence: Optional[str] = None
    scene_id: Optional[str] = None
    interpolate_n: int = Field(4, ge=0)
    cameras: Optional[list[str]] = None
    start_frame: int = Field(0, ge=0)
    num_frames: Optional[int] = Field(None, ge=1)
    extrinsics_direction: Optional[str] = None
    coordinate_convention: Optional[str] = None
    camera_model: Optional[str] = None


def _inspect(
    path: str,
    calib: Optional[str] = None,
    role_overrides: Optional[dict[str, str]] = None,
) -> SourceReport:
    """Nhận dạng thư mục; thư mục không có thì trả ``404``."""
    try:
        return inspect_source(
            Path(path).expanduser(),
            Path(calib).expanduser() if calib else None,
            role_overrides=role_overrides,
        )
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from None


@router.post("/api/sources/inspect")
def inspect(body: InspectBody) -> dict:
    """Xem thư mục dữ liệu gốc có gì.

    Returns:
        Kết quả nhận dạng: ``dataset``, ``versions``, ``cameras``, ``ingest_supported``,
        ``notes``, ``inventory``, ``probe`` (kèm ``checklist`` 12 vai trò)...
    """
    return _inspect(body.path, body.calib, body.role_overrides).to_dict()


class SlamBody(InspectBody):
    """Tham số ước lượng pose nguồn trước ingest.

    Attributes:
        camera: Camera tham chiếu; mặc định camera đầu tiên.
        camera_height: Chiều cao camera đã đo, mét; bỏ trống giữ scale SfM.
    """

    camera: Optional[str] = None
    camera_height: Optional[float] = Field(None, ge=0.2, le=6.0)


@router.post("/api/sources/slam", status_code=202)
def slam(body: SlamBody, request: Request) -> dict:
    """Xếp việc COLMAP CPU, trả đường dẫn pose qua result của việc nền.

    Returns:
        Việc nền có target riêng theo đường dẫn nguồn.
    """
    import uuid

    from drive2sim.slam import SlamParams
    from drive2sim.slam.runner import run_slam

    state = state_of(request)
    raw = Path(body.path).expanduser().resolve()
    if not raw.is_dir():
        raise HTTPException(404, f"không tìm thấy thư mục: {raw}")
    output = state.workdir.root / "uploads" / f"slam-{uuid.uuid4().hex}"

    def work() -> str:
        result = run_slam(
            raw,
            output,
            body.camera,
            params=SlamParams(
                scale="camera_height" if body.camera_height else "none",
                camera_height=body.camera_height,
            ),
            role_overrides=body.role_overrides,
            progress=state.jobs.report,
        )
        return str(result["poses_file"])

    try:
        return state.jobs.submit(
            "slam", f"COLMAP {raw.name}", work, target=str(raw), exclusive=True
        )
    except ValueError as error:
        raise HTTPException(409, str(error)) from None


@router.post("/api/sources/ingest", status_code=202)
def ingest(body: IngestBody, request: Request) -> dict:
    """Kiểm tra tên cảnh trước khi xếp việc ingest vào hàng đợi.

    Tên đã tồn tại hoặc đang được một việc ingest giữ trả 409 ngay, nên người dùng có thể
    sửa tên trong hộp thoại rồi gửi lại. Việc thất bại không tiếp tục giữ tên cảnh.

    Returns:
        Việc vừa xếp hàng: ``{"job_id", "status": "queued", "label", ...}``.
    """
    state = state_of(request)
    raw_dir = Path(body.path).expanduser()
    c_opts = custom_options(
        body.extrinsics_direction,
        body.coordinate_convention,
        body.camera_model,
        role_overrides=body.role_overrides,
    )
    target = plan_ingest(
        _inspect(body.path, body.calib, body.role_overrides),
        body.source_type,
        body.version,
        body.sequence,
        interpolate_n=body.interpolate_n,
        custom_opts=c_opts,
    )

    scene_id = body.scene_id or default_scene_id(target.dataset, target.sequence)
    identifiers.check_scene_id(scene_id)
    scene_dir = state.workdir.scene_dir(scene_id)
    if scene_dir.exists() or scene_dir.is_symlink():
        raise HTTPException(409, f"cảnh {scene_id} đã có; đặt tên cảnh khác để nạp")

    kitti360_options, phenikaa_options = converter_options(
        target.dataset,
        body.cameras,
        Path(body.calib).expanduser() if body.calib else None,
        body.start_frame,
        body.num_frames,
    )

    def work() -> str:
        scene_dir = run_ingest(
            raw_dir,
            state.workdir,
            target,
            scene_id=scene_id,
            interpolate_n=body.interpolate_n,
            kitti360_options=kitti360_options,
            phenikaa_options=phenikaa_options,
            custom_opts=c_opts,
        )
        # Sơ đồ camera, ảnh chồng LiDAR; lỗi không làm hỏng cảnh vừa ingest (trang cảnh có nút
        # tạo lại).
        scene_reports(scene_dir)
        return scene_dir.name

    try:
        return state.jobs.submit(
            "ingest",
            f"{target.dataset} {target.sequence}",
            work,
            target=f"scene:{scene_id}",
            exclusive=True,
        )
    except ValueError as error:
        raise HTTPException(409, str(error)) from None


@router.get("/api/jobs")
def list_jobs(request: Request) -> dict:
    """Liệt kê các việc nền từ lúc mở Studio, mới nhất trước."""
    items = state_of(request).jobs.list()
    return {"items": items, "total": len(items)}


@router.get("/api/jobs/{job_id}")
def get_job(job_id: str, request: Request) -> dict:
    """Trạng thái một việc nền.

    Trạng thái là ``queued``, ``running``, ``succeeded`` (``result`` là ``scene_id`` hoặc
    ``run_id`` liên quan) hoặc ``failed`` (kèm ``error``).
    """
    job = state_of(request).jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"không có việc {job_id}")
    return job


@router.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request) -> dict:
    """Huỷ việc tải từ Drive đang chờ hoặc đang chạy; phần đã tải giữ lại để tải tiếp.

    Returns:
        Trạng thái việc (``cancelled`` ngay nếu còn chờ; đang chạy thì thành ``cancelled`` sau
        vài giây). Không có việc trả ``404``, loại việc không huỷ được trả ``400``.
    """
    try:
        return state_of(request).jobs.cancel(job_id)
    except KeyError:
        raise HTTPException(404, f"không có việc {job_id}") from None


@router.post("/api/jobs/{job_id}/retry", status_code=202)
def retry_job(job_id: str, request: Request) -> dict:
    """Tải tiếp việc tải từ Drive đã huỷ hoặc lỗi (một việc mới, đi tiếp từ phần đã có).

    Returns:
        Việc mới (hoặc việc đang chạy cho cùng thư mục). Không có việc trả ``404``.
    """
    try:
        return state_of(request).jobs.retry(job_id)
    except KeyError:
        raise HTTPException(404, f"không có việc {job_id}") from None


class UploadFile(BaseModel):
    """Một file trong lần tải: đường dẫn tương đối trong thư mục người dùng chọn và kích thước.

    Attributes:
        path: Đường dẫn tương đối, dấu ``/``.
        size: Số byte.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=1024)
    size: int = Field(ge=0)


class UploadPlanBody(BaseModel):
    """Thân của ``POST /api/sources/uploads``.

    Attributes:
        name: Tên lần tải, thành thư mục ``uploads/<tên>/``.
        files: Các file sẽ gửi.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=uploads.NAME_PATTERN)
    files: list[UploadFile] = Field(min_length=1, max_length=50000)


@router.get("/api/sources/uploads")
def list_uploads(request: Request) -> dict:
    """Các thư mục đã tải lên.

    Returns:
        ``{"items": [{"name", "path", "path_abs", "files", "size_bytes", "partial",
        "partial_bytes", "modified", "used_by"}], "total"}`` (``uploads.list_uploads``).
    """
    items = uploads.list_uploads(state_of(request).workdir)
    return {"items": items, "total": len(items)}


@router.post("/api/sources/uploads")
def plan_upload(body: UploadPlanBody, request: Request) -> dict:
    """Lập kế hoạch tải: file đã có bỏ qua, file dở tải tiếp từ ``offset``.

    Returns:
        Kết quả ``uploads.plan_upload``; tên, đường dẫn sai hoặc hết chỗ trả ``400``.
    """
    files = [f.model_dump() for f in body.files]
    return uploads.plan_upload(state_of(request).workdir, body.name, files)


@router.post("/api/sources/uploads/{name}/chunk")
async def upload_chunk(name: str, path: str, offset: int, total: int, request: Request) -> dict:
    """Ghi một khối (thân là byte thô) vào file ``path`` của lần tải ``name``.

    Returns:
        ``{"path", "offset", "done"}``; khối không nối tiếp phần đã có trả ``409`` (trình duyệt
        gọi lại ``POST /api/sources/uploads`` để biết vị trí rồi gửi tiếp).
    """
    data = await request.body()
    workdir = state_of(request).workdir
    try:
        return await run_in_threadpool(
            uploads.write_chunk, workdir, name, path, offset, total, data
        )
    except uploads.UploadOffsetError as error:
        raise HTTPException(409, str(error)) from None


@router.delete("/api/sources/uploads/{name}")
def delete_upload(name: str, request: Request) -> dict:
    """Xoá thư mục ``uploads/<tên>/``.

    Việc tải từ Drive đang ghi vào thư mục này bị huỷ và chờ dừng trước; giao diện dừng việc tải
    từ trình duyệt trước, và cảnh báo khi có cảnh đọc dữ liệu gốc từ đây.

    Returns:
        ``{"removed": [...]}``; việc tải không dừng kịp trả ``409``.
    """
    state = state_of(request)
    active = [job["job_id"] for job in state.jobs.active_for(name)]
    for job_id in active:
        state.jobs.cancel(job_id)
    if active and not state.jobs.wait_stopped(active):
        raise HTTPException(409, "việc tải từ Drive chưa dừng kịp; thử xoá lại sau ít giây")
    return uploads.delete_upload(state.workdir, name)
