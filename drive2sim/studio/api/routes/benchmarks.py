"""Route benchmark: ``/api/benchmarks`` (CONTRACTS mục 11.1; benchmark ở CONTRACTS mục 6.5).

File này chứa:
- ``GET /api/benchmarks``: liệt kê các file định nghĩa ``benchmarks/<tên>.yaml`` trong thư mục
  làm việc.
- ``GET /api/benchmarks/{name}``: đọc file định nghĩa đó và trả ``d2s-benchresult`` do
  ``drive2sim.engine.benchmark.run_benchmark`` dựng, giống ``d2s benchmark`` nhưng không ghi file.
- ``POST /api/benchmarks/{name}/entries``: ghi một nhóm run vào file định nghĩa (tạo file nếu
  chưa có; nhóm cùng track, ô, cảnh, split thì thay), cho nút "Lưu thành benchmark" của trang So
  sánh (``drive2sim.engine.benchmark.save_entry``).
- ``POST /api/benchmarks/{name}/studies``: ghi một study scalability, sensitivity vào file định
  nghĩa (study cùng tên thì thay), cho nút "Lưu thành study" (``save_study``).

Không chạy GPU: chỉ đọc file kết quả của các run, và ghi file định nghĩa khi lưu một nhóm. Kết
quả tính lại mỗi lần gọi, nên run mới xong hiện ngay trong lần mở sau.
"""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from drive2sim.core import files
from drive2sim.core.schema import BenchmarkEntry, BenchmarkFile, BenchmarkStudy
from drive2sim.engine.benchmark import BENCHMARK_NAME_RE, run_benchmark, save_entry, save_study
from drive2sim.studio.api.state import state_of

router = APIRouter(prefix="/api/benchmarks", tags=["benchmarks"])

NAME_RE = BENCHMARK_NAME_RE


@router.get("")
def list_benchmarks(request: Request) -> dict:
    """Liệt kê file định nghĩa benchmark trong ``benchmarks/``.

    Args:
        request: Request đang xử lý.

    Returns:
        ``{"items": [{"name": ...}], "total": n}``, sắp theo tên; rỗng khi chưa có thư mục.
    """
    directory = state_of(request).workdir.benchmarks_dir
    names = sorted(path.stem for path in directory.glob("*.yaml")) if directory.is_dir() else []
    return {"items": [{"name": name} for name in names], "total": len(names)}


@router.get("/{name}")
def get_benchmark(name: str, request: Request, strict: bool = False) -> dict:
    """Dựng kết quả của một file định nghĩa benchmark.

    Mặc định (``strict=false``) bỏ qua các run chưa có trên máy và ghi cảnh báo vào từng nhóm,
    study, chunked để Studio vẫn hiển thị phần có dữ liệu thay vì báo lỗi 400. Đặt ``strict=true``
    để từ chối bằng ``400`` khi thiếu run.

    Args:
        name: Tên file không có đuôi ``.yaml``.
        request: Request đang xử lý.
        strict: ``True`` thì báo ``400`` khi có run tham chiếu không tồn tại trên máy.

    Returns:
        ``d2s-benchresult`` dạng JSON (CONTRACTS mục 6.5).

    Raises:
        HTTPException: ``400`` nếu tên có ký tự lạ, file sai schema, hoặc ``strict=true`` mà có
            run không hợp lệ; ``404`` nếu không có file.
    """
    if not NAME_RE.match(name):
        raise HTTPException(status_code=400, detail=f"tên benchmark không hợp lệ: {name!r}")
    workdir = state_of(request).workdir
    path: Path = workdir.benchmarks_dir / f"{name}.yaml"
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"không có benchmark {name!r}")
    try:
        result = run_benchmark(workdir, path, allow_missing=not strict)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    return result.model_dump(mode="json")


@router.post("/{name}/entries")
def post_entry(name: str, entry: BenchmarkEntry, request: Request) -> dict:
    """Ghi một nhóm run vào ``benchmarks/<name>.yaml``.

    Args:
        name: Tên file không có đuôi ``.yaml``; chưa có thì tạo.
        entry: Nhóm cần lưu (cùng schema với một mục ``entries`` của file định nghĩa).
        request: Request đang xử lý.

    Returns:
        ``{"name", "path", "replaced", "entries"}``: ``replaced`` là ``True`` khi đã thay nhóm cùng
        track, ô, cảnh, split; ``entries`` là số nhóm của file sau khi ghi.

    Raises:
        HTTPException: ``400`` nếu tên có ký tự lạ, file đang có sai schema hoặc một run không
            thuộc cảnh, split của nhóm.
    """
    if not NAME_RE.match(name):
        raise HTTPException(status_code=400, detail=f"tên benchmark không hợp lệ: {name!r}")
    workdir = state_of(request).workdir
    try:
        path, replaced = save_entry(workdir, name, entry)
        total = len(files.load(path, BenchmarkFile).entries)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    return {"name": name, "path": workdir.relative(path), "replaced": replaced, "entries": total}


@router.post("/{name}/studies")
def post_study(name: str, study: BenchmarkStudy, request: Request) -> dict:
    """Ghi một study vào ``benchmarks/<name>.yaml``.

    Args:
        name: Tên file không có đuôi ``.yaml``; chưa có thì tạo.
        study: Study cần lưu (cùng schema với một mục ``studies`` của file định nghĩa).
        request: Request đang xử lý.

    Returns:
        ``{"name", "path", "replaced", "studies"}``: ``replaced`` là ``True`` khi đã thay study
        cùng tên; ``studies`` là số study của file sau khi ghi.

    Raises:
        HTTPException: ``400`` nếu tên có ký tự lạ, file đang có sai schema, hoặc study không dựng
            được (run không có, biến không đọc được từ run mà điểm thiếu ``value``).
    """
    if not NAME_RE.match(name):
        raise HTTPException(status_code=400, detail=f"tên benchmark không hợp lệ: {name!r}")
    workdir = state_of(request).workdir
    try:
        path, replaced = save_study(workdir, name, study)
        total = len(files.load(path, BenchmarkFile).studies)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    return {"name": name, "path": workdir.relative(path), "replaced": replaced, "studies": total}
