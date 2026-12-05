"""Lưu, đọc, xoá phiên bản chỉnh actor (L3) và nháp của chúng trong thư mục run.

Cấu trúc (docs/drive2sim/L3_ACTOR_EDIT_PLAN.md mục 3)::

    runs/<scene>/<approach>/<run_id>/d2s/edits/
    ├── <edit_id>/edit.json   # ActorEdit, không sửa sau khi lưu
    ├── <edit_id>/meta.json   # ActorEditMeta
    └── draft.json            # ActorEditDraft: nháp tự lưu, không phải phiên bản

``edit_id`` có dạng ``YYYYMMDD-HHMMSS-<4 hex>`` như ``render_id``. Một phiên bản được ghi vào thư
mục ``<edit_id>.partial`` (tạo bằng ``mkdir``, nên cũng là khoá id: hai tiến trình không lấy cùng
id) rồi đổi tên thành ``<edit_id>``; thư mục không có hậu tố ``.partial`` luôn đầy đủ. Xoá run thì
xoá luôn ``edits/`` vì nó nằm trong thư mục run.

File này chứa:
- ``EditError`` (lỗi dữ liệu, API trả ``400``), ``EditConflictError`` (gói thiếu hoặc vân tay
  lệch, API trả ``409``), ``EditNotFoundError``.
- ``package_dir``, ``require_package``: thư mục gói xem trước của run.
- ``save_edit``, ``list_edits``, ``load_edit``, ``delete_edit``.
- ``read_draft``, ``write_draft``, ``delete_draft``.

Dùng chung cho API (``studio/api/routes/edits.py``) và CLI (``d2s edit``).
"""

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from drive2sim.core import files, identifiers
from drive2sim.core.schema import ActorEdit, ActorEditDraft, ActorEditMeta
from drive2sim.sim import actors

EDITS_DIR = "edits"
EDIT_FILE = "edit.json"
META_FILE = "meta.json"
DRAFT_FILE = "draft.json"
PARTIAL_SUFFIX = ".partial"
PREVIEW_STAGE = "export.preview"
# Số lần thử id khác khi id vừa sinh đã có (cùng giây, trùng 4 hex).
ID_ATTEMPTS = 20


class EditError(ValueError):
    """Phiên bản không hợp lệ với gói (track lạ, mốc ở khung vắng...); API trả ``400``."""


class EditConflictError(Exception):
    """Run chưa có gói xem trước, hoặc phiên bản dựa vào gói khác (vân tay lệch); ``409``."""


class EditNotFoundError(FileNotFoundError):
    """Không có phiên bản ``edit_id`` trong run; ``404``."""


def edits_dir(run_dir: Path) -> Path:
    """Thư mục ``d2s/edits`` của run (có thể chưa có)."""
    return Path(run_dir) / "d2s" / EDITS_DIR


def package_dir(run_dir: Path) -> Path:
    """Thư mục gói xem trước ``d2s/stages/export.preview`` của run (có thể chưa có)."""
    return Path(run_dir) / "d2s" / "stages" / PREVIEW_STAGE


def require_package(run_dir: Path) -> Path:
    """Thư mục gói xem trước đã xuất xong của run.

    Raises:
        EditConflictError: Nếu run chưa có gói (thiếu ``preview.json`` hoặc ``done``).
    """
    package = package_dir(run_dir)
    if not ((package / actors.PREVIEW_FILE).is_file() and (package / "done").is_file()):
        raise EditConflictError(
            f"run {Path(run_dir).name} chưa có gói xem trước: chạy export.preview trước khi "
            "chỉnh actor"
        )
    return package


def _edit_path(run_dir: Path, edit_id: str) -> Path:
    """Thư mục của phiên bản, sau khi kiểm định dạng ``edit_id``."""
    try:
        identifiers.check_render_id(edit_id)
    except ValueError:
        raise EditNotFoundError(
            f"edit_id {edit_id!r} sai định dạng YYYYMMDD-HHMMSS-<4 hex>"
        ) from None
    return edits_dir(run_dir) / edit_id


def _check_against_package(edit: ActorEdit, package: Path, data: dict) -> None:
    """Kiểm vân tay và nội dung của phiên bản với gói hiện tại."""
    current = actors.package_fingerprint(package)
    if edit.package.fingerprint != current:
        raise EditConflictError(
            "phiên bản dựa vào gói khác (vân tay lệch, gói đã xuất lại): mở lại gói rồi chỉnh "
            f"lại; gói hiện tại {current}, phiên bản {edit.package.fingerprint}"
        )
    problems = actors.validate_edit(edit, data)
    if problems:
        raise EditError("phiên bản không hợp lệ: " + "; ".join(problems))


def save_edit(
    run_dir: Path,
    edit: ActorEdit,
    name: str = "",
    parent: Optional[str] = None,
    now: Optional[datetime] = None,
) -> ActorEditMeta:
    """Lưu một phiên bản mới (không ghi đè phiên bản nào).

    Args:
        run_dir: Thư mục run.
        edit: Nội dung chỉnh sửa; vân tay phải khớp gói hiện tại.
        name: Nhãn người dùng đặt.
        parent: Phiên bản gốc (đang tồn tại) khi lưu tiếp, lưu thành bản mới hay nhân bản.
        now: Giờ lưu (UTC); mặc định bây giờ, test truyền vào.

    Returns:
        ``meta.json`` của phiên bản vừa lưu.

    Raises:
        EditConflictError: Nếu run chưa có gói hoặc vân tay lệch.
        EditError: Nếu phiên bản không hợp lệ với gói hoặc ``parent`` không tồn tại.
    """
    package = require_package(run_dir)
    data = actors.load_package(package)
    _check_against_package(edit, package, data)
    if parent is not None:
        try:
            parent_dir = _edit_path(run_dir, parent)
        except EditNotFoundError as error:
            raise EditError(str(error)) from None
        if not (parent_dir / META_FILE).is_file():
            raise EditError(f"không có phiên bản gốc {parent}")
    now = now or datetime.now(timezone.utc)
    text = json.dumps(edit.model_dump(mode="json", exclude_none=True), indent=2) + "\n"
    root = edits_dir(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(ID_ATTEMPTS):
        edit_id = identifiers.make_render_id(now)
        final = root / edit_id
        partial = root / (edit_id + PARTIAL_SUFFIX)
        if final.exists():
            continue
        try:
            partial.mkdir()  # khoá id: chỉ một tiến trình tạo được thư mục này
        except FileExistsError:
            continue
        try:
            (partial / EDIT_FILE).write_text(text, encoding="utf-8")
            meta = ActorEditMeta(
                edit_id=edit_id,
                name=name,
                parent=parent,
                created_utc=now,
                fingerprint=edit.package.fingerprint,
                edit_fingerprint=actors.edit_file_fingerprint(text.encode("utf-8")),
                summary=actors.edit_summary(edit),
            )
            files.dump(meta, partial / META_FILE)
            os.rename(partial, final)  # thư mục đích có rồi (không rỗng) thì lỗi, không ghi đè
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        return meta
    raise EditConflictError("không tạo được edit_id mới, thử lại")


def list_edits(run_dir: Path) -> list[ActorEditMeta]:
    """Mọi phiên bản của run, mới nhất trước; bỏ qua thư mục ``.partial`` và file hỏng."""
    root = edits_dir(run_dir)
    if not root.is_dir():
        return []
    items: list[ActorEditMeta] = []
    for child in root.iterdir():
        if not child.is_dir() or child.name.endswith(PARTIAL_SUFFIX):
            continue
        try:
            items.append(files.load(child / META_FILE, ActorEditMeta))
        except (OSError, ValueError):
            continue
    items.sort(key=lambda item: (item.created_utc, item.edit_id), reverse=True)
    return items


def load_edit(run_dir: Path, edit_id: str) -> tuple[ActorEditMeta, ActorEdit]:
    """Đọc ``meta.json`` và ``edit.json`` của một phiên bản.

    Raises:
        EditNotFoundError: Nếu không có phiên bản này.
    """
    path = _edit_path(run_dir, edit_id)
    if not (path / META_FILE).is_file() or not (path / EDIT_FILE).is_file():
        raise EditNotFoundError(f"run {Path(run_dir).name} không có phiên bản {edit_id}")
    return files.load(path / META_FILE, ActorEditMeta), files.load(path / EDIT_FILE, ActorEdit)


def delete_edit(run_dir: Path, edit_id: str) -> Path:
    """Xoá một phiên bản; phiên bản con vẫn giữ ``parent`` cũ.

    Returns:
        Thư mục vừa xoá.

    Raises:
        EditNotFoundError: Nếu không có phiên bản này.
    """
    path = _edit_path(run_dir, edit_id)
    if not path.is_dir():
        raise EditNotFoundError(f"run {Path(run_dir).name} không có phiên bản {edit_id}")
    # Đổi tên trước rồi mới xoá: đang xoá dở thì list_edits đã không còn thấy phiên bản.
    trash = path.with_name(path.name + PARTIAL_SUFFIX)
    os.rename(path, trash)
    shutil.rmtree(trash)
    return path


def read_draft(run_dir: Path) -> Optional[ActorEditDraft]:
    """Nháp của run, ``None`` nếu chưa có."""
    path = edits_dir(run_dir) / DRAFT_FILE
    return files.load(path, ActorEditDraft) if path.is_file() else None


def write_draft(
    run_dir: Path,
    edit: ActorEdit,
    base: Optional[str] = None,
    name: str = "",
    now: Optional[datetime] = None,
) -> ActorEditDraft:
    """Ghi nháp (thay nháp cũ) bằng ghi file tạm rồi đổi tên.

    Nháp không kiểm nội dung với gói (người dùng đang chỉnh dở), chỉ kiểm vân tay, để nháp của
    gói cũ không ghi đè lên gói mới.

    Raises:
        EditConflictError: Nếu run chưa có gói hoặc vân tay lệch.
    """
    package = require_package(run_dir)
    current = actors.package_fingerprint(package)
    if edit.package.fingerprint != current:
        raise EditConflictError(
            f"nháp dựa vào gói khác (vân tay lệch): gói hiện tại {current}, nháp "
            f"{edit.package.fingerprint}"
        )
    draft = ActorEditDraft(
        base=base, name=name, updated_utc=now or datetime.now(timezone.utc), edit=edit
    )
    root = edits_dir(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Nhiều tab có thể lưu cùng lúc: tên tạm cố định của files.dump gây tranh chấp rename.
    descriptor, temporary = tempfile.mkstemp(prefix=".draft-", suffix=".json", dir=root)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(draft.model_dump(mode="json", exclude_none=True), stream, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, root / DRAFT_FILE)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return draft


def delete_draft(run_dir: Path) -> bool:
    """Xoá nháp; trả ``True`` nếu đã có nháp."""
    path = edits_dir(run_dir) / DRAFT_FILE
    if not path.is_file():
        return False
    path.unlink()
    return True
