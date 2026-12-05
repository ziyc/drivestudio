"""Kiểm tra ``drive2sim/engine/edits.py``: lưu, đọc, xoá phiên bản chỉnh actor và nháp."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn

import pytest

from drive2sim.core.schema import ActorEdit
from drive2sim.engine import edits
from drive2sim.sim import actors
from tests.drive2sim.sim.edit_samples import blank_edit, translation, write_edit_package

NOW = datetime(2026, 12, 5, 8, 0, 0, tzinfo=timezone.utc)


def _run(tmp_path: Path) -> tuple[Path, str]:
    run_dir = tmp_path / "runs" / "scene" / "omnire" / "20261205-080000-omnire-abcd"
    write_edit_package(edits.package_dir(run_dir))
    return run_dir, actors.package_fingerprint(edits.package_dir(run_dir))


def _edit(fp: str, entries: dict) -> ActorEdit:
    return ActorEdit.model_validate(blank_edit(fp, entries))


def test_save_list_load_delete_roundtrip(tmp_path: Path) -> None:
    run_dir, fp = _run(tmp_path)
    edit = _edit(
        fp,
        {
            "rigid_0000": {"state": "deleted"},
            "rigid_0001": {"keys": [{"frame": 2, "T": translation(5, 1)}]},
            "deformable_0000": {"state": "hidden"},
        },
    )
    first = edits.save_edit(run_dir, edit, name="xoá xe", now=NOW)
    assert first.summary.model_dump() == {"hidden": 1, "deleted": 1, "moved": 1}
    assert first.fingerprint == fp
    text = (edits.edits_dir(run_dir) / first.edit_id / edits.EDIT_FILE).read_bytes()
    assert first.edit_fingerprint == actors.edit_file_fingerprint(text)
    child = edits.save_edit(run_dir, edit, name="nhánh", parent=first.edit_id, now=NOW)
    assert child.edit_id != first.edit_id and child.parent == first.edit_id
    assert [m.edit_id for m in edits.list_edits(run_dir)] == sorted(
        [first.edit_id, child.edit_id], reverse=True
    )
    meta, loaded = edits.load_edit(run_dir, first.edit_id)
    assert meta == first and loaded == edit
    # Xoá bản cha: bản con vẫn giữ parent cũ.
    edits.delete_edit(run_dir, first.edit_id)
    assert [m.edit_id for m in edits.list_edits(run_dir)] == [child.edit_id]
    assert edits.load_edit(run_dir, child.edit_id)[0].parent == first.edit_id
    with pytest.raises(edits.EditNotFoundError):
        edits.load_edit(run_dir, first.edit_id)
    with pytest.raises(edits.EditNotFoundError):
        edits.delete_edit(run_dir, "../../etc")
    assert not list(edits.edits_dir(run_dir).glob("*.partial"))


def test_save_is_atomic_and_never_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, fp = _run(tmp_path)
    edit = _edit(fp, {"rigid_0000": {"state": "hidden"}})
    ids = iter(["20261205-080000-aaaa", "20261205-080000-aaaa", "20261205-080000-bbbb"])
    monkeypatch.setattr(edits.identifiers, "make_render_id", lambda now=None: next(ids))
    first = edits.save_edit(run_dir, edit, now=NOW)
    second = edits.save_edit(run_dir, edit, now=NOW)
    assert (first.edit_id, second.edit_id) == ("20261205-080000-aaaa", "20261205-080000-bbbb")

    # Lỗi giữa chừng: không để lại thư mục .partial, không có phiên bản dở.
    monkeypatch.setattr(
        edits.identifiers, "make_render_id", lambda now=None: "20261205-080000-cccc"
    )

    def broken(*args: object, **kwargs: object) -> NoReturn:
        raise OSError("disk full")

    monkeypatch.setattr(edits.files, "dump", broken)
    with pytest.raises(OSError):
        edits.save_edit(run_dir, edit, now=NOW)
    names = sorted(p.name for p in edits.edits_dir(run_dir).iterdir())
    assert names == ["20261205-080000-aaaa", "20261205-080000-bbbb"]


def test_partial_directories_are_ignored(tmp_path: Path) -> None:
    run_dir, fp = _run(tmp_path)
    edits.save_edit(run_dir, _edit(fp, {}), now=NOW)
    stray = edits.edits_dir(run_dir) / "20261205-090000-dead.partial"
    stray.mkdir()
    (stray / "meta.json").write_text("{}")
    assert len(edits.list_edits(run_dir)) == 1


def test_save_rejects_bad_edits(tmp_path: Path) -> None:
    run_dir, fp = _run(tmp_path)
    with pytest.raises(edits.EditError, match="khung 2"):
        edits.save_edit(
            run_dir, _edit(fp, {"rigid_0000": {"keys": [{"frame": 2, "T": translation()}]}})
        )
    with pytest.raises(edits.EditError, match="chỉ có hộp"):
        edits.save_edit(
            run_dir, _edit(fp, {"deformable_0000": {"keys": [{"frame": 0, "T": translation()}]}})
        )
    with pytest.raises(edits.EditError, match="phiên bản gốc"):
        edits.save_edit(run_dir, _edit(fp, {}), parent="20261205-080000-ffff")
    with pytest.raises(edits.EditConflictError, match="vân tay"):
        edits.save_edit(run_dir, _edit("sha256:" + "1" * 64, {}))
    assert edits.list_edits(run_dir) == []


def test_no_package_is_a_conflict(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(edits.EditConflictError, match="chưa có gói"):
        edits.require_package(run_dir)
    with pytest.raises(edits.EditConflictError):
        edits.save_edit(run_dir, _edit("sha256:" + "1" * 64, {}))


def test_fingerprint_mismatch_after_reexport(tmp_path: Path) -> None:
    run_dir, fp = _run(tmp_path)
    saved = edits.save_edit(run_dir, _edit(fp, {"rigid_0000": {"state": "hidden"}}), now=NOW)
    poses = edits.package_dir(run_dir) / "actor_poses.json"
    data = json.loads(poses.read_text())
    data["T_object_world"][0][0] = translation(0.5)
    poses.write_text(json.dumps(data))
    assert actors.package_fingerprint(edits.package_dir(run_dir)) != fp
    # Phiên bản cũ vẫn đọc được (nơi gọi so vân tay), nhưng không lưu thêm được trên vân tay cũ.
    assert edits.load_edit(run_dir, saved.edit_id)[0].fingerprint == fp
    with pytest.raises(edits.EditConflictError):
        edits.save_edit(run_dir, _edit(fp, {}))


def test_draft_write_read_delete(tmp_path: Path) -> None:
    run_dir, fp = _run(tmp_path)
    assert edits.read_draft(run_dir) is None
    # Nháp nhận nội dung đang chỉnh dở mà không kiểm với gói, chỉ kiểm vân tay.
    edit = _edit(fp, {"rigid_0000": {"keys": [{"frame": 2, "T": translation()}]}})
    edits.write_draft(run_dir, edit, base=None, name="nháp", now=NOW)
    draft = edits.read_draft(run_dir)
    assert draft is not None and draft.edit == edit and draft.name == "nháp"
    with pytest.raises(edits.EditConflictError):
        edits.write_draft(run_dir, _edit("sha256:" + "2" * 64, {}))
    assert edits.delete_draft(run_dir) and not edits.delete_draft(run_dir)
    assert edits.list_edits(run_dir) == []  # nháp không phải phiên bản


def test_concurrent_draft_writers_use_distinct_temporary_files(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    run_dir, fp = _run(tmp_path)
    edit = _edit(fp, {})
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda i: edits.write_draft(run_dir, edit, name=str(i)), range(40))
        )
    assert len(results) == 40
    assert edits.read_draft(run_dir).name in {str(i) for i in range(40)}
    assert not list(edits.edits_dir(run_dir).glob(".draft-*"))
