"""Kiểm tra video gói có phiên bản: provenance, khung, lỗi và ghi nguyên tử.

Cảnh và encoder giả giữ test không dùng GPU hoặc codec; phép render thật được kiểm riêng.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from drive2sim.core.schema import ActorEdit
from drive2sim.engine import edits
from drive2sim.sim import actors
from drive2sim.sim.package_video import render_package_video
from tests.drive2sim.sim.edit_samples import blank_edit, write_edit_package


def _saved(tmp_path: Path) -> tuple[Path, str]:
    run = tmp_path / "run"
    package = write_edit_package(edits.package_dir(run))
    edit = ActorEdit.model_validate(
        blank_edit(
            actors.package_fingerprint(package),
            {
                "rigid_0000": {"state": "hidden"},
            },
        )
    )
    return run, edits.save_edit(run, edit).edit_id


def _fake_render(monkeypatch: pytest.MonkeyPatch, fail: bool = False) -> list:
    calls = []

    class Scene:
        cameras = {"front": {}}
        timeline_us = [0, 100000, 200000]

        def __init__(self, usdz: Path, package: Path, device: str, edit: ActorEdit) -> None:
            assert edit.actors["rigid_0000"].state == "hidden"

        def intrinsics(self, *args: object) -> tuple:
            return None, None, "opencv_pinhole"

        def render(self, *args: object, **kwargs: object) -> str:
            calls.append(kwargs)
            if fail:
                raise RuntimeError("render failed")
            return "rgb"

    class Writer:
        def __init__(self, path: str, **kwargs: object) -> None:
            Path(path).write_bytes(b"fake mp4")

        def __enter__(self) -> "Writer":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def append_data(self, image: object) -> None:
            assert image == "rgb"

    monkeypatch.setitem(
        sys.modules, "drive2sim.sim.package_scene", SimpleNamespace(PackageScene=Scene)
    )
    monkeypatch.setitem(
        sys.modules,
        "drive2sim.sim.carla_package",
        SimpleNamespace(write_package_usdz=lambda *a: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "drive2sim.sim.package_check",
        SimpleNamespace(camera_pose=lambda s, c, f: (f, s.timeline_us[f])),
    )
    monkeypatch.setitem(
        sys.modules, "imageio", SimpleNamespace(v2=SimpleNamespace(get_writer=Writer))
    )
    monkeypatch.setitem(sys.modules, "imageio.v2", SimpleNamespace(get_writer=Writer))
    return calls


def test_package_video_preserves_edit_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, edit_id = _saved(tmp_path)
    calls = _fake_render(monkeypatch)
    out = tmp_path / "video"
    result = render_package_video(run, edit_id, out, start=1, stop=3)
    assert result["edit_id"] == edit_id and result["num_frames"] == 2
    assert result["fps"] == 10.0 and result["camera"] == "front"
    assert [call["timestamp_us"] for call in calls] == [100000, 200000]
    assert json.loads((out / "video.json").read_text()) == result
    assert (
        actors.edit_file_fingerprint((out / "edit.json").read_bytes())
        == result["edit_fingerprint"]
    )
    assert (out / "video.mp4").is_file()
    with pytest.raises(FileExistsError):
        render_package_video(run, edit_id, out)


def test_package_video_cleans_failed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, edit_id = _saved(tmp_path)
    _fake_render(monkeypatch, fail=True)
    out = tmp_path / "video"
    with pytest.raises(RuntimeError, match="render failed"):
        render_package_video(run, edit_id, out)
    assert not out.exists() and not out.with_suffix(".partial").exists()


def test_package_video_rejects_changed_sources(tmp_path: Path) -> None:
    run, edit_id = _saved(tmp_path)
    package = edits.package_dir(run)
    (package / "preview.json").write_text((package / "preview.json").read_text() + "\n")
    with pytest.raises(edits.EditConflictError, match="vân tay"):
        render_package_video(run, edit_id, tmp_path / "out")


@pytest.mark.parametrize(
    "kwargs", [{"width": 1}, {"fps": float("nan")}, {"start": -1}, {"start": 2, "stop": 2}]
)
def test_package_video_rejects_invalid_options(tmp_path: Path, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        render_package_video(tmp_path, "unused", tmp_path / "out", **kwargs)
