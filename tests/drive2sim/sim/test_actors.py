"""Kiểm tra ``drive2sim/sim/actors.py``: phép chỉnh actor theo điểm mốc và đọc actor của gói.

Ca kiểm chung ``tests/drive2sim/fixtures/actor_edit_cases.json`` cũng chạy ở bản TypeScript
(``tests/drive2sim/studio/test_actor_edit.mjs``), nên hai bản không lệch nhau.
"""

import json
import math
from pathlib import Path

import pytest

from drive2sim.core.schema import ActorEdit
from drive2sim.sim import actors
from tests.drive2sim.sim.edit_samples import blank_edit, translation, write_edit_package

CASES = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "actor_edit_cases.json").read_text(encoding="utf-8")
)
TOL = CASES["tolerance"]


def _close(actual: list, expected: list) -> None:
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        if e is None:
            assert a is None
        else:
            assert a is not None and all(abs(x - y) <= TOL for x, y in zip(a, e)), (a, e)


@pytest.mark.parametrize("case", CASES["tracks"], ids=[c["name"] for c in CASES["tracks"]])
def test_shared_track_cases(case: dict) -> None:
    _close(actors.edit_track(case["entry"], case["recorded"]), case["expected"])


@pytest.mark.parametrize("case", CASES["errors"], ids=[c["name"] for c in CASES["errors"]])
def test_shared_error_cases(case: dict) -> None:
    with pytest.raises(ValueError, match="absent"):
        actors.edit_track(case["entry"], case["recorded"])


@pytest.mark.parametrize("case", CASES["apply"], ids=[c["name"] for c in CASES["apply"]])
def test_shared_apply_cases(case: dict) -> None:
    result = actors.apply_actor_edit(case["edit"], case["recorded"])
    assert result["track_ids"] == case["expected"]["track_ids"]
    for row, expected in zip(result["T_object_world"], case["expected"]["T_object_world"]):
        _close(row, expected)


def test_key_frame_pose_is_exact_and_rotation_stays_orthonormal() -> None:
    poses = [translation(f) for f in range(5)]
    angle = math.radians(37)
    c, s = math.cos(angle), math.sin(angle)
    key = [c, -s, 0.0, 7.0, s, c, 0.0, -2.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0]
    out = actors.edit_track(
        {"keys": [{"frame": 0, "T": translation()}, {"frame": 4, "T": key}]}, poses
    )
    assert all(abs(a - b) < 1e-12 for a, b in zip(out[4], key))
    middle = out[2]
    for i in range(3):
        for j in range(3):
            dot = sum(middle[i * 4 + k] * middle[j * 4 + k] for k in range(3))
            assert abs(dot - (1.0 if i == j else 0.0)) < 1e-12


def test_slerp_takes_the_short_way_round() -> None:
    q = actors.slerp((1.0, 0.0, 0.0, 0.0), (-math.cos(0.1), 0.0, 0.0, -math.sin(0.1)), 0.5)
    assert abs(abs(q[0]) - math.cos(0.05)) < 1e-12


def test_fingerprint_changes_with_pose_files(tmp_path: Path) -> None:
    package = write_edit_package(tmp_path / "pkg")
    first = actors.package_fingerprint(package)
    assert first.startswith("sha256:") and len(first) == 71
    assert actors.package_fingerprint(package) == first
    (package / "actor_poses.json").write_text('{"track_ids": [], "T_object_world": []}')
    second = actors.package_fingerprint(package)
    assert second != first
    (package / "boxes.json").write_text('{"boxes": []}')
    assert actors.package_fingerprint(package) != second
    # file khác (Gaussian, camera) không góp vào vân tay
    (package / "background.spz").write_bytes(b"x")
    assert actors.package_fingerprint(package) == actors.package_fingerprint(package)


def test_list_actors_preview_02_uses_node_types(tmp_path: Path) -> None:
    items = actors.list_actors(write_edit_package(tmp_path / "pkg"))
    by_id = {item["track_id"]: item for item in items}
    assert [item["track_id"] for item in items] == [
        "rigid_0000",
        "rigid_0001",
        "smpl_0000",
        "deformable_0000",
    ]
    assert by_id["rigid_0000"] | {} == {
        "track_id": "rigid_0000",
        "kind": "rigid",
        "node": "RigidNodes",
        "label": None,
        "size": None,
        "frames": [0, 3],
        "present_frames": 3,
        "has_gaussians": True,
        "editable": True,
    }
    assert by_id["smpl_0000"]["kind"] == "human" and by_id["smpl_0000"]["frames"] == [1, 3]
    assert by_id["deformable_0000"]["frames"] is None
    assert not by_id["deformable_0000"]["editable"]


def test_list_actors_preview_03_reads_boxes(tmp_path: Path) -> None:
    items = actors.list_actors(write_edit_package(tmp_path / "pkg", boxes=True))
    by_id = {item["track_id"]: item for item in items}
    assert by_id["rigid_0000"]["label"] == "RigidNodes"
    assert by_id["rigid_0000"]["size"] == [4.0, 2.0, 1.5]
    assert by_id["deformable_0000"]["frames"] == [0, 1]
    assert by_id["deformable_0000"]["present_frames"] == 2


def test_validate_edit_rejects_absent_frames_box_only_keys_and_unknown_tracks(
    tmp_path: Path,
) -> None:
    package = write_edit_package(tmp_path / "pkg")
    fp = actors.package_fingerprint(package)
    good = ActorEdit.model_validate(
        blank_edit(
            fp,
            {
                "rigid_0000": {"keys": [{"frame": 3, "T": translation(4)}]},
                "smpl_0000": {"keys": [{"frame": 1, "T": translation(1, 1)}]},
                "deformable_0000": {"state": "hidden"},
            },
        )
    )
    assert actors.validate_edit(good, package) == []
    bad = ActorEdit.model_validate(
        blank_edit(
            fp,
            {
                "rigid_0000": {"keys": [{"frame": 2, "T": translation()}]},
                "deformable_0000": {"keys": [{"frame": 0, "T": translation()}]},
                "rigid_0099": {"state": "deleted"},
                "smpl_0000": {"keys": [{"frame": 9, "T": translation()}]},
            },
        )
    )
    problems = " | ".join(actors.validate_edit(bad, package))
    assert "rigid_0000: mốc ở khung 2" in problems
    assert "deformable_0000: actor chỉ có hộp" in problems
    assert "rigid_0099: không có trong gói" in problems
    assert "smpl_0000: mốc ở khung 9" in problems
    assert actors.missing_tracks(bad, package) == ["rigid_0099"]


def test_schema_rejects_bad_keys() -> None:
    fp = "sha256:" + "a" * 64
    for entry in (
        {"keys": [{"frame": 2, "T": translation()}, {"frame": 1, "T": translation()}]},
        {"keys": [{"frame": 1, "T": [1.0] * 15}]},
        {"keys": [{"frame": 1, "T": translation()[:12] + [0.0, 0.0, 1.0, 1.0]}]},
        {"state": "gone"},
    ):
        with pytest.raises(ValueError):
            ActorEdit.model_validate(blank_edit(fp, {"rigid_0000": entry}))
    with pytest.raises(ValueError):
        ActorEdit.model_validate(blank_edit("sha256:xyz"))


def test_apply_to_human_rotates_about_the_human_origin() -> None:
    # Người ở (0, 2, 0); mốc xoay 90° quanh z tại chỗ: phần dời giữ nguyên, phần xoay đổi.
    rot = [0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    recorded = {
        "track_ids": ["smpl_0000"],
        "T_object_world": [[translation(0, 2)], [translation(1, 2)]],
    }
    edit = blank_edit("sha256:" + "0" * 64, {"smpl_0000": {"keys": [{"frame": 0, "T": rot}]}})
    out = actors.apply_actor_edit(edit, recorded)["T_object_world"]
    _close([out[0][0]], [rot])
    # khung 1: người dời 1 m theo x trong bản ghi, sau khi xoay thành 1 m theo y
    _close(
        [out[1][0]],
        [[0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
    )


@pytest.mark.parametrize(
    "rotation",
    [
        [2, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 0.2, 0, 0, 1, 0, 0, 0, 1],
        [-1, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
    ],
)
def test_actor_key_rejects_nonrigid_rotation(rotation: list[float]) -> None:
    from drive2sim.core.schema import ActorKey

    pose = translation()
    for i in range(3):
        pose[i * 4 : i * 4 + 3] = rotation[i * 3 : i * 3 + 3]
    with pytest.raises(ValueError, match="rotation"):
        ActorKey(frame=0, T=pose)
