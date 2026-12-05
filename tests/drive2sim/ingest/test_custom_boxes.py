"""Box của dữ liệu tự thu: chuẩn hoá lớp, tracking box chưa có ID, mặt nạ vật động."""

import json
import struct
import zlib
from pathlib import Path

import pytest

from drive2sim.ingest import custom_boxes
from drive2sim.ingest.custom import CameraInput, FrameInput, write_custom_scene
from drive2sim.ingest.readers.boxes import Box3D, normalize_class, read_generic_boxes_json
from drive2sim.ingest.readers.geometry import identity_se3


def _png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + b"\x40\x60\x80" * width
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def _mask_pixels(path: Path, width: int) -> list[bytes]:
    """Các dòng điểm ảnh của PNG xám 8 bit do ``write_mask_png`` ghi."""
    data = path.read_bytes()
    start = data.index(b"IDAT") + 4
    length = struct.unpack(">I", data[start - 8 : start - 4])[0]
    raw = zlib.decompress(data[start : start + length])
    return [raw[i + 1 : i + 1 + width] for i in range(0, len(raw), width + 1)]


def _box(frame: int, track_id: str, cls: str, x: float, tracked: bool = True) -> Box3D:
    pose = [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 10.0], [0, 0, 0, 1.0]]
    return Box3D(frame, track_id, cls, (2.0, 2.0, 2.0), pose, tracked)


def test_normalize_class_maps_common_and_hierarchical_names() -> None:
    assert normalize_class("Car") == "Car"
    assert normalize_class("vehicle") == "Car"
    assert normalize_class("Motorbike") == "Cyclist"
    assert normalize_class("vehicle.bicycle") == "Cyclist"
    assert normalize_class("vehicle.bus.rigid") == "Truck"
    assert normalize_class("human.pedestrian.adult") == "Pedestrian"
    assert normalize_class("Person sitting") == "Person_sitting"
    assert normalize_class("person_sitting") == "Person_sitting"
    assert normalize_class("traffic_cone") is None


def test_readers_mark_boxes_without_track_id(tmp_path: Path) -> None:
    path = tmp_path / "boxes.json"
    path.write_text(
        json.dumps(
            [
                {"frame": 0, "class": "car", "center": [0, 0, 0], "size": [4, 2, 1.5]},
                {
                    "frame": 0,
                    "track_id": "a",
                    "class": "car",
                    "center": [5, 0, 0],
                    "size": [4, 2, 1],
                },
            ]
        )
    )
    boxes = read_generic_boxes_json(path)
    assert [b.tracked for b in boxes] == [False, True]


def test_normalize_instances_drops_unknown_and_renumbers() -> None:
    info = {
        "0": {"id": 0, "class_name": "traffic_cone", "frame_annotations": {}},
        "1": {"id": 1, "class_name": "vehicle", "frame_annotations": {}},
    }
    frames = {"0": [0, 1], "1": [1]}
    out, out_frames, stats = custom_boxes.normalize_instances(info, frames)
    assert out == {"0": {"id": 0, "class_name": "Car", "frame_annotations": {}}}
    assert out_frames == {"0": [0], "1": [0]}
    assert stats["dropped_unknown_class"] == {"traffic_cone": 1}


def test_prepare_boxes_keeps_tracked_and_drops_unknown() -> None:
    boxes = [_box(t, "a", "vehicle", 0.0) for t in range(3)] + [_box(0, "b", "cone", 1.0)]
    out, stats = custom_boxes.prepare_boxes(boxes, [0, 100_000, 200_000])
    assert {b.track_id for b in out} == {"a"} and {b.class_name for b in out} == {"Car"}
    assert stats["dropped_unknown_class"] == {"cone": 1} and "tracking" not in stats


def test_prepare_boxes_links_untracked_boxes_into_objects() -> None:
    pytest.importorskip("scipy")
    boxes = [_box(t, f"f{t}_o0", "Car", 1.0 * t, tracked=False) for t in range(6)]
    boxes += [_box(t, f"f{t}_o1", "Pedestrian", 20.0 + 0.1 * t, tracked=False) for t in range(6)]
    out, stats = custom_boxes.prepare_boxes(boxes, [100_000 * t for t in range(6)])
    by_track: dict[str, list[Box3D]] = {}
    for box in out:
        by_track.setdefault(box.track_id, []).append(box)
    assert len(by_track) == 2
    assert sorted(len(v) for v in by_track.values()) == [6, 6]
    assert {v[0].class_name for v in by_track.values()} == {"Car", "Pedestrian"}
    assert stats["tracking"]["objects"] == 2


def test_gates_scale_with_frame_interval() -> None:
    assert custom_boxes.scaled_gates([0, 100_000, 200_000])["Car"] == pytest.approx(2.5)
    assert custom_boxes.scaled_gates([0, 500_000, 1_000_000])["Car"] == pytest.approx(12.5)
    assert custom_boxes.scaled_gates([0, 50_000])["Car"] == pytest.approx(2.5)


def test_custom_scene_writes_normalized_instances_and_dynamic_masks(tmp_path: Path) -> None:
    width, height = 64, 48
    (tmp_path / "raw").mkdir()
    frames = []
    for t in range(3):
        image = tmp_path / "raw" / f"{t}.png"
        image.write_bytes(_png(width, height))
        frames.append(FrameInput(100_000 * (t + 1), identity_se3(), [image]))
    camera = CameraInput("front", "ideal_pinhole", [50.0, 50.0, 32.0, 24.0], identity_se3())
    boxes = [_box(t, "a", "vehicle", 0.0) for t in range(3)] + [_box(1, "b", "cone", 3.0)]
    scene = tmp_path / "data" / "custom_boxes-01"
    write_custom_scene(scene, "custom_boxes-01", "boxes-01", [camera], frames, boxes=boxes)

    info = json.loads((scene / "instances" / "instances_info.json").read_text())
    assert [v["class_name"] for v in info.values()] == ["Car"]
    for group in ("all", "human", "vehicle"):
        assert sorted(p.name for p in (scene / "dynamic_masks" / group).iterdir()) == [
            "000_0.png",
            "001_0.png",
            "002_0.png",
        ]
    rows = _mask_pixels(scene / "dynamic_masks" / "vehicle" / "000_0.png", width)
    assert rows[24][32] == 255 and rows[0][0] == 0  # box 2 m ở 10 m trước camera, giữa ảnh
    assert set(b"".join(_mask_pixels(scene / "dynamic_masks" / "human" / "000_0.png", width))) == {
        0
    }
    report = json.loads((scene / "reports" / "ingest.json").read_text())
    assert report["dynamic_masks"] == {"written": True, "images": 3}
    assert report["boxes"]["dropped_unknown_class"] == {"cone": 1}


def test_dynamic_masks_skip_cameras_without_projection(tmp_path: Path) -> None:
    result = custom_boxes.write_dynamic_masks(
        tmp_path, {"0": {}}, ["unknown_lens"], [None], [tmp_path / "x.png"], [], []
    )
    assert result["written"] is False and "unknown_lens" in result["reason"]
    assert not (tmp_path / "dynamic_masks").exists()


def test_dynamic_masks_projects_ftheta_cameras(tmp_path: Path) -> None:
    width, height = 64, 48
    (tmp_path / "raw").mkdir()
    image = tmp_path / "raw" / "0.png"
    image.write_bytes(_png(width, height))
    ftheta = {
        "principal_point": [32.0, 24.0],
        "angle_to_pixeldist_poly": [0.0, 50.0],
        "max_angle": 1.5,
        "linear_cde": [1.0, 0.0, 0.0],
    }
    camera = CameraInput("front_ftheta", "ftheta", ftheta, identity_se3())
    frames = [FrameInput(100_000, identity_se3(), [image])]
    boxes = [_box(0, "car_0", "vehicle", 0.0)]
    scene = tmp_path / "data" / "custom_ftheta-01"
    write_custom_scene(scene, "custom_ftheta-01", "ftheta-01", [camera], frames, boxes=boxes)

    rows = _mask_pixels(scene / "dynamic_masks" / "vehicle" / "000_0.png", width)
    assert rows[24][32] == 255 and rows[0][0] == 0
    report = json.loads((scene / "reports" / "ingest.json").read_text())
    assert report["dynamic_masks"] == {"written": True, "images": 1}
