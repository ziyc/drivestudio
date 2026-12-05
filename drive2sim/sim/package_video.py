"""Render video camera ghi sẵn từ gói xem trước có phiên bản chỉnh actor.

File này chứa ``render_package_video`` để nạp phiên bản bất biến, kiểm vân tay, dựng USDZ
camera tạm từ gói rồi render bằng ``PackageScene``. ``d2s edit render`` gọi hàm này trong
môi trường GPU; không nạp checkpoint và không gửi job ra ngoài. Kết quả là thư mục nguyên tử
chứa ``video.mp4``, ``video.json`` và bản sao ``edit.json``. Xem CONTRACTS mục 7.2.
"""

import json
import math
import os
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from drive2sim.engine import edits
from drive2sim.sim import actors


def prepare_video_scene(run_dir: Path, package: Path, usdz: Path) -> dict:
    """Ghi camera và timeline cho video, không dựng bản đồ hay chứng nhận mô phỏng.

    Gói 0.2 lấy thông số render và loại camera còn thiếu từ config, manifest của chính run.
    Chỉ phần đã xuất được vẽ; danh sách phần thiếu được giữ trong provenance của video.

    Args:
        run_dir: Run sở hữu gói và cấu hình đã dùng khi train.
        package: Gói xem trước bất biến.
        usdz: File metadata camera tạm cho ``PackageScene``.

    Returns:
        Thông số render, nguồn bổ sung và cảnh báo để ghi vào ``video.json``.

    Raises:
        ValueError: Nếu không khôi phục được thông số gốc hoặc camera không tương thích.
    """
    import numpy as np
    import yaml

    from drive2sim.core import files
    from drive2sim.core.schema import Manifest, Preview, RunRecord
    from drive2sim.core.sensors import CanonicalSensorReader
    from drive2sim.sim.package_validation import RASTER_CAMERA_MODELS, validate_package

    preview = validate_package(package, preview_only=True)
    record = files.load(run_dir / "d2s" / "run.json", RunRecord)
    required = {"render_mode", "near_plane", "far_plane", "antialiased"}
    settings = {key: getattr(preview, key) for key in required}
    missing = required - preview.model_fields_set
    config_path = run_dir / "d2s" / "stages" / "train.drivestudio" / "config.yaml"
    if missing:
        if not config_path.is_file():
            raise ValueError("gói cũ thiếu cấu hình render gốc; tải config.yaml hoặc xuất lại gói")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        original = config.get("trainer", {}).get("render", {})
        if "render_mode" not in original:
            modes = {"3dgs": "default", "3dgut": "ut", "3dgeer": "geer"}
            renderer = record.approach.options.get("renderer")
            if renderer in modes:
                original["render_mode"] = modes[renderer]
        if missing - original.keys():
            raise ValueError("config.yaml chưa đủ thông số render gốc; cần xuất lại gói")
        settings.update({key: original[key] for key in missing})
    Preview.model_validate({**preview.model_dump(), **settings})
    cameras = json.loads((package / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    manifest = None
    if any("model" not in camera for camera in cameras):
        scene = run_dir.parents[3] / "data" / record.scene_id
        manifest = files.load(scene / "manifest.yaml", Manifest)
        reader = CanonicalSensorReader(scene, manifest)
    exact = {}
    for camera in cameras:
        name = camera["name"]
        model = camera.get("model")
        if model is None:
            model = manifest.camera(name).model
        if model == "ideal_pinhole":
            model = "opencv_pinhole"
        if model not in RASTER_CAMERA_MODELS[settings["render_mode"]]:
            raise ValueError(f"camera {name} không được renderer của gói hỗ trợ")
        distortion = camera.get("distortion") or {}
        if model == "opencv_fisheye" and not distortion and manifest is not None:
            calibration = reader.read_camera(0, name)
            if isinstance(calibration.intrinsics, list):
                distortion = dict(zip((f"k{i}" for i in range(1, 5)), calibration.intrinsics[4:]))
        if model == "opencv_fisheye" and not all(f"k{i}" in distortion for i in range(1, 5)):
            raise ValueError(f"camera {name} thiếu hệ số méo; cần xuất lại gói")
        exact[name] = {
            "resolution": [camera["width"], camera["height"]],
            "K": np.asarray(camera["K"][0]).reshape(3, 3).tolist(),
            "radial": [distortion.get(f"k{i}", 0.0) for i in range(1, 5)],
            "model": "fisheye" if model == "opencv_fisheye" else "pinhole",
            "T_sensor_rig": np.eye(4).tolist(),
        }
    count = len(cameras[0]["c2w"])
    if preview.timeline:
        stamps = json.loads((package / preview.timeline).read_text())["timestamps_us"]
    else:
        stamps = [frame * 100000 for frame in range(count)]
    with zipfile.ZipFile(usdz, "w") as archive:
        archive.writestr("drive2sim_cameras.json", json.dumps({"cameras": exact}))
        archive.writestr("data_info.json", json.dumps({"sequence_id": run_dir.name}))
        archive.writestr(
            "rig_trajectories.json",
            json.dumps(
                {
                    "rig_trajectories": [
                        {
                            "T_rig_worlds": cameras[0]["c2w"],
                            "T_rig_world_timestamps_us": stamps,
                        }
                    ]
                }
            ),
        )
    return {
        "render_settings": settings,
        "render_settings_source": str(config_path.relative_to(run_dir)) if missing else "package",
        "omitted": preview.omitted,
        "box_only_actors": preview.box_only_actors,
        "synthetic_timeline": preview.timeline is None,
    }


def render_package_video(
    run_dir: Path,
    edit_id: str,
    out_dir: Path,
    camera_id: Optional[str] = None,
    width: int = 640,
    height: int = 360,
    fps: Optional[float] = None,
    start: int = 0,
    stop: Optional[int] = None,
    device: str = "cuda",
) -> dict:
    """Render quỹ đạo camera ghi sẵn và ghi kết quả vào thư mục mới.

    Args:
        run_dir: Thư mục run có gói xem trước đã xuất xong.
        edit_id: Phiên bản đã lưu; không nhận nháp hoặc gói có vân tay khác.
        out_dir: Thư mục đích chưa tồn tại, kể cả thư mục rỗng.
        camera_id: Camera của gói; ``None`` chọn camera đầu theo tên.
        width: Chiều rộng ảnh, pixel chẵn, mặc định 640.
        height: Chiều cao ảnh, pixel chẵn, mặc định 360.
        fps: Tốc độ phát video; ``None`` lấy trung vị bước timeline gói (10 Hz nếu một khung).
        start: Khung bắt đầu, tính từ 0.
        stop: Khung dừng không bao gồm; ``None`` lấy hết timeline.
        device: Thiết bị torch cho ``PackageScene``, mặc định CUDA.

    Returns:
        Nội dung ``video.json`` có nguồn run, phiên bản, vân tay, camera và dải khung.

    Raises:
        ValueError: Nếu kích thước, tốc độ, camera, dải khung hoặc phiên bản không hợp lệ.
        FileExistsError: Nếu thư mục đích hoặc thư mục tạm của nó đã tồn tại.
        EditConflictError: Nếu gói chưa có hoặc vân tay không khớp phiên bản.
    """
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("kích thước video phải là số chẵn dương")
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("fps phải là số hữu hạn dương")
    if start < 0 or (stop is not None and stop <= start):
        raise ValueError("dải khung phải có 0 <= start < stop")
    package = edits.require_package(run_dir)
    meta, edit = edits.load_edit(run_dir, edit_id)
    package_fingerprint = actors.package_fingerprint(package)
    if edit.package.fingerprint != package_fingerprint:
        raise edits.EditConflictError("phiên bản dựa vào gói khác (vân tay lệch)")
    problems = actors.validate_edit(edit, package)
    if problems:
        raise ValueError("phiên bản không hợp lệ: " + "; ".join(problems))
    edit_bytes = (edits.edits_dir(run_dir) / edit_id / edits.EDIT_FILE).read_bytes()
    edit_fingerprint = actors.edit_file_fingerprint(edit_bytes)
    if edit_fingerprint != meta.edit_fingerprint:
        raise ValueError("vân tay edit.json không khớp meta.json")
    out_dir = Path(out_dir)
    partial = out_dir.with_name(out_dir.name + ".partial")
    if out_dir.exists():
        raise FileExistsError(f"thư mục đích đã có: {out_dir}")
    partial.mkdir(parents=True, exist_ok=False)
    try:
        # Nạp muộn để nhóm lệnh list/show vẫn dùng được trong môi trường nhẹ.
        import imageio.v2 as imageio

        from drive2sim.sim.package_scene import PackageScene

        with tempfile.TemporaryDirectory(prefix="d2s-package-video-") as temporary:
            usdz = Path(temporary) / "scene.usdz"
            video_source = prepare_video_scene(Path(run_dir), package, usdz)
            scene = PackageScene(
                usdz,
                package,
                device,
                edit=edit,
                preview_only=True,
                render_settings=video_source["render_settings"],
            )
            cameras = json.loads((package / "cameras.json").read_text())["cameras"]
            recorded = {camera["name"]: camera for camera in cameras}
            selected = camera_id or next(iter(sorted(scene.cameras)), None)
            if selected not in scene.cameras:
                raise ValueError(f"camera không có trong gói: {selected}")
            end = len(scene.timeline_us) if stop is None else stop
            if not start < end <= len(scene.timeline_us):
                raise ValueError("dải khung nằm ngoài timeline của gói")
            steps = sorted(
                b - a for a, b in zip(scene.timeline_us, scene.timeline_us[1:]) if b > a
            )
            rate = fps or (1e6 / steps[len(steps) // 2] if steps else 10.0)
            camera = scene.cameras[selected]
            intrinsic, radial, model = scene.intrinsics(camera, width, height)
            with imageio.get_writer(
                str(partial / "video.mp4"), fps=rate, codec="libx264", macro_block_size=2
            ) as writer:
                for frame in range(start, end):
                    pose_values = recorded[selected]["c2w"][frame]
                    pose = (
                        pose_values
                        if isinstance(pose_values[0], list)
                        else [pose_values[index : index + 4] for index in range(0, 16, 4)]
                    )
                    stamp = scene.timeline_us[frame]
                    intrinsic_values = recorded[selected]["K"][frame]
                    camera = {
                        **camera,
                        "K": (
                            intrinsic_values
                            if isinstance(intrinsic_values[0], list)
                            else [intrinsic_values[index : index + 3] for index in range(0, 9, 3)]
                        ),
                    }
                    intrinsic, radial, model = scene.intrinsics(camera, width, height)
                    writer.append_data(
                        scene.render(
                            pose,
                            intrinsic,
                            radial,
                            model,
                            width,
                            height,
                            timestamp_us=stamp,
                            camera_id=selected,
                        )
                    )
        # Không chứng nhận output nếu nguồn bị thay trong lúc render.
        if actors.package_fingerprint(package) != package_fingerprint:
            raise edits.EditConflictError("gói đã thay đổi trong lúc render video")
        provenance = {
            "run_id": Path(run_dir).name,
            "edit_id": edit_id,
            "edit_fingerprint": edit_fingerprint,
            "package_fingerprint": package_fingerprint,
            "camera": selected,
            "camera_path": "recorded",
            "start": start,
            "stop": end,
            "num_frames": end - start,
            "width": width,
            "height": height,
            "fps": rate,
            **video_source,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (partial / "edit.json").write_bytes(edit_bytes)
        (partial / "video.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.rename(partial, out_dir)
        return provenance
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
