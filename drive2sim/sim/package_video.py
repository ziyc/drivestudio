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
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from drive2sim.engine import edits
from drive2sim.sim import actors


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

        from drive2sim.sim.carla_package import write_package_usdz
        from drive2sim.sim.package_check import camera_pose
        from drive2sim.sim.package_scene import PackageScene

        with tempfile.TemporaryDirectory(prefix="d2s-package-video-") as temporary:
            usdz = Path(temporary) / "scene.usdz"
            write_package_usdz(package, usdz, Path(run_dir).name)
            scene = PackageScene(usdz, package, device, edit=edit)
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
                    pose, stamp = camera_pose(scene, selected, frame)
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
