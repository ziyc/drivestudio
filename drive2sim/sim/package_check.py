"""Đo độ khớp ảnh giữa gói xem trước và renderer gốc của cùng một run.

    python -m drive2sim.sim.package_check --run RUN_DIR --workdir WORKDIR
        [--package RUN_DIR/d2s/stages/export.preview] [--usdz scene.usdz]
        [--frames 3] [--threshold 37] [--out report.json]

Kiểm chứng bắt buộc số 1 của ``docs/drive2sim/SIM_PACKAGE.md`` (mục 6): cùng camera, cùng pose,
cùng mốc thời gian, vẽ một ảnh bằng ``RendererScene`` (nạp checkpoint DriveStudio, như
``sensorsim --run``) và một ảnh bằng ``PackageScene`` (đọc gói, như ``sensorsim --package``), rồi
tính PSNR giữa hai ảnh. Gói bị nén (SPZ, trời float16) nên không thể khớp tuyệt đối; ngưỡng mặc
định 37 dB là mức chốt ngày 03/12/2026 sau khi đo phần mất do nén. Lỗi exporter từng gặp (vẽ ngoài
vùng ống kính mắt cá, nền PVG sai vị trí, trời bị cắt) làm PSNR rơi xuống 10–30 dB, nên dưới
ngưỡng là dấu hiệu exporter hoặc ``PackageScene`` sai, không phải do nén.

Cả hai cảnh đọc camera và quỹ đạo rig từ cùng ``scene.usdz``. Pose camera ở mốc ``i`` là
``T_rig_worlds[i] @ T_sensor_rig`` (như CARLA đặt camera trên xe), ảnh vẽ ở độ phân giải gốc
của camera. Không có ``--usdz``: dựng tạm từ gói (``carla_package.write_package_usdz``).

Phần tính toán (``psnr_u8``, ``pick_frames``, ``camera_pose``, ``compare``, ``summarize``) không
cần GPU và được test bằng cảnh giả; chạy thật cần GPU và checkpoint của run.

Mã thoát: 0 khi mọi camera đạt ngưỡng, 1 khi có camera dưới ngưỡng.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

DEFAULT_THRESHOLD_DB = 37.0
DEFAULT_FRAMES = 3
PACKAGE_STAGE = Path("d2s") / "stages" / "export.preview"

log = logging.getLogger("drive2sim.package_check")


class SceneLike(Protocol):
    """Giao diện chung của ``RendererScene`` và ``PackageScene`` mà phép đo dùng."""

    cameras: dict[str, dict]
    trajectories: dict

    def intrinsics(
        self, camera: dict, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """K, hệ số méo và mô hình của camera ở độ phân giải được hỏi."""
        ...

    def render(
        self,
        world_from_camera: np.ndarray,
        k: np.ndarray,
        radial: np.ndarray,
        model: str,
        width: int,
        height: int,
        timestamp_us: int | None = None,
        camera_id: str | None = None,
    ) -> np.ndarray:
        """Ảnh RGB uint8 (H, W, 3) từ pose camera → world ở mốc ``timestamp_us``."""
        ...


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR (dB) giữa hai ảnh ``uint8`` cùng kích thước; ``inf`` khi trùng hoàn toàn."""
    if a.shape != b.shape:
        raise ValueError(f"hai ảnh khác kích thước: {a.shape} và {b.shape}")
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(255.0**2 / mse))


def pick_frames(count: int, wanted: int) -> list[int]:
    """``wanted`` chỉ số khung rải đều trên ``count`` khung, gồm cả khung đầu và cuối."""
    if count <= 0:
        raise ValueError("quỹ đạo không có khung nào")
    if wanted <= 0:
        raise ValueError("cần đo ít nhất một khung")
    if wanted >= count:
        return list(range(count))
    return sorted({int(round(v)) for v in np.linspace(0, count - 1, wanted)})


def camera_pose(scene: SceneLike, camera_id: str, frame: int) -> tuple[np.ndarray, int]:
    """Pose camera → world và mốc thời gian (µs) của khung ``frame``, đọc từ ``scene.usdz``."""
    trajectory = scene.trajectories["rig_trajectories"][0]
    rig_world = np.asarray(trajectory["T_rig_worlds"][frame], dtype=np.float64)
    sensor_rig = np.asarray(scene.cameras[camera_id]["T_sensor_rig"], dtype=np.float64)
    stamp = int(trajectory["T_rig_world_timestamps_us"][frame])
    return (rig_world @ sensor_rig).astype(np.float32), stamp


def compare(
    reference: SceneLike,
    package: SceneLike,
    frames: list[int],
    cameras: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Vẽ từng (khung, camera) bằng cả hai cảnh và tính PSNR.

    Args:
        reference: Cảnh vẽ từ checkpoint gốc (``RendererScene``).
        package: Cảnh vẽ từ gói (``PackageScene``).
        frames: Chỉ số khung trên quỹ đạo rig của ``scene.usdz``.
        cameras: Camera cần đo; mặc định mọi camera của ``scene.usdz``.

    Returns:
        Mỗi phần tử: ``camera``, ``frame``, ``timestamp_us``, ``psnr_db``, thời gian vẽ (ms) của
        từng cảnh.

    Raises:
        ValueError: Camera không có trong ``scene.usdz`` của một trong hai cảnh.
    """
    ids = cameras or sorted(reference.cameras)
    missing = [c for c in ids if c not in reference.cameras or c not in package.cameras]
    if missing:
        raise ValueError(f"camera không có trong scene.usdz: {', '.join(missing)}")
    rows: list[dict[str, Any]] = []
    for frame in frames:
        for camera_id in ids:
            camera = reference.cameras[camera_id]
            width, height = (int(v) for v in camera["resolution"])
            k, radial, model = reference.intrinsics(camera, width, height)
            pose, stamp = camera_pose(reference, camera_id, frame)
            images, times = [], []
            for scene in (reference, package):
                began = time.perf_counter()
                images.append(
                    np.asarray(
                        scene.render(
                            pose,
                            k,
                            radial,
                            model,
                            width,
                            height,
                            timestamp_us=stamp,
                            camera_id=camera_id,
                        )  # fmt: skip
                    )
                )
                times.append(1000.0 * (time.perf_counter() - began))
            rows.append(
                {
                    "camera": camera_id,
                    "frame": frame,
                    "timestamp_us": stamp,
                    "psnr_db": psnr_u8(images[0], images[1]),
                    "reference_ms": round(times[0], 2),
                    "package_ms": round(times[1], 2),
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]], threshold_db: float) -> dict[str, Any]:
    """Gộp kết quả theo camera: PSNR thấp nhất, trung bình, và camera nào đạt ngưỡng.

    Ngưỡng áp cho PSNR thấp nhất của mỗi camera (SIM_PACKAGE.md: "≥ 37 dB ở mọi camera").
    """
    if not rows:
        raise ValueError("không có kết quả nào để gộp")
    per_camera: dict[str, dict[str, Any]] = {}
    for camera_id in sorted({r["camera"] for r in rows}):
        mine = [r for r in rows if r["camera"] == camera_id]
        values = [r["psnr_db"] for r in mine]
        finite = [v for v in values if np.isfinite(v)]
        lowest = min(values)
        per_camera[camera_id] = {
            "min_psnr_db": lowest,
            "mean_psnr_db": float(np.mean(finite)) if finite else float("inf"),
            "reference_ms": float(np.mean([r["reference_ms"] for r in mine])),
            "package_ms": float(np.mean([r["package_ms"] for r in mine])),
            "passed": bool(lowest >= threshold_db),
        }
    return {
        "threshold_db": threshold_db,
        "passed": all(c["passed"] for c in per_camera.values()),
        "min_psnr_db": min(c["min_psnr_db"] for c in per_camera.values()),
        "cameras": per_camera,
        "frames": sorted({r["frame"] for r in rows}),
        "rows": rows,
    }


def format_report(report: dict[str, Any]) -> str:
    """Bảng chữ cho terminal: mỗi camera một dòng, dòng cuối là kết luận."""
    lines = [f"{'camera':<16} {'min dB':>8} {'TB dB':>8} {'gốc ms':>8} {'gói ms':>8}  kết quả"]
    for camera_id, c in report["cameras"].items():
        lines.append(
            f"{camera_id:<16} {c['min_psnr_db']:>8.2f} {c['mean_psnr_db']:>8.2f} "
            f"{c['reference_ms']:>8.1f} {c['package_ms']:>8.1f}  "
            + ("đạt" if c["passed"] else "DƯỚI NGƯỠNG")
        )
    verdict = "ĐẠT" if report["passed"] else "KHÔNG ĐẠT"
    lines.append(
        f"{verdict}: PSNR thấp nhất {report['min_psnr_db']:.2f} dB, ngưỡng "
        f"{report['threshold_db']:.1f} dB, khung {report['frames']}"
    )
    return "\n".join(lines)


def _json_safe(value: object) -> object:
    """Đổi ``inf`` thành chuỗi để ``report.json`` là JSON hợp lệ."""
    if isinstance(value, float) and not np.isfinite(value):
        return "inf"
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def main(argv: list[str] | None = None) -> int:
    """Nạp hai cảnh của run, đo PSNR, in bảng và ghi ``--out`` nếu có."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, type=Path, help="run có Renderer L2 và gói")
    p.add_argument("--workdir", required=True, type=Path, help="thư mục làm việc của run")
    p.add_argument("--package", type=Path, help=f"gói; mặc định <run>/{PACKAGE_STAGE}")
    p.add_argument("--usdz", type=Path, help="scene.usdz của run; mặc định dựng tạm từ gói")
    p.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="số khung rải đều")
    p.add_argument("--cameras", default="", help="camera cần đo, cách nhau dấu phẩy")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD_DB, help="dB")
    p.add_argument("--out", type=Path, help="ghi kết quả đầy đủ ra file JSON")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from drive2sim.sim import carla_drivestudio, carla_package
    from drive2sim.sim.package_scene import PackageScene

    package = a.package or a.run / PACKAGE_STAGE
    with tempfile.TemporaryDirectory(prefix="d2s-package-check-") as tmp:
        usdz = a.usdz
        if usdz is None:
            usdz = Path(tmp) / "scene.usdz"
            carla_package.write_package_usdz(package, usdz, a.run.name)
        packaged = PackageScene(usdz, package, "cuda")
        reference = carla_drivestudio.RendererScene(
            usdz, carla_drivestudio.load_run(a.run, a.workdir)
        )
        count = len(reference.trajectories["rig_trajectories"][0]["T_rig_worlds"])
        frames = pick_frames(count, a.frames)
        cameras = [c for c in a.cameras.split(",") if c] or None
        report = summarize(compare(reference, packaged, frames, cameras), a.threshold)
    print(format_report(report), flush=True)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
