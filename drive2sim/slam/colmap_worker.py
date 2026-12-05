"""Worker COLMAP cho G1 ``init.slam``: chạy SfM tuần tự bằng pycolmap trong một tiến trình riêng.

Chạy bằng Python có ``pycolmap`` và ``numpy`` (thường là môi trường chính ``drive2sim``)::

    python colmap_worker.py <spec.json>

Script độc lập, không import ``drive2sim``, để chạy được trong bất kỳ Python nào có pycolmap (môi
trường nhẹ của Studio không có numpy). ``spec.json`` gồm:

- ``image_dir``, ``image_names``: thư mục ảnh và tên ảnh theo thứ tự khung.
- ``camera_model``, ``camera_params``, ``width``, ``height``: intrinsics cố định theo COLMAP.
- ``work_dir``: nơi ghi ``database.db``, ``sparse/`` và ``result.json``.
- ``overlap``, ``max_image_size``, ``max_num_features``, ``num_threads``, ``max_points``, ``seed``.
- ``lidar`` (tuỳ chọn): ``{"files": {tên_ảnh: đường_dẫn_bin}, "columns", "ego_to_cam"}`` để tính
  tỉ số độ sâu LiDAR/SfM tại keypoint (điểm LiDAR coi là ở hệ ego).

``result.json``: ``images`` (``{tên: {"cam_from_world": 4×4}}``), ``points`` (mẫu điểm 3D),
``num_points3D``, ``mean_reproj_error_px``, ``num_reg_images``, ``num_models``, ``lidar_ratios``,
``timings_s``, ``pycolmap_version``. Tiến độ in ra stdout dạng ``PROGRESS <bước>``.
"""

import json
import sys
import time
from pathlib import Path


def _progress(step: str) -> None:
    print(f"PROGRESS {step}", flush=True)


def _lidar_ratios(rec, image, camera, lidar: dict, name: str, np) -> list:  # noqa: ANN001
    """Tỉ số độ sâu LiDAR / SfM tại các keypoint đã tam giác hoá của một ảnh."""
    path = lidar["files"].get(name)
    if not path:
        return []
    cols = int(lidar.get("columns", 4))
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size % cols:
        return []
    pts = raw.reshape(-1, cols)[:, :3].astype(np.float64)
    ego_to_cam = np.asarray(lidar["ego_to_cam"], dtype=np.float64)
    cam_pts = pts @ ego_to_cam[:3, :3].T + ego_to_cam[:3, 3]
    cam_pts = cam_pts[cam_pts[:, 2] > 0.5]
    if len(cam_pts) == 0:
        return []
    uv = camera.img_from_cam(cam_pts)
    ok = np.isfinite(uv).all(axis=1)
    uv, depth = uv[ok], cam_pts[ok, 2]
    w, h = camera.width, camera.height
    ui = np.round(uv[:, 0]).astype(int)
    vi = np.round(uv[:, 1]).astype(int)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    ui, vi, depth = ui[inside], vi[inside], depth[inside]
    depth_img = np.full((h, w), np.inf)
    order = np.argsort(-depth)  # ghi xa trước, gần sau: pixel giữ điểm gần nhất
    depth_img[vi[order], ui[order]] = depth[order]
    pose = image.cam_from_world().matrix()
    radius = int(lidar.get("pixel_radius", 2))
    out = []
    for p2d in image.points2D:
        if not p2d.has_point3D():
            continue
        xyz = rec.points3D[p2d.point3D_id].xyz
        z_sfm = float(pose[2, :3] @ xyz + pose[2, 3])
        if z_sfm <= 0:
            continue
        u, v = int(round(p2d.x)), int(round(p2d.y))
        win = depth_img[max(0, v - radius) : v + radius + 1, max(0, u - radius) : u + radius + 1]
        if win.size == 0:
            continue
        z_l = float(win.min())
        if np.isfinite(z_l) and z_l < 80.0:
            out.append(z_l / z_sfm)
    return out


def main(spec_path: str) -> int:
    """Chạy trích đặc trưng, so khớp tuần tự, incremental mapping; ghi ``result.json``."""
    import numpy as np
    import pycolmap

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    work = Path(spec["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    if db.exists():
        db.unlink()
    timings = {}
    threads = int(spec.get("num_threads", -1))
    device = pycolmap.Device.cpu if spec.get("cpu_only", True) else pycolmap.Device.auto

    _progress("extract")
    t0 = time.time()
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = spec["camera_model"]
    reader.camera_params = ",".join(repr(float(v)) for v in spec["camera_params"])
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = int(spec.get("max_image_size", 1600))
    extraction.num_threads = threads
    extraction.sift.max_num_features = int(spec.get("max_num_features", 8192))
    pycolmap.extract_features(
        db,
        spec["image_dir"],
        image_names=list(spec["image_names"]),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extraction,
        device=device,
    )
    timings["extract"] = time.time() - t0

    _progress("match")
    t0 = time.time()
    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = int(spec.get("overlap", 10))
    pairing.quadratic_overlap = True
    pairing.loop_detection = False
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = threads
    pycolmap.match_sequential(
        db, matching_options=matching, pairing_options=pairing, device=device
    )
    timings["match"] = time.time() - t0

    _progress("map")
    t0 = time.time()
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    opts.num_threads = threads
    opts.random_seed = int(spec.get("seed", 0))
    opts.multiple_models = True
    sparse = work / "sparse"
    sparse.mkdir(exist_ok=True)
    recs = pycolmap.incremental_mapping(db, spec["image_dir"], sparse, options=opts)
    timings["map"] = time.time() - t0

    result: dict = {
        "pycolmap_version": getattr(pycolmap, "__version__", "?"),
        "num_models": len(recs),
        "images": {},
        "points": [],
        "num_points3D": 0,
        "num_reg_images": 0,
        "mean_reproj_error_px": None,
        "lidar_ratios": [],
        "timings_s": timings,
    }
    if recs:
        rec = max(recs.values(), key=lambda r: r.num_reg_images())
        result["num_reg_images"] = rec.num_reg_images()
        result["num_points3D"] = rec.num_points3D()
        result["mean_reproj_error_px"] = rec.compute_mean_reprojection_error()
        for image in rec.images.values():
            if not image.has_pose:
                continue
            mat = np.vstack([image.cam_from_world().matrix(), [0.0, 0.0, 0.0, 1.0]])
            result["images"][image.name] = {"cam_from_world": mat.tolist()}
        xyz = np.array([p.xyz for p in rec.points3D.values()]) if rec.num_points3D() else None
        if xyz is not None:
            rng = np.random.default_rng(int(spec.get("seed", 0)))
            max_points = int(spec.get("max_points", 20000))
            if len(xyz) > max_points:
                xyz = xyz[rng.choice(len(xyz), max_points, replace=False)]
            result["points"] = xyz.tolist()
        lidar = spec.get("lidar")
        if lidar:
            _progress("lidar_scale")
            ratios = []
            for image in rec.images.values():
                if image.has_pose:
                    cam = rec.cameras[image.camera_id]
                    ratios += _lidar_ratios(rec, image, cam, lidar, image.name, np)
            if len(ratios) > 20000:
                rng = np.random.default_rng(0)
                ratios = [ratios[i] for i in rng.choice(len(ratios), 20000, replace=False)]
            result["lidar_ratios"] = ratios
    (work / "result.json").write_text(json.dumps(result), encoding="utf-8")
    _progress("done")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("dùng: python colmap_worker.py <spec.json>", file=sys.stderr)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
