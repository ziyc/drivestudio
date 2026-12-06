"""Rectify một camera pinhole của clip NCore về camera F-theta 120° của NVIDIA.

File này chứa:
- ``nv_front_wide_120.json`` (file kèm theo): intrinsics của ``camera_front_wide_120fov``, camera mà Instant NuRec
  ``pa-front`` đã học (đọc từ clip demo ``000da9de`` của NVIDIA, dataset
  ``nvidia/PhysicalAI-Autonomous-Vehicles-NCore``).
- ``main``: đọc clip NCore (cấu trúc component của converter ``kitti360_to_ncore.py``), resample
  ảnh của một camera sang camera đích, inpaint phần ngoài trường nhìn nguồn, ghi lại intrinsics
  và mask ego, rồi ghi clip mới (itar không đổi thì symlink).

Theo ``docs/camera_rectification.md`` của Instant NuRec (NVIDIA khuyên rectify camera nguồn về
intrinsics huấn luyện, và inpaint chứ không để đen). Khác bản mẫu của NVIDIA ở chỗ: clip của
converter đặt intrinsics và mask trong itar gốc (``intrinsics/default/cameras/<id>``,
``masks/default/cameras/<id>/ego``), không phải ``aux``, nên script mẫu không dùng thẳng được.

``train.nurec`` gọi file này (``rectify_front``) và chỉ đưa clip đã rectify cho bước suy luận
của NuRec; refine và eval vẫn đọc clip gốc nên số đo so được với run không rectify.

    <ncore-python> tools/rectify_ncore_camera.py --clip clip.json --out-dir out --camera camera_front_left_00
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ncore.impl.data.stores import IndexedTarStore, consolidate_compressed_metadata
from ncore.impl.data.types import (
    FThetaCameraModelParameters,
    ShutterType,
    encode_camera_model_parameters,
)
from ncore.impl.sensors.camera import CameraModel

INPAINT_RADIUS = 7.0
INPAINT_DILATE_PX = 3


def log(message: str) -> None:
    print(message, flush=True)


def load_target(path: Path) -> FThetaCameraModelParameters:
    """Đọc camera đích F-theta từ JSON (``camera_front_wide_120fov`` lấy ra từ clip NVIDIA)."""
    entry = json.loads(path.read_text())
    return FThetaCameraModelParameters(
        resolution=np.asarray(entry["resolution"], dtype=np.uint64),
        shutter_type=ShutterType.GLOBAL,
        external_distortion_parameters=None,
        principal_point=np.asarray(entry["principal_point"], dtype=np.float32),
        reference_poly=FThetaCameraModelParameters.PolynomialType[entry["reference_poly"]],
        pixeldist_to_angle_poly=np.asarray(entry["pixeldist_to_angle_poly"], dtype=np.float32),
        angle_to_pixeldist_poly=np.asarray(entry["angle_to_pixeldist_poly"], dtype=np.float32),
        max_angle=float(entry["max_angle"]),
        linear_cde=np.asarray(entry["linear_cde"], dtype=np.float32),
    )


def build_grid(
    source: dict, target: FThetaCameraModelParameters
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bản đồ remap từ ảnh đích về ảnh nguồn pinhole, kèm mặt nạ pixel đích nhìn thấy nguồn.

    NCore đặt tâm pixel ở ``+0.5``; ``cv2.remap`` đặt ở số nguyên, nên trừ ``0.5`` ở nguồn.
    """
    if any(float(c) != 0.0 for c in source["radial_coeffs"]):
        sys.exit("camera nguồn có méo xuyên tâm; script chỉ rectify pinhole không méo")
    fx, fy = source["focal_length"]
    cx, cy = source["principal_point"]
    src_w, src_h = source["resolution"]
    tw, th = (int(v) for v in target.resolution)
    model = CameraModel.from_parameters(target, device="cpu", dtype=torch.float64)
    ys, xs = torch.meshgrid(
        torch.arange(th, dtype=torch.float64), torch.arange(tw, dtype=torch.float64), indexing="ij"
    )
    rays = model.image_points_to_camera_rays(torch.stack([xs, ys], -1).reshape(-1, 2) + 0.5)
    rays = torch.nn.functional.normalize(rays, dim=-1).numpy()
    ok = rays[:, 2] > 1e-6
    z = np.where(ok, rays[:, 2], 1.0)
    map_x = fx * rays[:, 0] / z + cx - 0.5
    map_y = fy * rays[:, 1] / z + cy - 0.5
    ok &= (map_x >= 0) & (map_x <= src_w - 1) & (map_y >= 0) & (map_y <= src_h - 1)
    map_x = np.where(ok, map_x, -1.0).astype(np.float32).reshape(th, tw)
    map_y = np.where(ok, map_y, -1.0).astype(np.float32).reshape(th, tw)
    return map_x, map_y, ok.reshape(th, tw)


def inpaint(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Điền phần ngoài trường nhìn nguồn bằng Telea (khuyến nghị của NVIDIA; không để đen)."""
    mask = (~valid).astype(np.uint8) * 255
    kernel = np.ones((INPAINT_DILATE_PX * 2 + 1,) * 2, dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return cv2.inpaint(image, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)


def zarray_for(size: int) -> bytes:
    """``.zarray`` của một mục ``|S<size>`` không chia chunk (như writer của NCore)."""
    return json.dumps(
        {"chunks": [], "compressor": None, "dtype": f"|S{size}", "fill_value": "",
         "filters": None, "order": "C", "shape": [], "zarr_format": 2}
    ).encode()  # fmt: skip


_GRID = {}  # map_x, map_y, valid: đặt trước khi fork để các tiến trình con dùng chung


def rectify_jpeg(data: bytes) -> bytes:
    """Rectify một ảnh JPEG nguồn: remap, inpaint ngoài trường nhìn, mã hoá lại."""
    map_x, map_y, valid = _GRID["map_x"], _GRID["map_y"], _GRID["valid"]
    src = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    out = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    out = inpaint(out, valid)
    return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True, help="JSON của clip NCore V4")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--camera", required=True, help="sensor NCore cần rectify")
    parser.add_argument("--target", default=None, help="JSON intrinsics đích (mặc định: kèm theo)")
    args = parser.parse_args()

    clip_path = Path(args.clip)
    meta = json.loads(clip_path.read_text())
    in_dir, out_dir = clip_path.parent, Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stores = [c["path"] for c in meta["component_stores"]]
    cam_store = next(p for p in stores if p.endswith(f"-{args.camera}.zarr.itar"))
    base_store = next(p for p in stores if p.endswith(".ncore4.zarr.itar"))

    target_json = Path(args.target) if args.target else Path(__file__).with_name("nv_front_wide_120.json")
    target = load_target(target_json)

    base_in = IndexedTarStore(str(in_dir / base_store), mode="r")
    intr_key = f"intrinsics/default/cameras/{args.camera}/.zattrs"
    source = json.loads(bytes(base_in[intr_key]))["camera_model_parameters"]
    map_x, map_y, valid = build_grid(source, target)
    log(f"nguồn {source['resolution']} -> đích {list(map(int, target.resolution))}, "
        f"pixel thấy nguồn {valid.mean() * 100:.1f}%")

    # ---- ảnh
    cam_in = IndexedTarStore(str(in_dir / cam_store), mode="r")
    cam_out = IndexedTarStore(str(out_dir / cam_store), mode="w")
    prefix = f"cameras/{args.camera}/frames/"
    image_keys = []
    for key in cam_in.keys():
        if key == ".zmetadata.cbor.xz":
            continue
        parts = key.split("/")
        if key.startswith(prefix) and len(parts) == 6 and parts[4:] == ["image", "0"]:
            image_keys.append(key)
        elif key.startswith(prefix) and len(parts) == 6 and parts[4:] == ["image", ".zarray"]:
            continue  # ghi lại cùng ảnh, vì kích thước JPEG đổi
        else:
            cam_out[key] = bytes(cam_in[key])
    _GRID.update(map_x=map_x, map_y=map_y, valid=valid)
    # Telea đơn luồng mất cả giây mỗi ảnh; ảnh độc lập nhau nên chia cho các nhân
    with multiprocessing.get_context("fork").Pool(min(16, os.cpu_count() or 1)) as pool:
        results = pool.imap(rectify_jpeg, (bytes(cam_in[k]) for k in image_keys), chunksize=4)
        for frames, (key, jpeg) in enumerate(zip(image_keys, results), 1):
            cam_out[key] = jpeg
            cam_out["/".join(key.split("/")[:5]) + "/.zarray"] = zarray_for(len(jpeg))
            if frames % 100 == 0:
                log(f"  {frames} ảnh")
    frames = len(image_keys)
    consolidate_compressed_metadata(cam_out)
    cam_out.close()
    log(f"đã rectify {frames} ảnh")

    # ---- intrinsics và mask ego (itar gốc)
    base_out = IndexedTarStore(str(out_dir / base_store), mode="w")
    mask_key = f"masks/default/cameras/{args.camera}/ego/0"
    for key in base_in.keys():
        if key == ".zmetadata.cbor.xz":
            continue
        if key == intr_key:
            base_out[key] = json.dumps(encode_camera_model_parameters(target), indent=4).encode()
        elif key == mask_key:
            mask = np.asarray(Image.open(io.BytesIO(bytes(base_in[key]))))
            out = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=255)  # fmt: skip
            out[~valid] = 255  # ngoài trường nhìn nguồn: không có dữ liệu thật, loại khỏi loss
            buffer = io.BytesIO()
            Image.fromarray(out).save(buffer, format="png", optimize=True)
            base_out[key] = buffer.getvalue()
            base_out[f"masks/default/cameras/{args.camera}/ego/.zarray"] = zarray_for(
                len(buffer.getvalue())
            )
        elif key == f"masks/default/cameras/{args.camera}/ego/.zarray":
            continue
        else:
            base_out[key] = bytes(base_in[key])
    consolidate_compressed_metadata(base_out)
    base_out.close()

    # ---- JSON và itar còn lại
    for entry in meta["component_stores"]:
        path = entry["path"]
        if path in (cam_store, base_store):
            entry["md5"] = md5_of(out_dir / path)
        else:
            link = out_dir / path
            if not link.exists():
                os.symlink((in_dir / path).resolve(), link)
    (out_dir / clip_path.name).write_text(json.dumps(meta, indent=2))
    (out_dir / "valid_mask.png").write_bytes(
        cv2.imencode(".png", valid.astype(np.uint8) * 255)[1].tobytes()
    )
    log(f"xong: {out_dir / clip_path.name}")


if __name__ == "__main__":
    main()
