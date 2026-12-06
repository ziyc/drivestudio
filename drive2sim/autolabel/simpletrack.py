"""Adapter SimpleTrack upstream chạy trong môi trường worker riêng của G3.

``track_with_simpletrack`` chuyển Detection world sang FrameData/BBox của upstream và chạy một
MOTModel cho mỗi lớp, tránh ghép khác lớp. ``main`` đọc/ghi JSON cho hậu xử lý ở môi trường nhẹ.
Xem CONTRACTS mục chuẩn bị cảnh; mã upstream giữ ở bản cài riêng, không chép vào package.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

from drive2sim.autolabel.detection import Detection

SIMPLETRACK_COMMIT = "05c96bb7ed98fc179856f327544612a66c839b5e"


def track_with_simpletrack(
    detections: list[Detection],
    timestamps_us: list[int],
    num_frames: int,
    min_hits: int = 3,
    max_age: int = 3,
) -> list[Detection]:
    """Chạy Kalman + GIoU bipartite của SimpleTrack trên mọi khung, kể cả khung rỗng.

    Args:
        detections: Box world trước khi tracking.
        timestamps_us: Mốc micro giây; thiếu thì dùng khoảng cách 0,1 giây và ghi rõ ở report.
        num_frames: Số khung của cảnh để tracker già đi đúng ở khung không có detector.
        min_hits: Số lần cập nhật tối thiểu để sinh track.
        max_age: Số khung không cập nhật được giữ sống theo quy tắc upstream.

    Returns:
        Box hợp lệ có ID riêng theo lớp; pose/kích thước theo trạng thái Kalman upstream.

    Raises:
        ImportError: Nếu worker chưa có SimpleTrack hoặc thư viện số học.
        ValueError: Nếu timestamps không tăng nghiêm ngặt.
    """
    import numpy as np
    import yaml
    from mot_3d.data_protos import Validity
    from mot_3d.frame_data import FrameData
    from mot_3d.mot import MOTModel

    source = Path(os.environ["D2S_SIMPLETRACK_DIR"])
    config_path = source / "configs" / "nu_configs" / "giou.yaml"
    config = yaml.safe_load(config_path.read_text("utf-8"))
    config["running"]["min_hits_to_birth"] = min_hits
    config["running"]["max_age_since_update"] = max_age
    if timestamps_us and (
        len(timestamps_us) != num_frames
        or any(b <= a for a, b in zip(timestamps_us, timestamps_us[1:]))
    ):
        raise ValueError("timestamps phải đủ mọi khung và tăng nghiêm ngặt")
    result = []
    for name in sorted({box.class_name for box in detections}):
        model = MOTModel(config)
        for frame in range(num_frames):
            boxes = [box for box in detections if box.frame == frame and box.class_name == name]
            arrays = [np.asarray([*box.center, box.yaw, *box.size, box.score]) for box in boxes]
            timestamp = timestamps_us[frame] / 1e6 if timestamps_us else frame / 10
            data = FrameData(
                arrays,
                np.eye(4),
                time_stamp=timestamp,
                det_types=[name] * len(boxes),
                aux_info={"is_key_frame": True},
            )
            for box, track_id, state, _ in model.frame_mot(data):
                if not Validity.valid(state):
                    continue
                result.append(
                    Detection(
                        frame,
                        name,
                        float(box.s or 0),
                        (float(box.x), float(box.y), float(box.z)),
                        (float(box.l), float(box.w), float(box.h)),
                        float(box.o),
                        f"{name}_{track_id}",
                    )
                )
    return result


def main(argv: Optional[list[str]] = None) -> int:
    """Chuyển JSON của tiến trình chính qua SimpleTrack đã cài ở worker."""
    parser = argparse.ArgumentParser(description="SimpleTrack adapter")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    source = Path(os.environ["D2S_SIMPLETRACK_DIR"])
    sys.path.insert(0, str(source))
    data = json.loads(args.input.read_text("utf-8"))
    boxes = track_with_simpletrack(
        [Detection.from_json(item) for item in data["detections"]],
        data["timestamps_us"],
        data["num_frames"],
        data["min_hits"],
        data["max_age"],
    )
    args.output.write_text(json.dumps({"detections": [box.to_json() for box in boxes]}), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
