"""Chấm điểm nhãn tự động so với box GT của cảnh (thuần Python).

Ba nhóm số liệu, theo lớp chuẩn; GT Cyclist của dataset lớp thô ánh xạ thành bicycle:

- **AP khoảng cách tâm**: ghép dự đoán giảm dần độ tin cậy với GT cùng lớp và khung ở ngưỡng
  0,5 / 1 / 2 / 4 m. Dùng precision envelope 101 mức recall và chuẩn hoá với ngưỡng 0,1.
  Đây không phải số đo chính thức của devkit nuScenes. mAP lấy trung bình lớp có GT.
- **ID switch**: với mỗi vật GT, đếm số lần ID dự đoán ghép với nó (ngưỡng 2 m) đổi giữa hai lần
  ghép liên tiếp; kèm tỉ lệ box GT được ghép.
- **Độ rung (jitter)**: trên mỗi track dự đoán, trung bình |Δ kích thước| (m), |Δ yaw| (rad) giữa
  hai khung liên tiếp và độ lớn sai phân bậc hai của tâm (m, gia tốc theo khung).

Có thể lọc theo bán kính quanh xe (``max_range``) khi truyền vị trí xe từng khung, và lọc GT theo
vùng nhìn của các camera mà backend dùng (``visible``): backend chỉ camera chạy một camera trước
không bị chấm trên GT phía sau xe (giống nuScenes chỉ chấm GT có thể thấy).

File này chứa ``EvalBox``, ``load_instances_boxes``, ``average_precision``, ``evaluate``,
``evaluate_artifact``.
"""

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from drive2sim.autolabel.classes import canonical_class
from drive2sim.autolabel.detection import Detection, matrix_yaw_center, wrap_angle

THRESHOLDS_M: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
TRACK_MATCH_M = 2.0
MIN_RECALL = 0.1
MIN_PRECISION = 0.1
DETECTIONS_FILE = "detections_tracked.json"


@dataclass(frozen=True)
class EvalBox:
    """Một box dùng để chấm điểm.

    Attributes:
        frame: Khung.
        group: Nhóm lớp chấm điểm.
        center: Tâm world.
        size: ``(dài, rộng, cao)``.
        yaw: Yaw world.
        track_id: ID vật.
        score: Độ tin cậy (GT là 1).
    """

    frame: int
    group: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float
    track_id: str
    score: float = 1.0


def load_instances_boxes(instances_dir: Path) -> list[EvalBox]:
    """Đọc ``instances_info.json`` (mọi từ vựng lớp) thành ``EvalBox``; bỏ lớp không thuộc nhóm."""
    info = json.loads((instances_dir / "instances_info.json").read_text("utf-8"))
    boxes: list[EvalBox] = []
    for key, value in info.items():
        group = canonical_class(str(value.get("class_name", "")))
        if group is None:
            continue
        ann = value["frame_annotations"]
        for frame, matrix, size in zip(ann["frame_idx"], ann["obj_to_world"], ann["box_size"]):
            yaw, center = matrix_yaw_center(matrix)
            boxes.append(
                EvalBox(
                    int(frame),
                    group,
                    center,
                    (float(size[0]), float(size[1]), float(size[2])),
                    yaw,
                    str(key),
                )
            )
    return boxes


def detections_to_eval(detections: Sequence[Detection]) -> list[EvalBox]:
    """Đổi ``Detection`` (có ``track_id``) sang ``EvalBox``; bỏ lớp không thuộc nhóm."""
    out = []
    for det in detections:
        group = canonical_class(det.class_name)
        if group is None:
            continue
        out.append(
            EvalBox(
                det.frame,
                group,
                det.center,
                det.size,
                det.yaw,
                det.track_id or f"det_{len(out)}",
                det.score,
            )
        )
    return out


def _bev(a: EvalBox, b: EvalBox) -> float:
    return math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1])


def _match(
    gt: Sequence[EvalBox], pred: Sequence[EvalBox], threshold: float
) -> tuple[list[bool], dict[int, int]]:
    """Ghép tham lam theo độ tin cậy giảm dần; trả cờ TP theo thứ tự ``pred`` đã sắp và ghép."""
    gt_by_frame: dict[int, list[int]] = {}
    for index, box in enumerate(gt):
        gt_by_frame.setdefault(box.frame, []).append(index)
    taken: set[int] = set()
    flags: list[bool] = []
    pairs: dict[int, int] = {}  # chỉ số pred (đã sắp) → chỉ số gt
    for pi, box in enumerate(pred):
        best, best_d = -1, threshold
        for gi in gt_by_frame.get(box.frame, ()):
            if gi in taken or box.group != gt[gi].group:
                continue
            d = _bev(box, gt[gi])
            if d <= best_d:
                best, best_d = gi, d
        if best >= 0:
            taken.add(best)
            pairs[pi] = best
        flags.append(best >= 0)
    return flags, pairs


def average_precision(flags: Sequence[bool], num_gt: int) -> float:
    """Tính AP precision envelope 101 mức từ cờ TP đã sắp giảm dần độ tin cậy."""
    if num_gt == 0:
        return float("nan")
    tp = 0
    precision: list[float] = []
    recall: list[float] = []
    for i, flag in enumerate(flags, start=1):
        tp += int(flag)
        precision.append(tp / i)
        recall.append(tp / num_gt)
    samples = [i / 100 for i in range(101)]
    interp: list[float] = []
    for r in samples:
        candidates = [p for p, rr in zip(precision, recall) if rr >= r]
        interp.append(max(candidates) if candidates else 0.0)
    kept = [p for p, r in zip(interp, samples) if r > MIN_RECALL]
    kept = [max(0.0, p - MIN_PRECISION) for p in kept]
    return sum(kept) / len(kept) / (1.0 - MIN_PRECISION) if kept else 0.0


def _filter_range(
    boxes: Sequence[EvalBox],
    ego_xy: Optional[Sequence[tuple[float, float]]],
    max_range: Optional[float],
) -> list[EvalBox]:
    if ego_xy is None or max_range is None:
        return list(boxes)
    out = []
    for box in boxes:
        if 0 <= box.frame < len(ego_xy):
            ex, ey = ego_xy[box.frame]
            if math.hypot(box.center[0] - ex, box.center[1] - ey) <= max_range:
                out.append(box)
    return out


def _id_switches(gt: Sequence[EvalBox], pred: Sequence[EvalBox]) -> dict[str, object]:
    ordered = sorted(pred, key=lambda b: -b.score)
    _, pairs = _match(gt, ordered, TRACK_MATCH_M)
    matched: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for pi, gi in pairs.items():
        matched.setdefault((gt[gi].group, gt[gi].track_id), []).append(
            (gt[gi].frame, ordered[pi].track_id)
        )
    switches = 0
    for seq in matched.values():
        seq.sort()
        switches += sum(1 for a, b in zip(seq, seq[1:]) if a[1] != b[1])
    return {
        "id_switches": switches,
        "gt_objects": len({b.track_id for b in gt}),
        "gt_boxes": len(gt),
        "gt_boxes_matched": len(pairs),
        "match_rate": (len(pairs) / len(gt)) if gt else None,
    }


def _jitter(pred: Sequence[EvalBox]) -> dict[str, Optional[float]]:
    by_track: dict[tuple[str, str], list[EvalBox]] = {}
    for box in pred:
        by_track.setdefault((box.group, box.track_id), []).append(box)
    size_d: list[float] = []
    yaw_d: list[float] = []
    acc: list[float] = []
    for boxes in by_track.values():
        boxes.sort(key=lambda b: b.frame)
        for a, b in zip(boxes, boxes[1:]):
            if b.frame != a.frame + 1:
                continue
            size_d.append(sum(abs(a.size[i] - b.size[i]) for i in range(3)) / 3)
            yaw_d.append(abs(wrap_angle(b.yaw - a.yaw)))
        for a, b, c in zip(boxes, boxes[1:], boxes[2:]):
            if b.frame != a.frame + 1 or c.frame != b.frame + 1:
                continue
            acc.append(
                math.sqrt(
                    sum((a.center[i] - 2 * b.center[i] + c.center[i]) ** 2 for i in range(3))
                )
            )

    def mean(values: list[float]) -> Optional[float]:
        return sum(values) / len(values) if values else None

    return {
        "size_change_m": mean(size_d),
        "yaw_change_rad": mean(yaw_d),
        "center_accel_m": mean(acc),
    }


def evaluate(
    gt: Sequence[EvalBox],
    pred: Sequence[EvalBox],
    ego_xy: Optional[Sequence[tuple[float, float]]] = None,
    max_range: Optional[float] = None,
    visible: Optional[Callable[[EvalBox], bool]] = None,
    visible_label: Optional[str] = None,
) -> dict[str, object]:
    """Tính AP theo nhóm và ngưỡng, ID switch, độ rung.

    Args:
        gt: Box GT.
        pred: Box dự đoán (có ``track_id``, ``score``).
        ego_xy: Vị trí xe trên mặt đất theo khung, để lọc theo bán kính.
        max_range: Bán kính lọc (m); ``None`` thì không lọc.
        visible: Chỉ giữ GT mà hàm này trả ``True`` (tâm box rơi vào ảnh của camera backend
            dùng); ``None`` thì không lọc.
        visible_label: Mô tả bộ lọc ``visible`` ghi vào kết quả (ví dụ ``"cameras:CAM_FRONT"``).

    Returns:
        Dict JSON: ``ap`` (nhóm → ngưỡng → AP), ``map`` (nhóm → mAP), ``mAP``, ``tracking``,
        ``jitter``, ``thresholds_m``, ``max_range_m``.
    """
    gt = _filter_range(gt, ego_xy, max_range)
    pred = _filter_range(pred, ego_xy, max_range)
    if visible is not None:
        gt = [box for box in gt if visible(box)]
    groups = sorted({b.group for b in gt})
    ap: dict[str, dict[str, Optional[float]]] = {}
    group_map: dict[str, Optional[float]] = {}
    for group in groups:
        g = [b for b in gt if b.group == group]
        p = sorted((b for b in pred if b.group == group), key=lambda b: -b.score)
        ap[group] = {}
        for threshold in THRESHOLDS_M:
            flags, _ = _match(g, p, threshold)
            ap[group][str(threshold)] = round(average_precision(flags, len(g)), 4)
        values = [v for v in ap[group].values() if v is not None]
        group_map[group] = round(sum(values) / len(values), 4) if values else None
    maps = [v for v in group_map.values() if v is not None]
    return {
        "protocol": "center_distance_101point_envelope_v1",
        "thresholds_m": list(THRESHOLDS_M),
        "max_range_m": max_range,
        "gt_filter": visible_label,
        "ap": ap,
        "map": group_map,
        "mAP": round(sum(maps) / len(maps), 4) if maps else None,
        "num_gt": len(gt),
        "num_pred": len(pred),
        "tracking": _id_switches(gt, pred),
        "jitter": _jitter(pred),
    }


def load_artifact_predictions(artifact_dir: Path) -> list[EvalBox]:
    """Box dự đoán của một artifact ``prep.autolabel``.

    Ưu tiên ``detections_tracked.json`` (có độ tin cậy); không có thì đọc ``instances/``.
    """
    path = artifact_dir / DETECTIONS_FILE
    if path.is_file():
        data = json.loads(path.read_text("utf-8"))
        return detections_to_eval([Detection.from_json(item) for item in data["detections"]])
    return load_instances_boxes(artifact_dir / "instances")


def evaluate_artifact(
    scene_root: Path,
    artifact_dir: Path,
    ego_xy: Optional[Sequence[tuple[float, float]]] = None,
    max_range: Optional[float] = None,
    visible: Optional[Callable[[EvalBox], bool]] = None,
    visible_label: Optional[str] = None,
) -> Optional[dict[str, object]]:
    """Chấm artifact so với ``instances/`` GT của cảnh; ``None`` nếu cảnh không có GT."""
    gt_dir = scene_root / "instances"
    if not (gt_dir / "instances_info.json").is_file():
        return None
    return evaluate(
        load_instances_boxes(gt_dir),
        load_artifact_predictions(artifact_dir),
        ego_xy,
        max_range,
        visible,
        visible_label,
    )
