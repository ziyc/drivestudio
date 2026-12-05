r"""So chuyển động đã học của vật động BezierGS với box 3D của dataset, từ checkpoint của một run.

Với mỗi vật trong ``BezierNodes``: hướng của từng bước dời so với bước dời của box (cosin, 1 là
cùng hướng), tỉ lệ độ dài bước, sai lệch độ dời kể từ khung box đầu (mét) và sai số khi coi vật là
vật cứng. Cách tính: ``recon/tools/bezier_export.py`` (``trajectory_check``). Checkpoint phải có
``instances_trans`` (train bằng bản code từ 30/11/2026 trở đi).

    python -m drive2sim.recon.tools.check_bezier_motion \
        --ckpt <thư mục train>/checkpoint_final.pth [--out bezier_motion.json]

In một bảng mỗi vật một dòng và dòng tổng kết; ``--out`` ghi thêm JSON (danh sách dict như
``trajectory_check`` trả về, cộng khoá ``summary``). Mã thoát 0 kể cả khi có vật đi sai hướng: tool
chỉ đo, người đọc tự kết luận.
"""

import argparse
import json
from typing import Optional

import torch

from drive2sim.recon.tools import bezier_export

# Vật có bước dời đã học lệch hướng box hơn mức này (cos < 0,9, khoảng 25°) được đếm là sai hướng.
WRONG_HEADING_COS = 0.9


def summarize(report: list[dict]) -> dict:
    """Tổng kết các vật có ít nhất một bước để so hướng.

    Args:
        report: Kết quả của ``bezier_export.trajectory_check``.

    Returns:
        ``moving_actors`` (số vật có bước so được), ``wrong_heading`` (track id của vật có
        ``heading_cos_min`` dưới ``WRONG_HEADING_COS``), ``heading_cos_mean`` (trung bình các vật),
        ``position_error_max_m`` (lớn nhất các vật). Không có vật nào thì hai số cuối là ``None``.
    """
    moving = [row for row in report if row["box_steps"] > 0]

    def _mean(values: list[float]) -> Optional[float]:
        return sum(values) / len(values) if values else None

    return {
        "moving_actors": len(moving),
        "wrong_heading": [
            row["track_id"] for row in moving if row["heading_cos_min"] < WRONG_HEADING_COS
        ],
        "heading_cos_mean": _mean([row["heading_cos_mean"] for row in moving]),
        "position_error_max_m": max((row["position_error_max_m"] for row in moving), default=None),
    }


def _fmt(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.3f}"


def main() -> None:
    """Đọc checkpoint, in bảng so sánh, ghi JSON nếu có ``--out``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out")
    parser.add_argument("--min_opacity", type=float, default=0.005)
    args = parser.parse_args()
    # Checkpoint do chính stage train của tool ghi ra, không phải file của bên thứ ba.
    models = torch.load(args.ckpt, map_location="cpu", weights_only=False)["models"]
    if "BezierNodes" not in models:
        raise SystemExit("checkpoint không có BezierNodes (run không dùng method beziergs)")
    state = {key: value.detach().cpu().numpy() for key, value in models["BezierNodes"].items()}
    report = bezier_export.trajectory_check(state, args.min_opacity)
    columns = (
        "heading_cos_mean",
        "heading_cos_min",
        "speed_ratio_median",
        "position_error_max_m",
        "rigid_residual_m",
    )
    print("track_id      box_frames  box_steps  " + "  ".join(columns))
    for row in report:
        values = "  ".join(f"{_fmt(row[name]):>{len(name)}}" for name in columns)
        print(f"{row['track_id']:<12}  {row['box_frames']:>10}  {row['box_steps']:>9}  {values}")
    summary = summarize(report)
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w") as file:
            json.dump({"actors": report, "summary": summary}, file, indent=2)


if __name__ == "__main__":
    main()
