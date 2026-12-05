"""Box 3D một khung do backend gán nhãn tự động trả về (trước khi tracking).

File này chứa ``Detection`` và hai hàm đổi qua lại với ma trận ``obj_to_world`` 4×4.
"""

import math
from dataclasses import dataclass, replace
from typing import Optional

Matrix4 = list[list[float]]


@dataclass(frozen=True)
class Detection:
    """Một box 3D trong hệ ``world`` của cảnh ở một khung.

    Attributes:
        frame: Chỉ số khung (từ 0).
        class_name: Lớp chuẩn (``classes.CANONICAL_CLASSES``).
        score: Độ tin cậy trong ``[0, 1]``.
        center: Tâm box ``(x, y, z)`` trong world, mét.
        size: Kích thước ``(dài, rộng, cao)``, mét.
        yaw: Góc quay quanh trục z của world, radian.
        track_id: ID theo dõi do backend hoặc tracker gán; ``None`` khi chưa có.
    """

    frame: int
    class_name: str
    score: float
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float
    track_id: Optional[str] = None

    def with_track(self, track_id: str) -> "Detection":
        """Bản sao gắn ``track_id``."""
        return replace(self, track_id=track_id)

    def to_json(self) -> dict[str, object]:
        """Dạng JSON (``detections.json`` của worker)."""
        return {
            "frame": self.frame,
            "class_name": self.class_name,
            "score": self.score,
            "center": list(self.center),
            "size": list(self.size),
            "yaw": self.yaw,
            "track_id": self.track_id,
        }

    @classmethod
    def from_json(cls, data: dict) -> "Detection":
        """Đọc lại từ ``to_json``."""
        c, s = data["center"], data["size"]
        track = data.get("track_id")
        return cls(
            frame=int(data["frame"]),
            class_name=str(data["class_name"]),
            score=float(data.get("score", 1.0)),
            center=(float(c[0]), float(c[1]), float(c[2])),
            size=(float(s[0]), float(s[1]), float(s[2])),
            yaw=float(data["yaw"]),
            track_id=None if track is None else str(track),
        )


def yaw_matrix(yaw: float, center: tuple[float, float, float]) -> Matrix4:
    """Ma trận ``obj_to_world`` từ yaw và tâm."""
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        [c, -s, 0.0, center[0]],
        [s, c, 0.0, center[1]],
        [0.0, 0.0, 1.0, center[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def matrix_yaw_center(matrix: Matrix4) -> tuple[float, tuple[float, float, float]]:
    """Yaw (theo trục x của vật chiếu lên mặt đất) và tâm của ``obj_to_world``."""
    yaw = math.atan2(matrix[1][0], matrix[0][0])
    return yaw, (float(matrix[0][3]), float(matrix[1][3]), float(matrix[2][3]))


def wrap_angle(angle: float) -> float:
    """Đưa góc về ``(-pi, pi]``."""
    return math.atan2(math.sin(angle), math.cos(angle))
