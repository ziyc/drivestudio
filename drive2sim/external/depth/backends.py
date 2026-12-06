"""Bảng backend ước lượng độ sâu đơn mắt cho ``init.depth`` (G2).

File này chứa:
- ``BackendInfo``: mô tả một backend (model, licence, VRAM, tiêu cự tham chiếu để chỉnh tỉ lệ).
- ``BACKENDS``: bảng tên backend → ``BackendInfo``. Môi trường chính đọc bảng này (thuần Python)
  để kiểm tham số và ghi báo cáo, không nạp PyTorch.
- ``load_backend``: dựng backend để suy depth (chỉ gọi trong worker; nạp PyTorch khi cần).
- ``DepthAnythingV2Backend``, ``FakeBackend``.

Backend đầu tiên ``da2_metric_outdoor_small``: Depth Anything V2 Metric Outdoor Small (Yang và
cộng sự, NeurIPS 2024; checkpoint ``depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf``),
fine-tune metric trên Virtual KITTI 2, depth tối đa 80 m. Chọn vì: licence Apache-2.0 cho cả code
và checkpoint Small (bản Base, Large là CC-BY-NC-4.0); 24,8 triệu tham số, chạy trên GPU 4 GB và
cả CPU (VRAM chưa đo trên model thật); có sẵn trong
``transformers`` (>= 4.45) nên không phải chốt mã nguồn ngoài. Giới hạn: mô hình học trên ảnh
pinhole của Virtual KITTI, nên độ chính xác tỉ lệ trên camera thật cần đo.
Tham số ``focal_scale`` của ``init.depth``
cho phép chỉnh tường minh, không tự giả định scale theo tiêu cự); với ảnh mắt cá kết
quả chưa được đo.

Ứng viên backend thứ hai (chưa làm): Metric3D v2 ViT-S (BSD-2-Clause), nhận tiêu cự camera nên
ít phụ thuộc tiêu cự lúc train hơn. UniDepth (CC-BY-NC-4.0) bị loại vì licence.

``FakeBackend`` (``fake``) trả depth hằng số, chỉ để test đường job/result và phần hợp nhất mà
không cần PyTorch.
"""

from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass(frozen=True)
class BackendInfo:
    """Mô tả một backend depth.

    Attributes:
        name: Tên trong ``BACKENDS``.
        model_id: Checkpoint Hugging Face, hoặc ``""`` với backend giả.
        licence: Licence của code và checkpoint.
        params_m: Số tham số (triệu).
        vram_mb: VRAM ước lượng khi suy một ảnh (megabyte); 0 với backend giả.
        ref_fx_norm: Tiêu cự chuẩn hoá theo chiều rộng ảnh (``fx / rộng``) của dữ liệu train
            metric, để chỉnh tỉ lệ depth theo camera thật; ``None`` nếu backend đã nhận tiêu cự.
        max_depth: Depth lớn nhất backend trả (mét).
    """

    name: str
    model_id: str
    licence: str
    params_m: float
    vram_mb: int
    ref_fx_norm: Optional[float]
    max_depth: float


BACKENDS: dict[str, BackendInfo] = {
    "da2_metric_outdoor_small": BackendInfo(
        name="da2_metric_outdoor_small",
        model_id="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        licence="Apache-2.0",
        params_m=24.8,
        vram_mb=0,
        # Virtual KITTI 2: fx = 725.0087 px, ảnh rộng 1242 px.
        ref_fx_norm=725.0087 / 1242.0,
        max_depth=80.0,
    ),
    "fake": BackendInfo(
        name="fake",
        model_id="",
        licence="-",
        params_m=0.0,
        vram_mb=0,
        ref_fx_norm=None,
        max_depth=1000.0,
    ),
}


class DepthBackend(Protocol):
    """Giao diện chung: một ảnh RGB → depth metric (mét) cùng kích thước ảnh."""

    def predict(self, image: object) -> object:
        """Suy depth.

        Args:
            image: Mảng ``uint8`` ``H×W×3`` (RGB).

        Returns:
            Mảng ``float32`` ``H×W``, mét.
        """


class FakeBackend:
    """Backend giả: depth hằng số ``value`` mét ở mọi pixel (chỉ dùng trong test)."""

    def __init__(self, value: float = 10.0) -> None:
        self.value = float(value)

    def predict(self, image: object) -> object:
        """Trả depth hằng số cùng kích thước ảnh."""
        import numpy as np

        return np.full(image.shape[:2], self.value, dtype=np.float32)


class DepthAnythingV2Backend:
    """Depth Anything V2 metric qua ``transformers`` (``AutoModelForDepthEstimation``)."""

    def __init__(self, model_id: str, device: str = "auto") -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

    def predict(self, image: object) -> object:
        """Suy depth rồi nội suy song tuyến về kích thước ảnh vào."""
        import torch

        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            predicted = self.model(**inputs).predicted_depth  # (1, h, w), mét
        depth = torch.nn.functional.interpolate(
            predicted[:, None], size=image.shape[:2], mode="bilinear", align_corners=False
        )[0, 0]
        return depth.float().cpu().numpy()


def load_backend(name: str, device: str = "auto", fake_value: float = 10.0) -> DepthBackend:
    """Dựng backend theo tên.

    Raises:
        ValueError: Nếu tên không có trong ``BACKENDS``.
    """
    if name not in BACKENDS:
        raise ValueError(f"backend depth {name!r} chưa có; các backend: {', '.join(BACKENDS)}")
    if name == "fake":
        return FakeBackend(fake_value)
    return DepthAnythingV2Backend(BACKENDS[name].model_id, device)
