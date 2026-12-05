"""Kiểm tra bộ nhớ mask nhị phân và dữ liệu từng ảnh mà trainer nhận.

Camera giả dùng PNG có giá trị 0, 128 và 255 để kiểm tra phép lấy vùng dương như loader cũ.
So sánh mask boolean với bản lưu float32 ở nhiều hệ số resize, trên CPU và CUDA nếu có.
"""

import copy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("omegaconf")

from PIL import Image  # noqa: E402

from drive2sim.recon.data.base.pixel_source import CameraData  # noqa: E402

MASK_NAMES = ("dynamic_masks", "human_masks", "vehicle_masks", "sky_masks")


def _make_camera(root: Path) -> CameraData:
    """Dựng camera hai khung để kiểm tra đường nạp mask và lấy ảnh thật của loader.

    Args:
        root: Thư mục tạm để ghi hai ảnh PNG dùng làm các loại mask.

    Returns:
        Camera có ảnh, calib đơn vị và đủ bốn loại mask để gọi ``get_image``.
    """
    camera = CameraData.__new__(CameraData)
    camera.load_size = [4, 6]
    camera.undistort = False
    camera.device = torch.device("cpu")
    camera.cam_id = 0
    camera.cam_name = "CAM_P_F"
    camera.intrinsics = torch.eye(3).repeat(2, 1, 1)
    camera.cam_to_worlds = torch.eye(4).repeat(2, 1, 1)
    camera.images = torch.zeros(2, 4, 6, 3)
    camera.normalized_time = None
    camera.unique_img_idx = torch.arange(2)
    camera.egocar_mask = None
    camera.lidar_depth_maps = None
    camera.downscale_factor = 1.0
    pixels = np.resize(np.array([0, 128, 255], dtype=np.uint8), (4, 6))
    paths = []
    for frame in range(2):
        path = root / f"{frame}.png"
        Image.fromarray(np.roll(pixels, frame, axis=1)).save(path)
        paths.append(str(path))
    for name in ("dynamic", "human", "vehicle", "sky"):
        setattr(camera, f"{name}_mask_filepaths", paths)
    camera.load_dynamic_masks()
    camera.load_sky_masks()
    return camera


def test_binary_masks_keep_one_byte_per_pixel(tmp_path: Path) -> None:
    camera = _make_camera(tmp_path)
    for name in MASK_NAMES:
        mask = getattr(camera, name)
        assert mask.dtype == torch.bool
        assert mask.numel() * mask.element_size() == 2 * 4 * 6
        assert mask.any() and not mask.all()


@pytest.mark.parametrize("scale", [1.0, 0.5, 1.5])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mask_frames_match_float32_storage(
    tmp_path: Path,
    scale: float,
    device: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Máy không có CUDA")
    camera = _make_camera(tmp_path)
    camera.device = torch.device(device)
    camera.downscale_factor = scale
    for name in (*MASK_NAMES, "images", "intrinsics", "cam_to_worlds"):
        setattr(camera, name, getattr(camera, name).to(device))
    reference = copy.copy(camera)
    for name in MASK_NAMES:
        value = getattr(camera, name)
        setattr(reference, name, value.float())
        setattr(camera, name, value.bool())
    for frame in range(2):
        actual, _ = camera.get_image(frame)
        expected, _ = reference.get_image(frame)
        for name in MASK_NAMES:
            assert actual[name].dtype == torch.float32
            assert torch.equal(actual[name], expected[name])


def test_rgb_images_keep_uint8_and_match_float32_storage(tmp_path: Path) -> None:
    camera = _make_camera(tmp_path)
    img_paths = []
    expected_arrays = []
    for frame in range(2):
        arr = np.resize(np.arange(0, 256, 7, dtype=np.uint8), (4, 6, 3))
        arr = np.roll(arr, frame, axis=1)
        path = tmp_path / f"rgb_{frame}.png"
        Image.fromarray(arr).save(path)
        img_paths.append(str(path))
        expected_arrays.append(arr)
    camera.img_filepaths = np.array(img_paths)
    camera.load_images()
    assert camera.images.dtype == torch.uint8
    assert camera.images.numel() * camera.images.element_size() == 2 * 4 * 6 * 3
    reference = copy.copy(camera)
    reference.images = torch.from_numpy(np.stack(expected_arrays, axis=0)) / 255
    for scale in (1.0, 0.5):
        camera.downscale_factor = scale
        reference.downscale_factor = scale
        for frame in range(2):
            actual, _ = camera.get_image(frame)
            expected, _ = reference.get_image(frame)
            assert actual["pixels"].dtype == torch.float32
            assert torch.equal(actual["pixels"], expected["pixels"])
