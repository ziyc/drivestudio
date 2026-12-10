"""Kiểm tra điểm, màu và số lần lọc màu LiDAR khi khởi tạo vật thể.

Cảnh giả có hai khung, ba xe cùng hoạt động và một vật khác loại không hoạt động.
Màu và thứ tự điểm phải giữ nguyên, nhưng mỗi khung chỉ cần lọc bảng màu toàn cảnh một lần.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch3d")
pytest.importorskip("omegaconf")

from drive2sim.recon.data.base.scene_dataset import ModelType  # noqa: E402
from drive2sim.recon.data.driving_dataset import DrivingDataset  # noqa: E402


class _Colors:
    """Đếm số lần đọc bảng màu toàn cảnh và trả màu thật cho phép kiểm tra.

    Attributes:
        values: Màu khác nhau cho từng điểm để phát hiện việc ghép sai thứ tự.
        reads: Số lần dùng mask khung để đọc bảng màu toàn cảnh.
    """

    def __init__(self) -> None:
        self.values: torch.Tensor = torch.arange(36).reshape(12, 3).float() / 255
        self.reads: int = 0

    def __getitem__(self, mask: torch.Tensor) -> torch.Tensor:
        self.reads += 1
        return self.values[mask]


class _Lidar:
    """Cung cấp sáu điểm mỗi khung, mỗi xe chứa hai điểm.

    Attributes:
        colors: Bảng màu có bộ đếm để đo số lần lọc theo khung.
    """

    def __init__(self) -> None:
        self.colors: _Colors = _Colors()

    def get_lidar_rays(self, frame: int) -> dict[str, torch.Tensor]:
        """Trả điểm và mask chọn đúng sáu hàng của khung trong bảng màu.

        Args:
            frame: Chỉ số khung, nhận 0 hoặc 1.

        Returns:
            Các tensor có cùng trường mà ``get_init_objects`` đọc từ nguồn LiDAR thật.
        """
        points = torch.zeros(6, 3)
        points[:, 0] = torch.tensor([0, 0.5, 2, 2.5, 4, 4.5])
        selected = torch.zeros(12, dtype=torch.bool)
        selected[frame * 6 : (frame + 1) * 6] = True
        return {
            "lidar_origins": points,
            "lidar_viewdirs": torch.zeros_like(points),
            "lidar_ranges": torch.ones(6, 1),
            "lidar_mask": selected,
        }


def _make_dataset() -> SimpleNamespace:
    """Dựng dữ liệu hai khung để gọi hàm khởi tạo thật, không nạp ảnh hoặc GPU.

    Returns:
        Đối tượng có các trường mà ``DrivingDataset.get_init_objects`` cần.
    """
    poses = torch.eye(4).repeat(2, 4, 1, 1)
    poses[:, :3, 0, 3] = torch.tensor([0, 2, 4])
    active = torch.ones(2, 4, dtype=torch.bool)
    active[:, 3] = False
    return SimpleNamespace(
        type="phenikaa",
        frame_num=2,
        instance_num=4,
        lidar_source=_Lidar(),
        pixel_source=SimpleNamespace(
            per_frame_instance_mask=active,
            instances_model_types=torch.tensor(
                [ModelType.RigidNodes] * 3 + [ModelType.DeformableNodes]
            ),
            instances_pose=poses,
            instances_size=torch.full((4, 3), 2.0),
        ),
    )


@pytest.mark.parametrize("max_points", [2, 100])
def test_instance_colors_are_filtered_once_per_frame_without_changing_points(
    max_points: int,
) -> None:
    dataset = _make_dataset()
    generator = torch.Generator().manual_seed(7)
    sampled = [
        torch.randperm(4, generator=generator)[:max_points] if max_points < 4 else torch.arange(4)
        for _ in range(3)
    ]
    with torch.random.fork_rng():
        torch.manual_seed(7)
        result = DrivingDataset.get_init_objects(
            dataset, "RigidNodes", instance_max_pts=max_points, only_moving=False
        )
    assert set(result) == {0, 1, 2}
    expected_points = torch.tensor([[0, 0, 0], [0.5, 0, 0]]).repeat(2, 1)
    for instance_id, values in result.items():
        selected = torch.tensor([0, 1, 6, 7]) + 2 * instance_id
        sample = sampled[instance_id]
        assert torch.equal(values["pts"], expected_points[sample])
        assert torch.equal(values["colors"], dataset.lidar_source.colors.values[selected][sample])
        assert values["num_pts"] == min(4, max_points)
    assert dataset.lidar_source.colors.reads == 2


def test_frames_without_eligible_instances_do_not_read_colors() -> None:
    dataset = _make_dataset()
    result = DrivingDataset.get_init_objects(dataset, "DeformableNodes", only_moving=False)
    assert result == {}
    assert dataset.lidar_source.colors.reads == 0


def test_actor_initialization_from_camera_geometry_without_lidar() -> None:
    dataset = _make_dataset()
    source = dataset.lidar_source
    points, colors, frames = [], [], []
    for frame in range(2):
        value = source.get_lidar_rays(frame)
        points.append(value["lidar_origins"])
        colors.append(source.colors[value["lidar_mask"]])
        frames.append(torch.full((6,), frame))
    expected = DrivingDataset.get_init_objects(dataset, "RigidNodes", only_moving=False)
    dataset.depth_geometry = (torch.cat(points), torch.cat(colors), torch.cat(frames))
    dataset.lidar_source = None
    actual = DrivingDataset.get_init_objects(dataset, "RigidNodes", only_moving=False)
    for actor, record in expected.items():
        torch.testing.assert_close(actual[actor]["pts"], record["pts"])
        torch.testing.assert_close(actual[actor]["colors"], record["colors"])
