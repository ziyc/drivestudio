"""Chạy tiếp từ checkpoint khi lúc khởi tạo đã xoá node rỗng (CPU).

Lúc khởi tạo, ``scene_graph.init_gaussians_from_dataset`` xoá node Gaussian không có điểm nào
(cảnh không có người thì ``SMPLNodes`` bị xoá), nên checkpoint không có node đó. Khi chạy tiếp,
``BasicTrainer.load_state_dict`` trước đây chỉ bỏ node khỏi ``gaussian_classes`` mà vẫn giữ trong
``models``; ``initialize_optimizer`` gọi ``get_param_groups`` trên node rỗng và lỗi
``'SMPLNodes' object has no attribute 'instances_quats'`` (run ``20261205-162515-omnire-829c``,
KITTI-360 0003). File này giữ hồi quy cho lỗi đó.
"""

import pytest

torch = pytest.importorskip("torch")

from drive2sim.recon.trainers.base import BasicTrainer  # noqa: E402


def _trainer() -> "BasicTrainer":
    trainer = BasicTrainer.__new__(BasicTrainer)
    torch.nn.Module.__init__(trainer)
    trainer.models = {"Background": torch.nn.Linear(2, 2), "SMPLNodes": torch.nn.Linear(2, 2)}
    trainer.gaussian_classes = {"Background": 0, "SMPLNodes": 1}
    trainer.model_config = {"Background": {}, "SMPLNodes": {}}
    return trainer


def test_node_missing_from_checkpoint_is_removed_like_at_init() -> None:
    saved = torch.nn.Linear(2, 2)
    trainer = _trainer()
    trainer.load_state_dict(
        {"step": 500, "models": {"Background": saved.state_dict()}}, load_only_model=True
    )
    assert list(trainer.models) == ["Background"]
    assert list(trainer.gaussian_classes) == ["Background"]
    assert list(trainer.model_config) == ["Background"]
    assert torch.equal(trainer.models["Background"].weight, saved.weight)
    assert trainer.step == 500


def test_log_every_with_no_iterations_left() -> None:
    """Chạy tiếp khi checkpoint đã ở bước cuối: vòng train rỗng, không được chia cho 0."""
    from drive2sim.recon.utils.logging import MetricLogger

    assert list(MetricLogger().log_every(range(500, 500), 10)) == []
