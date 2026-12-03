"""Regression check for bounded LiDAR AABB sampling."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("omegaconf")

from drive2sim.recon.data.base import lidar_source  # noqa: E402


def test_aabb_keeps_quantile_input_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lidar_source, "_AABB_MAX_POINTS", 8, raising=False)
    quantile = torch.quantile

    def checked_quantile(points: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        assert 0 < len(points) <= 8
        return quantile(points, *args, **kwargs)

    monkeypatch.setattr(torch, "quantile", checked_quantile)
    origins = torch.ones((64, 3))
    source = SimpleNamespace(
        origins=origins,
        directions=torch.ones_like(origins),
        ranges=torch.full((64, 1), 2.0),
        data_cfg=SimpleNamespace(lidar_downsample_factor=1, lidar_percentile=0.05),
    )
    bounds = lidar_source.SceneLidarSource.get_aabb(source)
    assert bounds.tolist() == [3, 3, 3, 3, 3, 20]


def test_dataset_model_settings_do_not_add_nodes() -> None:
    from omegaconf import OmegaConf

    from drive2sim.recon.tools.train import _merge_dataset_config

    method = OmegaConf.create({"model": {"BezierNodes": {"type": "Bezier"}}})
    dataset = OmegaConf.create({"model": {"RigidNodes": {"ctrl": {"stop_split_at": 30000}}}})
    assert list(_merge_dataset_config(method, dataset).model) == ["BezierNodes"]
    method = OmegaConf.create({"model": {"RigidNodes": {"type": "Rigid"}}})
    dataset = OmegaConf.create({"model": {"RigidNodes": {"ctrl": {"stop_split_at": 30000}}}})
    assert _merge_dataset_config(method, dataset).model.RigidNodes.ctrl.stop_split_at == 30000
