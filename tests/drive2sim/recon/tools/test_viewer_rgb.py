"""Kiểm tra viewer giữ màu HDR tới sau bước ghép trời và chỉnh màu Affine.

Test chạy đường render viewer thật với rasterizer giả trên CPU, không cần cửa sổ hoặc GPU.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("viser")

from drive2sim.recon.tools import viewer  # noqa: E402


@pytest.mark.parametrize("has_gaussians", [False, True])
def test_viewer_blends_hdr_sky_before_affine(
    monkeypatch: pytest.MonkeyPatch, has_gaussians: bool
) -> None:
    gaussian = {
        "_means": torch.tensor([[0.0, 0.0, 1.0]]),
        "_scales": torch.ones(1, 3),
        "_quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        "_rgbs": torch.ones(1, 3),
        "_opacities": torch.ones(1, 1),
    }

    def rasterize(*args: object, **kwargs: object) -> tuple:
        return (
            torch.full((1, 1, 1, 3), 0.2),
            torch.full((1, 1, 1, 1), 0.25),
            {"radii": torch.ones(1, 1)},
        )

    monkeypatch.setattr(viewer, "rasterization", rasterize)
    trainer = SimpleNamespace(
        device=torch.device("cpu"),
        gaussian_classes={"Background": 0},
        models={
            "Background": SimpleNamespace(
                get_gaussians=lambda camera: gaussian if has_gaussians else None
            ),
            "Sky": lambda infos: torch.full((1, 1, 3), 1.6),
            "Affine": object(),
        },
        affine_transformation=lambda rgb, infos: rgb * 0.5,
    )
    camera = SimpleNamespace(
        c2w=np.eye(4, dtype=np.float32), get_K=lambda size: np.eye(3, dtype=np.float32)
    )
    state = viewer.GsplatRenderTabState()
    state.preview_render = False
    state.viewer_width = state.viewer_height = 1
    state.selected_gaussian_types = ("Background",)
    image = viewer.make_viewer_render_fn(trainer, torch.device("cpu"), 1)(camera, state)
    expected = (0.2 + 1.6 * 0.75) * 0.5 if has_gaussians else 1.6 * 0.5
    np.testing.assert_allclose(image, expected, atol=1e-6)
