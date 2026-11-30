"""Kiểm tra chuyển đổi ma trận pose và quaternion trong ``drive2sim/core/pose.py``."""

import math

import pytest


def test_quat_matrix_roundtrip_principal_axes() -> None:
    np = pytest.importorskip("numpy")
    from drive2sim.core.pose import matrix_to_quat, quat_to_matrix

    # Kiểm tra các góc quay 0, 90, 180 độ quanh từng trục (cả nhánh trace > 0 và trace <= 0).
    cases = [
        (1.0, 0.0, 0.0, 0.0),
        (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0),
        (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0),
        (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
        (0.5, 0.5, -0.5, 0.5),
    ]
    for w, x, y, z in cases:
        rot = quat_to_matrix(w, x, y, z)
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-12)
        q2 = matrix_to_quat(rot)
        rot2 = quat_to_matrix(*q2)
        assert np.allclose(rot2, rot, atol=1e-12)


def test_transform_matrix_roundtrip() -> None:
    np = pytest.importorskip("numpy")
    from drive2sim.core.pose import matrix_to_transform, transform_to_matrix

    angle = math.radians(37.0)
    m = np.eye(4, dtype=np.float64)
    c, s = math.cos(angle), math.sin(angle)
    m[:3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    m[:3, 3] = [1.5, -0.25, 4.0]
    transform = matrix_to_transform(m)
    m2 = transform_to_matrix(transform)
    assert np.allclose(m2, m, atol=1e-12)
    m3 = transform_to_matrix(transform.model_dump())
    assert np.allclose(m3, m, atol=1e-12)
