"""Kiểm tra bản cài NuRec đầy đủ trên máy lab (test ``server``).

Chỉ chạy khi ``D2S_SERVER_TESTS=1``. Máy lab không có quyền dùng Docker nên NuRec chạy bằng
Apptainer không cần root (``envs/install_nurec_full.sh``). Test xác nhận Studio nhận ra bản cài
(``environment_problems`` rỗng, ``container_runtime`` chọn được nơi chạy) và container thấy GPU,
là điều kiện để ``train.nurec_full`` chạy được.
"""

import subprocess

import pytest

from drive2sim.external.nurec import full

pytestmark = pytest.mark.server

CONTAINER_TIMEOUT_S = 300


@pytest.fixture
def runtime() -> str:
    """Nơi chạy NuRec trên máy này; bỏ qua khi máy chưa cài NuRec đầy đủ."""
    chosen = full.container_runtime()
    if chosen is None:
        pytest.skip("máy này chưa cài NuRec đầy đủ (Docker hoặc Apptainer)")
    return chosen


def test_environment_has_no_problems(runtime: str) -> None:
    assert full.environment_problems() == []


def test_dev_command_uses_the_chosen_runtime(runtime: str) -> None:
    command = full.dev_command(["true"])
    assert f"NUREC_RUNTIME={runtime}" in command
    assert command[-1] == "true"


def test_apptainer_container_sees_a_gpu(runtime: str) -> None:
    if runtime != full.APPTAINER:
        pytest.skip("máy này chạy NuRec bằng Docker")
    binary = full.apptainer_binary()
    assert binary is not None
    sif = full.apptainer_dir() / full.SIF_NAME
    result = subprocess.run(
        [str(binary), "exec", "--nv", str(sif), "nvidia-smi", "-L"],
        capture_output=True,
        text=True,
        timeout=CONTAINER_TIMEOUT_S,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "GPU 0" in result.stdout
