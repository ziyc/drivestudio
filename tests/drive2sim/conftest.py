"""Fixture dùng chung cho mọi test của drive2sim.

Ngoài các fixture chặn Kaggle, Colab và giao diện thật, file này bỏ qua test đánh dấu
``@pytest.mark.server`` (chạy trên máy GPU thật với dữ liệu, bản cài thật) trừ khi đặt
``D2S_SERVER_TESTS=1`` (``make test-server``). ``server_workdir`` trả thư mục làm việc thật cho
các test đó.
"""

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from drive2sim.colab import client as colab_client
from drive2sim.engine import environment
from drive2sim.kaggle import client


def _blocked_cli(command: Sequence[str]) -> "subprocess.CompletedProcess[str]":
    """Thay lệnh ``kaggle`` thật: luôn báo lỗi, không gọi mạng."""
    return subprocess.CompletedProcess(list(command), 1, "", "test không được gọi Kaggle thật")


@pytest.fixture(autouse=True)
def no_real_kaggle(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chặn mọi lần gọi Kaggle thật trong test.

    Máy phát triển thường đã có khoá API, nên một test lỡ đi tới executor Kaggle sẽ upload dataset
    và chạy notebook GPU thật trên tài khoản người chạy test. Test cần Kaggle thì truyền runner giả
    vào ``KaggleClient`` hoặc tự patch ``_run_cli``.
    """
    monkeypatch.setattr(client, "_run_cli", _blocked_cli)
    config: Path = tmp_path_factory.mktemp("kaggle_config")
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(config))
    # access_token, credentials.json: Kaggle CLI luôn đọc ở ~/.kaggle; đổi sang thư mục tạm.
    monkeypatch.setattr(client, "default_token_dir", lambda: config)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)


def _blocked_colab(command: Sequence[str], timeout_s: float) -> "subprocess.CompletedProcess[str]":
    """Thay lệnh ``colab`` thật: luôn báo lỗi, không gọi mạng."""
    return subprocess.CompletedProcess(list(command), 1, "", "test không được gọi Colab thật")


@pytest.fixture(autouse=True)
def no_real_colab(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chặn mọi lần gọi Colab thật trong test.

    Máy phát triển thường đã đăng nhập ``colab``, nên một test lỡ đi tới executor Colab sẽ tạo
    VM GPU thật (tốn compute unit) trên tài khoản người chạy test. Test cần Colab thì truyền
    client giả hoặc runner giả vào ``ColabClient``.
    """
    monkeypatch.setattr(colab_client, "_run_cli", _blocked_colab)


@pytest.fixture(autouse=True)
def no_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Coi máy chạy test như máy không có giao diện đồ hoạ.

    Trên máy phát triển, test lỡ gọi ``/api/reveal`` hay ``/api/pick-folder`` sẽ mở trình quản lý
    file hoặc hộp thoại thật và chờ người bấm. Test cần giao diện thì tự đặt ``DISPLAY`` và patch
    lệnh chạy.
    """
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


@pytest.fixture(autouse=True)
def main_environment_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """Coi máy chạy test như máy đã có môi trường chính (GPU, PyTorch, gsplat đúng phiên bản).

    ``d2s run start --executor local`` và ``POST /api/runs`` dừng sớm khi máy thiếu môi trường
    (``require_local_environment``); máy chạy test thường không có GPU, và hỏi ``nvidia-smi``,
    PyTorch thật làm test chậm, kết quả tuỳ máy. Test cần máy thiếu môi trường thì tự patch
    ``environment._gpus``, ``package_versions``, ``_cached_torch_cuda``.
    """
    expected = environment.EXPECTED["main"]
    cuda_tag = expected["cuda"].replace(".", "")
    monkeypatch.setattr(environment, "_gpus", lambda: [("Test GPU", 16384, "550")])
    monkeypatch.setattr(
        environment,
        "package_versions",
        lambda: {
            "pytorch": f"{expected['pytorch']}+cu{cuda_tag}",
            "cuda": expected["cuda"],
            "gsplat": expected["gsplat"],
        },
    )
    monkeypatch.setattr(environment, "_cached_torch_cuda", lambda: (True, "Test GPU"))


SERVER_TESTS_ENV = "D2S_SERVER_TESTS"
SERVER_WORKDIR_ENV = "D2S_SERVER_WORKDIR"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Bỏ qua test ``server`` khi chưa đặt ``D2S_SERVER_TESTS=1``.

    Test ``server`` đọc dữ liệu thật trong thư mục làm việc và gọi Apptainer, GPU thật; trên máy
    phát triển hay CI chúng không có gì để chạy nên phải bỏ qua mặc định, không báo lỗi.
    """
    if os.environ.get(SERVER_TESTS_ENV) == "1":
        return
    skip = pytest.mark.skip(reason=f"test trên máy thật; đặt {SERVER_TESTS_ENV}=1 để chạy")
    for item in items:
        if "server" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def server_workdir() -> Path:
    """Thư mục làm việc thật cho test ``server``.

    Lấy ``D2S_SERVER_WORKDIR``, mặc định ``~/d2s_work`` (thư mục Studio dùng trên máy lab). Test
    chỉ đọc thư mục này, không ghi.

    Raises:
        pytest.skip.Exception: Khi thư mục không có ``runs/``.
    """
    workdir = Path(os.environ.get(SERVER_WORKDIR_ENV, "~/d2s_work")).expanduser()
    if not (workdir / "runs").is_dir():
        pytest.skip(f"không có thư mục làm việc thật ở {workdir}")
    return workdir
