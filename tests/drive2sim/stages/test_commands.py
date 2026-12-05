"""Kiểm tra ``drive2sim.stages.commands``: lỗi import và tự chọn GPU rảnh nhất."""

import sys
from pathlib import Path

import pytest

from drive2sim.engine import machine
from drive2sim.stages.commands import find_import_error, run_logged


def test_only_terminal_import_error_changes_error_kind() -> None:
    assert find_import_error("Traceback:\nModuleNotFoundError: No module named 'numpy'\n")
    assert find_import_error("ImportError: optional backend\nValueError: bad input") is None
    assert find_import_error("") is None


def test_run_logged_picks_freest_gpu_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(machine, "freest_gpu", lambda: 2)
    log = tmp_path / "stage.log"
    run_logged(
        [
            sys.executable,
            "-c",
            "import os; print('GPU=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''))",
        ],
        log,
    )
    text = log.read_text(encoding="utf-8")
    assert "GPU=2" in text
    assert "tự chọn GPU 2" in text


def test_run_logged_respects_existing_cuda_visible_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(machine, "freest_gpu", lambda: 3)
    log = tmp_path / "stage.log"
    run_logged(
        [
            sys.executable,
            "-c",
            "import os; print('GPU=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''))",
        ],
        log,
    )
    text = log.read_text(encoding="utf-8")
    assert "GPU=1" in text
    assert "tự chọn GPU" not in text


def test_run_logged_skips_gpu_selection_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(machine, "freest_gpu", lambda: 2)
    log = tmp_path / "stage.log"
    run_logged(
        [
            sys.executable,
            "-c",
            "import os; print('GPU=' + os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'))",
        ],
        log,
        select_gpu=False,
    )
    assert "GPU=unset" in log.read_text(encoding="utf-8")
