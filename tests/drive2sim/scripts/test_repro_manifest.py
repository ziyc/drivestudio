"""Kiểm tra ``drive2sim.scripts.repro_manifest``: tham số khác mặc định, lệnh tái lập, băm file."""

import hashlib
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

from pydantic import BaseModel

from drive2sim.engine.registry import StageRegistry
from drive2sim.scripts import repro_manifest


class _Params(BaseModel):
    method: str
    num_iters: int = 30000
    sizes: tuple[int, int] = (1, 2)


class _Stage:
    Params: ClassVar[type[BaseModel]] = _Params


def _registry() -> StageRegistry:
    registry = StageRegistry()
    registry._stages["train.toy"] = _Stage  # type: ignore[assignment]
    return registry


def test_changed_params_keeps_required_and_non_default_values() -> None:
    params = {"method": "omnire", "num_iters": 30000, "sizes": [1, 2]}
    assert repro_manifest.changed_params("train.toy", params, _registry()) == {"method": "omnire"}
    params["num_iters"] = 1000
    changed = repro_manifest.changed_params("train.toy", params, _registry())
    assert changed == {"method": "omnire", "num_iters": 1000}
    # stage không còn trong bảng: giữ mọi tham số
    assert repro_manifest.changed_params("gone.stage", {"a": 1}, _registry()) == {"a": 1}


def test_reproduce_command_round_trips_through_shell() -> None:
    approach = SimpleNamespace(
        approach_id="omnire", preset="fast", quick=False, options={"renderer": "3dgeer"}
    )
    record = SimpleNamespace(approach=approach, scene_id="s", split_id="every8")
    command = repro_manifest.reproduce_command(
        record, {"train.toy": {"overrides": {"a": 1}, "num_iters": 1000}}
    )
    assert shlex.split(command) == [
        "d2s", "run", "start", "omnire", "--scene", "s", "--split", "every8",
        "--preset", "fast", "--set", "renderer=3dgeer",
        "--set", "train.toy.num_iters=1000", "--set", 'train.toy.overrides={"a": 1}',
    ]  # fmt: skip


def test_sha256_reads_in_blocks(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 5000)
    assert repro_manifest.sha256(path, block=1024) == hashlib.sha256(b"x" * 5000).hexdigest()
