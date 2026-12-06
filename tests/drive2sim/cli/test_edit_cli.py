"""Kiểm tra nhóm lệnh ``d2s edit`` (``list``, ``show``, ``delete``)."""

import json
from pathlib import Path

import pytest

from drive2sim.cli.main import main
from drive2sim.core.schema import ActorEdit
from drive2sim.engine import edits
from drive2sim.sim import actors
from tests.drive2sim.sim.edit_samples import blank_edit, translation, write_edit_package

RUN_ID = "20261205-080000-omnire-abcd"


def test_edit_list_show_delete(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    run_dir = tmp_path / "runs" / "nuscenes_scene-x" / "omnire" / RUN_ID
    write_edit_package(edits.package_dir(run_dir))
    fp = actors.package_fingerprint(edits.package_dir(run_dir))
    entries = {"rigid_0000": {"keys": [{"frame": 1, "T": translation(4)}]}}
    meta = edits.save_edit(run_dir, ActorEdit.model_validate(blank_edit(fp, entries)), name="a")
    common = ["--workdir", str(tmp_path), "--json"]

    assert main(["edit", "list", RUN_ID, *common]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [item["edit_id"] for item in listed] == [meta.edit_id] and listed[0]["fingerprint_ok"]

    assert main(["edit", "show", RUN_ID, meta.edit_id, *common]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["edit"]["actors"]["rigid_0000"]["keys"][0]["frame"] == 1
    assert shown["missing_tracks"] == []

    assert main(["edit", "delete", RUN_ID, meta.edit_id, *common, "--yes"]) == 0
    assert json.loads(capsys.readouterr().out) == {"removed": meta.edit_id}
    assert main(["edit", "show", RUN_ID, meta.edit_id, *common]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "not_found"
