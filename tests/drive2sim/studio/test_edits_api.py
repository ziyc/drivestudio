"""Kiểm tra route API Studio chỉnh actor (L3): ``/api/runs/{run_id}/actors`` và ``/edits``."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from drive2sim.engine import edits
from drive2sim.engine.registry import REGISTRY, load_builtin_stages
from drive2sim.engine.workdir import Workdir
from drive2sim.sim import actors
from drive2sim.studio.api.app import create_app
from tests.drive2sim.sim.edit_samples import blank_edit, translation, write_edit_package

RUN_ID = "20261205-080000-omnire-abcd"


def _client(tmp_path: Path, package: bool = True) -> tuple[TestClient, Path]:
    load_builtin_stages()
    workdir = Workdir(tmp_path)
    run_dir = workdir.runs_dir / "nuscenes_scene-x" / "omnire" / RUN_ID
    (run_dir / "d2s").mkdir(parents=True)
    if package:
        write_edit_package(edits.package_dir(run_dir))
    app = create_app(workdir, registry=REGISTRY, frontend_dir=None)
    return TestClient(app, base_url="http://127.0.0.1:8000"), run_dir


def test_no_package_is_409(tmp_path: Path) -> None:
    client, _ = _client(tmp_path, package=False)
    for method, path in (
        ("get", "actors"),
        ("get", "edits"),
        ("get", "edits/draft"),
        ("delete", "edits/draft"),
        ("get", "edits/20261205-080000-aaaa"),
    ):
        response = getattr(client, method)(f"/api/runs/{RUN_ID}/{path}")
        assert response.status_code == 409, path
        assert response.json()["error"]["code"] == "conflict"
    response = client.post(
        f"/api/runs/{RUN_ID}/edits", json={"edit": blank_edit("sha256:" + "0" * 64)}
    )
    assert response.status_code == 409


def test_actors_lists_package(tmp_path: Path) -> None:
    client, run_dir = _client(tmp_path)
    data = client.get(f"/api/runs/{RUN_ID}/actors").json()
    assert data["total"] == 4 and data["num_frames"] == 4
    assert data["fingerprint"] == actors.package_fingerprint(edits.package_dir(run_dir))
    assert [item["kind"] for item in data["items"]] == ["rigid", "rigid", "human", "box_only"]


def test_create_list_get_delete_versions(tmp_path: Path) -> None:
    client, run_dir = _client(tmp_path)
    fp = client.get(f"/api/runs/{RUN_ID}/actors").json()["fingerprint"]
    base = f"/api/runs/{RUN_ID}/edits"
    edit = blank_edit(fp, {"rigid_0000": {"keys": [{"frame": 0, "T": translation(2)}]}})
    created = client.post(base, json={"name": "dời xe", "edit": edit})
    assert created.status_code == 201, created.text
    first = created.json()
    assert first["summary"] == {"hidden": 0, "deleted": 0, "moved": 1}
    child = client.post(
        base, json={"name": "nhánh", "parent": first["edit_id"], "edit": blank_edit(fp)}
    ).json()
    listed = client.get(base).json()
    assert listed["total"] == 2 and listed["fingerprint"] == fp
    assert {item["edit_id"] for item in listed["items"]} == {first["edit_id"], child["edit_id"]}
    assert all(item["fingerprint_ok"] and not item["parent_missing"] for item in listed["items"])
    got = client.get(f"{base}/{first['edit_id']}").json()
    assert got["edit"]["actors"]["rigid_0000"]["keys"][0]["frame"] == 0
    assert got["fingerprint_ok"] and got["missing_tracks"] == []

    # Phiên bản đã lưu không sửa được: không có route PUT/PATCH.
    assert client.put(f"{base}/{first['edit_id']}", json={"edit": edit}).status_code == 405
    assert client.patch(f"{base}/{first['edit_id']}", json={"edit": edit}).status_code == 405

    assert client.delete(f"{base}/{first['edit_id']}").json() == {"removed": first["edit_id"]}
    listed = client.get(base).json()["items"]
    assert [item["edit_id"] for item in listed] == [child["edit_id"]]
    assert listed[0]["parent"] == first["edit_id"] and listed[0]["parent_missing"]
    assert client.get(f"{base}/{first['edit_id']}").status_code == 404
    assert client.delete(f"{base}/{first['edit_id']}").status_code == 404
    assert client.get(f"{base}/not-an-id").status_code == 404


def test_create_rejects_invalid_edits(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    fp = client.get(f"/api/runs/{RUN_ID}/actors").json()["fingerprint"]
    base = f"/api/runs/{RUN_ID}/edits"
    bad_frame = blank_edit(fp, {"rigid_0000": {"keys": [{"frame": 2, "T": translation()}]}})
    response = client.post(base, json={"edit": bad_frame})
    assert response.status_code == 400 and "khung 2" in response.json()["error"]["message"]
    box_only = blank_edit(fp, {"deformable_0000": {"keys": [{"frame": 0, "T": translation()}]}})
    assert client.post(base, json={"edit": box_only}).status_code == 400
    unknown = blank_edit(fp, {"rigid_0042": {"state": "hidden"}})
    assert client.post(base, json={"edit": unknown}).status_code == 400
    schema = blank_edit(fp, {"rigid_0000": {"state": "gone"}})
    assert client.post(base, json={"edit": schema}).status_code == 400
    assert client.post(base, json={"edit": blank_edit(fp), "extra": 1}).status_code == 400
    missing_parent = {"edit": blank_edit(fp), "parent": "20261205-080000-ffff"}
    assert client.post(base, json=missing_parent).status_code == 400
    assert client.get(base).json()["total"] == 0


def test_fingerprint_mismatch(tmp_path: Path) -> None:
    client, run_dir = _client(tmp_path)
    fp = client.get(f"/api/runs/{RUN_ID}/actors").json()["fingerprint"]
    base = f"/api/runs/{RUN_ID}/edits"
    saved = client.post(
        base, json={"edit": blank_edit(fp, {"rigid_0001": {"state": "hidden"}})}
    ).json()
    # Xuất lại gói: bỏ rigid_0001 khỏi gói, vân tay đổi.
    package = edits.package_dir(run_dir)
    preview = json.loads((package / "preview.json").read_text())
    preview["rigid_actors"] = ["rigid_0000"]
    (package / "preview.json").write_text(json.dumps(preview))
    response = client.post(base, json={"edit": blank_edit(fp)})
    assert response.status_code == 409 and "vân tay" in response.json()["error"]["message"]
    assert not client.get(base).json()["items"][0]["fingerprint_ok"]
    got = client.get(f"{base}/{saved['edit_id']}").json()
    assert not got["fingerprint_ok"] and got["missing_tracks"] == ["rigid_0001"]
    assert client.put(f"{base}/draft", json={"edit": blank_edit(fp)}).status_code == 409


def test_draft_roundtrip(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    fp = client.get(f"/api/runs/{RUN_ID}/actors").json()["fingerprint"]
    url = f"/api/runs/{RUN_ID}/edits/draft"
    assert client.get(url).json() == {"draft": None, "fingerprint_ok": None}
    edit = blank_edit(fp, {"smpl_0000": {"state": "deleted"}})
    put = client.put(url, json={"name": "nháp", "edit": edit})
    assert put.status_code == 200, put.text
    got = client.get(url).json()
    assert got["fingerprint_ok"]
    assert got["draft"]["edit"]["actors"] == {"smpl_0000": {"state": "deleted", "keys": []}}
    assert got["draft"]["name"] == "nháp" and got["draft"]["base"] is None
    assert client.put(url, json={"base": "bad", "edit": edit}).status_code == 400
    assert client.get(f"/api/runs/{RUN_ID}/edits").json()["total"] == 0
    assert client.delete(url).json() == {"removed": True}
    assert client.delete(url).json() == {"removed": False}
