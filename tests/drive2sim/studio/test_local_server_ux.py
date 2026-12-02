"""Kiểm tra các cải tiến cho máy cá nhân và server riêng: duyệt thư mục server và đệm cache."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from drive2sim.engine.workdir import Workdir
from drive2sim.studio.api.app import create_app
from drive2sim.studio.api.routes import cache as cache_route


def test_sources_browse_lists_dirs_and_handles_errors(tmp_path: Path) -> None:
    workdir = Workdir(tmp_path / "work")
    workdir.root.mkdir(parents=True)
    (workdir.root / "beta").mkdir()
    (workdir.root / "Alpha").mkdir()
    (workdir.root / ".hidden").mkdir()
    sample_file = workdir.root / "readme.txt"
    sample_file.write_text("hi", encoding="utf-8")

    client = TestClient(create_app(workdir, frontend_dir=None), base_url="http://127.0.0.1")

    # Mặc định mở workdir, sắp xếp không phân biệt hoa thường và ẩn thư mục bắt đầu bằng dấu chấm.
    res = client.get("/api/sources/browse")
    assert res.status_code == 200
    body = res.json()
    assert body["path"] == str(workdir.root.resolve())
    assert [d["name"] for d in body["dirs"]] == ["Alpha", "beta"]
    assert body["truncated"] is False
    assert any(s["label"] == "workdir" for s in body["shortcuts"])

    # Bật show_hidden thì thấy thư mục ẩn.
    res_hidden = client.get("/api/sources/browse", params={"show_hidden": "true"})
    assert [d["name"] for d in res_hidden.json()["dirs"]] == [".hidden", "Alpha", "beta"]

    # Truyền đường dẫn là file thì tự lùi về thư mục cha.
    res_file = client.get("/api/sources/browse", params={"path": str(sample_file)})
    assert res_file.status_code == 200
    assert res_file.json()["path"] == str(workdir.root.resolve())

    # Thư mục không tồn tại trả 404.
    res_missing = client.get("/api/sources/browse", params={"path": str(tmp_path / "nope")})
    assert res_missing.status_code == 404


def test_cache_listing_uses_ttl_and_invalidates_on_refresh_and_gc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = Workdir(tmp_path / "work")
    workdir.root.mkdir(parents=True)
    cache_route.invalidate_cache_listing()

    calls = 0
    real_cache_entries = cache_route.cache_entries

    def counting_entries(wd: Workdir, scene_id: object = None) -> list:
        nonlocal calls
        calls += 1
        return real_cache_entries(wd, scene_id)

    monkeypatch.setattr(cache_route, "cache_entries", counting_entries)
    client = TestClient(create_app(workdir, frontend_dir=None), base_url="http://127.0.0.1")

    assert client.get("/api/cache").status_code == 200
    assert calls == 1

    # Gọi lại trong cửa sổ TTL: dùng lại đệm, không quét đĩa lại.
    assert client.get("/api/cache").status_code == 200
    assert calls == 1

    # Truyền refresh=1: bỏ qua đệm và quét lại ngay.
    assert client.get("/api/cache", params={"refresh": "1"}).status_code == 200
    assert calls == 2

    # Dry-run GC không xoá đệm; GC thật xoá đệm để lần đọc kế tiếp tính lại.
    assert client.post("/api/cache/gc", json={"dry_run": True}).status_code == 200
    assert client.get("/api/cache").status_code == 200
    assert calls == 2

    assert client.post("/api/cache/gc", json={"dry_run": False}).status_code == 200
    assert client.get("/api/cache").status_code == 200
    assert calls == 3
