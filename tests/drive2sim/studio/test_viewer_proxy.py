"""Kiểm tra route chuyển tiếp viewer GPU ``/api/gpu-viewer/proxy`` (``viewer_proxy.py``).

Viewer thật (viser) cần GPU, nên test dựng một server giả giống viser: cùng một cổng trả trang
HTML qua HTTP và nhận websocket, chọn subprotocol ``viser-v…`` như viser 1.0.30, rồi trả lại mọi
tin nhận được. Test kiểm tra:
- trang của viewer đi qua Studio, giữ ``Content-Type`` và query;
- websocket đi qua Studio hai chiều (tin nhị phân và chữ), giữ subprotocol;
- viewer chưa chạy thì HTTP ``409`` và websocket bị đóng;
- websocket từ trang lạ (``Origin`` khác) bị từ chối.
"""

import asyncio
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

import pytest

pytest.importorskip("websockets")

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402
from websockets.datastructures import Headers  # noqa: E402
from websockets.http11 import Response as WsResponse  # noqa: E402

from drive2sim.engine.workdir import Workdir  # noqa: E402
from drive2sim.studio.api.app import create_app  # noqa: E402


@pytest.fixture(autouse=True)
def direct_local_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bỏ proxy môi trường cho server giả ở hai địa chỉ loopback."""
    monkeypatch.setenv("no_proxy", "127.0.0.1,127.0.0.2")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,127.0.0.2")


PAGE = b"<!doctype html><title>Viser</title>"
# TestClient gửi Host theo URL; websocket theo URL tương đối có Host "testserver" nên bị chặn.
WS_URL = "ws://127.0.0.1/api/gpu-viewer/proxy"


class FakeViewers:
    """Thay ``GpuViewers``: báo một viewer đang chạy ở ``port`` (hoặc không chạy)."""

    def __init__(self, port: Optional[int], host: str = "127.0.0.1") -> None:
        self.port = port
        self.host = host

    def status(self) -> dict:
        """Trạng thái theo hình dạng của ``GpuViewers.status`` (chỉ các trường route đọc)."""
        if self.port is None:
            return {"state": "stopped", "kind": None, "port": None}
        return {"state": "running", "kind": "viewer", "port": self.port, "host": self.host}

    def stop(self) -> None:
        """Không làm gì: Studio gọi khi tắt."""


@pytest.fixture(scope="module", params=["127.0.0.1", "127.0.0.2"])
def fake_viser(request: pytest.FixtureRequest) -> Iterator[tuple[str, int]]:
    """Server giả giống viser trên một cổng trống; trả về cổng."""
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    holder: dict = {}

    def http(connection: object, request: object) -> Optional[WsResponse]:
        if request.headers.get("Upgrade") == "websocket":  # type: ignore[attr-defined]
            return None
        body = PAGE + request.path.encode()  # type: ignore[attr-defined]
        headers = Headers([("Content-Type", "text/html"), ("Content-Length", str(len(body)))])
        return WsResponse(200, "OK", headers, body)

    async def echo(websocket: object) -> None:
        async for message in websocket:  # type: ignore[attr-defined]
            await websocket.send(message)  # type: ignore[attr-defined]

    async def main() -> None:
        async with serve(
            echo,
            request.param,
            0,
            process_request=http,
            select_subprotocol=lambda _, offered: next(
                (p for p in offered if p.startswith("viser-v")), None
            ),
        ) as server:
            holder["port"] = server.sockets[0].getsockname()[1]
            holder["stop"] = loop.create_future()
            ready.set()
            await holder["stop"]

    thread = threading.Thread(target=lambda: loop.run_until_complete(main()), daemon=True)
    thread.start()
    ready.wait(10)
    yield request.param, holder["port"]
    loop.call_soon_threadsafe(holder["stop"].set_result, None)
    thread.join(10)


def make_client(tmp_path: Path, target: Optional[tuple[str, int]]) -> TestClient:
    app = create_app(Workdir(tmp_path / "work"), frontend_dir=None)
    host, port = target if target else ("127.0.0.1", None)
    app.state.gpu_viewers = FakeViewers(port, host)
    return TestClient(app, base_url="http://127.0.0.1")


def test_proxy_serves_viewer_page(tmp_path: Path, fake_viser: tuple[str, int]) -> None:
    client = make_client(tmp_path, fake_viser)
    response = client.get("/api/gpu-viewer/proxy/?run=a&port=1")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.content == PAGE + b"/?run=a&port=1"


def test_proxy_bridges_websocket_both_ways(tmp_path: Path, fake_viser: tuple[str, int]) -> None:
    client = make_client(tmp_path, fake_viser)
    with client.websocket_connect(WS_URL, subprotocols=["viser-v1.0.30"]) as socket:
        assert socket.accepted_subprotocol == "viser-v1.0.30"
        socket.send_bytes(b"\x01\x02msgpack")
        assert socket.receive_bytes() == b"\x01\x02msgpack"
        socket.send_text("xin chao")
        assert socket.receive_text() == "xin chao"


def test_proxy_when_viewer_not_running(tmp_path: Path) -> None:
    client = make_client(tmp_path, None)
    assert client.get("/api/gpu-viewer/proxy/").status_code == 409
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(WS_URL) as socket:
            socket.receive_bytes()
    assert closed.value.code == 1013


def test_proxy_rejects_websocket_from_foreign_page(
    tmp_path: Path, fake_viser: tuple[str, int]
) -> None:
    client = make_client(tmp_path, fake_viser)
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(
            WS_URL, headers={"origin": "https://evil.example"}
        ) as socket:
            socket.receive_bytes()
    assert closed.value.code == 1008


def test_proxy_does_not_serve_frame_server(tmp_path: Path) -> None:
    client = make_client(tmp_path, None)
    client.app.state.gpu_viewers.status = lambda: {
        "state": "running",
        "kind": "frames",
        "host": "127.0.0.1",
        "port": 1,
    }
    assert client.get("/api/gpu-viewer/proxy/").status_code == 409
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(WS_URL) as socket:
            socket.receive_bytes()
    assert closed.value.code == 1013
