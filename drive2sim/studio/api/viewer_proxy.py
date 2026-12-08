"""Chuyển tiếp viewer GPU (viser) qua chính cổng của Studio.

Viewer GPU là một tiến trình con nghe trên ``127.0.0.1`` ở một cổng riêng (``gpu_viewer.py``).
Địa chỉ upstream lấy từ trạng thái tiến trình: giữ địa chỉ cụ thể, đổi địa chỉ nghe mọi
interface về loopback để kết nối nội bộ. Khi mở Studio từ máy khác (IP Tailscale, đường hầm
SSH, proxy), trình duyệt không chạm
tới được cổng đó, nên khung nhúng của mode Render GPU báo "refused to connect". File này cho
Studio đứng giữa: trình duyệt chỉ cần vào được cổng của Studio.

File này chứa:
- ``fetch_http``: lấy một file tĩnh của viser (trang ``index.html`` một file) và trả nguyên.
- ``bridge_websocket``: nối websocket của trình duyệt với websocket của viser, chuyển tin hai
  chiều cho tới khi một bên đóng, giữ nguyên subprotocol ``viser-v<phiên bản>``.

``app.py`` dùng hai hàm này cho route ``/api/gpu-viewer/proxy/`` (HTTP và websocket); trang Xem 3D
nhúng đường dẫn đó thay cho địa chỉ ``127.0.0.1:<cổng>``. Trang của viser tự lấy địa chỉ websocket
từ URL của trang (bỏ phần ``?…`` và dấu ``/`` cuối), nên websocket tới ``/api/gpu-viewer/proxy``.
Xem CONTRACTS mục 11.1, ARCHITECTURE mục 2.12.
"""

import asyncio
import urllib.error
import urllib.request
from typing import Optional

from fastapi import WebSocket
from starlette.websockets import WebSocketDisconnect

UPSTREAM_HOST = "127.0.0.1"
HTTP_TIMEOUT_S = 10
CONNECT_TIMEOUT_S = 10
# viser đặt giới hạn tin 50 MB (``viser/infra/_infra.py``); bên chuyển tiếp không được chặt hơn.
MAX_MESSAGE_BYTES = 50 * 1024 * 1024
# Mã đóng websocket (RFC 6455): 1011 lỗi phía server, 1013 thử lại sau.
CLOSE_UPSTREAM_ERROR = 1011
CLOSE_NOT_RUNNING = 1013


def fetch_http(
    port: int, path: str, query: str = "", host: str = UPSTREAM_HOST
) -> tuple[int, bytes, str]:
    """Lấy một đường dẫn HTTP từ viewer đang nghe ở ``127.0.0.1:<port>``.

    Viser chỉ phục vụ file tĩnh qua HTTP (trang client gói trong một ``index.html``), nên chỉ cần
    GET. Không gửi ``Accept-Encoding`` để viser trả bản không nén: Studio trả lại nguyên thân và
    ``Content-Type``, không phải lo header nén.

    Args:
        port: Cổng của viewer.
        path: Đường dẫn bên trong viewer, không có ``/`` đầu; rỗng là trang chính.
        query: Chuỗi truy vấn (không có ``?``), gửi nguyên cho viewer.
        host: Địa chỉ viewer từ trạng thái tiến trình do Studio quản lý.

    Returns:
        ``(mã HTTP, thân, Content-Type)``; viewer trả lỗi HTTP thì vẫn trả mã và thân lỗi đó.

    Raises:
        OSError: Không kết nối được viewer (đã tắt, chưa mở cổng).
    """
    address = f"[{host}]" if ":" in host and not host.startswith("[") else host
    url = f"http://{address}:{port}/{path}" + (f"?{query}" if query else "")
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            url, timeout=HTTP_TIMEOUT_S
        ) as response:  # noqa: S310
            content_type = response.headers.get("Content-Type", "application/octet-stream")
            return response.status, response.read(), content_type
    except urllib.error.HTTPError as error:
        content_type = error.headers.get("Content-Type", "text/plain") if error.headers else ""
        return error.code, error.read(), content_type or "text/plain"


async def bridge_websocket(
    client: WebSocket, port: Optional[int], host: str = UPSTREAM_HOST
) -> None:
    """Nối websocket của trình duyệt với websocket của viewer rồi chuyển tin hai chiều.

    Mở kết nối tới viewer trước, với đúng các subprotocol trình duyệt xin (viser chọn
    ``viser-v<phiên bản>`` và từ chối client khác phiên bản), rồi mới nhận kết nối của trình duyệt
    bằng subprotocol viser đã chọn. Sau đó hai vòng chạy song song: trình duyệt → viewer và viewer
    → trình duyệt; một bên đóng thì đóng bên kia.

    Args:
        client: Websocket của trình duyệt (chưa ``accept``).
        port: Cổng của viewer đang chạy; ``None`` nếu không có viewer nào chạy, khi đó đóng
            ngay với mã 1013 (thử lại sau).
        host: Địa chỉ viewer từ trạng thái tiến trình do Studio quản lý.

    Returns:
        ``None`` khi một trong hai bên đã đóng.
    """
    if port is None:
        await client.close(code=CLOSE_NOT_RUNNING)
        return
    # Nhập muộn: ``websockets`` có sẵn khi có viser (môi trường GPU) và trong nhóm ``studio``.
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed, InvalidHandshake

    address = f"[{host}]" if ":" in host and not host.startswith("[") else host
    subprotocols = list(client.scope.get("subprotocols") or [])
    try:
        upstream = await connect(
            f"ws://{address}:{port}/",
            subprotocols=subprotocols or None,  # type: ignore[arg-type]
            max_size=MAX_MESSAGE_BYTES,
            compression=None,  # viser tắt nén vì chậm; giữ như vậy
            open_timeout=CONNECT_TIMEOUT_S,
        )
    except (OSError, InvalidHandshake, asyncio.TimeoutError):
        await client.close(code=CLOSE_UPSTREAM_ERROR)
        return

    async def browser_to_viewer() -> None:
        while True:
            message = await client.receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                await upstream.send(message["bytes"])
            elif message.get("text") is not None:
                await upstream.send(message["text"])

    async def viewer_to_browser() -> None:
        async for data in upstream:
            if isinstance(data, bytes):
                await client.send_bytes(data)
            else:
                await client.send_text(data)

    async with upstream:
        await client.accept(subprotocol=upstream.subprotocol)
        tasks = [
            asyncio.ensure_future(browser_to_viewer()),
            asyncio.ensure_future(viewer_to_browser()),
        ]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            # Lỗi do một bên đóng ngang là chuyện thường (đóng tab, tắt viewer), không báo lên.
            error = task.exception()
            if error and not isinstance(
                error, (ConnectionClosed, WebSocketDisconnect, RuntimeError)
            ):
                raise error
    try:
        await client.close()
    except (RuntimeError, WebSocketDisconnect):
        pass  # trình duyệt đã đóng trước
