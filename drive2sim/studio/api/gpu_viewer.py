"""Bật viewer GPU của DriveStudio cho một run, để trang Xem 3D nhúng vào (mode "Render GPU").

Viewer là ``drive2sim/recon/tools/viewer.py`` (bản vá của Bosch, viser + nerfview): nạp checkpoint
bằng trainer của DriveStudio và vẽ bằng renderer gốc, nên thấy đủ mọi phần của model (nền, xe,
người, vật biến dạng, bầu trời), tự xoay camera, chọn khung, chọn loại Gaussian, xem độ sâu.
Studio chạy nó thành một tiến trình con, nghe trên ``127.0.0.1`` ở một cổng trống, rồi trang Xem
3D nhúng địa chỉ đó.

Viewer cần dữ liệu cảnh theo cấu trúc DriveStudio. Thư mục cảnh ảo mà stage train dựng
(``scene_view/``) có thể không dùng được trên máy này (run chạy trên Kaggle thì symlink trỏ tới
đường dẫn Kaggle), nên mỗi lần bật, Studio dựng lại một cảnh ảo trong ``d2s/viewer/`` từ thư mục
cảnh và cache trên máy, rồi ghi một bản ``config.yaml`` trỏ ``data.data_root`` vào đó.

Mỗi lúc chỉ chạy một viewer (GPU của máy cá nhân thường ít VRAM); bật viewer khác thì viewer cũ
bị tắt. Tắt Studio thì tắt viewer.

File này chứa ``GpuViewers``, ``GpuViewerError``.
"""

import os
import signal
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import IO, Any, Optional

from drive2sim.engine import gpu_process, machine
from drive2sim.engine.render_check import render_readiness
from drive2sim.engine.workdir import Workdir
from drive2sim.paths import SMPL_MODEL_ENV, find_smpl_model
from drive2sim.sim.model_files import CONFIG as CONFIG  # noqa: F401
from drive2sim.sim.model_files import VIEWER_DIR as VIEWER_DIR  # noqa: F401
from drive2sim.sim.model_files import ModelFilesError as GpuViewerError
from drive2sim.sim.model_files import prepare

HOST = "127.0.0.1"
LOG = "viewer.log"
LOG_TAIL_LINES = 40
# Tiến trình GPU theo loại: viewer (viser, vẽ liên tục) hoặc frame server (vẽ một ảnh khi được hỏi,
# cho chế độ Kết hợp của trang Xem 3D). Mỗi lúc chỉ chạy một tiến trình: GPU nhỏ (4 GB) không giữ
# nổi hai bản model.
MODULES = {
    "viewer": "drive2sim.recon.tools.viewer",
    "frames": "drive2sim.recon.tools.frame_server",
}
RENDER_TIMEOUT_S = 30


def _probe_host(host: str) -> str:
    """Địa chỉ dùng để kiểm tra cổng lắng nghe (``0.0.0.0`` hoặc ``::`` chuyển sang loopback)."""
    return HOST if host in ("0.0.0.0", "::", "") else host


def _free_port(host: str = HOST) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((_probe_host(host), 0))
        return int(probe.getsockname()[1])


def _listening(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        return probe.connect_ex((_probe_host(host), port)) == 0


def _tail(path: Path) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-LOG_TAIL_LINES:])


class GpuViewers:
    """Giữ tối đa một tiến trình viewer GPU cho cả Studio.

    Args:
        workdir: Thư mục làm việc.
        python: Trình thông dịch chạy viewer; mặc định chính Python đang chạy Studio (cùng môi
            trường đã kiểm bằng ``render_readiness``).
    """

    def __init__(
        self,
        workdir: Workdir,
        python: str = sys.executable,
        host: str = HOST,
        viewer_port: Optional[int] = None,
    ) -> None:
        self.workdir = workdir
        self.python = python
        self.host = host
        self.viewer_port = viewer_port if viewer_port and viewer_port > 0 else None
        self._lock = threading.Lock()
        # Cả lượt bật (dựng lại cảnh ảo bằng rmtree rồi mkdir, rồi chạy tiến trình) đi một lần một:
        # bấm "Bật viewer GPU" hai lần nhanh từng làm hai luồng cùng dựng thư mục đó và một bên
        # lỗi FileExistsError hoặc báo nhầm "không dựng được dữ liệu cảnh".
        self._start_lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._log_file: Optional[IO[str]] = None
        self._run_id: Optional[str] = None
        self._port: Optional[int] = None
        self._host: Optional[str] = None
        self._log: Optional[Path] = None
        self._kind: Optional[str] = None

    def start(self, run_id: str, kind: str = "viewer") -> dict[str, Any]:
        """Tắt tiến trình đang chạy (nếu có) rồi bật ``kind`` (``viewer``, ``frames``) cho run.

        Frame server đang chạy đúng run đó thì giữ nguyên (khỏi nạp lại model).

        Returns:
            Trạng thái như ``status``.

        Raises:
            GpuViewerError: Nếu máy chưa đủ điều kiện render GPU hoặc run thiếu dữ liệu.
        """
        if kind not in MODULES:
            raise GpuViewerError(f"không có loại {kind}")
        with self._start_lock:
            current = self.status()
            if (
                kind == "frames"
                and current["kind"] == kind
                and current["run_id"] == run_id
                and current["state"] in ("starting", "running")
            ):
                return current
            return self._start(run_id, kind)

    def _start(self, run_id: str, kind: str) -> dict[str, Any]:
        run_dir = self.workdir.find_run(run_id)
        readiness = render_readiness(run_dir)
        if not readiness["ready"]:
            missing = ", ".join(c["id"] for c in readiness["checks"] if not c["ok"])
            raise GpuViewerError(f"máy chưa đủ điều kiện render GPU, còn thiếu: {missing}")
        checkpoint, config, out = prepare(self.workdir, run_dir)
        with self._lock:
            self._stop_locked()
            # Frame server chỉ phục vụ nội bộ cho backend Studio nên luôn nghe trên 127.0.0.1;
            # viewer GPU (viser) nghe trên cùng địa chỉ với Studio (ví dụ IP mạng riêng) để máy
            # khác trong mạng riêng nhúng được iframe.
            bind_host = self.host if kind == "viewer" else HOST
            port = (
                self.viewer_port
                if kind == "viewer" and self.viewer_port is not None
                else _free_port(bind_host)
            )
            log = out / LOG
            self._log_file = log.open("w", encoding="utf-8")
            command = [
                self.python,
                "-m",
                MODULES[kind],
                "--ckpt",
                str(checkpoint),
                "--config",
                str(config),
                "--port",
                str(port),
                "--host",
                bind_host,
                "--output_dir",
                str(out),
            ]
            # Model có người (SMPL) nạp file mô hình SMPL theo biến D2S_SMPL_MODEL, mặc định là
            # đường dẫn tương đối "smpl_models/..." tính từ thư mục hiện tại (ở đây là ``out``)
            # nên không thấy. Tìm file như stage train rồi truyền đường dẫn tuyệt đối.
            env = dict(os.environ)
            smpl_model = find_smpl_model(self.workdir.root)
            if smpl_model is not None:
                env[SMPL_MODEL_ENV] = str(smpl_model)
            if "CUDA_VISIBLE_DEVICES" not in env:
                gpu = machine.freest_gpu()
                if gpu is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            self._process = subprocess.Popen(  # noqa: S603  (danh sách tham số, không qua shell)
                command,
                env=env,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=str(out),
            )
            self._run_id, self._port, self._host, self._log, self._kind = (
                run_id,
                port,
                bind_host,
                log,
                kind,
            )
            # Ghi lại để train trên máy (kể cả lệnh d2s ở tiến trình khác) tắt nó trước khi chạy.
            gpu_process.record(self.workdir, self._process.pid, MODULES[kind], run_id)
        return self.status()

    def render_frame(self, run_id: str, body: bytes) -> tuple[bytes, str]:
        """Chuyển yêu cầu vẽ một ảnh (JSON của ``frame_server``) tới frame server của run.

        Returns:
            ``(JPEG, thời gian vẽ ms)``.

        Raises:
            GpuViewerError: Nếu frame server của run này chưa chạy hoặc vẽ lỗi.
        """
        with self._lock:
            ready = (
                self._kind == "frames"
                and self._run_id == run_id
                and self._process is not None
                and self._process.poll() is None
            )
            port = self._port
        if not ready or port is None:
            raise GpuViewerError(f"frame server của run {run_id} chưa chạy")
        request = urllib.request.Request(
            f"http://{HOST}:{port}/render",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=RENDER_TIMEOUT_S) as response:  # noqa: S310
                return response.read(), response.headers.get("X-Render-Ms", "")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise GpuViewerError(f"frame server vẽ lỗi: {detail}") from None
        except (urllib.error.URLError, OSError) as error:
            raise GpuViewerError(f"frame server chưa vẽ được: {error}") from None

    def status(self) -> dict[str, Any]:
        """Trạng thái viewer.

        Returns:
            ``{"state": "stopped" | "starting" | "running" | "exited", "run_id", "url",
            "exit_code", "log"}``. ``starting``: tiến trình còn chạy nhưng chưa mở cổng (đang
            nạp checkpoint và dữ liệu); ``exited``: tiến trình đã dừng, ``log`` là phần cuối log.
        """
        with self._lock:
            if self._process is None:
                return {
                    "state": "stopped",
                    "kind": None,
                    "run_id": None,
                    "host": None,
                    "port": None,
                    "url": None,
                    "exit_code": None,
                    "log": "",
                }
            bind_host = self._host or HOST
            code = self._process.poll()
            if code is not None:
                state = "exited"
            elif self._port is not None and _listening(self._port, bind_host):
                state = "running"
            else:
                state = "starting"
            url_host = _probe_host(bind_host)
            return {
                "state": state,
                "kind": self._kind,
                "run_id": self._run_id,
                "host": bind_host,
                "port": self._port,
                "url": f"http://{url_host}:{self._port}/" if state == "running" else None,
                "exit_code": code,
                "log": _tail(self._log) if self._log else "",
            }

    def stop(self) -> None:
        """Tắt viewer đang chạy, nếu có."""
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        process = self._process
        if process is not None:
            gpu_process.clear(self.workdir, process.pid)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if self._log_file is not None:
            self._log_file.close()
        self._process = self._log_file = None
        self._run_id = self._port = self._host = None
