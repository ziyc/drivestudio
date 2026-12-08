"""Route cài môi trường: ``/api/environment/install`` (CONTRACTS mục 11.1).

Cùng việc với ``bash envs/install_main.sh`` chạy tay, nhưng bấm được từ Studio khi bảng kiểm tra
môi trường báo thiếu (``drive2sim/engine/env_install.py``).

File này chứa:
- ``GET /api/environment/install``: trạng thái lần cài (bước, log cuối, kết quả).
- ``POST /api/environment/install``: bắt đầu cài, hoặc cài tiếp từ một bước.
- ``POST /api/environment/install/cancel``: dừng lần cài đang chạy.
- ``GET /api/environment/nurec/notebook/{platform}``: notebook Instant NuRec cho Colab hoặc Kaggle
  (``drive2sim/external/nurec/tools/nurec_notebook.py``, như Fisheye Fusion Lab).
"""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from drive2sim.engine.env_install import InstallFlow
from drive2sim.paths import SMPL_MODEL_NAME, find_smpl_model
from drive2sim.studio.api.state import state_of

router = APIRouter(prefix="/api/environment", tags=["environment"])


@router.put("/smpl")
async def upload_smpl(request: Request) -> dict:
    """Lưu model đã được duyệt bằng SHA-256, không ghi đè model đang dùng."""
    approved = os.environ.get("D2S_SMPL_SHA256", "").strip().lower()
    if not approved:
        raise HTTPException(403, "SMPL upload requires an administrator-approved SHA-256.")
    root = state_of(request).workdir.root
    if find_smpl_model(root):
        raise HTTPException(409, "SMPL model already installed.")
    folder = root / "smpl_models"
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with TemporaryDirectory(dir=folder) as scratch:
        temp = Path(scratch) / SMPL_MODEL_NAME
        with temp.open("wb") as output:
            async for chunk in request.stream():
                size += len(chunk)
                if size > 300 * 1024 * 1024:
                    raise HTTPException(413, "SMPL model exceeds 300 MiB.")
                digest.update(chunk)
                output.write(chunk)
        # Pickle can run code on load, so accept only the approved artifact.
        if digest.hexdigest() != approved:
            raise HTTPException(422, "SMPL SHA-256 does not match the approved model.")
        try:
            temp.chmod(0o600)
            os.link(temp, folder / SMPL_MODEL_NAME)
        except FileExistsError:
            raise HTTPException(409, "SMPL model already installed.") from None
    return {"found": True}


class InstallBody(BaseModel):
    """Thân của ``POST /api/environment/install``.

    Attributes:
        env: Môi trường cần cài.
        from_step: Cài tiếp từ bước này; 1 là từ đầu.
    """

    model_config = ConfigDict(extra="forbid")

    env: Literal["main", "nurec", "nurec_full", "xsim", "fixer", "carla"] = "main"
    from_step: int = Field(1, ge=1, le=20)


def install_flow(request: Request) -> InstallFlow:
    """Lần cài của Studio: một bản cho cả app, log ở ``<thư mục làm việc>/logs/``."""
    app_state = request.app.state
    if not hasattr(app_state, "env_install"):
        app_state.env_install = InstallFlow(state_of(request).workdir.root / "logs")
    return app_state.env_install


@router.get("/install")
def install_status(request: Request) -> dict:
    """Trạng thái lần cài (``idle``, ``running``, ``succeeded``, ``failed``, ``cancelled``)."""
    return install_flow(request).view()


@router.post("/install")
def install_start(body: InstallBody, request: Request) -> dict:
    """Bắt đầu cài môi trường bằng Python đang chạy Studio; máy không cài được thì ``400``."""
    return install_flow(request).start(body.env, body.from_step)


@router.post("/install/cancel")
def install_cancel(request: Request) -> dict:
    """Dừng lần cài đang chạy (cài tiếp sau bằng ``from_step``)."""
    return install_flow(request).cancel()


@router.get("/nurec/notebook/{platform}")
def nurec_notebook(platform: Literal["colab", "kaggle"]) -> Response:
    """Notebook chạy Instant NuRec trên Colab hoặc Kaggle (tải về, mở trên nền tảng đó).

    Returns:
        File ``.ipynb``.
    """
    from drive2sim.external.nurec.tools.nurec_notebook import make_nurec_notebook

    return Response(
        make_nurec_notebook(platform),
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": f'attachment; filename="instant-nurec-{platform}.ipynb"'},
    )
