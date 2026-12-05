"""Stage ``render.novel``: render video từ quỹ đạo camera tuỳ ý ở mức năng lực L2.

File này chứa:
- ``NovelParams``: tham số cho một lần render quỹ đạo mới (dời pose từ camera gốc, preset
  ``chase`` hoặc đọc file ``trajectory.json``, đổi mô hình camera, kích thước, đoạn khung, FPS,
  vòng Fixer).
- ``build_command``: dựng câu lệnh chạy tiến trình con ``drive2sim.sim.render_video``.
- ``build_fixer_commands``: hai câu lệnh của vòng Fixer (vá ảnh, rồi trộn và ghi
  ``novel_fixer.mp4``).
- ``RenderNovelStage``: stage ``render.novel`` có ``keep_outputs = True``; mỗi lần chạy ghi vào
  thư mục con ``<output_dir>/<render_id>/`` gồm ``novel.mp4``, ``trajectory.json``, ``novel.json``
  và ``params.json`` để các lần render trước còn nguyên khi chạy lại.

Gọi qua ``d2s render novel`` hoặc ``POST /api/runs/{run_id}/renders`` (``reset_stage`` rồi
``execute_run``). Xem ARCHITECTURE mục 2.20, CONTRACTS mục 5.1 và 8.1.
"""

import json
import shutil
import sys
from pathlib import Path
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from drive2sim.core import files, identifiers
from drive2sim.core.schema import NovelRender, RunRecord
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.engine.workdir import Workdir
from drive2sim.sim.renderer import RendererUnavailableError, require_l2
from drive2sim.stages.commands import CAMERAS_FILE, LOG_FILE, run_logged
from drive2sim.stages.train.drivestudio import FINAL_CHECKPOINT

STAGE_ID = "render.novel"
VIDEO_FILE = "novel.mp4"
TRAJECTORY_FILE = "trajectory.json"
META_FILE = "novel.json"
PARAMS_FILE = "params.json"
FIXER_VIDEO_FILE = "novel_fixer.mp4"
FIXER_DIR = "fixer_frames"  # ảnh trung gian của vòng Fixer: render/, alpha/, fixed/; xoá khi xong


def find_cameras_json(run_dir: Path, record: Optional[RunRecord] = None) -> Path:
    """Tìm ``cameras.json`` trong thư mục stage ``train.*`` của run.

    Args:
        run_dir: Thư mục run.
        record: Bản ghi ``run.json`` nếu nơi gọi đã đọc sẵn.

    Returns:
        Đường dẫn tới ``cameras.json``.

    Raises:
        FileNotFoundError: Nếu run không có ``cameras.json``.
    """
    loaded = record or files.load(run_dir / "d2s" / "run.json", RunRecord)
    stages_dir = run_dir / "d2s" / "stages"
    for stage in loaded.stages:
        if stage.stage_id.startswith("train."):
            candidate = stages_dir / stage.stage_id / CAMERAS_FILE
            if candidate.is_file():
                return candidate
    fallback = stages_dir / "train.drivestudio" / CAMERAS_FILE
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        "run này không có cameras.json (train trước khi tool ghi pose camera); "
        "không dựng được quỹ đạo từ offset"
    )


def validate_novel_params(
    run_dir: Path, record: RunRecord, workdir: Workdir, params: "NovelParams"
) -> None:
    """Kiểm tra tham số ``render.novel`` theo split, ``cameras.json`` và ``workdir``.

    Hàm dùng chung cho route ``POST /api/runs/{run_id}/renders`` (trả 400 trước khi giữ chỗ run)
    và lệnh ``d2s render novel`` (báo lỗi sớm trước khi sửa ``run.json``).

    Args:
        run_dir: Thư mục run.
        record: Bản ghi ``run.json`` của run.
        workdir: Thư mục làm việc hiện tại.
        params: Tham số ``NovelParams`` đã kiểm tra kiểu.

    Raises:
        ValueError: Nếu ``camera`` không thuộc split, ``trajectory_file`` thoát ra ngoài
            ``workdir``, ``frames`` nằm ngoài ``0..F-1`` của ``cameras.json``, hoặc
            ``fixer: true`` mà máy chưa cài Fixer.
    """
    if params.fixer:
        from drive2sim.external import fixer

        try:
            fixer.fixer_python()
        except RuntimeError as error:
            raise ValueError(str(error)) from None

    if params.camera is not None:
        split = workdir.load_split(record.scene_id, record.split_id)
        if params.camera not in split.cameras:
            allowed = ", ".join(split.cameras)
            raise ValueError(
                f"camera {params.camera!r} không thuộc split {record.split_id} ({allowed})"
            )

    if params.trajectory_file is not None:
        raw = Path(params.trajectory_file)
        target = raw.resolve() if raw.is_absolute() else (workdir.root / raw).resolve()
        root = workdir.root.resolve()
        if root not in target.parents:
            raise ValueError(f"file quỹ đạo phải nằm trong workdir: {params.trajectory_file}")
        if not target.is_file():
            raise ValueError(f"không tìm thấy file quỹ đạo: {params.trajectory_file}")

    if params.frames is not None:
        start, end = params.frames
        if start < 0 or end < start:
            raise ValueError(f"đoạn khung [{start}, {end}] không hợp lệ: cần 0 <= đầu <= cuối")
        try:
            cameras_path = find_cameras_json(run_dir, record)
        except FileNotFoundError as error:
            raise ValueError(str(error)) from None
        try:
            cam_data = json.loads(cameras_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"không đọc được cameras.json: {error}") from None
        cameras = cam_data.get("cameras") or []
        entry = None
        if params.camera is not None:
            entry = next((c for c in cameras if c.get("name") == params.camera), None)
        if entry is None and cameras:
            entry = cameras[0]
        num_frames = len(entry.get("c2w") or []) if isinstance(entry, dict) else 0
        if num_frames <= 0:
            raise ValueError("cameras.json không có pose camera nào")
        if end >= num_frames:
            raise ValueError(
                f"đoạn khung [{start}, {end}] vượt phạm vi khung của run (0..{num_frames - 1})"
            )


def has_local_checkpoint(run_dir: Path, record: RunRecord) -> bool:
    """Kiểm tra run đã có checkpoint huấn luyện trên máy chưa.

    Cho phép render cục bộ cả các run train trên Kaggle/Colab đã được ``pull`` về máy.
    """
    stages_dir = run_dir / "d2s" / "stages"
    for stage in record.stages:
        if stage.stage_id.startswith("train."):
            if (stages_dir / stage.stage_id / FINAL_CHECKPOINT).is_file():
                return True
    return False


def require_renderable_run(
    run_dir: Path, record: RunRecord, approaches_dir: Optional[Path] = None
) -> None:
    """Kiểm tra run đủ điều kiện chạy ``render.novel`` trên máy (approach ≥ L2 và có checkpoint).

    Args:
        run_dir: Thư mục run.
        record: Bản ghi ``run.json`` của run.
        approaches_dir: Thư mục file approach (tuỳ chọn, dùng trong test).

    Raises:
        RendererUnavailableError: Nếu approach dưới L2 hoặc chưa có checkpoint trên máy.
    """
    require_l2(record.approach.approach_id, approaches_dir=approaches_dir)
    if not has_local_checkpoint(run_dir, record):
        if record.executor in ("kaggle", "colab"):
            cmd = f"d2s {record.executor} pull {record.run_id}"
            raise RendererUnavailableError(
                f"run {record.run_id} chưa có checkpoint trên máy; hãy tải về bằng `{cmd}` trước"
            )
        raise RendererUnavailableError(
            f"run {record.run_id} chưa có {FINAL_CHECKPOINT}; cần hoàn tất stage train trước"
        )


def list_renders(run_dir: Path) -> list[NovelRender]:
    """Đọc mọi ``render.novel/*/novel.json`` của run, sắp xếp mới nhất trước.

    Args:
        run_dir: Thư mục run.

    Returns:
        Danh sách ``NovelRender`` hợp lệ, sắp theo ``created_utc`` giảm dần.
    """
    stage_dir = run_dir / "d2s" / "stages" / STAGE_ID
    if not stage_dir.is_dir():
        return []
    items: list[NovelRender] = []
    for child in stage_dir.iterdir():
        meta_path = child / META_FILE
        if not (child.is_dir() and meta_path.is_file()):
            continue
        try:
            items.append(files.load(meta_path, NovelRender))
        except (OSError, ValueError):
            continue
    items.sort(key=lambda item: (item.created_utc, item.render_id), reverse=True)
    return items


def delete_render(run_dir: Path, render_id: str) -> Path:
    """Xoá thư mục ``render.novel/<render_id>/`` của một lần render.

    Args:
        run_dir: Thư mục run.
        render_id: Định danh lần render dạng ``YYYYMMDD-HHMMSS-<4 hex>``.

    Returns:
        Đường dẫn thư mục vừa xoá.

    Raises:
        ValueError: Nếu ``render_id`` sai định dạng.
        FileNotFoundError: Nếu không có thư mục của ``render_id`` trong run.
    """
    identifiers.check_render_id(render_id)
    stage_dir = (run_dir / "d2s" / "stages" / STAGE_ID).resolve()
    target = (stage_dir / render_id).resolve()
    if target.parent != stage_dir or not target.is_dir():
        raise FileNotFoundError(f"run {run_dir.name} không có lần render {render_id}")
    shutil.rmtree(target)
    return target


class NovelParams(BaseModel):
    """Tham số của stage ``render.novel`` cho một lần render quỹ đạo mới.

    Attributes:
        render_id: Định danh lần render dạng ``YYYYMMDD-HHMMSS-<4 hex>``; bắt buộc khi chạy.
        name: Nhãn ngắn do người dùng đặt để phân biệt các lần render; có thể để trống.
        camera: Định danh camera nguồn trong split (mặc định camera đầu của run).
        shift_right_m: Dời camera sang phải theo trục ``+x`` camera (mét).
        shift_up_m: Dời camera lên trên theo trục ``-y`` camera (mét).
        yaw_deg: Quay ngang quanh trục ``-y`` camera (độ; dương là quay trái).
        pitch_deg: Ngẩng/cúi quanh trục ``+x`` camera (độ; dương là ngẩng lên).
        trajectory_file: Đường dẫn file ``trajectory.json`` tương đối với ``D2S_WORKDIR``.
        model: Mô hình ống kính ảo; ``None`` giữ nguyên mô hình của camera nguồn.
        fov_deg: Góc nhìn ngang (độ) khi đổi mô hình hoặc muốn đổi FOV.
        width: Chiều rộng ảnh đầu ra (pixel); ``None`` giữ nguyên camera nguồn.
        height: Chiều cao ảnh đầu ra (pixel); ``None`` giữ nguyên camera nguồn.
        frames: Đoạn khung ``(đầu, cuối)`` theo chỉ số khung của run, tính cả hai đầu.
        fps: Số khung hình mỗi giây của file ``novel.mp4``.
        preset: Quỹ đạo dựng sẵn thay cho offset; ``"chase"`` là camera bay sau xe kiểu
            dashsplat (``drive2sim/sim/chase.py``), mặc định ảnh 1024×576, FOV dọc 50°.
        fixer: Vá từng khung bằng Fixer rồi ghi thêm ``novel_fixer.mp4`` (cần
            ``envs/install_fixer.sh`` và GPU NVIDIA).
        fixer_mode: ``full`` dùng nguyên ảnh Fixer; ``holes`` trộn theo alpha, chỉ thay chỗ splat
            phủ ít (giữ vạch kẻ đường, xe đã dựng).
        fixer_dtype: Kiểu số của Fixer; ``auto`` dùng bf16 nếu GPU hỗ trợ, không thì thử fp16
            rồi fp32 (T4 cần fp32).
        keep_frames: Giữ ``fixer_frames/`` (``render/``, ``alpha/``, ``fixed/``) sau khi vòng
            Fixer xong, để ``scripts/novel_metrics.py`` đo; mặc định xoá cho đỡ tốn chỗ.
        chase_distance_m: Với ``preset: chase``: khoảng cách pivot tới camera khi xe đứng yên
            (mét); ``None`` giữ mặc định của ``ChaseRig``. Dùng để dựng rig "chưa thấy".
        chase_elevation_deg: Với ``preset: chase``: góc nâng của camera (độ); ``None`` giữ mặc
            định của ``ChaseRig``.
        chase_shift_right_m: Với ``preset: chase``: dời thêm sang phải theo trục ``+x`` của
            camera chase (mét), áp sau khi dựng pose chase.
    """

    model_config = ConfigDict(extra="forbid")

    render_id: str = ""
    name: str = Field("", max_length=80)
    camera: Optional[str] = None
    shift_right_m: float = Field(0.0, ge=-20, le=20)
    shift_up_m: float = Field(0.0, ge=-10, le=10)
    yaw_deg: float = Field(0.0, ge=-180, le=180)
    pitch_deg: float = Field(0.0, ge=-89, le=89)
    trajectory_file: Optional[str] = None
    model: Optional[Literal["opencv_pinhole", "opencv_fisheye", "ftheta"]] = None
    fov_deg: Optional[float] = Field(None, gt=0, le=180)
    width: Optional[int] = Field(None, ge=64, le=3840)
    height: Optional[int] = Field(None, ge=64, le=2160)
    frames: Optional[tuple[int, int]] = None
    fps: float = Field(10.0, gt=0, le=60)
    preset: Optional[Literal["chase"]] = None
    fixer: bool = False
    fixer_mode: Literal["full", "holes"] = "full"
    fixer_dtype: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    keep_frames: bool = False
    chase_distance_m: Optional[float] = Field(None, gt=0, le=100)
    chase_elevation_deg: Optional[float] = Field(None, ge=0, le=89)
    chase_shift_right_m: float = Field(0.0, ge=-20, le=20)

    @model_validator(mode="after")
    def _check_preset(self) -> "NovelParams":
        """Không cho dùng ``preset`` cùng ``trajectory_file`` hay offset dời, xoay.

        Ba tham số ``chase_*`` chỉ có nghĩa với ``preset: chase``.

        Raises:
            ValueError: Nếu ``preset`` đi cùng ``trajectory_file`` hoặc offset khác 0, hoặc
                ``chase_*`` được đặt mà không có ``preset``.
        """
        if self.preset is None:
            chase_only = (self.chase_distance_m, self.chase_elevation_deg)
            if any(value is not None for value in chase_only) or self.chase_shift_right_m:
                raise ValueError(
                    "chase_distance_m, chase_elevation_deg, chase_shift_right_m cần preset chase"
                )
            return self
        if self.trajectory_file is not None:
            raise ValueError("preset và trajectory_file không dùng cùng nhau")
        offsets = (self.shift_right_m, self.shift_up_m, self.yaw_deg, self.pitch_deg)
        if any(value != 0 for value in offsets):
            raise ValueError(
                "preset tự dựng pose; bỏ shift_right_m, shift_up_m, yaw_deg, pitch_deg"
            )
        return self


def build_command(run_dir: Path, workdir: Path, params_file: Path, out_dir: Path) -> list[str]:
    """Dựng câu lệnh chạy tiến trình con ``python -u -m drive2sim.sim.render_video``.

    Args:
        run_dir: Thư mục run.
        workdir: Thư mục làm việc (``D2S_WORKDIR``).
        params_file: Đường dẫn file ``params.json`` vừa ghi.
        out_dir: Thư mục ``render.novel/<render_id>/`` nhận video và siêu dữ liệu.

    Returns:
        Câu lệnh dạng danh sách.
    """
    return [
        sys.executable,
        "-u",
        "-m",
        "drive2sim.sim.render_video",
        "--run-dir",
        str(run_dir),
        "--workdir",
        str(workdir),
        "--params",
        str(params_file),
        "--out",
        str(out_dir),
    ]


def build_fixer_commands(params: "NovelParams", render_dir: Path) -> list[list[str]]:
    """Hai câu lệnh của vòng Fixer: vá ảnh (venv Fixer), rồi trộn, ghi ``novel_fixer.mp4``.

    Args:
        params: Tham số của lần render, có ``fixer: true``.
        render_dir: Thư mục ``render.novel/<render_id>/`` đã có ``fixer_frames/render``.

    Returns:
        ``[lệnh Fixer, lệnh drive2sim.sim.novel_fixer]``.

    Raises:
        RuntimeError: Nếu Fixer chưa được cài (``envs/install_fixer.sh``).
    """
    from drive2sim.external import fixer

    frames = render_dir / FIXER_DIR
    patch = fixer.fixer_command(frames / "render", frames / "fixed", dtype=params.fixer_dtype)
    finish = [
        sys.executable, "-u", "-m", "drive2sim.sim.novel_fixer", "--dir", str(render_dir),
        "--mode", params.fixer_mode,
    ]  # fmt: skip
    return [patch, finish]


def completed_render(render_dir: Path, params: "NovelParams") -> Optional[NovelRender]:
    """Đọc kết quả chính đã hoàn thành để chạy lại bước dẫn xuất mà không render lại.

    Args:
        render_dir: Thư mục một lần render; ``novel.json`` là dấu kết quả đã ghi xong.
        params: Tham số đầy đủ của lần chạy lại, phải khớp kết quả đã có.

    Returns:
        Metadata kết quả chính, hoặc ``None`` khi chưa có metadata hoàn thành.

    Raises:
        ValueError: Nếu kết quả thiếu file, sai định danh hoặc tham số không khớp; không ghi đè
            kết quả đã có bằng một yêu cầu khác dùng trùng ``render_id``.
    """
    if not (render_dir / META_FILE).is_file():
        return None
    meta = files.load(render_dir / META_FILE, NovelRender)
    if meta.render_id != params.render_id or meta.params != params.model_dump(mode="json"):
        raise ValueError("render_id đã có kết quả với tham số khác")
    for filename in (VIDEO_FILE, TRAJECTORY_FILE):
        path = render_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"kết quả đã hoàn thành nhưng thiếu {filename}")
    return meta


@register_stage("render.novel")
class RenderNovelStage(Stage):
    """Render video quỹ đạo mới của một run qua ``Renderer`` L2 và giữ lại mọi lần render."""

    version: ClassVar[str] = "0.2.0"
    cacheable: ClassVar[bool] = False
    keep_outputs: ClassVar[bool] = True
    affects_run_status: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"model": "model"}
    outputs: ClassVar[dict[str, str]] = {"videos": "videos"}
    Params: ClassVar[type[BaseModel]] = NovelParams

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Chạy ``drive2sim.sim.render_video`` trong tiến trình con cho một ``render_id``.

        Khi ``fixer: true``, sau đó chạy ``build_fixer_commands`` (cùng file log) rồi xoá
        ``fixer_frames/``.

        Log tiến trình con ghi vào ``<output_dir>/<render_id>/log.txt`` để xoá cùng lần render.
        Nếu render chính lỗi hoặc bị huỷ, chép log rồi xoá thư mục đang ghi dở. Khi kết quả chính
        đã hoàn tất, lỗi bước dẫn xuất chỉ ghi cảnh báo và giữ nguyên nguồn để chạy lại. Stage
        vẫn báo lỗi hoặc huỷ, nên CLI/Studio không nhầm rằng mọi đầu ra yêu cầu đã hoàn thành.

        Args:
            ctx: Ngữ cảnh do engine tạo.
            inputs: ``{"model": <thư mục stage train>}``.
            params: ``NovelParams`` đã kiểm tra.

        Returns:
            ``{"videos": ctx.output_dir}``.

        Raises:
            ValueError: Nếu ``render_id`` rỗng hoặc sai định dạng.
            RuntimeError: Nếu tiến trình con lỗi hoặc thiếu ``novel.mp4``, ``trajectory.json``,
                ``novel.json``.
        """
        assert isinstance(params, NovelParams)
        if not params.render_id:
            raise ValueError("thiếu render_id cho stage render.novel")
        identifiers.check_render_id(params.render_id)

        run_dir = ctx.output_dir.parents[2]  # <run>/d2s/stages/render.novel
        render_dir = ctx.output_dir / params.render_id
        render_dir.mkdir(parents=True, exist_ok=True)
        meta = completed_render(render_dir, params)
        primary_complete = meta is not None
        params_file = render_dir / PARAMS_FILE
        params_file.write_text(
            json.dumps(params.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        command = build_command(run_dir, ctx.workdir, params_file, render_dir)
        render_log = render_dir / LOG_FILE
        ctx.progress(0.05, f"đang render quỹ đạo mới ({params.render_id})")
        try:
            if not primary_complete:
                run_logged(command, render_log, should_stop=ctx.should_stop)
            for filename in (VIDEO_FILE, TRAJECTORY_FILE, META_FILE):
                if not (render_dir / filename).is_file():
                    raise RuntimeError(
                        f"render_video.py xong nhưng thiếu {params.render_id}/{filename}"
                    )
            meta = files.load(render_dir / META_FILE, NovelRender)
            primary_complete = True
            ctx.report_peak_vram(int(meta.peak_vram_mb))
            if params.fixer:
                ctx.progress(0.7, f"đang vá bằng Fixer ({params.render_id})")
                for fixer_step in build_fixer_commands(params, render_dir):
                    run_logged(fixer_step, render_log, should_stop=ctx.should_stop)
                if not (render_dir / FIXER_VIDEO_FILE).is_file():
                    raise RuntimeError(f"vòng Fixer xong nhưng thiếu {FIXER_VIDEO_FILE}")
                if not params.keep_frames:
                    shutil.rmtree(render_dir / FIXER_DIR, ignore_errors=True)
            meta = files.load(render_dir / META_FILE, NovelRender)
            if meta.postprocess_error is not None:
                meta.postprocess_error = None
                files.dump(meta, render_dir / META_FILE)
        except BaseException as error:
            if not primary_complete:
                # Tiến trình có thể bị huỷ ngay sau khi đã commit metadata cuối cùng.
                try:
                    meta = completed_render(render_dir, params)
                    primary_complete = meta is not None
                except (OSError, ValueError):
                    pass
            if render_log.is_file():
                try:
                    shutil.copy2(render_log, ctx.output_dir / f"failed-{params.render_id}.log")
                except OSError:
                    pass
            if primary_complete:
                # Metadata chính đã commit; rollback của hậu xử lý không được xoá nguồn.
                assert meta is not None
                meta.postprocess_error = str(error) or type(error).__name__
                try:
                    files.dump(meta, render_dir / META_FILE)
                except OSError:
                    pass  # Giữ nguyên lỗi gốc và kết quả nguồn khi ổ đĩa không ghi được.
            else:
                shutil.rmtree(render_dir, ignore_errors=True)
            raise
        ctx.progress(1.0, f"đã render xong {params.render_id}")
        return {"videos": ctx.output_dir}
