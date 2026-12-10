"""Stage ``render.nurec_video``: video đi dọc cả đoạn đường từ PLY của Instant NuRec.

Video của ``eval.ncore`` chỉ có khung test của một camera (split ``every8`` trên 120 khung là 15
khung, cỡ 2 giây). Stage này vẽ PLY ở **mọi khung** của clip NCore cho các camera của split, như
``render_flythrough.py`` của Fisheye Fusion Lab và video dựng cả đoạn của các approach DriveStudio:
1. ``ncore_eval_export.py --every 1`` (môi trường NuRec): pose, thông số camera, ảnh thật của mọi
   khung.
2. ``ncore_render_video.py`` (môi trường chính, gsplat; camera mắt cá bằng 3DGUT): mỗi khung là
   một hàng ảnh dựng của các camera, mặc định thêm hàng ảnh thật ở trên; ghi ``flythrough.mp4``
   (H.264) và ``flythrough.json`` (số khung, fps, thời lượng). Mặc định video chạy đúng tốc độ gốc:
   mỗi khung giữ trên màn hình bằng khoảng thời gian thật tới khung sau (KITTI-360 trong NuRec
   thường 0,5 s một khung, nên 120 khung là cỡ 1 phút); ``speed`` khác 1 thì nhanh, chậm hơn.
   ``interpolate`` (mặc định bật, 30 fps): khung video giữa hai khung nguồn được vẽ thật từ pose
   camera nội suy, nên chuyển động mượt dù nguồn chỉ 2 ảnh/giây; tắt thì lặp khung nguồn.
   ``dense_gt`` (cảnh KITTI-360 còn dữ liệu gốc): ``kitti360_dense_gt.py`` lấy ảnh thật 10 Hz nằm
   giữa các khung clip từ ``data_2d_raw``, nên hàng ảnh thật cũng mượt; thiếu dữ liệu gốc thì bỏ
   qua. ``gt_flow`` (mặc định bật): không có ảnh thật ở giữa thì ảnh giữa hai ảnh thật được nội suy
   bằng optical flow (ô ghi ``ground truth (interp)``), chỉ ở đoạn cuối ``gt_flow_window`` của mỗi
   quãng (mặc định 20%, phần còn lại giữ ảnh thật); tắt hoặc 0 thì hàng ảnh thật giữ ảnh gần nhất.
``preset: chase`` (Reality View, như ``render.novel``): thay video đi dọc bằng camera bay sau xe
của ``drive2sim/sim/chase.py`` (cùng hàm dựng pose ``trajectory.chase_trajectory``), chỉ camera
trước ``image_00``; rig đổi được (``distance_m``, ``elevation_deg``, ``shift_right_m``,
``shift_up_m``, ``pitch_deg``); ``fixer`` vá từng khung bằng Fixer rồi ghi ``novel_fixer.mp4``.
Ghi vào thư mục con ``<name>/`` của stage, cùng tên file với ``render.novel`` (``novel.mp4``,
``novel.json``).
Ghép bầu trời từ ``*.sky.npz`` chưa làm (chưa kiểm định dạng file): trời đen đi vào Fixer.
Tab Video của Studio liệt kê mọi MP4 trong thư mục stage nên video hiện ra ở đó.

Nằm trong danh sách stage của approach ``nurec`` (sau ``export.nurec_ply``); run tạo trước đó thì
thêm bằng ``d2s export video <run_id>`` hoặc nút "Xuất video đi dọc đường" trên Studio.

File này chứa ``NurecVideoParams``, ``build_render_command``, ``build_chase_commands`` và
``RenderNurecVideoStage``.
"""

import json
import shutil
import sys
from pathlib import Path
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from drive2sim.core.identifiers import make_render_id
from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.external import nurec
from drive2sim.stages.commands import LOG_FILE, run_logged
from drive2sim.stages.prep.ncore import CLIP_FILE, missing_raw_files, raw_kitti360_dir
from drive2sim.stages.render.novel import (
    FIXER_DIR,
    FIXER_VIDEO_FILE,
    NovelParams,
    build_fixer_commands,
)
from drive2sim.stages.render.novel import VIDEO_FILE as CHASE_VIDEO_FILE
from drive2sim.stages.train.nurec import MERGED_PLY

VIDEO_FILE = "flythrough.mp4"
VIEWS_FILE = "views_all.npz"
DENSE_GT_FILE = "gt_dense.npz"
CHASE_SKY_FILE = "chase_sky.npz"
CHASE_CAMERA = "image_00"  # camera nguồn của chase: camera trước pinhole của KITTI-360
CHASE_SIZE = (1024, 576)  # cỡ làm việc của Fixer, như ``render.novel`` ``preset: chase``


class NurecVideoParams(BaseModel):
    """Tham số của ``render.nurec_video``.

    Attributes:
        fps: Khung hình mỗi giây của file video.
        speed: Tốc độ so với thời gian thật (1 là tốc độ gốc, 2 nhanh gấp đôi); 0 là mỗi khung
            nguồn một khung video (bỏ qua mốc thời gian, nhanh như video của ``eval.ncore``).
        height: Chiều cao (pixel) của ảnh mỗi camera trong hàng.
        with_gt: Thêm hàng ảnh thật ở trên hàng ảnh dựng.
        interpolate: Vẽ khung giữa hai khung nguồn từ pose nội suy (mượt; thời gian vẽ tăng theo
            fps) thay vì lặp lại khung nguồn.
        dense_gt: Cùng ``interpolate``: hàng ảnh thật dùng ảnh 10 Hz gốc của KITTI-360 nằm giữa
            các khung clip (cần dữ liệu gốc trên máy).
        gt_flow: Cùng ``interpolate``: không có ảnh thật ở giữa thì nội suy hàng ảnh thật bằng
            optical flow (ô ghi ``ground truth (interp)``); tắt thì giữ ảnh gần nhất.
        gt_flow_window: Phần cuối mỗi quãng giữa hai ảnh thật được nội suy (0..1); phần trước
            giữ nguyên ảnh thật. 0 là không nội suy, 1 là nội suy cả quãng.
        preset: ``chase`` vẽ Reality View (camera bay sau xe) thay cho video đi dọc; các tham số
            ``fps``, ``speed``, ``height``, ``with_gt``, ``interpolate``, ``dense_gt``, ``gt_flow``
            không dùng ở chế độ này (``fps`` vẫn là fps của video).
        name: Tên thư mục con của stage nhận kết quả chase (để hai rig không ghi đè nhau).
        distance_m: Khoảng cách camera chase tới pivot (mét); bỏ trống là mặc định của
            ``ChaseRig`` (16,2). Rig chưa thấy của notebook 19: 12 m.
        elevation_deg: Góc nâng camera chase (độ); bỏ trống là mặc định (16,9). Notebook 19: 24.
        shift_right_m: Dời camera chase sang phải (mét), trong hệ camera chase.
        shift_up_m: Dời camera chase lên trên (mét).
        pitch_deg: Ngẩng thêm (độ, dương là ngẩng lên).
        frames: Đoạn ``(đầu, cuối)`` theo thứ tự khung của camera trước trong clip, tính cả hai
            đầu (thử nhanh vài khung); bỏ trống là cả clip.
        fixer: Vá từng khung chase bằng Fixer rồi ghi ``novel_fixer.mp4`` (cần
            ``envs/install_fixer.sh``).
        fixer_mode: ``full`` hoặc ``holes``, như ``render.novel``.
        fixer_dtype: Kiểu số của Fixer, như ``render.novel``.
        keep_frames: Giữ ``fixer_frames/`` (``render/``, ``alpha/``, ``ground/``, ``fixed/``) sau
            khi xong, để ``scripts/novel_metrics.py`` đo; mặc định xoá khi có Fixer.
        sky: Ghép bầu trời của NuRec (``*.sky.npz`` của ``train.nurec``) vào ảnh chase: thêm bước
            xuất pose chase và bước lấy mẫu cubemap ở môi trường NuRec (``ncore_sky_views.py``).
    """

    model_config = ConfigDict(extra="forbid")

    fps: float = Field(default=30, gt=0, le=60)
    speed: float = Field(default=1, ge=0, le=32)
    height: int = Field(default=360, ge=120, le=1080)
    with_gt: bool = True
    interpolate: bool = True
    dense_gt: bool = True
    gt_flow: bool = True
    gt_flow_window: float = Field(default=0.2, ge=0, le=1)
    preset: Optional[Literal["chase"]] = None
    name: str = Field(default="chase", pattern=r"^[A-Za-z0-9_-]{1,40}$")
    distance_m: Optional[float] = Field(default=None, gt=0, le=100)
    elevation_deg: Optional[float] = Field(default=None, gt=0, lt=89)
    shift_right_m: float = Field(default=0.0, ge=-20, le=20)
    shift_up_m: float = Field(default=0.0, ge=-10, le=10)
    pitch_deg: float = Field(default=0.0, ge=-89, le=89)
    frames: Optional[tuple[int, int]] = None
    fixer: bool = False
    fixer_mode: Literal["full", "holes"] = "full"
    fixer_dtype: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    keep_frames: bool = False
    sky: bool = False

    @model_validator(mode="after")
    def _check_chase_options(self) -> "NurecVideoParams":
        """Tuỳ chọn của chase (rig, dời, Fixer, đoạn khung) chỉ dùng với ``preset: chase``.

        Raises:
            ValueError: Nếu có tuỳ chọn chase mà ``preset`` trống, hoặc ``frames`` sai thứ tự.
        """
        chase_only = (
            self.distance_m, self.elevation_deg, self.frames,
            self.shift_right_m or None, self.shift_up_m or None, self.pitch_deg or None,
            self.fixer or None, self.keep_frames or None, self.sky or None,
        )  # fmt: skip
        if self.preset is None and any(value is not None for value in chase_only):
            raise ValueError(
                "distance_m, elevation_deg, dời, xoay, frames, fixer cần preset: chase"
            )
        if self.frames is not None and not 0 <= self.frames[0] <= self.frames[1]:
            raise ValueError(f"frames {self.frames} sai: cần 0 <= đầu <= cuối")
        return self


def build_render_command(
    params: NurecVideoParams,
    ply: Path,
    views: Path,
    out: Path,
    cameras: list[str],
    dense_gt: Optional[Path] = None,
) -> list[str]:
    """Câu lệnh ``ncore_render_video.py`` (môi trường chính).

    Args:
        params: Tham số đã kiểm tra.
        ply: ``scene_nurec.ply`` của ``train.nurec``.
        views: ``views_all.npz`` của bước xuất.
        out: File MP4 cần ghi.
        cameras: Tên sensor NCore theo thứ tự camera của split.
        dense_gt: ``gt_dense.npz`` (ảnh thật giữa các khung), nếu có.
    """
    command = [
        sys.executable, "-u", str(nurec.TOOLS_DIR / "ncore_render_video.py"),
        str(ply), str(views), "--out", str(out),
        "--cameras", ",".join(cameras), "--fps", str(params.fps), "--speed", str(params.speed),
        "--height", str(params.height),
    ]  # fmt: skip
    if not params.with_gt:
        command.append("--no-gt")
    if params.interpolate:
        command.append("--interp")
        if dense_gt is not None and params.with_gt:
            command += ["--gt-dense", str(dense_gt)]
        if params.gt_flow and params.with_gt and params.gt_flow_window > 0:
            command += ["--gt-flow", "--gt-flow-window", str(params.gt_flow_window)]
    return command


def build_chase_commands(
    params: NurecVideoParams,
    ply: Path,
    views: Path,
    render_dir: Path,
    camera: str,
    render_id: str,
    sky_file: Optional[Path] = None,
) -> list[list[str]]:
    """Câu lệnh render chase (``ncore_render_chase.py``, môi trường chính) và vòng Fixer.

    Args:
        params: Tham số đã kiểm tra, ``preset == "chase"``.
        ply: ``scene_nurec.ply`` của ``train.nurec``.
        views: ``views_all.npz`` của camera trước (``ncore_eval_export.py --every 1``).
        render_dir: Thư mục nhận ``novel.mp4``, ``novel.json`` (``<stage>/<name>/``).
        camera: Tên sensor NCore của camera trước.
        render_id: Định danh ghi vào ``novel.json``.
        sky_file: ``*.sky.npz`` của run; cần khi ``params.sky``.

    Returns:
        ``[lệnh render]``; khi ``params.sky`` là ``[xuất pose chase, lấy mẫu trời, render ghép
        trời]``; thêm hai lệnh Fixer (vá, trộn) khi ``params.fixer``.

    Raises:
        ValueError: ``params.sky`` mà không có ``sky_file``.
    """
    render = [
        sys.executable, "-u", str(nurec.TOOLS_DIR / "ncore_render_chase.py"),
        str(ply), str(views), "--out", str(render_dir), "--camera", camera,
        "--width", str(CHASE_SIZE[0]), "--height", str(CHASE_SIZE[1]),
        "--render-id", render_id,
        "--shift-right-m", str(params.shift_right_m), "--shift-up-m", str(params.shift_up_m),
        "--pitch-deg", str(params.pitch_deg),
    ]  # fmt: skip
    if params.distance_m is not None:
        render += ["--distance-m", str(params.distance_m)]
    if params.elevation_deg is not None:
        render += ["--elevation-deg", str(params.elevation_deg)]
    if params.frames is not None:
        render += ["--frames", str(params.frames[0]), str(params.frames[1])]
    steps: list[list[str]] = []
    if params.sky:
        if sky_file is None:
            raise ValueError("sky: true cần file *.sky.npz của train.nurec")
        chase_views, chase_sky = render_dir / "chase_views.npz", render_dir / CHASE_SKY_FILE
        steps += [
            [*render, "--export-views", str(chase_views)],
            [
                str(nurec.nurec_python()), "-u", str(nurec.TOOLS_DIR / "ncore_sky_views.py"),
                str(chase_views), str(sky_file), "--out", str(chase_sky),
                "--max-side", str(max(CHASE_SIZE)),
            ],
        ]  # fmt: skip
        render += ["--sky-views", str(chase_sky)]
    if params.keep_frames or params.fixer:
        render.append("--keep-frames")
    steps.append(render)
    if not params.fixer:
        return steps
    fixer_params = NovelParams(
        fixer=True, fixer_mode=params.fixer_mode, fixer_dtype=params.fixer_dtype
    )
    return [*steps, *build_fixer_commands(fixer_params, render_dir)]


def dense_gt_command(
    raw_dir: Path, sequence: str, clip_json: Path, out: Path, height: int
) -> list[str]:
    """Câu lệnh ``kitti360_dense_gt.py`` bằng Python của môi trường NuRec."""
    return [
        str(nurec.nurec_python()), "-u", str(nurec.TOOLS_DIR / "kitti360_dense_gt.py"),
        "--data", str(raw_dir), "--sequence", sequence, "--clip", str(clip_json),
        "--out", str(out), "--height", str(height),
    ]  # fmt: skip


@register_stage("render.nurec_video")
class RenderNurecVideoStage(Stage):
    """Vẽ PLY của NuRec ở mọi khung của clip thành video ``flythrough.mp4``."""

    version: ClassVar[str] = "0.3.0"
    cacheable: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"model": "model", "clip": "ncore_clip", "split": "split"}
    outputs: ClassVar[dict[str, str]] = {"videos": "videos"}
    Params: ClassVar[type[BaseModel]] = NurecVideoParams

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Xuất mọi khung của clip rồi vẽ video.

        Returns:
            ``{"videos": <thư mục stage>}``.

        Raises:
            RuntimeError: Clip không có camera nào của split, hoặc một bước lỗi.
        """
        assert isinstance(params, NurecVideoParams)
        clip = json.loads((inputs["clip"] / CLIP_FILE).read_text(encoding="utf-8"))
        if params.preset == "chase":
            return self.run_chase(ctx, inputs, clip, params)
        sensors = [clip["sensors"][c] for c in ctx.split.cameras if c in clip["sensors"]]
        if not sensors:
            raise RuntimeError("clip NCore không có camera nào của split")
        log = ctx.output_dir / LOG_FILE
        views = ctx.output_dir / VIEWS_FILE
        ctx.progress(0.05, f"xuất mọi khung của clip ({len(sensors)} camera)")
        run_logged(
            [
                str(nurec.nurec_python()), "-u", str(nurec.TOOLS_DIR / "ncore_eval_export.py"),
                str(inputs["clip"] / clip["clip"]), "--out", str(views), "--every", "1",
                "--cameras", ",".join(sensors),
            ],
            log,
            should_stop=ctx.should_stop,
        )  # fmt: skip
        dense = self.dense_gt(ctx, inputs["clip"], clip, params, log)
        ctx.progress(0.4, "vẽ từng khung bằng gsplat")
        command = build_render_command(
            params,
            inputs["model"] / MERGED_PLY,
            views,
            ctx.output_dir / VIDEO_FILE,
            sensors,
            dense,
        )
        try:
            run_logged(command, log, should_stop=ctx.should_stop)
        finally:
            views.unlink(missing_ok=True)  # ảnh thật mọi khung: lớn, đã có trong cảnh
            if dense is not None:
                dense.unlink(missing_ok=True)
        if not (ctx.output_dir / VIDEO_FILE).is_file():
            raise RuntimeError(f"ncore_render_video.py xong nhưng không có {VIDEO_FILE}")
        return {"videos": ctx.output_dir}

    def run_chase(
        self, ctx: StageContext, inputs: dict[str, Path], clip: dict, params: NurecVideoParams
    ) -> dict[str, Path]:
        """Xuất camera trước, vẽ Reality View, vá bằng Fixer nếu bật.

        Returns:
            ``{"videos": <thư mục stage>}``; kết quả nằm ở ``<thư mục stage>/<name>/``.

        Raises:
            RuntimeError: Clip không có camera trước, hoặc một bước lỗi.
        """
        sensor = clip["sensors"].get(CHASE_CAMERA)
        if sensor is None:
            raise RuntimeError(
                f"clip NCore không có camera {CHASE_CAMERA} (camera nguồn của chase)"
            )
        render_dir = ctx.output_dir / params.name
        render_dir.mkdir(parents=True, exist_ok=True)
        log = ctx.output_dir / LOG_FILE
        views = ctx.output_dir / VIEWS_FILE
        ctx.progress(0.05, "xuất pose camera trước của clip")
        run_logged(
            [
                str(nurec.nurec_python()), "-u", str(nurec.TOOLS_DIR / "ncore_eval_export.py"),
                str(inputs["clip"] / clip["clip"]), "--out", str(views), "--every", "1",
                "--cameras", sensor,
            ],
            log,
            should_stop=ctx.should_stop,
        )  # fmt: skip
        sky_file = None
        if params.sky:
            from drive2sim.scripts.nurec_sky_eval import find_sky_file

            sky_file = find_sky_file(inputs["model"])
        commands = build_chase_commands(
            params,
            inputs["model"] / MERGED_PLY,
            views,
            render_dir,
            sensor,
            make_render_id(),
            sky_file,
        )
        try:
            for step, command in enumerate(commands):
                ctx.progress(0.2 + 0.7 * step / len(commands), f"chase bước {step + 1}")
                run_logged(command, log, should_stop=ctx.should_stop)
        finally:
            views.unlink(missing_ok=True)
            (render_dir / CHASE_SKY_FILE).unlink(missing_ok=True)  # ảnh trời float: cỡ 3 GB
        if not (render_dir / CHASE_VIDEO_FILE).is_file():
            raise RuntimeError(f"ncore_render_chase.py xong nhưng không có {CHASE_VIDEO_FILE}")
        if params.fixer:
            if not (render_dir / FIXER_VIDEO_FILE).is_file():
                raise RuntimeError(f"vòng Fixer xong nhưng thiếu {FIXER_VIDEO_FILE}")
            if not params.keep_frames:
                shutil.rmtree(render_dir / FIXER_DIR, ignore_errors=True)
        return {"videos": ctx.output_dir}

    def dense_gt(
        self, ctx: StageContext, clip_dir: Path, clip: dict, params: NurecVideoParams, log: Path
    ) -> Optional[Path]:
        """Ghi ``gt_dense.npz`` (ảnh thật 10 Hz giữa các khung clip) khi làm được; không thì None.

        Chỉ với cảnh KITTI-360 còn dữ liệu gốc, clip thưa hơn nguồn, ``with_gt``, ``interpolate``
        và ``dense_gt``. Lỗi ở bước này không làm hỏng video: ghi lý do vào log rồi bỏ qua.
        """
        manifest = ctx.scene.manifest
        ids = [int(f) for f in clip.get("frame_ids", [])]
        if not (params.dense_gt and params.with_gt and params.interpolate):
            return None
        if manifest.source.dataset != "kitti360" or not any(
            b - a > 1 for a, b in zip(ids, ids[1:])
        ):
            return None
        sequence = manifest.source.sequence_id
        try:
            raw = raw_kitti360_dir(ctx.scene.root)
            missing = missing_raw_files(raw, sequence, list(clip["sensors"]), lidar=False)
            if missing:
                raise RuntimeError(f"thiếu {', '.join(missing)} trong {raw}")
            out = ctx.output_dir / DENSE_GT_FILE
            ctx.progress(0.3, "lấy ảnh thật 10 Hz giữa các khung từ KITTI-360 gốc")
            run_logged(
                dense_gt_command(raw, sequence, clip_dir / CLIP_FILE, out, params.height),
                log,
                should_stop=ctx.should_stop,
            )
            return out if out.is_file() else None
        except RuntimeError as err:
            if ctx.should_stop():
                raise
            with log.open("a", encoding="utf-8") as f:
                f.write(f"bỏ qua ảnh thật 10 Hz (hàng ảnh thật giữ ảnh gần nhất): {err}\n")
            return None
