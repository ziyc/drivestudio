"""Stage ``train.nurec_refine``: tối ưu tiếp PLY của Instant NuRec trên ảnh train của clip.

Instant NuRec đoán Gaussian trong một lượt từ vài khung ngữ cảnh, nên ảnh dựng nhoè và nhạt (độ
tương phản thấp hơn ảnh thật nhiều). Stage này lấy ``scene_nurec.ply`` của ``train.nurec`` làm
điểm xuất phát rồi tối ưu tiếp như 3DGS:
1. ``ncore_eval_export.py`` (môi trường NuRec): pose, thông số camera, ảnh, mask ego của mọi khung
   train của split trong clip, lọc đúng từng cặp khung–camera qua ``train_views.json``.
   Camera chỉ test không được xuất sang refinement.
2. ``ncore_refine.py`` (môi trường chính, gsplat; camera mắt cá bằng 3DGUT): L1 + D-SSIM, giữ
   nguyên số Gaussian (``strategy: mcmc`` thêm Gaussian, còn thử nghiệm). ``gpus`` > 1 (hoặc 0:
   mọi GPU còn trống) chia clip theo quãng đường cho các GPU, mỗi GPU tối ưu một đoạn: PLY quá
   lớn cho một GPU không phải tỉa, và xong nhanh gần ``gpus`` lần.

3. ``fixer: true`` (mặc định tắt): sau bước 2, ``ncore_pseudo_views.py`` render góc lệch làn
   (``fixer_shifts_m`` mét sang ngang, cứ ``fixer_every`` khung một lần) từ PLY vừa tối ưu, Fixer
   (venv riêng, ``drive2sim.external.fixer``) vá các ảnh đó, rồi tối ưu thêm ``fixer_iters`` bước
   trên ảnh train cộng ảnh đã vá (lỗi của ảnh vá nhân ``fixer_weight``). Như Difix3D+ (mục
   "progressive 3D update"); chỉ dùng một GPU. Xem docs/methods/fixer.md.

File bầu trời ``*.sky.npz`` của ``train.nurec`` được chép theo (``copy_sky``).

Kết quả ``scene_nurec.ply`` cùng định dạng với PLY của ``train.nurec`` nên ``eval.ncore``,
``export.nurec_ply``, ``render.nurec_video``, ``render.carla`` đứng sau dùng luôn (đầu vào
``model`` nhận stage gần nhất phía trước). ``train_stats.json`` cộng thời gian tối ưu vào thời gian
dựng. ``iters`` = 0 thì chỉ chép PLY (tắt tối ưu).

File này chứa ``RefineParams``, ``train_indices``, ``refine_command`` và ``TrainNurecRefineStage``.
"""

import json
import shutil
import sys
import time
from pathlib import Path
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from drive2sim.engine.registry import register_stage
from drive2sim.engine.stage import Stage, StageContext
from drive2sim.external import fixer, nurec
from drive2sim.stages.commands import LOG_FILE, run_logged
from drive2sim.stages.eval.ncore import clip_test_indices, clip_test_views
from drive2sim.stages.prep.ncore import CLIP_FILE
from drive2sim.stages.train.nurec import BEFORE_FIXER_PLY, MERGED_PLY, STATS_FILE

VIEWS_FILE = "train_views.npz"
REFINE_FILE = "refine.json"
REFINE_BASE_FILE = "refine_base.json"
PSEUDO_DIR = "fixer_views"
FIXER_FILE = "fixer.json"


class RefineParams(BaseModel):
    """Tham số của ``train.nurec_refine``.

    Attributes:
        iters: Số bước tối ưu; 0 là tắt (chép PLY của NuRec).
        strategy: ``none`` (mặc định) giữ nguyên số Gaussian; ``mcmc`` dời và thêm Gaussian
            (thử nghiệm: với drive_0006 làm PSNR giảm).
        cap_factor: Với ``mcmc``: số Gaussian tối đa so với PLY của NuRec.
        max_side: Ảnh có cạnh dài hơn bị thu nhỏ về cỡ này khi tối ưu.
        means_lr: Tốc độ học vị trí Gaussian (mét mỗi bước), giảm dần còn 1% ở bước cuối.
        ssim_weight: Trọng số D-SSIM trong hàm lỗi (phần còn lại là L1).
        max_gaussians: PLY nhiều Gaussian hơn thì tỉa (giữ Gaussian đục nhất) trước khi tối ưu;
            0 là tự tính theo VRAM trống (PLY "không giới hạn" của clip dài vượt 48 GB).
        gpus: Số GPU tối ưu song song (chia clip theo quãng đường, mỗi GPU một đoạn); 0 là mọi
            GPU còn trống. Chỉ dùng với ``strategy: none``.
        overlap_m: Với nhiều GPU: Gaussian của đoạn khác trong chừng này mét quanh camera của một
            đoạn được đưa vào làm ngữ cảnh khi tối ưu đoạn đó.
        fixer: Bật vòng Fixer sau khi tối ưu (cần ``envs/install_fixer.sh``).
        fixer_iters: Số bước tối ưu thêm trên ảnh train cộng ảnh Fixer.
        fixer_every: Cứ chừng này khung lấy một khung làm góc lệch làn (10 Hz: 25 khung là
            2,5 giây).
        fixer_shifts_m: Các khoảng dời ngang (mét, âm là sang trái) của góc lệch làn.
        fixer_weight: Trọng số lỗi của ảnh Fixer so với ảnh train thật.
    """

    model_config = ConfigDict(extra="forbid")

    iters: int = Field(default=30000, ge=0, le=200000)
    strategy: Literal["none", "mcmc"] = "none"
    cap_factor: float = Field(default=1.5, ge=1, le=4)
    max_side: int = Field(default=1408, ge=256, le=4096)
    means_lr: float = Field(default=1e-3, gt=0, le=0.1)
    ssim_weight: float = Field(default=0.2, ge=0, le=1)
    max_gaussians: int = Field(default=0, ge=0, le=500_000_000)
    gpus: int = Field(default=1, ge=0, le=16)
    overlap_m: float = Field(default=50.0, ge=0, le=1000)
    fixer: bool = False
    fixer_iters: int = Field(default=10000, ge=1, le=200000)
    fixer_every: int = Field(default=25, ge=1, le=1000)
    fixer_shifts_m: list[float] = Field(default=[-1.5, 1.5], min_length=1, max_length=8)
    fixer_weight: float = Field(default=0.5, gt=0, le=1)


def copy_sky(source_dir: Path, out: Path) -> list[Path]:
    """Chép ``*.sky.npz`` của Instant NuRec sang thư mục stage (tối ưu không đổi bầu trời).

    ``render.nurec_video`` (``sky: true``) và Studio tìm file trời trong ``model`` của stage gần
    nhất, mà plan NuRec luôn có ``train.nurec_refine`` (kể cả ``iters: 0``).
    """
    copied = []
    for sky in sorted(source_dir.rglob("*.sky.npz")):
        target = out / sky.name
        shutil.copy2(sky, target)
        copied.append(target)
    return copied


def train_indices(clip: dict, test_frames: list[int]) -> list[int]:
    """Chỉ số khung của clip dùng để tối ưu: mọi khung trừ khung test của split.

    Args:
        clip: ``clip.json`` của ``prep.ncore``.
        test_frames: Chỉ số khung test trong cảnh (``split.test``).
    """
    test = set(clip_test_indices(clip, test_frames))
    return [i for i in range(len(clip["frame_ids"])) if i not in test]


def refine_command(
    params: RefineParams, ply: Path, views: Path, out: Path, extra_views: Optional[Path] = None
) -> list[str]:
    """Câu lệnh ``ncore_refine.py`` (môi trường chính, cần gsplat).

    Với ``extra_views`` (vòng Fixer): ``fixer_iters`` bước trên một GPU, thêm ảnh Fixer.
    """
    if extra_views is not None:
        return [
            sys.executable, "-u", str(nurec.TOOLS_DIR / "ncore_refine.py"), str(ply), str(views),
            "--out", str(out), "--iters", str(params.fixer_iters), "--strategy", "none",
            "--max-side", str(params.max_side), "--means-lr", str(params.means_lr),
            "--ssim-weight", str(params.ssim_weight), "--max-gaussians", str(params.max_gaussians),
            "--gpus", "1", "--extra-views", str(extra_views),
            "--extra-weight", str(params.fixer_weight),
        ]  # fmt: skip
    return [
        sys.executable, "-u", str(nurec.TOOLS_DIR / "ncore_refine.py"), str(ply), str(views),
        "--out", str(out), "--iters", str(params.iters), "--strategy", params.strategy,
        "--cap-factor", str(params.cap_factor), "--max-side", str(params.max_side),
        "--means-lr", str(params.means_lr), "--ssim-weight", str(params.ssim_weight),
        "--max-gaussians", str(params.max_gaussians), "--gpus", str(params.gpus),
        "--overlap-m", str(params.overlap_m),
    ]  # fmt: skip


@register_stage("train.nurec_refine")
class TrainNurecRefineStage(Stage):
    """Tối ưu tiếp PLY của Instant NuRec trên các khung train của clip NCore."""

    # 0.2.0 (lọc cặp khung–camera train) và 0.3.0 (refine nhiều GPU) tách nhánh từ 0.1.0; bản
    # gộp cả hai là hành vi mới.
    version: ClassVar[str] = "0.6.0"  # 0.6.0: giữ PLY trước vòng Fixer (BEFORE_FIXER_PLY)
    cacheable: ClassVar[bool] = False
    uses_lidar: ClassVar[bool] = False
    inputs: ClassVar[dict[str, str]] = {"model": "model", "clip": "ncore_clip", "split": "split"}
    outputs: ClassVar[dict[str, str]] = {"model": "model"}
    Params: ClassVar[type[BaseModel]] = RefineParams

    def run(
        self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel
    ) -> dict[str, Path]:
        """Xuất khung train, tối ưu, ghi ``scene_nurec.ply`` và ``train_stats.json``.

        Returns:
            ``{"model": <thư mục stage>}``.

        Raises:
            RuntimeError: Split không có khung train nào trong clip, hoặc một bước lỗi.
        """
        assert isinstance(params, RefineParams)
        out = ctx.output_dir
        source = inputs["model"] / MERGED_PLY
        stats_path = inputs["model"] / STATS_FILE
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
        copy_sky(inputs["model"], out)
        if params.iters == 0:
            shutil.copy2(source, out / MERGED_PLY)
            (out / STATS_FILE).write_text(json.dumps(stats, indent=2) + "\n")
            return {"model": out}
        clip = json.loads((inputs["clip"] / CLIP_FILE).read_text(encoding="utf-8"))
        indices = clip_test_indices(
            clip,
            [
                frame
                for frame, camera in ctx.split.train
                if camera not in ctx.split.test_only_cameras
            ],
        )
        if not indices:
            raise RuntimeError("không có khung train nào của split nằm trong clip NCore")
        sensors = [
            clip["sensors"][c]
            for c in ctx.split.cameras
            if c in clip["sensors"] and c not in ctx.split.test_only_cameras
        ]
        view_plan = out / "train_views.json"
        view_plan.write_text(
            json.dumps(
                clip_test_views(
                    clip,
                    ctx.split.train,
                    {
                        c: clip["sensors"][c]
                        for c in ctx.split.cameras
                        if c in clip["sensors"] and c not in ctx.split.test_only_cameras
                    },
                    {camera.camera_id: i for i, camera in enumerate(ctx.scene.manifest.cameras)},
                )
            ),
            encoding="utf-8",
        )
        log = out / LOG_FILE
        views = out / VIEWS_FILE
        ctx.progress(0.02, f"xuất {len(indices)} khung train ({len(sensors)} camera)")
        try:
            run_logged(
                [
                    str(nurec.nurec_python()), "-u", str(nurec.TOOLS_DIR / "ncore_eval_export.py"),
                    str(inputs["clip"] / clip["clip"]), "--out", str(views),
                    "--frame-indices", ",".join(map(str, indices)),
                    "--cameras", ",".join(sensors), "--views-json", str(view_plan),
                ],
                log,
                should_stop=ctx.should_stop,
            )  # fmt: skip
            ctx.progress(0.1, f"tối ưu {params.iters} bước bằng gsplat ({params.strategy})")
            run_logged(
                refine_command(params, source, views, out / MERGED_PLY),
                log,
                should_stop=ctx.should_stop,
            )
            fixer_stats = None
            if params.fixer:
                shutil.copy2(out / MERGED_PLY, out / BEFORE_FIXER_PLY)
                fixer_stats = self._fixer_round(ctx, params, views, log)
        finally:
            views.unlink(missing_ok=True)  # ảnh mọi khung train: hàng chục GB, đã có trong cảnh
        refine = json.loads((out / REFINE_FILE).read_text(encoding="utf-8"))
        if fixer_stats is not None:
            refine["fixer"] = fixer_stats
            refine["refine_time_s"] = round(refine["refine_time_s"] + fixer_stats["time_s"], 1)
            refine["peak_vram_mb"] = max(
                int(refine.get("peak_vram_mb", 0)), fixer_stats["refine"]["peak_vram_mb"]
            )
            (out / REFINE_FILE).write_text(json.dumps(refine, indent=2) + "\n")
        ctx.report_peak_vram(int(refine.get("peak_vram_mb", 0)))
        stats.update(
            {
                "train_time_s": round(
                    float(stats.get("train_time_s") or 0) + refine["refine_time_s"], 1
                ),
                "num_gaussians": refine["gaussians_after"],
                "num_iters": params.iters,
                "refine": refine,
            }
        )
        (out / STATS_FILE).write_text(json.dumps(stats, indent=2) + "\n")
        return {"model": out}

    def _fixer_round(
        self, ctx: StageContext, params: RefineParams, views: Path, log: Path
    ) -> dict:
        """Vòng Fixer: render góc lệch làn, vá bằng Fixer, tối ưu thêm trên ảnh train + ảnh vá.

        Ghi đè ``scene_nurec.ply`` (bản trước vòng nằm ở ``BEFORE_FIXER_PLY``); ``refine.json``
        giữ thống kê của lần tối ưu đầu, thống kê
        của vòng thêm nằm trong ``fixer.json``. Ảnh render và ảnh vá (``fixer_views/``) giữ lại
        để xem.

        Returns:
            Thống kê của vòng: số ảnh, thời gian từng bước, ``refine.json`` của vòng thêm.
        """
        out = ctx.output_dir
        began = time.perf_counter()
        pseudo = out / PSEUDO_DIR
        tools = nurec.TOOLS_DIR / "ncore_pseudo_views.py"
        shifts = ",".join(f"{shift:g}" for shift in params.fixer_shifts_m)
        ctx.progress(0.6, f"Fixer: render góc lệch {shifts} m, mỗi {params.fixer_every} khung")
        run_logged(
            [
                sys.executable, "-u", str(tools), "render", str(out / MERGED_PLY), str(views),
                "--out-dir", str(pseudo / "render"), "--every", str(params.fixer_every),
                f"--shifts={shifts}", "--max-side", str(params.max_side),
            ],
            log,
            should_stop=ctx.should_stop,
        )  # fmt: skip
        rendered = time.perf_counter()
        ctx.progress(0.7, "Fixer: vá ảnh")
        run_logged(
            fixer.fixer_command(pseudo / "render", pseudo / "fixed"),
            log,
            should_stop=ctx.should_stop,
        )
        fixed = time.perf_counter()
        extra = pseudo / "pseudo_views.npz"
        run_logged(
            [
                sys.executable, "-u", str(tools), "pack", str(pseudo / "render"),
                "--fixed", str(pseudo / "fixed"), "--out", str(extra),
            ],
            log,
            should_stop=ctx.should_stop,
        )  # fmt: skip
        (out / REFINE_FILE).replace(out / REFINE_BASE_FILE)
        ctx.progress(0.75, f"Fixer: tối ưu thêm {params.fixer_iters} bước")
        try:
            run_logged(
                refine_command(params, out / MERGED_PLY, views, out / MERGED_PLY, extra),
                log,
                should_stop=ctx.should_stop,
            )
        finally:
            extra.unlink(missing_ok=True)  # ảnh vá đã có dạng PNG trong fixed/
        round_stats = json.loads((out / REFINE_FILE).read_text(encoding="utf-8"))
        (out / REFINE_BASE_FILE).replace(out / REFINE_FILE)
        info = json.loads((pseudo / "render" / "pseudo.json").read_text(encoding="utf-8"))
        stats = {
            "views": info["views"], "frames": len(info["frames"]), "shifts_m": info["shifts_m"],
            "iters": params.fixer_iters, "weight": params.fixer_weight,
            "render_s": round(rendered - began, 1), "fix_s": round(fixed - rendered, 1),
            "time_s": round(time.perf_counter() - began, 1), "refine": round_stats,
        }  # fmt: skip
        (out / FIXER_FILE).write_text(json.dumps(stats, indent=2) + "\n")
        return stats
