"""Chấm lại một run Instant NuRec khi ghép bầu trời (cubemap), tách riêng khỏi kết quả không ghép.

File này chứa:
- ``build_commands``: bốn lệnh: xuất view test từ clip NCore, tính ảnh trời cho từng view
  (``ncore_sky_views.py``, môi trường NuRec), chấm không ghép và chấm có ghép trời
  (``ncore_eval_render.py``, ``--sky-views``, môi trường chính). Chấm lại cả bản không ghép bằng
  cùng mã để hai bên cùng có ``sky_psnr`` (PSNR riêng vùng trời theo mask SegFormer).
- ``find_sky_file``: file ``*.sky.npz`` của run.
- ``compare``: bảng ``không ghép`` và ``có ghép`` cạnh nhau.
- ``main``: ``python -m drive2sim.scripts.nurec_sky_eval <thư mục run> [--workdir ...]``.

``eval.ncore`` chấm ảnh render từ PLY, mà trời của NuRec nằm ngoài PLY nên pixel trời đen; số đó
giữ nguyên là kết quả "không ghép". Script này dùng lại ``views.json`` của ``eval.ncore`` (cùng
khung test, cùng mask) và ghi kết quả có trời vào ``<run>/d2s/stages/eval.ncore/sky/`` cùng
``sky_comparison.json``. Chạy trên máy có môi trường NuRec và môi trường chính (máy thuê).
Công thức ghép lấy từ ``instant_nurec/predict/render_preview.py``; cubemap lấy mẫu bằng đường CPU
của ``sample_sky_cubemap`` (không qua nvdiffrast), nên khác nhẹ ở đường nối giữa các mặt.
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from drive2sim.external import nurec
from drive2sim.stages.eval.ncore import METRICS_FILE, PLAN_FILE
from drive2sim.stages.train.nurec import MERGED_PLY

SKY_DIR = "sky"
COMPARISON_FILE = "sky_comparison.json"
SUMMARY_KEYS = (
    "psnr_mean",
    "ssim_mean",
    "lpips_mean",
    "coverage_mean",
    "occupied_psnr",
    "sky_psnr",
)
NO_SKY_DIR = "nosky"


def build_commands(
    clip_json: Path,
    ply: Path,
    sky: Path,
    plan: Path,
    work: Path,
    frame_indices: Sequence[int],
    sensors: Sequence[str],
) -> list[list[str]]:
    """Bốn lệnh của lần chấm có và không ghép trời (xem docstring file).

    Args:
        clip_json: File JSON của clip NCore (``clip.json["clip"]``).
        ply: ``scene_nurec.ply`` của run.
        sky: ``*.sky.npz`` của run.
        plan: ``views.json`` của ``eval.ncore`` (khung test, mask, góc).
        work: Thư mục ghi ``views.npz``, ``sky_views.npz`` và kết quả.
        frame_indices: Chỉ số khung trong clip của các view test.
        sensors: Tên sensor NCore.

    Returns:
        ``[xuất view, tính trời, chấm không ghép (``work/nosky``), chấm có ghép (``work``)]``.
    """
    python = str(nurec.nurec_python())
    views, sky_views = work / "views.npz", work / "sky_views.npz"
    export = [
        python, "-u", str(nurec.TOOLS_DIR / "ncore_eval_export.py"), str(clip_json),
        "--out", str(views),
        "--frame-indices", ",".join(str(i) for i in sorted(set(frame_indices))),
        "--cameras", ",".join(sensors),
    ]  # fmt: skip
    sky_cmd = [
        python, "-u", str(nurec.TOOLS_DIR / "ncore_sky_views.py"), str(views), str(sky),
        "--out", str(sky_views),
    ]  # fmt: skip
    render = [
        sys.executable,
        "-u",
        str(nurec.TOOLS_DIR / "ncore_eval_render.py"),
        str(ply),
        str(views),
    ]
    plain = [*render, "--out", str(work / NO_SKY_DIR), "--views-json", str(plan)]
    evaluate = [
        *plain[:-4],
        "--out",
        str(work),
        "--views-json",
        str(plan),
        "--sky-views",
        str(sky_views),
    ]
    return [export, sky_cmd, plain, evaluate]


def find_sky_file(model_dir: Path) -> Path:
    """File ``*part00.sky.npz`` trong thư mục ``train.nurec`` của run.

    Raises:
        FileNotFoundError: Nếu không có file trời (run không giữ đầu ra gốc của NuRec).
    """
    found = sorted(model_dir.rglob("*.sky.npz"))
    if not found:
        raise FileNotFoundError(f"không có *.sky.npz trong {model_dir}")
    if len(found) > 1:
        print(
            f"CẢNH BÁO: {len(found)} file trời, chỉ dùng {found[0].name} (chưa hỗ trợ nhiều lượt)"
        )
    return found[0]


def compare(without: dict, with_sky: dict) -> dict:
    """Bảng số ``không ghép`` / ``có ghép`` theo camera và tổng."""
    result = {}
    for camera in sorted(set(without) | set(with_sky)):
        a = without.get(camera, {}).get("_summary", without.get(camera, {}))
        b = with_sky.get(camera, {}).get("_summary", with_sky.get(camera, {}))
        result[camera] = {
            key: {"without_sky": a.get(key), "with_sky": b.get(key)}
            for key in SUMMARY_KEYS
            if key in a or key in b
        }
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào dòng lệnh."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)

    stages = args.run_dir / "d2s" / "stages"
    eval_dir = stages / "eval.ncore"
    artifact = json.loads((eval_dir / "artifact.json").read_text(encoding="utf-8"))
    cache = {
        k.split("/")[1].split("@")[0]: k for k in artifact["inputs"] if "/" in k and ":" not in k
    }
    clip_dir = args.workdir / "cache" / cache["prep.ncore"]
    clip = json.loads((clip_dir / "clip.json").read_text(encoding="utf-8"))
    model_stage = (
        "train.nurec_refine" if (stages / "train.nurec_refine").is_dir() else "train.nurec"
    )
    plan = eval_dir / PLAN_FILE
    plan_doc = json.loads(plan.read_text(encoding="utf-8"))
    indices = sorted({int(i) for frames in plan_doc["views"].values() for i in frames})
    sensors = sorted(plan_doc["views"])
    work = eval_dir / SKY_DIR
    work.mkdir(exist_ok=True)
    commands = build_commands(
        clip_dir / clip["clip"],
        stages / model_stage / MERGED_PLY
        if (stages / model_stage / MERGED_PLY).is_file()
        else stages / "train.nurec" / MERGED_PLY,
        find_sky_file(stages / "train.nurec"),
        plan,
        work,
        indices,
        sensors,
    )
    (work / NO_SKY_DIR).mkdir(exist_ok=True)
    for command in commands:
        subprocess.run(command, check=True)
    without = json.loads((work / NO_SKY_DIR / METRICS_FILE).read_text(encoding="utf-8"))
    with_sky = json.loads((work / METRICS_FILE).read_text(encoding="utf-8"))
    table = {"cameras": compare(without, with_sky)}
    (eval_dir / COMPARISON_FILE).write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(table, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
