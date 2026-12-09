#!/usr/bin/env python3
"""Queue DriveStudio Street Gaussians training from the repository root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from tempfile import mkdtemp


def train_scenes(gpu, pending, batch_dir):
    env = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": gpu,
        "PYTHONPATH": str(Path.cwd()),
    }
    failed = 0
    while True:
        try:
            scene = pending.get_nowait()
        except Empty:
            return failed

        run_name = f"{scene:03d}-front-f000-099"
        run_dir = batch_dir / run_name
        run_dir.mkdir()
        log_path = run_dir / "train.log"
        print(f"START scene {scene:03d} on GPU {gpu} | {log_path}", flush=True)
        command = [
            sys.executable, "-u", "tools/train.py",
            "--config_file", "configs/streetgs.yaml",
            "--output_root", "work_dirs",
            "--project", str(batch_dir.relative_to("work_dirs")),
            "--run_name", run_name,
            "dataset=waymo/1cams", f"data.scene_idx={scene}",
            "data.start_timestep=0", "data.end_timestep=99",
            "data.pixel_source.load_smpl=false", "render.render_novel=null",
            "render.fps=20",
        ]
        with log_path.open("wb") as log:
            try:
                result = subprocess.run(
                    command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, check=False,
                )
                status = result.returncode
            except OSError as exc:
                log.write(f"Could not start training: {exc}\n".encode("utf-8"))
                status = 1
        if status:
            failed += 1
            print(f"FAILED scene {scene:03d} on GPU {gpu} (exit {status}) | {log_path}", flush=True)
        else:
            print(f"DONE scene {scene:03d} on GPU {gpu}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="Comma-separated GPU IDs, e.g. 0,1,2,3")
    parser.add_argument("--jobs-per-gpu", type=int, default=1, help="Concurrent jobs per GPU (default 1)")
    parser.add_argument("--all", action="store_true", help="Queue every processed Waymo training scene")
    parser.add_argument("scenes", nargs="*", type=int, help="Scene IDs, e.g. 000 007 016 043")
    args = parser.parse_args()

    gpus = [gpu.strip() for gpu in args.gpus.split(",")]
    if any(re.fullmatch(r"0|[1-9][0-9]*", gpu) is None for gpu in gpus) or len(set(gpus)) != len(gpus):
        parser.error("--gpus must contain distinct non-negative GPU IDs")
    if args.jobs_per_gpu < 1:
        parser.error("--jobs-per-gpu must be at least 1")
    if args.all == bool(args.scenes):
        parser.error("pass --all or list scene IDs")
    if len(set(args.scenes)) != len(args.scenes):
        parser.error("duplicate scene IDs")

    data_root = Path("data/waymo/processed/training")
    if not (Path("tools/train.py").is_file() and Path("configs/streetgs.yaml").is_file() and data_root.is_dir()):
        parser.error("run from the DriveStudio root with processed Waymo training data")
    available = {
        int(path.name) for path in data_root.iterdir()
        if path.is_dir() and re.fullmatch(r"[0-9]{3}", path.name)
    }
    scenes = sorted(available) if args.all else args.scenes
    missing = sorted(set(scenes) - available)
    if not scenes or missing:
        parser.error(f"processed scenes missing: {missing}" if missing else "no processed scenes found")

    output_root = Path("work_dirs/thesis_streetgs")
    output_root.mkdir(parents=True, exist_ok=True)
    done = [s for s in scenes if any(output_root.glob(f"*/{s:03d}-front-f000-099/checkpoint_final.pth"))]
    if done:
        print(f"Skipping {len(done)} scenes with checkpoint_final.pth: {' '.join(f'{s:03d}' for s in done)}", flush=True)
        scenes = [s for s in scenes if s not in done]
    if not scenes:
        print("All requested scenes already trained.", flush=True)
        return 0
    batch_name = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=output_root)).name
    batch_dir = output_root / batch_name
    pending = Queue()
    for scene in scenes:
        pending.put(scene)

    workers = (gpus * min(args.jobs_per_gpu, len(scenes)))[:len(scenes)]
    print(f"Queued {len(scenes)} scenes with {len(workers)} training slots | {batch_dir}", flush=True)
    with ThreadPoolExecutor(max_workers=len(workers)) as executor:
        futures = [executor.submit(train_scenes, gpu, pending, batch_dir) for gpu in workers]
        failed = sum(future.result() for future in futures)

    print(f"Finished: {len(scenes) - failed} succeeded, {failed} failed | {batch_dir}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
