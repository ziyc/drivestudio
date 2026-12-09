"""Train Stage 22 plain and sparse U-Nets with feature ablations on shared draws.

Each scene gets its 2,000-update quota in visits of up to ten consecutive
updates, cycling through its five windows. Shuffled scene visits replace Stage
21's one-scene-per-update rotation. All active arms finish each draw before
advancing, and disjoint arm shards run the identical deterministic schedule.
"""
import argparse
import gc
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
import re
import time

import numpy as np
import torch

import os
import sys
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import features as D
from rollout import train_step
from protocol import ARMS, parse_arm, select_arms

def save_atomic(state, path):
    temporary = Path(path).with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


BLOCK = 10
VERSION = 2


def schedule(scenes, start=0, steps=D.E.STEPS):
    scenes = tuple(scenes)
    if not scenes or len(set(scenes)) != len(scenes) or not 0 <= start <= steps:
        raise ValueError("invalid scene list or resume step")
    order, samples = np.random.default_rng(0), np.random.default_rng(0)
    base, extra = divmod(steps, len(scenes))
    quota = [base + int(i < extra) for i in range(len(scenes))]
    complete = [0] * len(scenes)
    step = 0
    while step < steps:
        for i in order.permutation(len(scenes)):
            for _ in range(min(BLOCK, quota[i] - complete[i])):
                window = complete[i] % len(D.N.WINDOWS)
                vs, ps = D.win(window)
                views = [vs[j] for j in samples.choice(len(vs), 4, replace=False)]
                photos = [ps[j] for j in samples.choice(len(ps), 4, replace=False)]
                complete[i] += 1
                step += 1
                if step > start:
                    yield step, scenes[i], window, views, photos


def default_tag(arms):
    arms = select_arms(arms=arms)
    if arms == ARMS:
        return "all"
    archs = sorted({parse_arm(a)[0] for a in arms})
    modes = sorted({parse_arm(a)[1] for a in arms})
    depths = sorted({parse_arm(a)[2] for a in arms})
    return f"{''.join(archs)}_{''.join(modes)}_d{'-'.join(map(str, depths))}"


def progress_path(root, tag):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError(f"Invalid Stage 22 resume tag: {tag!r}")
    return Path(root) / f"s22_resume_{tag}.pt"


def make_arms(device, arms=ARMS):
    arms = select_arms(arms=arms)
    models, opts = {}, {}
    for key in arms:
        arch, mode, _ = parse_arm(key)
        torch.manual_seed(0)
        models[key] = D.make(f"{arch}{mode}").to(device)
        opts[key] = torch.optim.Adam(models[key].parameters(), lr=D.E.LR_NET)
    return models, opts


def save_progress(path, fingerprint, step, models, opts, seconds, arms=None):
    active = tuple(models) if arms is None else select_arms(arms=arms)
    save_atomic(dict(version=VERSION, protocol_fingerprint=fingerprint, arms=list(active), step=step,
                     models={k: models[k].state_dict() for k in active},
                     optimizers={k: opts[k].state_dict() for k in active},
                     seconds={k: seconds[k] for k in active}), path)


def restore_progress(path, fingerprint, models, opts, arms=None):
    active = tuple(models) if arms is None else select_arms(arms=arms)
    if not path.exists():
        return 0, dict.fromkeys(active, 0.0)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("version") != VERSION or state.get("protocol_fingerprint") != fingerprint
            or tuple(state.get("arms", ())) != active
            or not 0 <= state.get("step", -1) <= D.E.STEPS
            or any(set(state.get(k, ())) != set(active) for k in ("models", "optimizers", "seconds"))):
        raise ValueError("incompatible Stage 22 progress bundle")
    for key in active:
        models[key].load_state_dict(state["models"][key])
        opts[key].load_state_dict(state["optimizers"][key])
    return state["step"], state["seconds"]


def update(W, Fs, fw, views, photos, key, net, opt, vox=None):
    arch, mode, depth = parse_arm(key)
    variant = f"{arch}{mode}"
    opt.zero_grad(set_to_none=True)
    losses = train_step(W, net, Fs, fw, views, photos, depth, arm=variant, vox=vox if arch == "s" else None)
    if not all(np.isfinite(v) for v in losses.values()):
        raise FloatingPointError(f"{key} has nonfinite image loss: {losses}")
    torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
    opt.step()
    return losses


def train_block(scene, rows, models, opts, seconds, progress, digest, arms=None):
    active = tuple(models) if arms is None else select_arms(arms=arms)
    need_vox = any(parse_arm(key)[0] == "s" for key in active)
    # Only one mmap-backed scene is resident. The base render fixes every dense
    # shifted mask before training; active editors cannot alter each other's masks.
    worlds, features, windows = D.resident20([scene], max_gb=51.5, mmap_windows=True)
    world, Fs = worlds[scene], features[scene]
    D.E.move(world, Fs, "cuda")
    vox = D.N.to(D.N.build_vox(world.spatial_coords()), "cuda") if need_vox else None
    try:
        for step, _, window, views, photos in rows:
            fw = D.N.to(windows[scene][window], "cuda")
            losses = {}
            torch.cuda.synchronize()
            for key in active:
                start = time.monotonic()
                losses[key] = update(world, Fs, fw, views, photos, key, models[key], opts[key], vox=vox)
                torch.cuda.synchronize()
                seconds[key] += time.monotonic() - start
            del fw
            # One atomic bundle means partial updates of a draw are replayed together.
            if step == 1 or step % BLOCK == 0 or step == D.E.STEPS:
                save_progress(progress, digest, step, models, opts, seconds, arms=active)
            metrics = " ".join(f"{k}={v['photos']:.5f}/{v['run2']:.5f}" for k, v in losses.items())
            print(f"step {step}/{D.E.STEPS} scene {scene} window {window} photos/run2 {metrics}", flush=True)
    finally:
        del vox


def train(protocol, digest, arms=ARMS, tag=None):
    active = select_arms(arms=arms)
    root = Path(D.E.OUT)
    bundle_tag = default_tag(active) if tag is None else tag
    progress = progress_path(root, bundle_tag)
    models, opts = make_arms("cuda", arms=active)
    start, seconds = restore_progress(progress, digest, models, opts, arms=active)
    rows = schedule(protocol["train"], start)
    for scene, block in groupby(rows, key=lambda row: row[1]):
        train_block(scene, block, models, opts, seconds, progress, digest, arms=active)
        gc.collect()
        torch.cuda.empty_cache()
    for key in active:
        save_atomic(models[key].state_dict(), root / f"net22_{key}_{D.E.STEPS}.pt")
    print(f"Stage 22 training complete ({bundle_tag}, {len(active)} arms); synchronized seconds per arm",
          seconds, flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", help="Comma-separated arm ids (overrides --arch/--modes/--depths)")
    parser.add_argument("--arch", help="Comma-separated architectures from p,s (default: all)")
    parser.add_argument("--modes", help="Comma-separated feature modes from A,I,C,B (default: all)")
    parser.add_argument("--depths", help="Comma-separated rollout depths from 1,3,12 (default: all)")
    parser.add_argument("--tag", help="Resume bundle tag (default derived from selected arms)")
    args = parser.parse_args(argv)
    if args.arms:
        selected = select_arms(arms=[item.strip() for item in args.arms.split(",") if item.strip()])
    else:
        archs = [item.strip() for item in args.arch.split(",") if item.strip()] if args.arch else None
        modes = [item.strip() for item in args.modes.split(",") if item.strip()] if args.modes else None
        depths = [int(item.strip()) for item in args.depths.split(",") if item.strip()] if args.depths else None
        selected = select_arms(archs=archs, modes=modes, depths=depths)
    return selected, args.tag


if __name__ == "__main__":
    import fcntl
    from protocol import configure, fingerprint, load_protocol

    torch.set_num_threads(4)
    selected, tag = parse_args()
    p = load_protocol()
    configure(p)
    lock_dir = Path(D.E.OUT) / "s22_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for arm in sorted(selected):
            handle = stack.enter_context((lock_dir / f"{arm}.lock").open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(p, fingerprint(p), arms=selected, tag=tag)
