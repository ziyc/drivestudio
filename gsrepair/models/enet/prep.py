"""Protocol-gated, bulk-cached per-scene preparation helpers for Stage 22."""
import argparse
import json
import os
from pathlib import Path
import sys

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import paths
from protocol import configure, load_protocol

GS = Path(paths.DATA_ROOT)
BULK_ROOT = Path(paths.BULK_ROOT)
EXPECTED_HOLD = list(range(5, 100, 10))


def allow_scene(scene, protocol, verify_lock=None):
    """Ensure scene belongs to Stage 22 and gate test scenes behind a verified weight lock."""
    if not isinstance(scene, str) or "/" in scene or "\\" in scene or ".." in scene:
        raise ValueError(f"Invalid Stage 22 scene id: {scene!r}")
    for split in ("train", "val", "test"):
        if scene in protocol[split]:
            if split == "test":
                if verify_lock is None:
                    from eval import validated_weights
                    verify_lock = validated_weights
                verify_lock(protocol)
            return split
    raise ValueError(f"Scene {scene!r} is outside the Stage 22 splits")


def cache_directory(cache, bulk):
    """Reuse an existing scene cache directory; symlink new scene caches onto bulk storage."""
    cache, bulk = Path(cache), Path(bulk)
    if cache.is_symlink():
        target = Path(os.readlink(cache))
        if not target.is_absolute():
            target = (cache.parent / target).resolve()
        target.mkdir(parents=True, exist_ok=True)
        return cache
    if cache.exists():
        if not cache.is_dir():
            raise ValueError(f"Expected directory at {cache}")
        return cache
    bulk.mkdir(parents=True, exist_ok=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.symlink_to(bulk, target_is_directory=True)
    return cache


def ensure_caches(scene, protocol, gs_root=GS, bulk_root=BULK_ROOT, verify_lock=None):
    """Gate scene access and link new holdout, step18, and LiDAR directories onto bulk storage."""
    allow_scene(scene, protocol, verify_lock=verify_lock)
    gs_root, bulk_root = Path(gs_root), Path(bulk_root)
    return dict(
        holdout=cache_directory(gs_root / "holdout_runs" / "hold" / scene, bulk_root / "holdout_runs" / scene),
        step18=cache_directory(gs_root / "step18" / scene, bulk_root / "step18" / scene),
        lidar=cache_directory(gs_root / "step18" / "lidar_root" / scene, bulk_root / "lidar_root" / scene),
    )


def check_holdout(scene, gs_root=GS):
    from omegaconf import OmegaConf
    hold_dir = Path(gs_root) / "holdout_runs" / "hold" / scene
    ckpt = hold_dir / "checkpoint_final.pth"
    cfg_path = hold_dir / "config.yaml"
    if not ckpt.is_file() or ckpt.stat().st_size == 0:
        raise FileNotFoundError(f"{scene}: missing held-out checkpoint {ckpt}")
    cfg = OmegaConf.load(cfg_path)
    if int(cfg.trainer.optim.num_iters) != 15000 or int(cfg.data.pixel_source.test_image_stride) != 10:
        raise ValueError(
            f"{scene}: unexpected holdout config num_iters={cfg.trainer.optim.num_iters} "
            f"test_image_stride={cfg.data.pixel_source.test_image_stride}"
        )


def _s18_views():
    import views as S
    return S.fix_views() + S.unseen_views(), S.vname


def _all_exist(directory, names):
    return all((directory / name).is_file() and (directory / name).stat().st_size > 0 for name in names)


def run_s18_prep(scene, protocol):
    allow_scene(scene, protocol)
    configure(protocol)
    import plain as E
    views, vname = _s18_views()
    out = Path(E.OUT) / scene
    needed = [f"{prefix}_{vname(t, s)}.png" for t, s in views for prefix in ("render", "lidar", "depth")]
    needed += [f"ref_{t:03d}.png" for t, _ in views]
    if _all_exist(out, needed):
        print(f"{scene}: s18_prep already complete", flush=True)
        return
    E.S.prep(scene)


def run_s18_fix(scene, protocol):
    allow_scene(scene, protocol)
    configure(protocol)
    import plain as E
    views, vname = _s18_views()
    out = Path(E.OUT) / scene
    needed = [f"fixed_{vname(t, s)}.png" for t, s in views]
    if _all_exist(out, needed):
        print(f"{scene}: s18_fix already complete", flush=True)
        return
    E.S.fix(scene)


def run_s18_feat(scene, protocol):
    allow_scene(scene, protocol)
    configure(protocol)
    import plain as E
    out = Path(E.OUT) / scene
    if _all_exist(out, ("feat.pt", "feat.json")):
        meta = json.loads((out / "feat.json").read_text(encoding="utf-8"))
        if meta.get("version") == E.FEAT_VERSION:
            print(f"{scene}: s18_feat already complete", flush=True)
            return
    E.feat(scene)


def run_s20_prep(scene, protocol):
    allow_scene(scene, protocol)
    configure(protocol)
    import features as D
    D.prep(scene)


def run_s20_fix(scene, protocol):
    allow_scene(scene, protocol)
    configure(protocol)
    import features as D
    D.fix(scene)


def run_s20_feat(scene, protocol):
    allow_scene(scene, protocol)
    configure(protocol)
    import features as D
    out = Path(D.OUT) / scene
    stem = D.feat20_stem()
    if _all_exist(out, (f"{stem}.pt", f"{stem}.json")):
        meta = json.loads((out / f"{stem}.json").read_text(encoding="utf-8"))
        sky_ok = (not D.S.CLEAN_SKY) or _all_exist(out, ("sky_clean.pt", "sky_clean.json"))
        if (sky_ok and meta.get("version") == 20 and meta.get("allow") == D.ALLOW
                and bool(meta.get("photo_include_sky", False)) == bool(D.S.PHOTO_INCLUDE_SKY)
                and bool(meta.get("clean_sky", False)) == bool(D.S.CLEAN_SKY)
                and bool(meta.get("edit_rigid", False)) == bool(D.S.EDIT_RIGID)):
            print(f"{scene}: s20_feat ({stem}) already complete", flush=True)
            return
    D.feat(scene)


def verify_scene(scene, protocol, gs_root=GS):
    allow_scene(scene, protocol)
    configure(protocol)
    import features as D
    check_holdout(scene, gs_root=gs_root)
    lidar_meta_path = Path(gs_root) / "step18" / "lidar_root" / scene / "lidar_cond" / "v2_src0_ds2_f0-100" / "meta.json"
    if not lidar_meta_path.is_file():
        raise FileNotFoundError(f"{scene}: missing LiDAR metadata {lidar_meta_path}")
    lidar_meta = json.loads(lidar_meta_path.read_text(encoding="utf-8"))
    if lidar_meta.get("src_cams") != [0] or lidar_meta.get("hold") != EXPECTED_HOLD:
        raise ValueError(f"{scene}: invalid LiDAR holdout metadata {lidar_meta}")
    out = Path(gs_root) / "step18" / scene
    stem = D.feat20_stem()
    needed_files = ["feat.pt", "feat.json", f"{stem}.pt", f"{stem}.json"]
    if D.S.CLEAN_SKY:
        needed_files += ["sky_clean.pt", "sky_clean.json"]
    if not _all_exist(out, needed_files):
        raise FileNotFoundError(f"{scene}: missing feature cache files under {out} (expected {needed_files})")
    views, vname = _s18_views()
    all_views = sorted(set(views) | set(D.DENSE))
    missing = [f"fixed_{vname(t, s)}.png" for t, s in all_views
               if not ((out / f"fixed_{vname(t, s)}.png").is_file() and (out / f"fixed_{vname(t, s)}.png").stat().st_size > 0)]
    if missing:
        raise FileNotFoundError(f"{scene}: missing {len(missing)} Run 2 fixed images (first: {missing[0]})")
    feat_meta = json.loads((out / "feat.json").read_text(encoding="utf-8"))
    feat20_meta = json.loads((out / f"{stem}.json").read_text(encoding="utf-8"))
    if (feat_meta.get("version") != D.E.FEAT_VERSION or feat20_meta.get("version") != 20
            or bool(feat20_meta.get("photo_include_sky", False)) != bool(D.S.PHOTO_INCLUDE_SKY)
            or bool(feat20_meta.get("clean_sky", False)) != bool(D.S.CLEAN_SKY)
            or bool(feat20_meta.get("edit_rigid", False)) != bool(D.S.EDIT_RIGID)):
        raise ValueError(f"{scene}: stale feature metadata versions ({stem})")
    n_g = feat20_meta.get("gaussians", feat_meta["gaussians"])
    print(f"{scene}: verified ({len(all_views)} fixed views, {n_g} gaussians, stem={stem})", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("setup", "check_holdout", "s18_prep", "s18_fix", "s18_feat",
                                            "s20_prep", "s20_fix", "s20_feat", "verify"))
    parser.add_argument("scene")
    args = parser.parse_args(argv)
    protocol = load_protocol()
    if args.command == "setup":
        ensure_caches(args.scene, protocol)
    elif args.command == "check_holdout":
        allow_scene(args.scene, protocol)
        check_holdout(args.scene)
    elif args.command == "s18_prep":
        run_s18_prep(args.scene, protocol)
    elif args.command == "s18_fix":
        run_s18_fix(args.scene, protocol)
    elif args.command == "s18_feat":
        run_s18_feat(args.scene, protocol)
    elif args.command == "s20_prep":
        run_s20_prep(args.scene, protocol)
    elif args.command == "s20_fix":
        run_s20_fix(args.scene, protocol)
    elif args.command == "s20_feat":
        run_s20_feat(args.scene, protocol)
    elif args.command == "verify":
        verify_scene(args.scene, protocol)


if __name__ == "__main__":
    main()
