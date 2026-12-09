"""Score the Stage 22 plain and sparse editors under a single immutable weight lock.

lock before test preparation; scene ID evaluates a validation or test scene;
summary [val|test|all] aggregates paired scene-level scores and ablations.
"""
import argparse
import hashlib
import io
import json
import math
import time
from pathlib import Path
from statistics import mean

from filelock import FileLock

import os
import sys
import tempfile
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import features as D
from protocol import (
    ARCHS,
    ARMS as PROTOCOL_ARMS,
    DEPTHS,
    FEATURE_MODES,
    configure,
    fingerprint,
    load_protocol,
    parse_arm,
    select_arms,
)



FEEDBACK_SEED = 21


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(record, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(data)
    os.replace(f.name, path)


def feedback_draws():
    import numpy as np
    rng = np.random.default_rng(FEEDBACK_SEED)
    return [([vs[i] for i in rng.choice(len(vs), 4, replace=False)],
             [ps[i] for i in rng.choice(len(ps), 4, replace=False)])
            for vs, ps in (D.win(w) for w in range(len(D.N.WINDOWS)))]


def average_edits(total, count):
    divisor = count.clamp_min(1)
    return {k: t / divisor.reshape((-1,) + (1,) * (t.ndim - 1)) for k, t in total.items()}

ARMS = {arm: (f"{parse_arm(arm)[0]}{parse_arm(arm)[1]}", parse_arm(arm)[2]) for arm in PROTOCOL_ARMS}
METRICS = dict(real_photo_lpips="lpips", real_photo_psnr_db="psnr", shifted_run2_lpips="unseen")
OUTPUT = Path(D.GS) / "results" / "stage22"
EXPOSURE_NOTE = ("Run 2 trained on the new scenes. Shifted LPIPS measures agreement with its generated "
                 "targets. Real-photo PSNR and LPIPS compare against reserved camera observations.")


def weight_path(arm):
    return Path(D.OUT) / f"net22_{arm}_2000.pt"


def load_weights(raw):
    import torch
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def metadata(p, raws, arms=None):
    active = PROTOCOL_ARMS if arms is None else select_arms(arms=arms)
    return dict(protocol_fingerprint=fingerprint(p), step=2000, arms=list(active),
                sha256={a: hashlib.sha256(raws[a]).hexdigest() for a in active},
                feedback_seed=FEEDBACK_SEED, feedback_draws=json.loads(json.dumps(feedback_draws())),
                held_photo_frames=list(D.HELD), shifted_eval_frames=list(D.S.EVAL_T), shifts_m=[-3, 3])


def validated_weights(p, arms=None):
    """Verify all locked endpoints before any reader opens a scene. Return the exact checked bytes."""
    lock = read_json(OUTPUT / "weights.lock.json")
    locked_arms = select_arms(arms=lock.get("arms"))
    if arms is not None and locked_arms != select_arms(arms=arms):
        raise ValueError("Requested Stage 22 arms do not match existing immutable weights.lock.json")
    raws = {a: weight_path(a).read_bytes() for a in locked_arms}
    if lock != metadata(p, raws, arms=locked_arms):
        raise ValueError("Stage 22 endpoints or evaluation protocol changed after the lock")
    return lock, raws


def _states_equal(a, b):
    import torch
    return (bool(a) and set(a) == set(b)
            and all(v.dtype == b[k].dtype and torch.equal(v, b[k]) for k, v in a.items()))


def load_completed_bundle_models(p, active):
    """Load verified step-2000 model states across one full bundle or disjoint shard bundles."""
    import torch
    digest = fingerprint(p)
    root = Path(D.OUT)
    candidates = sorted(root.glob("s22_resume_*.pt"))
    if not candidates:
        raise ValueError("No completed Stage 22 training bundle found")
    collected = {}
    for bundle_path in candidates:
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        if bundle.get("protocol_fingerprint") != digest or bundle.get("step") != 2000:
            continue
        bundle_arms = bundle.get("arms")
        models = bundle.get("models", {})
        if not bundle_arms or set(bundle_arms) != set(models):
            raise ValueError(f"Malformed Stage 22 training bundle: {bundle_path.name}")
        for arm in bundle_arms:
            if arm not in active:
                continue
            if arm in collected and not _states_equal(collected[arm], models[arm]):
                raise ValueError(f"Conflicting completed Stage 22 bundles for arm {arm}")
            collected[arm] = models[arm]
    missing = [arm for arm in active if arm not in collected]
    if missing:
        raise ValueError(f"Missing completed step-2000 Stage 22 bundle(s) for arms: {missing}")
    return collected


def lock_weights(p, arms=None):
    active = PROTOCOL_ARMS if arms is None else select_arms(arms=arms)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "weights.guard")):
        path = OUTPUT / "weights.lock.json"
        if path.exists():
            return validated_weights(p, arms=arms)[0]
        bundle_models = load_completed_bundle_models(p, active)
        raws = {a: weight_path(a).read_bytes() for a in active}
        for arm, raw in raws.items():
            state, original = load_weights(raw), bundle_models[arm]
            if not _states_equal(state, original):
                raise ValueError(f"{arm}: weights differ from the completed step-2000 training bundle")
        lock = metadata(p, raws, arms=active)
        write_json(path, lock)
        return lock


def merged(W, net, fs, windows, draws, arm, vox=None):
    import torch
    from rollout import rollout
    kind, edits = ARMS[arm]
    total = {k: torch.zeros_like(v) for k, v in W.base.items()}
    count = torch.zeros_like(W.base["_means"][:, 0])
    if len(windows) != len(draws):
        raise ValueError("Window cache does not match registered evaluation draws")
    for window, (views, photos) in zip(windows, draws):
        fw = D.N.to(window, "cuda")
        delta = rollout(W, net, fs, fw, views, photos, edits, arm=kind, vox=vox if kind[0] == "s" else None)
        with torch.no_grad():
            edited = torch.zeros_like(fw["seen"])
            for k in total:
                total[k].add_(delta[k].detach())
                edited |= delta[k].detach().flatten(1).abs().sum(1) > 0
            count.add_(fw["seen"] | edited)
        del delta, fw
    return average_edits(total, count)


def score_arms(scene, raws, arms=None):
    import torch
    active = select_arms(arms=list(raws) if arms is None else arms)
    W = D.S.Views(scene)
    fs = dict(tree=D.E.build_tree(W.spatial_coords())) if D.S.EDIT_RIGID else D.E.load_feat(scene)
    draws = feedback_draws()
    with torch.no_grad():
        for views, _ in draws:
            for v in views:
                W.shifted(v)
    windows = D.load20(scene, mmap=True)
    need_vox = any(ARMS[arm][0][0] == "s" for arm in active)
    vox = D.N.to(D.N.build_vox(W.spatial_coords()), "cuda") if need_vox else None
    scores, seconds = {"identity": D.S.score(W)}, {}
    try:
        for arm in active:
            kind, _ = ARMS[arm]
            net = D.make(kind).cuda().eval().requires_grad_(False)
            net.load_state_dict(load_weights(raws[arm]))
            torch.cuda.synchronize()
            begin = time.monotonic()
            try:
                delta = merged(W, net, fs, windows, draws, arm, vox=vox if kind[0] == "s" else None)
                torch.cuda.synchronize()
                seconds[arm] = time.monotonic() - begin
                W.set_params({k: W.base[k] + v for k, v in delta.items()})
                scores[arm] = D.S.score(W)
                del delta
            finally:
                W.restore()
            del net
    finally:
        del vox
    return scores, seconds


def scene_tags(scene, p):
    for split in ("val", "test"):
        if scene in p[split]:
            return dict(scene=scene, split=split, run2_exposed=scene in p[f"new_{split}"])
    raise ValueError(f"Scene {scene} is outside the Stage 22 evaluation splits")


def checked(record, tags, lock):
    expected_arms = lock["arms"]
    if (record.get("lock") != lock or any(record.get(k) != v for k, v in tags.items())
            or set(record.get("scores", {})) != {"identity", *expected_arms}):
        raise ValueError(f"Inconsistent Stage 22 scene record for {tags['scene']}")
    for score in record["scores"].values():
        if any(not math.isfinite(score[k]) for k in METRICS.values()):
            raise ValueError(f"Nonfinite Stage 22 score for {tags['scene']}")
    return record


def score_scene(scene, p):
    tags = scene_tags(scene, p)
    lock, raws = validated_weights(p)
    path = OUTPUT / f"scene_{scene}.json"
    with FileLock(str(path) + ".guard"):
        if path.exists():
            return checked(read_json(path), tags, lock)
        configure(p)
        scores, seconds = score_arms(scene, raws, arms=lock["arms"])
        record = checked(dict(tags, lock=lock, scores=scores, edit_seconds=seconds), tags, lock)
        write_json(path, record)
        print(scene, {a: {m: s[k] for m, k in METRICS.items()} for a, s in scores.items()}, flush=True)
        return record


def comparison_groups(arms):
    """Build matched ablation and architecture comparison pairs available in arms."""
    present = set(arms)

    def keep(candidates):
        return [(a, b) for a, b in candidates if a in present and b in present]

    image_features = keep(
        [(f"{a}I_{d}", f"{a}A_{d}") for d in DEPTHS for a in ARCHS]
        + [(f"{a}B_{d}", f"{a}C_{d}") for d in DEPTHS for a in ARCHS]
    )
    camera_features = keep(
        [(f"{a}C_{d}", f"{a}A_{d}") for d in DEPTHS for a in ARCHS]
        + [(f"{a}B_{d}", f"{a}I_{d}") for d in DEPTHS for a in ARCHS]
    )
    combined_features = keep([(f"{a}B_{d}", f"{a}A_{d}") for d in DEPTHS for a in ARCHS])
    image_vs_camera = keep([(f"{a}I_{d}", f"{a}C_{d}") for d in DEPTHS for a in ARCHS])
    sparse_vs_plain = keep([(f"s{m}_{d}", f"p{m}_{d}") for d in DEPTHS for m in FEATURE_MODES])
    depth_scaling = keep([
        (f"{a}{m}_{hi}", f"{a}{m}_{lo}")
        for a in ARCHS for m in FEATURE_MODES for hi, lo in ((3, 1), (12, 3), (12, 1))
    ])
    return dict(
        image_features=image_features,
        camera_features=camera_features,
        combined_features=combined_features,
        image_vs_camera=image_vs_camera,
        sparse_vs_plain=sparse_vs_plain,
        depth_scaling=depth_scaling,
    )


def describe(records, arms=PROTOCOL_ARMS):
    scene_ids = [r["scene"] for r in records]
    if not records:
        return dict(scene_ids=[], n=0)
    active = select_arms(arms=arms)

    def differences(arm, base, k):
        sign = 1 if k == "psnr" else -1
        return [sign * (r["scores"][arm][k] - r["scores"][base][k]) for r in records]

    def gains(arm, base):
        return {m: mean(differences(arm, base, k)) for m, k in METRICS.items()}

    def wins(arm, base):
        return {m: sum(v > 0 for v in differences(arm, base, k)) for m, k in METRICS.items()}

    groups = comparison_groups(active)
    all_pairs = []
    for pair_list in groups.values():
        for pair in pair_list:
            if pair not in all_pairs:
                all_pairs.append(pair)

    ablations = {
        group_name: dict(
            gain={f"{a}_minus_{b}": gains(a, b) for a, b in pair_list},
            scene_wins={f"{a}_minus_{b}": wins(a, b) for a, b in pair_list},
        )
        for group_name, pair_list in groups.items()
    }
    timing = {
        a: mean(r["edit_seconds"][a] for r in records)
        for a in active if all("edit_seconds" in r and a in r["edit_seconds"] for r in records)
    }
    return dict(
        scene_ids=scene_ids,
        n=len(records),
        mean={a: {m: mean(r["scores"][a][k] for r in records) for m, k in METRICS.items()}
              for a in ("identity", *active)},
        mean_edit_seconds=timing,
        gain_over_identity={a: gains(a, "identity") for a in active},
        paired_gain={f"{a}_minus_{b}": gains(a, b) for a, b in all_pairs},
        paired_scene_wins={f"{a}_minus_{b}": wins(a, b) for a, b in all_pairs},
        ablations=ablations,
    )


def report(p, split="all"):
    lock, _ = validated_weights(p)
    active = lock["arms"]
    splits = ("val", "test") if split == "all" else (split,)
    subsets, scenes = {}, {}
    for name in splits:
        rows = []
        for scene in p[name]:
            row = checked(read_json(OUTPUT / f"scene_{scene}.json"), scene_tags(scene, p), lock)
            scenes[scene] = row["scores"]
            rows.append(row)
        subsets[name] = dict(
            all=describe(rows, arms=active),
            run2_exposed=describe([r for r in rows if r["run2_exposed"]], arms=active),
            run2_unexposed=describe([r for r in rows if not r["run2_exposed"]], arms=active),
        )
    result = dict(lock=lock, exposure_note=EXPOSURE_NOTE, gain_convention="Positive favors the first arm",
                  splits=subsets, scenes=scenes)
    write_json(OUTPUT / f"summary_{split}.json", result)
    return result


def _parse_arm_filters(args):
    if getattr(args, "arms", None):
        return select_arms(arms=[item.strip() for item in args.arms.split(",") if item.strip()])
    archs = [item.strip() for item in args.arch.split(",") if item.strip()] if getattr(args, "arch", None) else None
    modes = [item.strip() for item in args.modes.split(",") if item.strip()] if getattr(args, "modes", None) else None
    depths = [int(item.strip()) for item in args.depths.split(",") if item.strip()] if getattr(args, "depths", None) else None
    if archs is None and modes is None and depths is None:
        return None
    return select_arms(archs=archs, modes=modes, depths=depths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    lock_cmd = sub.add_parser("lock")
    lock_cmd.add_argument("--arms", help="Optional comma-separated arm ids to lock (default: all 24)")
    lock_cmd.add_argument("--arch", help="Optional comma-separated architectures from p,s")
    lock_cmd.add_argument("--modes", help="Optional comma-separated feature modes from A,I,C,B")
    lock_cmd.add_argument("--depths", help="Optional comma-separated rollout depths from 1,3,12")
    sub.add_parser("scene").add_argument("scene_id")
    sub.add_parser("summary").add_argument("split", nargs="?", choices=("all", "val", "test"), default="all")
    args, protocol = parser.parse_args(), load_protocol()
    if args.command == "lock":
        print(json.dumps(lock_weights(protocol, arms=_parse_arm_filters(args)), indent=2))
    elif args.command == "scene":
        import torch
        torch.set_num_threads(4)
        score_scene(args.scene_id, protocol)
    else:
        print(json.dumps(report(protocol, args.split)["splits"], indent=2))
