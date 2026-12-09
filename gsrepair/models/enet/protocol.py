"""Frozen Stage 22 expansion of the ENet split, drawn before training."""
import hashlib
import json
import random


# From the server's difix_lidar/data/pairs.json scenes.train, in sorted order.
TEACHER_TRAIN = tuple("016 043 077 097 103 105 144 145 152 211 225 268 312 319 325 340 364 368 396 485 499 518 525 575 599 618 627 635 702 749".split())
ORIGINAL = {"train": "000 065 099 290 446 455 535 547 563 657".split(),
            "val": "258 724 775".split(), "test": "007 267 416 432 567".split()}

# Stage 22 factorial arm grid: architecture x extra-feature ablation x edit depth.
#   arch:  p = plain U-Net (h=64), s = sparse U-Net (SpUNet)
#   mode:  A = gradients only, I = +image features (VGG), C = +camera/pose features, B = +image+camera
#   depth: 1, 3, or 12 shared-weight rollout edits
ARCHS = ("p", "s")
FEATURE_MODES = ("A", "I", "C", "B")
DEPTHS = (1, 3, 12)
VARIANTS = tuple(f"{arch}{mode}" for arch in ARCHS for mode in FEATURE_MODES)
ARMS = tuple(f"{variant}_{depth}" for depth in DEPTHS for variant in VARIANTS)


def parse_arm(arm):
    """Parse an arm id like 'sI_3' into (arch, feature_mode, depth)."""
    if not isinstance(arm, str) or "_" not in arm:
        raise ValueError(f"Invalid Stage 22 arm name: {arm!r}")
    variant, depth_text = arm.split("_", 1)
    if len(variant) != 2 or variant[0] not in ARCHS or variant[1] not in FEATURE_MODES:
        raise ValueError(f"Invalid Stage 22 arm variant: {arm!r}")
    try:
        depth = int(depth_text)
    except ValueError as exc:
        raise ValueError(f"Invalid Stage 22 arm depth: {arm!r}") from exc
    if depth not in DEPTHS or f"{variant}_{depth}" != arm:
        raise ValueError(f"Unsupported Stage 22 arm: {arm!r}")
    return variant[0], variant[1], depth


def select_arms(arms=None, archs=None, modes=None, depths=None):
    """Return a canonical, deduplicated tuple of Stage 22 arms matching the filters."""
    if arms is not None:
        requested = []
        for arm in arms:
            parse_arm(arm)
            if arm not in requested:
                requested.append(arm)
        selected = tuple(arm for arm in ARMS if arm in requested)
    else:
        allowed_archs = set(ARCHS if archs is None else archs)
        allowed_modes = set(FEATURE_MODES if modes is None else modes)
        allowed_depths = set(DEPTHS if depths is None else depths)
        if not allowed_archs <= set(ARCHS):
            raise ValueError(f"Unknown architectures: {sorted(allowed_archs - set(ARCHS))}")
        if not allowed_modes <= set(FEATURE_MODES):
            raise ValueError(f"Unknown feature modes: {sorted(allowed_modes - set(FEATURE_MODES))}")
        if not allowed_depths <= set(DEPTHS):
            raise ValueError(f"Unknown rollout depths: {sorted(allowed_depths - set(DEPTHS))}")
        selected = tuple(
            arm for arm in ARMS
            if parse_arm(arm)[0] in allowed_archs
            and parse_arm(arm)[1] in allowed_modes
            and parse_arm(arm)[2] in allowed_depths
        )
    if not selected:
        raise ValueError("Stage 22 arm selection is empty")
    return selected


def load_protocol():
    scenes = list(TEACHER_TRAIN)
    random.Random(22).shuffle(scenes)
    p = dict(version=22, seed=22, updates=2000, photo_include_sky=True, clean_sky=True,
             edit_rigid=True, asymmetric_bounds=True, step_supervision=True,
             new_train=sorted(scenes[:24]), new_val=sorted(scenes[24:27]), new_test=sorted(scenes[27:]))
    for key, original in ORIGINAL.items():
        p[key] = sorted(original + p["new_" + key])
    validate(p)
    return p


def validate(p):
    new = []
    for key, count in (("train", 24), ("val", 3), ("test", 3)):
        added = p["new_" + key]
        if len(added) != count or sorted(ORIGINAL[key] + added) != sorted(p[key]):
            raise ValueError(f"Stage 22 {key} membership differs from the specified expansion")
        new.extend(added)
    if sorted(new) != list(TEACHER_TRAIN) or len(set(p["train"] + p["val"] + p["test"])) != 48:
        raise ValueError("Stage 22 has overlapping splits or an incorrect teacher-training pool")


def fingerprint(p):
    data = json.dumps(p, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def configure(p):
    """Enable these held-out reconstructions in this process only."""
    import plain as E
    validate(p)
    E.ALL = tuple(p["train"] + p["val"] + p["test"])
    E.S.VAL_S = E.ALL
    E.S.PHOTO_INCLUDE_SKY = bool(p.get("photo_include_sky", False))
    E.S.CLEAN_SKY = bool(p.get("clean_sky", False))
    E.S.EDIT_RIGID = bool(p.get("edit_rigid", False))
    E.S.ASYMMETRIC_BOUNDS = bool(p.get("asymmetric_bounds", False))
    E.S.STEP_SUPERVISION = bool(p.get("step_supervision", False))
