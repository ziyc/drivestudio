"""Ghi file context cho NuRec (chỉ ảnh train) và danh sách khung test của clip Waymo.

Chạy bằng Python của venv NuRec: waymo_ctx.py <clip.json> <thư mục ra> [--every 8]
Khung test = chỉ số khung chia hết cho N (trừ khung 0), như split every8_5cams của cảnh Waymo.
"""
import argparse
import json
from pathlib import Path

from upath import UPath

from ncore.data.v4 import CameraSensorComponent, SequenceComponentGroupsReader

FRONT = "camera_front_50fov"
VARIANTS = {
    "front": [FRONT],
    "mv3": [FRONT, "camera_front_left_50fov", "camera_front_right_50fov"],
    "mv5": [FRONT, "camera_front_left_50fov", "camera_front_right_50fov",
            "camera_side_left_50fov", "camera_side_right_50fov"],
}

p = argparse.ArgumentParser()
p.add_argument("clip")
p.add_argument("out")
p.add_argument("--every", type=int, default=8)
a = p.parse_args()
meta = json.loads(Path(a.clip).read_text())
base = UPath(a.clip).parent
r = SequenceComponentGroupsReader([base / s["path"] for s in meta["component_stores"]])
stamps = {cid: c.frames_timestamps_us[:, 1] for cid, c in r.open_component_readers(CameraSensorComponent.Reader).items()}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
n = min(len(v) for v in stamps.values())
test = [i for i in range(1, n) if i % a.every == 0]
train = [i for i in range(n) if i not in set(test)]
(out / "test_frames.txt").write_text(",".join(map(str, test)))
for name, cams in VARIANTS.items():
    ctx = {c: sorted(int(stamps[c][i]) for i in train) for c in cams}
    (out / f"ctx_{name}.json").write_text(json.dumps(ctx))
    (out / f"cams_{name}.txt").write_text(" ".join(f"--camera-id {c}" for c in cams))
print("frames", n, "test", len(test), "train", len(train), "cams", sorted(stamps))
