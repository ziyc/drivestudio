"""Context cho NuRec với toàn bộ khung trừ khung cuối (full data); khung cuối làm khung test.

Chạy bằng Python của venv NuRec: waymo_ctx_all.py <clip.json> <thư mục ra>
"""
import json
import sys
from pathlib import Path

from upath import UPath

from ncore.data.v4 import CameraSensorComponent, SequenceComponentGroupsReader

FRONT = "camera_front_50fov"
VARIANTS = {
    "mv3": [FRONT, "camera_front_left_50fov", "camera_front_right_50fov"],
    "mv5": [FRONT, "camera_front_left_50fov", "camera_front_right_50fov",
            "camera_side_left_50fov", "camera_side_right_50fov"],
}
clip, out = sys.argv[1], Path(sys.argv[2])
meta = json.loads(Path(clip).read_text())
base = UPath(clip).parent
r = SequenceComponentGroupsReader([base / s["path"] for s in meta["component_stores"]])
stamps = {cid: c.frames_timestamps_us[:, 1] for cid, c in r.open_component_readers(CameraSensorComponent.Reader).items()}
n = min(len(v) for v in stamps.values())
out.mkdir(parents=True, exist_ok=True)
(out / "test_frames_all.txt").write_text(str(n - 1))
(out / "train_frames_all.txt").write_text(",".join(str(i) for i in range(n - 1)))
for name, cams in VARIANTS.items():
    (out / f"ctx_{name}_all.json").write_text(json.dumps({c: sorted(int(stamps[c][i]) for i in range(n - 1)) for c in cams}))
print("frames", n)
