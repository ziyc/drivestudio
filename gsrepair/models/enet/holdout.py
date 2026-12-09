"""Train a Street Gaussians scene with held-out front photos (first built in Stage 16a as train_holdout.py). It runs DriveStudio's own tools/train.py with two
functions patched IN MEMORY (no DriveStudio file is edited), because DriveStudio's own hold-out leaks in two ways:
  1 split_train_test: the held-out frames are HELD (5, 15, ..., 95, the frames our test images use), instead of 10, 20, ..., 90
  2 project_lidar_pts_on_images: every photo colours the LiDAR points, including held-out ones, and those colours initialise the
    Gaussians. Here held-out photos never set a colour or a visibility mark: a point seen only in them is dropped.
The depth supervision still uses the LiDAR of held-out frames (LiDAR isn't a photo). Run in the drivestudio env (it changes to DRIVESTUDIO_ROOT):
  python models/enet/holdout.py <drivestudio train.py arguments>      (they must include data.pixel_source.test_image_stride=10)
Python hash check: datasets/driving_dataset.py must be the version the patch was written for."""
import hashlib
import inspect
import os
import re
import runpy
import sys
import textwrap
from functools import lru_cache

import paths
DS = paths.DRIVESTUDIO_ROOT
HELD = list(range(5, 100, 10))
EXPECTED = "c4bbe3c3ad2e3a4d"


def patched_source(src):
    """The patched text of DrivingDataset.project_lidar_pts_on_images: held-out frames set neither the colour nor the mark."""
    for line in ("self.lidar_source.visible_masks[visible_indices] = True", "self.lidar_source.colors[visible_indices] = points_color"):
        pat = re.compile(rf"^( +){re.escape(line)}$", re.M)
        assert len(pat.findall(src)) == 1, line
        src = pat.sub(lambda m, line=line: f"{m.group(1)}if frame_idx not in HELD_OUT:\n{m.group(1)}    {line}", src)
    return src


def patched_split(src):
    """The patched text of DrivingDataset.split_train_test: the held-out frames are HELD_OUT."""
    out, k = re.subn(r"test_timesteps = np\.arange\((?:.|\n)*?\n\s*\)", "test_timesteps = np.array([i for i in HELD_OUT if i < self.num_img_timesteps])", src, count=1)
    assert k == 1, "the arange of the held-out frames was not found"
    return out


@lru_cache(maxsize=1)  # once per process: a second call can't read the source of the function it compiled
def apply_patch():
    """Patches DrivingDataset in memory. Also needed by everything that LOADS these runs: their config says stride 10, and the stock
    code would take 10, 20, ..., 90 as the test frames, and colour the LiDAR points with held-out photos."""
    path = f"{DS}/datasets/driving_dataset.py"
    assert hashlib.sha256(open(path, "rb").read()).hexdigest().startswith(EXPECTED), "datasets/driving_dataset.py changed: look at it before patching"
    sys.path.insert(0, DS)
    import datasets.driving_dataset as dd
    for name, fn in (("project_lidar_pts_on_images", patched_source), ("split_train_test", patched_split)):
        src = textwrap.dedent(inspect.getsource(getattr(dd.DrivingDataset, name)))
        ns = {**vars(dd), "HELD_OUT": HELD}
        exec(compile(fn(src), f"<patched {name}>", "exec"), ns)
        setattr(dd.DrivingDataset, name, ns[name])


def main():
    assert any(a.startswith("data.pixel_source.test_image_stride=") for a in sys.argv), "the held-out switch is missing"
    os.chdir(DS)
    apply_patch()
    print("HOLDOUT patch on; held-out frames", HELD, flush=True)
    sys.argv[0] = f"{DS}/tools/train.py"
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
