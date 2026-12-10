"""Central environment-configurable path defaults for gsrepair."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DIFIX_DIR = REPO_ROOT / "models" / "difix"
WEIGHTS_DIR = REPO_ROOT / "weights"
RESULTS_DIR = REPO_ROOT / "results"

DRIVESTUDIO_ROOT = os.path.expanduser(
    os.environ.get("DRIVESTUDIO_ROOT", "~/projects/drivestudio")
)
DATA_ROOT = os.path.expanduser(
    os.environ.get("GSREPAIR_DATA", "~/aris_experiments/gsrepair")
)
BULK_ROOT = os.path.expanduser(
    os.environ.get("GSREPAIR_BULK", "~/data/aris_experiments/gsrepair/stage22_bulk")
)
DIFIX3D_ROOT = os.path.expanduser(
    os.environ.get("DIFIX3D_ROOT", "~/aris_experiments/Difix3D")
)
SPCONV_SITE = os.path.expanduser(
    os.environ.get("SPCONV_SITE", "~/aris_experiments/.venv_sp/lib/python3.9/site-packages")
)


def difix_weights() -> str:
    env = os.environ.get("DIFIX_WEIGHTS")
    if env:
        return os.path.expanduser(env)
    local = WEIGHTS_DIR / "difix" / "model.pt"
    if local.exists():
        return str(local)
    return os.path.expanduser("~/aris_experiments/difix_lidar/runs/lidar2d_ng_mix/model.pt")


def difix_run_json() -> str:
    local = WEIGHTS_DIR / "difix" / "run.json"
    if local.exists():
        return str(local)
    return os.path.expanduser("~/aris_experiments/difix_lidar/runs/lidar2d_ng_mix/run.json")
