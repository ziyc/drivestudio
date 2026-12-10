"""Danh mục thư viện và môi trường Studio cần, kèm kiểm tra và cách cài từng mục (CONTRACTS 11.1).

Như bảng "Thư viện" của Fisheye Fusion Lab: mỗi mục nói dùng để làm gì, link tới nguồn, dung lượng,
thời gian cài ước lượng, trạng thái trên máy chạy Studio, và nút cài khi cài được không cần root.
Mục thuộc môi trường chính cài bằng các bước của ``envs/install_main.sh`` (``--from``), Instant
NuRec bằng ``envs/install_nurec.sh``; mục khác là một lệnh (pip vào Python đang chạy Studio, tải
weight, ``uv tool install``). Việc cài đi qua ``InstallFlow`` (mỗi lúc một việc, có log, dừng
được).

File này chứa:
- ``CATALOG``: danh mục (dữ liệu tĩnh).
- ``item_status``: trạng thái một mục trên máy này.
- ``install_plan``: cách cài một mục (``("env", tên, bước)`` hoặc ``("command", lệnh)``).
- ``catalog``: danh mục kèm trạng thái cho Studio.
- ``bulk_ids``: các mục mà "Cài tất cả" cài, theo thứ tự phụ thuộc.

"Cài tất cả" (``InstallFlow.start_all``, nút trên trang Thư viện, ``d2s libraries install --all``)
cài lần lượt mọi mục cài được còn thiếu, bỏ mục ``bulk: False`` (Waymo kéo TensorFlow 2.11 và có
thể đổi numpy của môi trường; nuPlan ghim nhiều gói): hai mục này vẫn cài riêng được.

Mọi lệnh ``pip`` của bảng (``install_plan``) chạy với file ràng buộc ghim đúng phiên bản các gói
đang có trong Python của Studio (``pip_constraints``): pip chỉ thêm gói mới, không nâng, hạ gói
của môi trường chính (thử trên máy lab: nuscenes-devkit 1.2.0 kéo matplotlib 3.5.3 → 3.10.9 và
opencv-python-headless đè lên cv2); không thoả được thì pip báo lỗi, môi trường giữ nguyên.
Mục cần công cụ hệ thống (``needs``, ví dụ ``cargo`` để build av2) mà máy chưa có thì không cài,
nói lý do.

Sau mỗi lần cài, ``remove_stray_packages`` xoá package tên chung (``tests``) mà một gói cài nhầm
vào thẳng ``site-packages``: gmplot (PandaSet devkit kéo theo) cài ``tests/__init__.py`` ở đó, che
mất ``tests`` của repo nên ``pytest tests/drive2sim`` không import được.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Union

SEGFORMER = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
GROUPS = ("Môi trường", "Huấn luyện", "Dữ liệu", "Công cụ")
CATALOG: list[dict] = [
    {
        "id": "env-depth", "group": "Môi trường", "name": "Depth metric (G2)",
        "desc": "Depth Anything V2 metric outdoor small trong venv riêng cho init.depth. "
        "Checkpoint tải khi chạy lần đầu; không sửa môi trường DriveStudio.",
        "links": [["Model", "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"]],
        "check": ("depth", None), "install": ("env", "depth", 1), "requires": ["uv"],
        "size": "ước lượng 6 GB", "minutes": 15, "bulk": False,
        "bulk_note": "Chỉ cần khi chuẩn bị hình học từ camera",
    },
    {
        "id": "env-main", "group": "Môi trường", "name": "Môi trường chính (DriveStudio)",
        "desc": "PyTorch 2.4.1 + CUDA 12.1, requirements.txt, gsplat-geer, nvdiffrast, pytorch3d, "
        "smplx, 4D-Humans: mọi approach dòng DriveStudio chạy trên máy cần môi trường này.",
        "links": [["DriveStudio", "https://github.com/ziyc/drivestudio"]],
        "check": ("env", "drivestudio"), "install": ("env", "main", 1),
        "size": "~12 GB", "minutes": 60,
    },
    {
        "id": "env-nurec", "group": "Môi trường", "name": "Instant NuRec",
        "desc": "Mô hình feed-forward của NVIDIA (mã nguồn chốt commit, venv Python 3.11 riêng có "
        "nvidia-ncore, checkpoint pa-multiview) cho approach Instant NuRec.",
        "links": [
            ["GitHub", "https://github.com/NVIDIA/instant-nurec"],
            ["Hugging Face", "https://huggingface.co/nvidia/instant-nurec"],
        ],
        "check": ("env", "external:nurec"), "install": ("env", "nurec", 1), "requires": ["uv"],
        "size": "~7 GB", "minutes": 15,
    },
    {
        "id": "env-nurec-full", "group": "Môi trường", "name": "NuRec (NVIDIA)",
        "desc": "NuRec train theo cảnh, khởi tạo từ PLY của Instant NuRec, cho phương pháp Hybrid "
        "\"Instant NuRec + NuRec\". Mã nguồn nhánh release/26.10, Docker image nurec_dev:local "
        "build tại máy (cần Docker có Buildx, NVIDIA Container Toolkit, driver R580+); train cần "
        "GPU trên 24 GB.",
        "links": [
            ["GitHub", "https://github.com/NVIDIA/NuRec"],
            ["Tài liệu", "https://docs.nvidia.com/nurec/"],
        ],
        "check": ("nurec_full", None), "install": ("env", "nurec_full", 1),
        "requires": ["env-nurec"], "size": "chưa đo (Docker image)", "minutes": 30,
    },
    {
        "id": "env-fixer", "group": "Môi trường", "name": "Fixer (NVIDIA)",
        "desc": "Mô hình diffusion một bước của NVIDIA vá ảnh render ở góc lệch làn cho vòng "
        "Fixer của Instant NuRec (train.nurec_refine, fixer: true). Venv Python 3.10 riêng "
        "(torch 2.6 + CUDA 12.6), mã nguồn chốt commit, weights pretrained_fixer.pkl.",
        "links": [
            ["GitHub", "https://github.com/nv-tlabs/Fixer"],
            ["Hugging Face", "https://huggingface.co/nvidia/Fixer"],
        ],
        "check": ("fixer", None), "install": ("env", "fixer", 1),
        "requires": ["env-nurec"], "size": "~12 GB", "minutes": 20,
    },
    {
        "id": "env-carla", "group": "Môi trường", "name": "CARLA 1.0",
        "desc": "Simulator CARLA 1.0 (Unreal Engine 5) cho stage render.carla và trang Lái thử: "
        "gói Linux ~14 GB tải từ carlasim.com, venv ~/venvs/carla có gói carla, grpcio, "
        "protobuf 5. Cần Linux có GPU NVIDIA.",
        "links": [
            ["GitHub", "https://github.com/carla-simulator/carla/releases/tag/1.0"],
            ["Tài liệu", "https://carla-ue5.readthedocs.io/en/latest/"],
        ],
        "check": ("carla", None), "install": ("env", "carla", 1),
        "size": "~15 GB", "minutes": 30,
    },
    {
        "id": "renderers", "group": "Huấn luyện",
        "name": "Renderer CUDA: gsplat-geer, nvdiffrast, pytorch3d",
        "desc": "Bắt buộc để train và chấm điểm (3DGS, 3DGUT, 3DGEER). Build từ mã nguồn với CUDA "
        "của máy (bước 4 tới 8 của install_main.sh).",
        "links": [
            ["3dgeer (gsplat-geer)", "https://github.com/boschresearch/3dgeer/tree/gsplat-geer"],
            ["pytorch3d", "https://github.com/facebookresearch/pytorch3d"],
            ["nvdiffrast", "https://github.com/NVlabs/nvdiffrast"],
        ],
        "check": ("import", ["gsplat", "nvdiffrast", "pytorch3d"]), "install": ("env", "main", 4),
        "requires": ["env-main"], "size": "~3 GB", "minutes": 40,
    },
    {
        "id": "ncore", "group": "Huấn luyện", "name": "NVIDIA NCore",
        "desc": "Đọc, ghi dữ liệu NCore: nguồn PhysicalAI và CARLA, xuất cho NuRec.",
        "links": [["nvidia-ncore", "https://pypi.org/project/nvidia-ncore/"]],
        "check": ("import", ["ncore"]), "install": ("pip", ["nvidia-ncore==19.9.0"]),
        "requires": ["env-main"], "size": "~50 MB", "minutes": 2,
    },
    {
        "id": "smpl-tools", "group": "Huấn luyện", "name": "4D-Humans, PHALP (dựng người)",
        "desc": "Cho stage prep.smpl (OmniRe tự tính tư thế người); bước 8 của install_main.sh. "
        "File mô hình SMPL_NEUTRAL.pkl tải riêng ở smpl.is.tue.mpg.de (cần tài khoản).",
        "links": [
            ["4D-Humans", "https://github.com/shubham-goel/4D-Humans"],
            ["PHALP", "https://github.com/brjathu/PHALP"],
        ],
        "check": ("import", ["hmr2", "phalp"]), "install": ("env", "main", 8),
        "requires": ["env-main"], "size": "~2 GB", "minutes": 15,
    },
    {
        "id": "segformer", "group": "Dữ liệu", "name": "SegFormer-B5 (mask bầu trời, vật động)",
        "desc": "Model của stage prep.masks_segformer; tải sẵn để bước tạo mask không phải chờ.",
        "links": [["Hugging Face", f"https://huggingface.co/{SEGFORMER}"]],
        "check": ("hf", SEGFORMER), "install": ("hf", SEGFORMER),
        "requires": ["env-main"], "size": "~340 MB", "minutes": 1,
    },
    {
        "id": "sdk-nuscenes", "group": "Dữ liệu", "name": "nuScenes devkit", "dataset": "nuscenes",
        "desc": "Đọc dữ liệu nuScenes khi ingest.",
        "links": [["GitHub", "https://github.com/nutonomy/nuscenes-devkit"]],
        "check": ("import", ["nuscenes"]), "install": ("pip", ["nuscenes-devkit"]),
        "size": "~30 MB", "minutes": 1,
    },
    {
        "id": "sdk-waymo", "group": "Dữ liệu", "name": "Waymo Open Dataset SDK",
        "dataset": "waymo",
        "desc": "Đọc file .tfrecord của Waymo (kèm TensorFlow 2.11; có thể đổi phiên bản numpy "
        "của môi trường).",
        "links": [["GitHub", "https://github.com/waymo-research/waymo-open-dataset"]],
        "check": ("import", ["waymo_open_dataset"]),
        "install": ("pip", ["waymo-open-dataset-tf-2-11-0==1.6.0"]),
        "size": "~1.5 GB", "minutes": 5,
        "bulk": False, "bulk_note": "kéo TensorFlow 2.11, có thể đổi numpy của môi trường chính",
    },
    {
        "id": "sdk-pandaset", "group": "Dữ liệu", "name": "PandaSet devkit", "dataset": "pandaset",
        "desc": "Đọc dữ liệu PandaSet.",
        "links": [["GitHub", "https://github.com/ziyc/pandaset-devkit"]],
        "check": ("import", ["pandaset"]),
        "install": ("pip", ["git+https://github.com/ziyc/pandaset-devkit.git#subdirectory=python"]),
        "size": "~20 MB", "minutes": 1,
    },
    {
        "id": "sdk-argoverse", "group": "Dữ liệu", "name": "Argoverse 2 API",
        "dataset": "argoverse",
        "desc": "Đọc dữ liệu Argoverse 2.",
        "links": [["GitHub", "https://github.com/ziyc/av2-api"]],
        "check": ("import", ["av2"]), "install": ("pip", ["git+https://github.com/ziyc/av2-api"]),
        "needs": [["cargo", "Rust (cargo) để build phần mở rộng của av2: https://rustup.rs"]],
        "size": "~50 MB", "minutes": 3,
    },
    {
        "id": "sdk-kitti", "group": "Dữ liệu", "name": "pykitti", "dataset": "kitti",
        "desc": "Đọc dữ liệu KITTI (bản gốc; KITTI-360 không cần).",
        "links": [["GitHub", "https://github.com/utiasSTARS/pykitti"]],
        "check": ("import", ["pykitti"]), "install": ("pip", ["pykitti"]),
        "size": "~5 MB", "minutes": 1,
    },
    {
        "id": "sdk-nuplan", "group": "Dữ liệu", "name": "nuPlan devkit", "dataset": "nuplan",
        "desc": "Đọc dữ liệu nuPlan (nặng, kéo theo nhiều gói).",
        "links": [["GitHub", "https://github.com/motional/nuplan-devkit"]],
        "check": ("import", ["nuplan"]),
        "install": ("pip", ["git+https://github.com/motional/nuplan-devkit"]),
        "size": "~500 MB", "minutes": 6,
        "bulk": False, "bulk_note": "ghim nhiều gói, có thể đổi phiên bản trong môi trường chính",
    },
    {
        "id": "sdk-physicalai", "group": "Dữ liệu", "name": "PhysicalAI (Hugging Face hub)",
        "dataset": "physicalai",
        "desc": "Tải và đọc bộ NVIDIA PhysicalAI-Autonomous-Vehicles (cùng NCore).",
        "links": [
            ["Dataset", "https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles"]
        ],
        "check": ("import", ["huggingface_hub", "zarr"]),
        "install": ("pip", ["huggingface_hub>=0.34,<1.0", "zarr==2.17.1", "numcodecs==0.12.1"]),
        "size": "~20 MB", "minutes": 1,
    },
    {
        "id": "sdk-phenikaa", "group": "Dữ liệu", "name": "laspy (LiDAR PHENIKAA)",
        "dataset": "phenikaa",
        "desc": "Đọc LiDAR .laz của PHENIKAA khi ingest (kèm bộ giải nén lazrs).",
        "links": [["GitHub", "https://github.com/laspy/laspy"]],
        "check": ("import", ["laspy", "lazrs"]), "install": ("pip", ["laspy[lazrs]==2.7.0"]),
        "size": "~5 MB", "minutes": 1,
    },
    {
        "id": "uv", "group": "Công cụ", "name": "uv (quản lý Python)",
        "desc": "Cài Instant NuRec và Colab CLI.",
        "links": [["Docs", "https://docs.astral.sh/uv/"]],
        "check": ("which", "uv"), "install": ("pip", ["uv"]),
        "size": "~40 MB", "minutes": 1,
    },
    {
        "id": "colab-cli", "group": "Công cụ", "name": "Google Colab CLI",
        "desc": "Phiên Colab, Google Drive, chạy run trên GPU Colab.",
        "links": [["PyPI", "https://pypi.org/project/google-colab-cli/"]],
        "check": ("which", "colab"),
        "install": ("uv-tool", ["google-colab-cli", "--with", "keyrings.alt"]),
        "requires": ["uv"], "size": "~60 MB", "minutes": 1,
    },
    {
        "id": "anthropic", "group": "Công cụ", "name": "Anthropic SDK (Trợ lý)",
        "desc": "Cho Trợ lý khi chọn nhà cung cấp Anthropic (Claude).",
        "links": [["GitHub", "https://github.com/anthropics/anthropic-sdk-python"]],
        "check": ("import", ["anthropic"]), "install": ("pip", ["anthropic"]),
        "size": "~10 MB", "minutes": 1,
    },
    {
        "id": "node", "group": "Công cụ", "name": "Node.js ≥ 18",
        "desc": "Chỉ cần khi sửa giao diện Studio (npm run build); bản build đã kèm repo. Cài cần "
        "quyền quản trị nên chỉ có hướng dẫn.",
        "links": [["Tải về", "https://nodejs.org/en/download"]],
        "check": ("which", "node"), "install": None,
        "size": "~100 MB", "minutes": 3,
    },
]  # fmt: skip
CATALOG.extend(
    [
        {
            "id": "env-mcgs",
            "group": "Môi trường",
            "name": "MCGS-SLAM",
            "desc": "Môi trường riêng cho approach mcgs; kiểm Python và các extension đã build.",
            "links": [["Hướng dẫn", "https://github.com/mcgs-slam/mcgs-slam"]],
            "check": ("worker", "mcgs"),
            "install": ("env", "mcgs", 1),
            "size": "ước lượng 12 GB",
            "minutes": 60,
            "bulk": False,
            "bulk_note": "Chỉ cần cho approach mcgs",
        },
        {
            "id": "env-sam2",
            "group": "Môi trường",
            "name": "SAM2.1 (mask thân xe)",
            "desc": "Venv riêng, processor và weights cho công cụ vẽ mask thân xe.",
            "links": [["Model", "https://huggingface.co/facebook/sam2.1-hiera-large"]],
            "check": ("worker", "sam2"),
            "install": ("env", "sam2", 1),
            "requires": ["env-main", "uv"],
            "size": "ước lượng 2 GB",
            "minutes": 10,
            "bulk": False,
            "bulk_note": "Chỉ cần khi vẽ mask bằng SAM2",
        },
        {
            "id": "slam",
            "group": "Môi trường",
            "name": "COLMAP (ước lượng pose)",
            "desc": "Cần Python có pycolmap. Cài pycolmap trong môi trường riêng rồi đặt "
            "D2S_SLAM_PYTHON tới Python đó; checker không chứng nhận CUDA của COLMAP.",
            "links": [["Hướng dẫn", "https://colmap.github.io/pycolmap/"]],
            "check": ("worker", "slam"),
            "install": None,
            "size": "tuỳ bản cài",
            "minutes": 10,
        },
        {
            "id": "autolabel",
            "group": "Môi trường",
            "name": "CenterPoint (gán nhãn LiDAR)",
            "desc": "Cài bằng envs/install_autolabel.sh (Python 3.9, CUDA toolkit 11.8). "
            "Cần checkpoint CenterPoint riêng trong thư mục checkpoints của D2S_AUTOLABEL_DIR.",
            "links": [
                [
                    "Model zoo",
                    "https://github.com/open-mmlab/OpenPCDet/blob/master/docs/MODEL_ZOO.md",
                ]
            ],
            "check": ("worker", "autolabel"),
            "install": None,
            "size": "tuỳ bản cài",
            "minutes": 40,
        },
        {
            "id": "autolabel-camera",
            "group": "Môi trường",
            "name": "FCOS3D (gán nhãn camera)",
            "desc": "Chuẩn bị worker MMDetection3D 1.4.0 riêng qua D2S_AUTOLABEL_CAM_DIR; "
            "cần config cùng _base_ và checkpoint FCOS3D. Chưa có bộ cài tự động đã nghiệm thu.",
            "links": [["Hướng dẫn", "https://github.com/open-mmlab/mmdetection3d/tree/v1.4.0"]],
            "check": ("worker", "autolabel-camera"),
            "install": None,
            "size": "tuỳ bản cài",
            "minutes": 40,
        },
        {
            "id": "smpl-model",
            "group": "Huấn luyện",
            "name": "File SMPL_NEUTRAL.pkl",
            "desc": "Tải model theo điều kiện truy cập SMPL, đặt D2S_SMPL_MODEL hoặc dùng mục "
            "cung cấp model ở trang tạo run. Cài 4D-Humans không thay thế file này.",
            "links": [["SMPL", "https://smpl.is.tue.mpg.de/"]],
            "check": ("smpl", None),
            "install": None,
            "size": "tuỳ file",
            "minutes": 0,
        },
    ]
)
# uv cần có trước những worker dựng venv riêng khi cài hàng loạt.
CATALOG.sort(key=lambda item: item["id"] != "uv")
BY_ID = {item["id"]: item for item in CATALOG}
_PROBE_CACHE: dict[tuple[str, tuple[str, ...]], tuple[float, dict]] = {}


def clear_checks() -> None:
    """Bỏ cache import và GPU để lần quét chủ động đọc trạng thái mới trên máy.

    Studio gọi khi refresh và bộ cài gọi trước khi xác nhận kết quả.
    """
    from drive2sim.engine import environment
    from drive2sim.external import nurec, xsim

    _PROBE_CACHE.clear()
    environment._cuda_cache.clear()
    nurec.clear_cache()
    xsim.clear_cache()


def _import_status(python: str, modules: list[str]) -> dict:
    """Thử import trong Python đích có timeout, không nạp thư viện vào Studio.

    Args:
        python: Python của môi trường cần kiểm tra.
        modules: Các module bắt buộc phải import được.

    Returns:
        Trạng thái và tên module đã import hoặc lỗi cuối; cache tối đa 120 giây.
    """
    key = (python, tuple(modules))
    cached = _PROBE_CACHE.get(key)
    if cached and time.monotonic() - cached[0] < 120:
        return dict(cached[1])
    code = (
        "import importlib,json,sys\nok=[]; errors=[]\n"
        "for name in json.loads(sys.argv[1]):\n"
        " try: importlib.import_module(name); ok.append(name)\n"
        " except Exception as error: errors.append(name+': '+str(error))\n"
        "print(json.dumps({'ok':ok,'errors':errors}))"
    )
    try:
        result = subprocess.run(
            [python, "-c", code, json.dumps(modules)],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        data = json.loads(result.stdout.strip().splitlines()[-1]) if result.returncode == 0 else {}
        have = data.get("ok", [])
        status = "ok" if len(have) == len(modules) else "partial" if have else "missing"
        found = ", ".join(have) or ("; ".join(data.get("errors", [])) or result.stderr[-500:])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as error:
        status, found = "missing", str(error)
    value = {"status": status, "found": found or None}
    _PROBE_CACHE[key] = (time.monotonic(), value)
    return dict(value)


def _worker_status(name: str) -> dict:
    """Kiểm Python, module và file bắt buộc của worker theo đường dẫn runtime.

    Args:
        name: Tên worker trong danh mục.

    Returns:
        Trạng thái import và danh sách file còn thiếu; không tải model hoặc chạy suy luận.
    """
    required: list[Path] = []
    if name == "mcgs":
        from drive2sim.external.mcgs import mcgs_dir, mcgs_python

        python = mcgs_python()
        required = [mcgs_dir() / "demo.py"]
        modules = [
            "torch",
            "droid_backends",
            "lietorch",
            "simple_knn._C",
            "diff_gaussian_rasterization",
            "torch_scatter",
        ]
    elif name == "sam2":
        from drive2sim.paths import PACKAGE_DIR

        # Cùng override với ego_mask_tool; engine không phụ thuộc package Studio.
        models = PACKAGE_DIR.parent / "models"
        python = Path(os.environ.get("D2S_SAM2_PYTHON", models / "sam2-venv/bin/python"))
        root = Path(os.environ.get("D2S_SAM2_MODEL", models / "sam2.1-hiera-large"))
        required = [
            root / filename
            for filename in ("config.json", "preprocessor_config.json", "model.safetensors")
        ]
        modules = ["torch", "transformers.models.sam2.modeling_sam2", "cv2"]
    elif name == "slam":
        from drive2sim.slam.colmap_backend import slam_python

        python = Path(slam_python() or "/nonexistent/drive2sim-slam-python")
        modules = ["pycolmap"]
    else:
        from drive2sim.autolabel import backends

        if name == "autolabel":
            python = backends.autolabel_python()
            required = [
                backends.autolabel_dir()
                / "checkpoints"
                / "cbgs_voxel0075_centerpoint_nds_6648.pth"
            ]
            modules = ["torch", "pcdet", "spconv"]
        else:
            python = backends.autolabel_cam_python()
            root = backends.autolabel_cam_dir()
            required = [
                root / "checkpoints" / backends.FCOS3D_CKPT_NAME,
                root / "configs" / backends.FCOS3D_CONFIG_NAME,
            ]
            modules = ["torch", "mmdet3d.apis"]
    if not python.is_file():
        return {"status": "missing", "found": f"Thiếu Python worker: {python}"}
    value = _import_status(str(python), modules)
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        value = {"status": "partial", "found": "Thiếu file: " + ", ".join(missing)}
    return value


Plan = Union[tuple[str, str, int], tuple[str, list[str]]]


def _which(name: str) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for folder in (Path(sys.executable).parent, Path.home() / ".local" / "bin"):
        if (folder / name).is_file():
            return str(folder / name)
    return None


def _hf_cached(repo: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    files = ("config.json", "preprocessor_config.json")
    required = [try_to_load_from_cache(repo, name) for name in files]
    weights = [
        try_to_load_from_cache(repo, name) for name in ("model.safetensors", "pytorch_model.bin")
    ]
    return all(
        isinstance(path, str) and Path(path).is_file() and Path(path).stat().st_size > 0
        for path in required
    ) and any(
        isinstance(path, str) and Path(path).is_file() and Path(path).stat().st_size > 0
        for path in weights
    )


def item_status(item: dict) -> dict:
    """Kiểm tra thư viện, Python worker và tài sản cần thiết của một mục.

    Args:
        item: Mục thuộc danh mục, có kiểu checker và đường cài tương ứng.

    Returns:
        Trạng thái ``ok``, ``partial`` hoặc ``missing`` kèm chi tiết ``found``.
        Các phép import chạy ngoài tiến trình Studio và có timeout.
    """
    kind, value = item["check"]
    if kind == "worker":
        return _worker_status(value)
    if kind == "smpl":
        from drive2sim.paths import find_smpl_model

        path = find_smpl_model()
        return {"status": "ok" if path else "missing", "found": str(path) if path else None}
    if kind == "env":
        from drive2sim.engine.environment import environment_check

        env = environment_check(value)
        status = {"ok": "ok", "warn": "partial"}.get(env["level"], "missing")
        missing = [c["id"] for c in env["checks"] if c["level"] != "ok"]
        if status == "ok" and value == "drivestudio":
            return _import_status(
                sys.executable,
                [
                    "torch",
                    "torchvision",
                    "numpy",
                    "gsplat.cuda._wrapper",
                    "nvdiffrast.torch",
                    "pytorch3d.ops",
                    "smplx",
                ],
            )
        return {"status": status, "found": ", ".join(missing) and "thiếu: " + ", ".join(missing)}
    if kind == "import":
        return _import_status(sys.executable, value)
    if kind == "which":
        path = _which(value)
        return {"status": "ok" if path else "missing", "found": path}
    if kind == "depth":
        from drive2sim.external.depth import depth_python

        try:
            python = depth_python()
            probe = subprocess.run(
                [
                    str(python),
                    "-c",
                    "import torch, transformers, PIL, numpy, pydantic; "
                    "from transformers import AutoModelForDepthEstimation; "
                    "assert tuple(map(int, transformers.__version__.split('.')[:2])) >= (4, 45)",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return {
                "status": "ok" if probe.returncode == 0 else "partial",
                "found": str(python) if probe.returncode == 0 else probe.stderr[-500:],
            }
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            return {"status": "missing", "found": str(exc)}
    if kind == "nurec_full":
        from drive2sim.external.nurec import full

        problems = full.environment_problems()
        if not problems:
            return {"status": "ok", "found": str(full.nurec_full_dir())}
        started = (full.nurec_full_dir() / "deps").is_dir()
        return {"status": "partial" if started else "missing", "found": "; ".join(problems)}
    if kind == "fixer":
        from drive2sim.external.fixer import fixer_home, fixer_python

        try:
            python = fixer_python()
            return _import_status(str(python), ["torch", "diffusers", "transformers", "cv2"])
        except RuntimeError:
            started = (fixer_home() / "venv").is_dir()
            return {"status": "partial" if started else "missing", "found": None}
    if kind == "carla":
        from drive2sim.stages.render.carla import carla_python, carla_root, carla_script

        root = carla_root()
        stubs = root / "PythonAPI" / "examples" / "nvidia" / "nurec" / "nre"
        have = [carla_script(root).is_file(), carla_python().is_file(), stubs.is_dir()]
        status = "ok" if all(have) else "partial" if any(have) or root.is_dir() else "missing"
        return {"status": status, "found": str(root) if have[0] else None}
    if kind == "hf":
        cached = _hf_cached(value)
        return {"status": "ok" if cached else "missing", "found": "đã tải" if cached else None}
    raise ValueError(f"kiểu kiểm tra lạ: {kind}")


def install_plan(item_id: str, python: str = sys.executable) -> Plan:
    """Cách cài một mục.

    Returns:
        ``("env", <môi trường>, <bước bắt đầu>)`` cho mục cài bằng script môi trường, hoặc
        ``("command", <lệnh>)``.

    Raises:
        ValueError: Mục lạ hoặc không cài được từ Studio.
    """
    item = BY_ID.get(item_id)
    if item is None:
        raise ValueError(f"không có mục {item_id}")
    plan = item["install"]
    if plan is None:
        raise ValueError(f"{item['name']} cần cài tay (quyền quản trị): {item['links'][0][1]}")
    for tool, why in item.get("needs", []):
        if not _which(tool):
            raise ValueError(f"cần {why}")
    kind = plan[0]
    if kind == "env":
        return ("env", plan[1], plan[2])
    if kind == "pip":
        constraints = pip_constraints(python)
        return ("command", [*pip_command(python, "install"), "-c", str(constraints), *plan[1]])
    if kind == "hf":
        code = (
            "from transformers import SegformerForSemanticSegmentation as M, "
            "SegformerImageProcessor as P; "
            f"M.from_pretrained({plan[1]!r}); P.from_pretrained({plan[1]!r}); "
            f"print('đã tải {plan[1]}')"
        )
        return ("command", [python, "-c", code])
    if kind == "uv-tool":
        uv = _which("uv")
        if not uv:
            raise ValueError("chưa có uv: cài mục uv trước")
        return ("command", [uv, "tool", "install", "--upgrade", *plan[1]])
    raise ValueError(f"kiểu cài lạ: {kind}")


def _has_pip(python: str) -> bool:
    try:
        done = subprocess.run([python, "-m", "pip", "--version"], capture_output=True, check=False)
    except OSError:
        return False
    return done.returncode == 0


def pip_command(python: str, action: str) -> list[str]:
    """Đầu lệnh pip cho ``python``, ví dụ ``[python, "-m", "pip", "install"]``.

    Venv tạo bằng ``uv venv`` (không ``--seed``) không có pip: khi đó dùng
    ``uv pip <action> --python <python>`` nếu có uv; không có cả hai thì vẫn trả lệnh pip, để lỗi
    "No module named pip" hiện trong log.
    """
    if not _has_pip(python):
        uv = _which("uv")
        if uv:
            return [uv, "pip", action, "--python", python]
    return [python, "-m", "pip", action]


def pip_constraints(python: str, path: Optional[Path] = None) -> Path:
    """Ghi file ràng buộc pip ghim phiên bản mọi gói đang có trong ``python``.

    Dòng cài từ đường dẫn, git (``tên @ url``) và gói editable bị bỏ: chúng không ghim được
    bằng ``==`` và pip không nâng, hạ chúng khi không được yêu cầu.

    Args:
        python: Python mà pip cài vào.
        path: File cần ghi; mặc định ``~/.cache/drive2sim/pip-constraints.txt``.

    Returns:
        Đường dẫn file.
    """
    path = path or Path.home() / ".cache" / "drive2sim" / "pip-constraints.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [*pip_command(python, "freeze"), "--exclude-editable"]
    try:
        frozen = subprocess.run(command, capture_output=True, text=True, check=False).stdout
    except OSError:  # không chạy được Python đó: không ghim gì, lệnh pip sau sẽ báo lỗi rõ hơn
        frozen = ""
    pins = [line for line in frozen.splitlines() if "==" in line and " @ " not in line]
    path.write_text("".join(f"{line}\n" for line in pins), encoding="utf-8")
    return path


STRAY_PACKAGES = ("tests",)


def remove_stray_packages(site_packages: Optional[Path] = None) -> list[str]:
    """Xoá package tên chung (``STRAY_PACKAGES``) mà một gói đã cài đặt nhầm vào site-packages.

    Chỉ xoá khi thư mục nằm trong ``RECORD`` của một gói đã cài (tức do pip đặt vào), không đụng
    thư mục do người dùng tự tạo.

    Args:
        site_packages: Thư mục cần dọn; mặc định ``purelib`` của Python đang chạy.

    Returns:
        Mô tả từng thư mục đã xoá, ví dụ ``["tests/ (của gmplot 1.4.1)"]``.
    """
    import sysconfig

    root = site_packages or Path(sysconfig.get_paths()["purelib"])
    removed = []
    for name in STRAY_PACKAGES:
        folder = root / name
        if not (folder / "__init__.py").is_file():
            continue
        owner = None
        for record in root.glob("*.dist-info/RECORD"):
            try:
                text = record.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if f"\n{name}/__init__.py," in "\n" + text:
                owner = record.parent.name.removesuffix(".dist-info")
                break
        if owner is None:
            continue
        shutil.rmtree(folder, ignore_errors=True)
        removed.append(f"{name}/ (của {owner})")
    return removed


def catalog(refresh: bool = False, workdir_root: Optional[Path] = None) -> dict:
    """Danh mục kèm trạng thái cho Studio.

    Args:
        refresh: Bỏ cache và import lại thư viện khi người dùng yêu cầu quét mới.
        workdir_root: Workspace đang mở, để tìm file SMPL giống luồng tạo run.

    Returns:
        ``{"groups": [...], "items": [{"id", "group", "name", "desc", "links", "size", "minutes",
        "requires", "dataset", "installable", "status", "found"}]}``.
    """
    if refresh:
        clear_checks()
    items = []
    for item in CATALOG:
        public = {k: v for k, v in item.items() if k not in ("check", "install")}
        public.setdefault("requires", [])
        public.setdefault("bulk", item["install"] is not None)
        public["installable"] = item["install"] is not None
        public.update(item_status(item))
        if item["id"] == "smpl-model":
            from drive2sim.paths import find_smpl_model

            path = find_smpl_model(workdir_root)
            public.update(status="ok" if path else "missing", found=str(path) if path else None)
        items.append(public)
    return {"groups": list(GROUPS), "items": items}


def bulk_ids() -> list[str]:
    """Các mục "Cài tất cả" cài: cài được, không đánh dấu ``bulk: False``, theo thứ tự ``CATALOG``.

    Thứ tự trong ``CATALOG`` đã đặt mục được cần trước mục cần nó (môi trường chính trước renderer,
    uv trước Colab CLI).
    """
    return [
        item["id"] for item in CATALOG if item["install"] is not None and item.get("bulk", True)
    ]
