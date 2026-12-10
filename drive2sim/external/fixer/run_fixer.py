"""Chạy Fixer (``src/inference_pretrained_model.py`` của nv-tlabs/Fixer) ngoài container Cosmos.

    <venv Fixer>/bin/python run_fixer.py --home <D2S_FIXER_HOME> --input DIR --output DIR
        [--timestep 250] [--dtype auto|bf16|fp16|fp32] [các tuỳ chọn khác của script gốc]

- Đặt ``te_shim`` lên đầu ``sys.path`` (Transformer Engine bản PyTorch thuần).
- Fixer gọi ``Text2ImagePipeline`` với ``use_text_encoder=False`` nhưng cosmos_predict2 vẫn import
  bộ Qwen (cần flash_attn): hai module đó được thay bằng stub rỗng.
- Đường dẫn base model trong mã Fixer là ``/work/models`` (trong container): sửa trong config sau
  khi import, trước khi dựng model.
- Không có ``--dtype``: chạy nguyên script gốc (bf16 cố định, ``torch.compile``).
- Có ``--dtype``: dùng ``load_and_compile_model(compile=False)`` và ``process_single_image`` của
  script gốc trong vòng lặp riêng, vì GPU không có bf16 (T4, sm_75) không chạy được script gốc
  (Triton không biên dịch bf16 cho sm_75). ``auto``: bf16 nếu GPU hỗ trợ, không thì fp16; ảnh đầu
  ra phẳng (NaN, toàn đen) thì thử kiểu kế tiếp tới fp32. Ghi ``<output>/fixer_run.json``: kiểu
  số đã dùng, các lần thử, thời gian mỗi ảnh, VRAM đỉnh. Trên Kaggle T4 (02/12/2026), fp16 ra ảnh
  đen, fp32 chạy 1,5 s/ảnh 1024×576, VRAM đỉnh 3,3 GB.
"""

import json
import runpy
import sys
import time
import types
from glob import glob
from pathlib import Path

DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}

argv = sys.argv[1:]
at = argv.index("--home")
home = Path(argv[at + 1]).expanduser()
del argv[at : at + 2]
models = home / "src" / "models"
model_path = models / "pretrained" / "pretrained_fixer.pkl"
dtype_name = None
if "--dtype" in argv:
    at = argv.index("--dtype")
    dtype_name = argv[at + 1]
    del argv[at : at + 2]
elif "--model" not in argv:
    argv += ["--model", str(model_path)]

sys.path.insert(0, str(Path(__file__).resolve().parent / "te_shim"))
sys.path.insert(0, str(home / "src" / "src"))
for name, attrs in {
    "imaginaire.models.vlm_qwen": {"build_tokenizer": lambda *args, **kwargs: None},
    "imaginaire.models.vlm_qwen_omni": {"QwenVLBaseModel": type("QwenVLBaseModel", (), {})},
}.items():
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module

import pix2pix_turbo_nocond_cosmos_base_faster_tokenizer as fixer_model  # noqa: E402

fixer_model.config.dit_path = str(models / "base" / "model_fast_tokenizer.pt")
fixer_model.config.tokenizer["vae_pth"] = str(models / "base" / "tokenizer_fast.pth")


def _value(flag: str, default: str) -> str:
    return argv[argv.index(flag) + 1] if flag in argv else default


def _run_loop() -> None:
    """Vòng lặp vá ảnh với kiểu số chọn được, không ``torch.compile``."""
    import inference_pretrained_model as infer
    import numpy as np
    import torch

    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    input_dir, output_dir = _value("--input", ""), Path(_value("--output", ""))
    timestep, resolution = int(_value("--timestep", "250")), int(_value("--resolution", "1024"))
    paths = sorted(glob(input_dir + "/*.png") + glob(input_dir + "/*.jpg"))
    if not paths:
        raise SystemExit(f"không có ảnh PNG/JPG trong {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if dtype_name == "auto":
        order = ["bf16", "fp16", "fp32"] if torch.cuda.is_bf16_supported() else ["fp16", "fp32"]
    else:
        order = [dtype_name]
    log = {"gpu": torch.cuda.get_device_name(0), "tried": []}

    def fix(model: object, dtype: object, path: str) -> tuple[object, str]:
        return infer.process_single_image(model, path, resolution, 1, 1024, 576, dtype, device)

    model = dtype = used = None
    for name in order:
        try:
            dtype = getattr(torch, DTYPES[name])
            model = infer.load_and_compile_model(
                model_path=str(model_path), timestep=timestep, vae_skip_connection=False,
                batch_size=1, device=device, dtype=dtype, compile=False,
            )  # fmt: skip
            image, _ = fix(model, dtype, paths[0])
            values = np.asarray(image, dtype=np.float32)
            flat = not np.isfinite(values).all() or float(values.std()) < 1.0
            log["tried"].append({"dtype": name, "first_image_std": float(values.std())})
            if not flat:
                used = name
                break
        except Exception as error:  # noqa: BLE001 - ghi lỗi rồi thử kiểu số kế tiếp
            log["tried"].append({"dtype": name, "error": repr(error)[:500]})
        model = None
        torch.cuda.empty_cache()
    if used is None:
        (output_dir / "fixer_run.json").write_text(json.dumps(log, indent=1))
        raise SystemExit(f"Fixer không chạy được với {order}: xem {output_dir}/fixer_run.json")

    torch.cuda.reset_peak_memory_stats()
    seconds = []
    for index, path in enumerate(paths, start=1):
        started = time.time()
        image, name = fix(model, dtype, path)
        torch.cuda.synchronize()
        seconds.append(time.time() - started)
        image.save(str(output_dir / name))
        if index == 1 or index == len(paths) or index % 20 == 0:
            print(f"[fixer] {index}/{len(paths)} ({seconds[-1]:.2f} s)", flush=True)
    log.update({
        "dtype": used, "images": len(paths), "timestep": timestep, "resolution": resolution,
        "seconds_per_image": float(np.mean(seconds[1:] or seconds)),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
    })  # fmt: skip
    (output_dir / "fixer_run.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log), flush=True)


if dtype_name is None:
    sys.argv = ["inference_pretrained_model.py", *argv]
    runpy.run_path(
        str(home / "src" / "src" / "inference_pretrained_model.py"), run_name="__main__"
    )
else:
    _run_loop()
