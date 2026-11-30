"""Chạy ``src/inference_pretrained_model.py`` của Fixer ngoài container Cosmos.

    <venv Fixer>/bin/python run_fixer.py --home <D2S_FIXER_HOME> --input DIR --output DIR
        [--timestep 250] [các tuỳ chọn khác của script gốc]

- Đặt ``te_shim`` lên đầu ``sys.path`` (Transformer Engine bản PyTorch thuần).
- Fixer gọi ``Text2ImagePipeline`` với ``use_text_encoder=False`` nhưng cosmos_predict2 vẫn import
  bộ Qwen (cần flash_attn): hai module đó được thay bằng stub rỗng.
- Đường dẫn base model trong mã Fixer là ``/work/models`` (trong container): sửa trong config sau
  khi import, trước khi dựng model.
"""

import runpy
import sys
import types
from pathlib import Path

argv = sys.argv[1:]
at = argv.index("--home")
home = Path(argv[at + 1]).expanduser()
del argv[at : at + 2]
models = home / "src" / "models"
if "--model" not in argv:
    argv += ["--model", str(models / "pretrained" / "pretrained_fixer.pkl")]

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

sys.argv = ["inference_pretrained_model.py", *argv]
runpy.run_path(str(home / "src" / "src" / "inference_pretrained_model.py"), run_name="__main__")
