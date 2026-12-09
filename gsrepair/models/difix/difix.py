"""Difix (+ a LiDAR view) for fine-tuning on our side-camera pairs, built from the released nvidia/difix_ref (2026-11-28).

DifixFT is Difix3D's training model (src/model.py: SD-Turbo UNet with multi-view self-attention, VAE with skip convs and a
rank-4 decoder LoRA), but built from difix_ref's own configs and weights instead of SD-Turbo plus random init, so step 0
is difix_ref itself (check_equiv.py tests that against the official DifixPipeline). Views: 0 = the render to fix,
1 = the reference photo, 2 = the LiDAR image (views=3 and 4), 3 = the LiDAR depth view (views=4 only, v2 pairs from
export_v2.py: grey, near = bright, empty = black). The UNet's self-attention spans all views
(our mv_unet copy reads NUM_VIEWS; Difix3D's has 2 hard-coded). Only view 0 is decoded and returned.
Nothing in ~/aris_experiments/Difix3D is modified; its src/ is imported for the VAE forward functions.
Env: ~/aris_experiments/.venv_difix (diffusers 0.25.1, peft 0.9.0).
"""
import glob
import os
import sys

import numpy as np
import torch
from diffusers import AutoencoderKL, DDPMScheduler
from einops import rearrange
from peft import LoraConfig
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer, CLIPTextModel

import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
DIFIX3D_SRC = os.path.expanduser(os.environ.get("DIFIX3D_ROOT", "~/aris_experiments/Difix3D")) + "/src"
if DIFIX3D_SRC not in sys.path:
    sys.path.append(DIFIX3D_SRC)
import unet as mv_unet  # noqa: E402
_spec = importlib.util.spec_from_file_location("_difix3d_model", os.path.join(DIFIX3D_SRC, "model.py"))
_d3d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_d3d)
my_vae_decoder_fwd, my_vae_encoder_fwd = _d3d.my_vae_decoder_fwd, _d3d.my_vae_encoder_fwd

def _default_ref():
    env = os.environ.get("DIFIX_REF")
    if env:
        return os.path.expanduser(env)
    hf = os.path.expanduser(os.environ.get("HF_HOME", "~/aris_experiments/hf_cache"))
    hits = glob.glob(os.path.join(hf, "hub", "models--nvidia--difix_ref", "snapshots", "*"))
    return hits[0] if hits else "nvidia/difix_ref"

REF = _default_ref()
PROMPT = "remove degradation"
VAE_LORA = ["conv1", "conv2", "conv_in", "conv_shortcut", "conv", "conv_out", "skip_conv_1", "skip_conv_2", "skip_conv_3",
            "skip_conv_4", "to_k", "to_q", "to_v", "to_out.0"]  # Difix3D model.py
SIZE = (512, 768)  # (H, W) for training and inference: the 640x960 pairs keep their 2:3 aspect


class DifixFT(torch.nn.Module):
    def __init__(self, views=2, timestep=199, ref=REF):
        super().__init__()
        assert views in (2, 3, 4)
        mv_unet.NUM_VIEWS = self.views = views
        self.tokenizer = AutoTokenizer.from_pretrained(f"{ref}/tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(f"{ref}/text_encoder").requires_grad_(False)
        self.sched = DDPMScheduler.from_pretrained(f"{ref}/scheduler")
        self.sched.set_timesteps(1, device="cuda")
        self.sched.alphas_cumprod = self.sched.alphas_cumprod.cuda()
        cfg = {k: v for k, v in AutoencoderKL.load_config(f"{ref}/vae").items() if k not in ("gamma", "ignore_skip", "lora_rank")}
        vae = AutoencoderKL.from_config(cfg)
        vae.encoder.forward = my_vae_encoder_fwd.__get__(vae.encoder, vae.encoder.__class__)
        vae.decoder.forward = my_vae_decoder_fwd.__get__(vae.decoder, vae.decoder.__class__)
        for i, (cin, cout) in enumerate(((512, 512), (256, 512), (128, 512), (128, 256)), 1):
            setattr(vae.decoder, f"skip_conv_{i}", torch.nn.Conv2d(cin, cout, 1, bias=False))
        vae.decoder.ignore_skip, vae.decoder.gamma = False, 1
        self.vae_lora_targets = [n for n, _ in vae.named_modules() if "decoder" in n and any(n.endswith(x) for x in VAE_LORA)]
        vae.add_adapter(LoraConfig(r=4, init_lora_weights="gaussian", target_modules=self.vae_lora_targets), adapter_name="vae_skip")
        miss, unexp = vae.load_state_dict(load_file(f"{ref}/vae/diffusion_pytorch_model.safetensors"), strict=False)
        assert not miss and not unexp, ("vae", miss[:5], unexp[:5])
        unet = mv_unet.UNet2DConditionModel.from_config(mv_unet.UNet2DConditionModel.load_config(f"{ref}/unet"))
        miss, unexp = unet.load_state_dict(load_file(f"{ref}/unet/diffusion_pytorch_model.safetensors"), strict=False)
        assert not miss and not unexp, ("unet", miss[:5], unexp[:5])
        self.vae, self.unet = vae, unet
        self.register_buffer("timesteps", torch.tensor([timestep]).long(), persistent=False)
        ids = self.tokenizer(PROMPT, max_length=self.tokenizer.model_max_length, padding="max_length", truncation=True,
                             return_tensors="pt").input_ids
        self.register_buffer("prompt_ids", ids, persistent=False)

    def trainable(self):
        """As Difix3D's set_train: the whole UNet, the VAE decoder LoRA and the skip convs."""
        self.unet.requires_grad_(True)
        self.vae.requires_grad_(False)
        for n, p in self.vae.named_parameters():
            if "lora" in n or "skip_conv" in n:
                p.requires_grad = True
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x, sample=True):
        """x (B, V, 3, H, W) in [-1, 1] -> the fixed view 0, (B, 3, H, W) in [-1, 1]."""
        B, V = x.shape[:2]
        assert V == self.views, (V, self.views)
        cap = self.text_encoder(self.prompt_ids)[0].expand(B * V, -1, -1)
        post = self.vae.encode(rearrange(x, "b v c h w -> (b v) c h w")).latent_dist
        z = (post.sample() if sample else post.mode()) * self.vae.config.scaling_factor
        pred = self.unet(z, self.timesteps, encoder_hidden_states=cap).sample
        zd = self.sched.step(pred, self.timesteps, z, return_dict=True).prev_sample
        first = lambda t: rearrange(t, "(b v) ... -> b v ...", v=V)[:, 0]
        self.vae.decoder.incoming_skip_acts = [first(s) for s in self.vae.encoder.current_down_blocks]
        return self.vae.decode(first(zd) / self.vae.config.scaling_factor).sample.clamp(-1, 1)

    def state_to_save(self):
        return dict(views=self.views, unet=self.unet.state_dict(),
                    vae={k: v for k, v in self.vae.state_dict().items() if "lora" in k or "skip_conv" in k})

    def load_saved(self, path):
        sd = torch.load(path, map_location="cpu")
        assert sd["views"] == self.views, (sd["views"], self.views)
        self.unet.load_state_dict(sd["unet"])
        miss, unexp = self.vae.load_state_dict(sd["vae"], strict=False)
        assert not unexp, unexp[:5]


def load_view(path, nearest=False, size=SIZE):
    """An image as (3, H, W) in [-1, 1]. The LiDAR view is resized with nearest, so 1 px points keep their colour."""
    im = Image.open(path).convert("RGB").resize(size[::-1], Image.NEAREST if nearest else Image.LANCZOS)
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 127.5 - 1


class Pairs(torch.utils.data.Dataset):
    """items from data/pairs.json (or pairs_v2.json); views 2: [render, ref], 3: + lidar, 4: + depth; target: the photo.
    cond_of(item) -> the item whose LiDAR and depth views are used (a shuffle control swaps both together);
    lidar_of(item) -> a LiDAR image path overrides the LiDAR view alone (eval.py's v1 shuffle)."""

    def __init__(self, items, views, lidar_of=None, cond_of=None):
        self.items, self.views = items, views
        self.cond_of = cond_of or (lambda it: it)
        self.lidar_of = lidar_of or (lambda it: self.cond_of(it)["lidar_image"])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        x = [load_view(it["image"]), load_view(it["ref_image"])]
        if self.views >= 3:
            x.append(load_view(self.lidar_of(it), nearest=True))
        if self.views == 4:
            x.append(load_view(self.cond_of(it)["depth_image"], nearest=True))
        return dict(x=torch.stack(x), y=load_view(it["target_image"]), i=i)
