import torch

from .attention import DotProductAttention, apply_rotary_pos_emb  # noqa: F401


class RMSNorm(torch.nn.RMSNorm):
    def __init__(self, hidden_size, eps=1e-5, **kwargs):
        super().__init__(hidden_size, eps=eps, elementwise_affine=True)

    def forward(self, x):
        # TE tính RMSNorm ở float32 rồi trả về kiểu đầu vào
        return super().forward(x.float()).to(x.dtype) if x.dtype != torch.float32 else super().forward(x)

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)


def __getattr__(name):
    # Phần TE khác (Linear, LayerNorm, distributed...) không có trong shim: báo ImportError để
    # megatron.core coi như không có TE (nó chỉ bắt ImportError khi dò TE).
    raise ImportError(f"transformer_engine shim has no pytorch.{name}")
