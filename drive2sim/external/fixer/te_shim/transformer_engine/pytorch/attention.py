import torch
import torch.nn.functional as F


def _rotate_half(x):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(t, freqs, tensor_format="sbhd", fused=False, **kwargs):
    """Giống nhánh không fused của TE: freqs dạng [s, 1, 1, d]."""
    if tensor_format == "bshd":
        seq_len = t.shape[1]
        freqs = freqs[:seq_len].transpose(0, 1)  # [1, s, 1, d]
    elif tensor_format == "sbhd":
        freqs = freqs[: t.shape[0]]
    else:
        raise NotImplementedError(tensor_format)
    rot_dim = freqs.shape[-1]
    t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    cos_, sin_ = torch.cos(freqs).to(t.dtype), torch.sin(freqs).to(t.dtype)
    t_rot = t_rot * cos_ + _rotate_half(t_rot) * sin_
    return torch.cat((t_rot, t_pass), dim=-1)


class DotProductAttention(torch.nn.Module):
    def __init__(self, num_attention_heads, kv_channels, qkv_format="sbhd", **kwargs):
        super().__init__()
        self.qkv_format = qkv_format

    def forward(self, q, k, v, **kwargs):
        if self.qkv_format == "sbhd":
            q, k, v = (x.permute(1, 2, 0, 3) for x in (q, k, v))  # b h s d
        elif self.qkv_format == "bshd":
            q, k, v = (x.permute(0, 2, 1, 3) for x in (q, k, v))
        else:
            raise NotImplementedError(self.qkv_format)
        out = F.scaled_dot_product_attention(q, k, v)  # b h s d
        b, h, s, d = out.shape
        if self.qkv_format == "sbhd":
            return out.permute(2, 0, 1, 3).reshape(s, b, h * d)
        return out.permute(0, 2, 1, 3).reshape(b, s, h * d)
