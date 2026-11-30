"""Shim tối thiểu thay Transformer Engine cho suy luận Fixer (không có quyền Docker/nvcc trên máy lab).

Chỉ cài phần text2image_dit của cosmos_predict2 dùng: RMSNorm, DotProductAttention (SDPA của PyTorch),
apply_rotary_pos_emb (công thức không fused của TE, tensor_format sbhd/bshd).
"""
from . import pytorch  # noqa: F401
