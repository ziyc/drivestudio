"""Tự động gán nhãn 3D (G3, stage ``prep.autolabel``) cho cảnh không có box.

Package chạy thuần Python ở môi trường chính (môi trường Studio nhẹ không có numpy):
- ``classes``: lớp chuẩn nội bộ (10 lớp nuScenes) và ánh xạ sang từ vựng loader của dataset.
- ``backends``: ``Detection``, interface ``AutoLabelBackend``, bảng backend (``gt_noise``,
  ``centerpoint``).
- ``tracker``: tracker 3D đơn giản (ghép tham lam theo tâm BEV + vận tốc không đổi).
- ``evaluate``: AP theo lớp, ID switch, độ rung box.
- ``postprocess``: track → ``instances/``, ``dynamic_masks/``, ``provenance.json``.
- ``worker``: worker CenterPoint (OpenPCDet) chạy trong môi trường riêng qua ``d2s-worker``.
"""
