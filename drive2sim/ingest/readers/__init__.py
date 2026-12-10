"""Bộ đọc đa định dạng dữ liệu cảm biến cho xe tự hành và tái dựng 3D.

Package này gom các bộ đọc thuần Python (không bắt buộc PyTorch/NumPy) dùng chung giữa bước
quét tự động (``drive2sim/ingest/probe.py``) và bộ chuyển đổi cảnh chuẩn
(``drive2sim/ingest/custom.py``):
- ``geometry``: phép toán SE(3), quaternion và quy đổi hệ trục (OpenCV / FLU / OpenGL).
- ``pointcloud``: đọc và kiểm tra LiDAR ``.bin`` (4/5/6 float32), ``.pcd``, ``.ply``, ``.las``,
  ``.laz``.
- ``calib``: đọc intrinsics/extrinsics từ ``.txt``, ``.json``, ``.yaml/.yml`` (OpenCV, ROS,
  Kalibr, F-theta).
- ``poses``: đọc quỹ đạo ``ego_pose`` và mốc thời gian từ thư mục 4×4, KITTI, TUM, CSV, JSON.
- ``boxes``: đọc box 3D từ ``instances/``, KITTI ``label_2``, JSON/ASAM OpenLABEL.
- ``colmap``: đọc trực tiếp ``sparse/0/cameras.{bin,txt}`` và ``images.{bin,txt}``.
- ``nerfstudio``: đọc trực tiếp ``transforms.json`` của Nerfstudio / Instant-NGP.

Xem ARCHITECTURE mục 4.2, CONTRACTS mục 2.
"""
