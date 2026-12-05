"""Lớp đường của cảnh (G4): dựng ``road/`` (``road.json`` + ``map.xodr``) và dùng lại nó.

Gồm ``backends`` (registry backend của ``prep.road``), ``lidar_traj`` (backend LiDAR + quỹ đạo,
cần numpy), ``xodr`` (ghi và kiểm OpenDRIVE, thuần Python), ``store`` (tìm, đọc, biến đổi đường),
``align`` (căn đường vào hệ world của ``scene.usdz``, cần numpy). Xem docs/drive2sim/ROAD_DATA.md.
"""
