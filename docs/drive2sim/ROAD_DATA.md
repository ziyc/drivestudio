# Dữ liệu đường của cảnh

`prep.road` ghi artifact có cache gồm `road.json` (`d2s-road/0.1`), `map.xodr` và
`report.json`. Không ghi đè dữ liệu nguồn và không nằm trong pipeline train. Backend
`lidar_traj` đọc qua `CanonicalSensorReader`, tách đất bằng mặt phẳng cục bộ, lấy đường tham chiếu
từ quỹ đạo ego và suy các làn cùng/ngược chiều từ track xe đang chạy. Không dùng GPS hay OSM.

Bề rộng là trung vị khoảng cách giữa cụm quỹ đạo kề nhau trong khoảng 2,7–4,3 m; thiếu bằng chứng
thì dùng `default_lane_width=3.5` và ghi `lane_width_source: default`. Đây là suy luận hình học,
không phải phép đo vạch làn. Làn có bằng chứng ghi `source: observed`; ô làn cần lấp ghi `assumed`.
Mặc định `assume_opposite_lane=false`: không tự thêm làn ngược chiều khi không thấy quỹ đạo đó.
Vạch, ngã tư và topology đầy đủ chưa cài; OpenDRIVE dùng roadMark `none`.

## File và hệ toạ độ

`road.json` lưu `reference_line` (trạm x,y,z,heading,s và mép đất trái/phải), `lane_offset`,
`lanes` (id OpenDRIVE, direction, centerline, width, source, support), `provenance`, `quality`
và kết quả `validation`. Mọi vị trí thuộc canonical world của cảnh. `provenance.geometry_source`
phân biệt `lidar`, `depth`, `trajectory`. Chỉ có quỹ đạo thì chưa có cao độ mặt đất đo được.

`map.xodr` là một đoạn đường OpenDRIVE 1.4: đường cong Hermite `paramPoly3`, cao độ từng đoạn,
bề rộng làn hằng. Bộ kiểm XML nội bộ kiểm tính liên tục và chiều dài; không thay thế kiểm nhập
CARLA. `report.json` ghi nguồn và số đo tự nhất quán; không phải độ chính xác so HD-map chuẩn.

Artifact `init.depth` tuỳ chọn truyền qua đầu vào `depth`: `points_init.npz` phải chứa điểm Nx3
canonical world, `depth_index.json` có `coordinate_system: canonical_world`,
`depth_convention: optical_z_m`. Backend `fake` bị từ chối. Dải điểm thấp cục bộ là ứng viên đất;
chất lượng mặt đường từ depth metric ngoài trời chưa được nghiệm thu trên dữ liệu thật.

## Dùng ở Studio và CARLA

`GET /api/scenes/{scene_id}/road` trả bản cache hoàn chỉnh mới nhất hoặc road gốc, không có trả
null. Sơ đồ BEV trang Cảnh phân biệt chiều, làn giả định và lề; hiển thị nguồn bề rộng.
Nút chuẩn bị cảnh dùng `SceneEnricher.run_stage(..., "prep.road", ...)` như các lớp khác.

`sim.carla_scene.write_usdz(..., road_file=...)` đưa map và road.json vào scene.usdz, kiểm map
trước khi ghi. Caller phải biến đổi road sang world của rig trước khi truyền; dùng
`road.store.transform_road` cho phép quay yaw + tịnh tiến. Chưa tự căn canonical world sang world
đã chuẩn hoá của từng run/package. Không truyền thì giữ tuyến quỹ đạo cũ và ghi rõ
`data_info.road_source.backend: trajectory_assumption`.

## Kiểm chứng CPU ngày 05/12/2026

Dữ liệu thật `kitti360_0003_local`, 40 khung LiDAR 4 cột, ego_pose, 12 track xe đang chạy:
14,833 giây (conda drive2sim CPU), đường 232,43 m, hai làn có bằng chứng, bề rộng suy 3,812 m;
44 mẫu track nằm trong làn đúng chiều. Độ phủ mép đất hai phía 100%, rộng mặt đất trung vị 8,5 m.
117 geometry, bộ kiểm XML đạt, khoảng hở lớn nhất 0,000105 m; sai khác với đường gấp khúc tham
chiếu 0,0621 m. Các số này không chứng minh mép đất là mép đường thật và không phải chấm HD-map.
Chưa chạy nhập CARLA thật. Test tổng hợp kiểm loại vật cao khỏi đất, làn ngược chiều không bị
bịa mặc định, suy chiều/bề rộng từ track và đường cong liên tục không có vạch giả.
