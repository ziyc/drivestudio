# Dữ liệu làn đường của cảnh (thiết kế, chưa cài đặt)

Dữ liệu làn đường (mặt đường, vạch, đường tim làn, chiều, topology) do module auto-label và road
layer sinh ra từ log camera và LiDAR. Tài liệu này chốt chỗ lưu và cách dùng dữ liệu đó.

## Quyết định: dữ liệu làn là artifact có cache, không nằm trong model

- Module auto-label và road layer (`prep.road`) ghi ra artifact `road/` trong `cache/` (cảnh nào có
  sẵn HD map gốc từ dataset mới đặt ở `data/<scene_id>/road/`): mặt đường, vạch, đường tim làn,
  chiều, topology.
- Thư mục này đi vào package và `scene.usdz` (`map.xodr`), và hiển thị trên Studio.
- Mọi approach dùng chung. Đổi backend hoặc sửa làn không ghi đè dữ liệu chuẩn và không phải train lại.

## Vì sao không lưu làn trong checkpoint của approach

| | Node của model (Background, Rigid, SMPL…) | Dữ liệu làn đường |
|---|---|---|
| Bản chất | Tập Gaussian được tối ưu bằng loss ảnh | Dữ liệu hình học và ngữ nghĩa: đường tim làn, mép, chiều, kết nối giữa các làn |
| Ai dùng | Renderer | CARLA (`map.xodr`), traffic sim, road layer, Studio |
| Gắn với approach nào | Riêng từng approach | Mọi approach: OmniRe, Street GS, PVG, package, CARLA |

Nếu cất làn trong checkpoint (`.pth`) của một approach:

- Bị khoá vào approach đó. Các approach khác và đường package lại phải lấy làn từ chỗ khác.
- Muốn sửa làn phải đụng vào checkpoint (khoảng 474 MB với OmniRe). Xuất lại làn có thể kéo theo
  việc train lại hoặc ghi đè checkpoint.

```text
LiDAR/camera ─▶ prep.road (backend LiDAR / camera) ─▶ road/ (cache) ─▶ map.xodr, package, Studio
```
