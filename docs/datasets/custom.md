# Dữ liệu tự thu / định dạng riêng (`custom`)

Hướng dẫn đưa một bộ dữ liệu lái xe mới (không thuộc 9 nguồn hỗ trợ sẵn như KITTI-360, nuScenes,
PHENIKAA, PhysicalAI...) vào `drive2sim` **mà không cần viết loader hay file config `<k>cams.yaml`
mới**.

Sau khi chuyển dữ liệu về đúng khung thư mục chuẩn bên dưới với `source.dataset: custom`, toàn bộ
luồng phía sau (`d2s scene validate`, `prep.masks_segformer`, `prep.smpl`, `prep.observations`,
`train.drivestudio`, `eval.*`, `export.*`, Studio và Viewer L2) sẽ tự chạy bằng cấu hình chung
`drive2sim/configs/datasets/standard.yaml` và `StandardPixelSource`.

## 1. Quy ước hệ toạ độ và định dạng file

```
data/custom_<tên_chuỗi>/
├── manifest.yaml                 do build_manifest sinh (source.dataset: custom)
├── images/<khung>_<cam>.<ext>    khung 3 chữ số (000..), cam 0..K-1; đuôi .jpg, .jpeg hoặc .png
├── intrinsics/
│   ├── <cam>.txt                 pinhole (9 số) / ideal_pinhole (4 hoặc 9 số) / fisheye (8 số)
│   └── <cam>.json                F-theta (khi cameras[].model == "ftheta")
├── extrinsics/<cam>.txt          ma trận 4×4 cố định: camera (trục OpenCV) → ego
├── ego_pose/<khung>.txt          ma trận 4×4: ego → world (khung 0 nên là ma trận đơn vị)
├── lidar/<khung>.bin             tuỳ chọn; float32 Nx4 [x, y, z, intensity] trong hệ ego
├── timestamps.txt                mốc thời gian nguyên (micro giây), tăng ngặt, mỗi khung 1 dòng
├── ego_masks/<camera_id>.png     tuỳ chọn; ảnh xám cùng cỡ ảnh gốc (255: thân xe, 0: giữ)
├── instances/                    tuỳ chọn; instances_info.json + frame_instances.json (khung KITTI)
├── dynamic_masks/{all,human,vehicle}/<khung>_<cam>.png   khi có box: mặt nạ vật động vẽ từ box
├── reports/ingest.json           khi có box: số box bỏ theo lớp, số liệu tracking, mặt nạ
└── reports/validation.json       kết quả kiểm tra cấu trúc sau khi xuất
```

**Box 3D (`drive2sim/ingest/custom_boxes.py`), xử lý như converter KITTI-360 và PHENIKAA:**
- **Lớp:** tên lớp của nguồn được đổi sang 7 lớp mà loader nhận (`Car`, `Van`, `Truck`, `Tram`,
  `Pedestrian`, `Person_sitting`, `Cyclist`) theo `CLASS_ALIASES` trong `readers/boxes.py`, ví dụ
  `vehicle` → `Car`, `bus` → `Truck`, `motorbike`/`bicycle`/`rider` → `Cyclist`, tên phân cấp
  `vehicle.bus.rigid` → `Truck`. Box có lớp lạ bị bỏ và được đếm trong `reports/ingest.json`.
  `instances/` chuẩn có sẵn cũng được chuẩn hoá lớp và đánh lại ID liên tục.
- **Tracking:** box không có ID theo dõi (KITTI `label_2` 15 cột, JSON thiếu `track_id`/`id`) được
  nối qua các khung bằng thuật toán của `phenikaa_tracking` (ngưỡng ghép nhân theo khoảng cách
  khung so với 10 Hz; vật ngắn hơn 5 khung bị bỏ). Bước này cần `numpy`, `scipy`
  (`pip install "drive2sim[ingest]"`). Box đã có ID giữ nguyên.
- **Mặt nạ vật động:** hình chữ nhật bao box chiếu lên ảnh (`kitti360_boxes.dynamic_mask_rects`),
  cho mọi khung và camera. Cảnh có camera `ftheta` không được ghi mặt nạ (chưa có phép chiếu);
  `reports/ingest.json` ghi lý do và trainer tự tắt phần mặt nạ.

**Quy ước quan trọng:**
- **Hệ camera:** trục OpenCV (`+x` phải, `+y` xuống, `+z` hướng nhìn tới trước).
- **Hệ xe (`ego`) và LiDAR:** điểm LiDAR trong `lidar/<khung>.bin` nằm trong chính hệ `ego`;
  `extrinsics/<cam>.txt` đưa điểm từ hệ camera sang hệ `ego`.
- **Hệ `world`:** nên đặt trùng hệ `ego` ở khung đầu tiên (`inv(pose_0) @ pose_t`) để toạ độ nhỏ
  và ổn định khi tối ưu Gaussian Splatting.
- **Bốn mô hình camera hỗ trợ trong `StandardPixelSource`:**

| `cameras[].model` | File intrinsics | Nội dung | Renderer chạy được |
|---|---|---|---|
| `opencv_pinhole` | `intrinsics/<cam>.txt` | 9 số: `fx fy cx cy k1 k2 p1 p2 k3` | `3dgs`, `3dgut`, `3dgeer` |
| `ideal_pinhole` | `intrinsics/<cam>.txt` | 4 số: `fx fy cx cy` (hoặc 9 số với méo = 0) | `3dgs`, `3dgut`, `3dgeer` |
| `opencv_fisheye` | `intrinsics/<cam>.txt` | 8 số: `fx fy cx cy k1 k2 k3 k4` (`cv2.fisheye`) | `3dgut`, `3dgeer` |
| `ftheta` | `intrinsics/<cam>.json` | JSON gồm `resolution`, `principal_point`, `reference_poly`, `pixeldist_to_angle_poly`, `angle_to_pixeldist_poly`, `max_angle`, `linear_cde` | `3dgut`, `3dgeer`* |

*\*`3dgeer` với `ftheta` yêu cầu bản `gsplat` có `ftheta_coeffs` trong `get_camera_tanfov`.*

## 2. Cách nạp tự động 1 bước (khuyến nghị)

Chỉ cần trỏ thẳng vào thư mục dữ liệu gốc (hoặc chọn trong hộp thoại **Nạp cảnh** của Studio):

```bash
d2s source inspect /path/to/raw_folder   # xem cây thư mục, phân nhóm file, dự báo method chạy được
d2s scene ingest /path/to/raw_folder     # tự chuyển sang cảnh chuẩn + kiểm tra + bảng Method Readiness
```

Hệ thống tự nhận diện và chuyển đổi các dạng sau:
- **COLMAP** (`sparse/0/cameras.{bin,txt}`, `images.{bin,txt}` + ảnh)
- **Nerfstudio / Instant-NGP** (`transforms.json`, tự đổi OpenGL → OpenCV)
- **`scene_spec.json`** hoặc **thư mục đã ở bố cục chuẩn** (`images/`, `intrinsics/`, `extrinsics/`)
- **Thư mục tự do** gồm ảnh camera (`.jpg/.png`), calib (`.txt`, `.json`, OpenCV/ROS `.yaml`, `ftheta` JSON), pose (thư mục 4×4, KITTI `poses.txt`, TUM, CSV, JSON), LiDAR tuỳ chọn (`.bin` 4/5/6 float32, `.pcd`, `.ply`, `.las/.laz`), và box 3D tuỳ chọn (`instances/`, KITTI `label_2`, JSON/OpenLABEL).

Nếu file extrinsics trần không ghi nhãn chiều/hệ trục (và không có LiDAR tự kiểm chứng chéo), lệnh dừng và báo rõ 1–2 cờ cần xác nhận, ví dụ:

```bash
d2s scene ingest /path/to/raw_folder --extrinsics-dir cam_to_ego --convention opencv
```

## 2.1 Chuyển thủ công bằng script mẫu có sẵn

### Cách A: Không cần viết code trong `drive2sim` (dùng file JSON spec)

Tạo một file `scene_spec.json` trỏ tới ảnh, calib, pose và LiDAR của bạn:

```json
{
  "scene_id": "custom_vinfast-01",
  "sequence_id": "vinfast-01",
  "lidar_id": "LIDAR_TOP",
  "cameras": [
    {
      "camera_id": "front_wide",
      "model": "opencv_pinhole",
      "intrinsics": [1100.0, 1100.0, 960.0, 540.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      "camera_to_ego": [
        [0, 0, 1, 1.5],
        [-1, 0, 0, 0.0],
        [0, -1, 0, 1.4],
        [0, 0, 0, 1.0]
      ],
      "ego_mask": "masks/front_wide.png"
    },
    {
      "camera_id": "side_ftheta",
      "model": "ftheta",
      "intrinsics": {
        "resolution": [1920, 1080],
        "principal_point": [960.0, 540.0],
        "reference_poly": "PIXELDIST_TO_ANGLE",
        "pixeldist_to_angle_poly": [0.0, 0.001, 0.0, 0.0, 0.0, 0.0],
        "angle_to_pixeldist_poly": [0.0, 1000.0, 0.0, 0.0, 0.0, 0.0],
        "max_angle": 1.4,
        "linear_cde": [1.0, 0.0, 0.0]
      },
      "camera_to_ego": [
        [1, 0, 0, 0.0],
        [0, 1, 0, 0.8],
        [0, 0, 1, 1.2],
        [0, 0, 0, 1.0]
      ]
    }
  ],
  "frames": [
    {
      "timestamp_us": 1000000,
      "ego_to_world": [
        [1, 0, 0, 0.0],
        [0, 1, 0, 0.0],
        [0, 0, 1, 0.0],
        [0, 0, 0, 1.0]
      ],
      "images": ["raw/000_front.jpg", "raw/000_side.png"],
      "lidar_bin": "raw/000_lidar.bin"
    }
  ]
}
```

Sau đó chạy:

```bash
python -m drive2sim.scripts.convert_custom_scene --spec scene_spec.json --workdir .
```

Script tự dựng `data/custom_vinfast-01/`, đưa `ego_pose` về gốc khung 0, ghi `manifest.yaml` và
chạy kiểm tra cấu trúc vào `reports/validation.json`.

### Cách B: Gọi hàm Python từ script converter riêng của bạn

Nếu nguồn thô của bạn là ROS bag, `.laz`, `.pcd` hoặc format riêng, chỉ cần đọc dữ liệu thô rồi gọi
hàm `write_custom_scene(...)` trong `drive2sim/scripts/convert_custom_scene.py` (không cần tự viết
lại `manifest.yaml` hay `validation.json`).

## 3. Kiểm chứng bắt buộc sau khi xuất

Chạy kiểm tra hình học và chiếu LiDAR lên ảnh:

```bash
d2s scene validate custom_vinfast-01
```

Sau đó mở trang cảnh trong Studio (`make studio WORKDIR=.`) và kiểm tra:
1. **`reports/validation.json`:** 0 lỗi.
2. **`reports/rig.json`:** hướng nhìn các camera và quỹ đạo xe khớp thực tế.
3. **`reports/lidar_overlay/`:** điểm LiDAR chồng khít cột đèn, vỉa hè, thân xe trên từng camera.
   Nếu lệch, hầu hết là do ngược chiều ma trận `camera_to_ego` (`ego → cam` thay vì `cam → ego`),
   sai trục OpenCV hoặc nhầm thứ tự quaternion `xyzw`/`wxyz`.

## 4. Giới hạn hiện tại

- **Global shutter:** `StandardPixelSource` hiện giả định camera gắn cố định trên xe và màn trập
  toàn cục (`GLOBAL`). Nếu dataset cần rolling shutter theo từng dòng quét, cần mở rộng hợp đồng
  pose đầu/cuối phơi sáng (xem `ARCHITECTURE.md` mục 2.4).
- **Điều kiện dữ liệu của từng method:** OmniRe và Street GS cần LiDAR (và box 3D nếu muốn tách
  node xe/người); cảnh không có LiDAR chỉ chạy được các method không đòi LiDAR.
- **Instant NuRec:** `prep.ncore` hiện chỉ mở cho KITTI-360 và tự khoá kèm lý do trên cảnh
  `custom`.
