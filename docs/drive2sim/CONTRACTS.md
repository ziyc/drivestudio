# drive2sim: hợp đồng dữ liệu và giao diện

Tài liệu này quy định định dạng của dữ liệu đi qua tool, interface mà approach và stage phải theo, cùng quy tắc đặt tên và lệnh CLI (mục 10). Người thêm approach mới chỉ cần đọc tài liệu này cùng `ARCHITECTURE.md` mục 4. Người làm Studio đọc thêm mục 11 (API).

Đây là thiết kế đích (`ARCHITECTURE.md` mục 7). Mọi file do tool ghi đều có trường `schema_version`; thay đổi làm vỡ tương thích thì tăng số đầu của phiên bản. Khi đọc, tool chấp nhận file cùng loại và cùng số đầu; khoá lạ bị báo lỗi để bắt lỗi gõ sai trong file viết tay.

Các schema ở đây được cài trong `drive2sim/core/schema.py` (định danh ở `drive2sim/core/identifiers.py`, đọc ghi ở `drive2sim/core/files.py`). Test `tests/drive2sim/core/test_contracts_examples.py` đọc mọi ví dụ JSON và YAML có `schema_version` trong tài liệu này và kiểm tra chúng theo schema, nên tài liệu và code phải sửa cùng nhau.

Trạng thái: bản nháp, ngày 12/11/2026.

## 1. Quy ước chung

Mọi file và interface **của tool** (manifest, run, preview, interface L2–L4) theo **quy ước của NCore** (`docs/data/conventions.rst` trong repo NCore), vì quy ước này trùng proto `SensorsimService` và NCore là định dạng xuất khi nối NuRec hoặc CARLA. Dữ liệu chuẩn trong `data/<scene_id>/` thì giữ quy ước của script tiền xử lý từng dataset (mục 2.1); loader của dataset đó đổi về quy ước DriveStudio khi đọc. Codebase nào dùng quy ước khác thì tự đổi ở biên của nó.

| Mục | Quy ước |
|---|---|
| Đơn vị | Mét, giây, radian. Độ chỉ dùng trong giao diện. |
| Thời gian | Số nguyên micro giây. NCore lưu `uint64`; file của tool lưu số nguyên, tên trường kết thúc bằng `_us`. |
| Hệ `rig` | Thân xe: x tới trước, y sang trái, z lên trên; gốc ở giữa trục sau, trên mặt đất. |
| Hệ `world` | Hệ cục bộ của cảnh; pose đầu tiên của xe làm gốc. `T_world_world_global` nối với hệ toàn cầu (ECEF) nếu nguồn có. |
| Hệ camera | Theo OpenCV: x sang phải, y xuống dưới, z nhìn tới trước. |
| Toạ độ ảnh | u sang phải, v xuống dưới, gốc ở góc trên trái; pixel đầu tiên phủ khoảng `[0, 1]` trên cả hai trục, nên tâm của nó là `(0.5, 0.5)`. |
| Phép biến đổi | Ma trận 4×4 SE(3). **`T_a_b` đưa điểm từ hệ `a` sang hệ `b`**: `p_b = T_a_b · p_a`; ghép chuỗi: `T_a_c = T_b_c · T_a_b`. Ví dụ: extrinsic camera là `T_camera_rig`; quỹ đạo xe là `T_rig_world`. |
| Lưu phép biến đổi | Trong dữ liệu chuẩn: theo script tiền xử lý của dataset. Trong YAML/JSON của tool: `{translation: [x, y, z], rotation_wxyz: [w, x, y, z]}`. |
| Chỉ số khung | Số nguyên từ 0, theo dòng thời gian tham chiếu của cảnh (mục 2.2). |

Đổi sang quy ước của DriveStudio: DriveStudio lưu pose camera dạng `camtoworlds` (ma trận đưa điểm từ camera sang world), tức `T_camera_world` theo cách viết của NCore. Mọi chuyển đổi đi qua hàm trong `drive2sim/core`.

### 1.1 Lý do của các quy ước

| Quy ước | Lý do | Đánh đổi |
|---|---|---|
| File của tool theo quy ước NCore | Trùng proto `SensorsimService` và định dạng xuất NCore; giữ một quy ước cho mọi file của tool | Ngược chiều với nhiều tài liệu khác về `T_a_b`; phải đọc kỹ tên biến |
| Thời gian là số nguyên micro giây | So sánh bằng nhau chính xác; NCore và proto `SensorsimService` (`frame_start_us`, `frame_end_us`) cùng dùng micro giây | Nguồn ghi nano giây (ví dụ Argoverse 2) bị làm tròn |
| Gốc `world` ở pose đầu của xe | Toạ độ nhỏ, giữ độ chính xác khi train bằng số thực 32 bit | Phải dùng `T_world_world_global` nếu cần vị trí toàn cầu |
| Hệ `rig` x trước, y trái, z lên | Trùng NCore, Waymo, REP 103 của ROS | CARLA dùng hệ tay trái (y sang phải); converter CARLA và server phải đổi dấu trục y |
| Quaternion thứ tự w, x, y, z trong YAML/JSON | Trùng viser và `rot_0..3` trong PLY của 3DGS | scipy mặc định x, y, z, w; dùng hàm trong `core` để tránh nhầm |

## 2. Dữ liệu chuẩn

### 2.1 Cấu trúc thư mục

Dữ liệu chuẩn là **thư mục cảnh của DriveStudio**, đúng như script tiền xử lý có sẵn của từng dataset ghi ra (`drive2sim/recon/preprocess/<dataset>/`, hướng dẫn ở `docs/datasets/<dataset>.md`), cộng thêm các file của tool (`ARCHITECTURE.md` mục 2.2):

```
data/<scene_id>/
├── images/<khung>_<camera>.jpg  # ghi bởi script tiền xử lý của dataset
├── intrinsics/<camera>.txt      # pinhole (9 hoặc 4 số) / fisheye (8 số); hoặc <camera>.json cho ftheta
├── extrinsics/  ego_pose/  lidar_pose/   # tuỳ dataset, xem bên dưới
├── lidar/<khung>.bin
├── timestamps.txt                 # mốc thời gian (micro giây) của từng khung, một số mỗi dòng
├── instances/frame_instances.json, instances_info.json
├── dynamic_masks/<khung>_<camera>.png    # nếu script sinh từ box
├── manifest.yaml                # tool ghi khi ingest
├── splits/<split_id>.json
├── reports/validation.json
├── reports/rig.json            # sơ đồ camera, quỹ đạo xe (mục 3.3)
├── reports/lidar_check.json    # LiDAR chiếu lên ảnh: số liệu (mục 3.4)
├── reports/lidar_overlay/      # ảnh LiDAR chồng lên ảnh, <khung>_<camera>.jpg (mục 3.4)
├── map/lanes.json              # làn của HD map quanh quỹ đạo (mục 2.3), nếu dataset có (nuPlan)
└── kaggle_scene.json            # chỉ có khi cảnh ingest trên Kaggle (mục 9.4)
```

Cảnh ingest bằng `d2s kaggle ingest` (mục 9.4) chỉ có file nhỏ trên máy: `manifest.yaml`, `reports/`, `splits/`, `kaggle_scene.json`, file text ở cấp gốc và pose, calib (`intrinsics/`, `extrinsics/`, `ego_pose/` hoặc `lidar_pose/`) để xem model bằng renderer gốc; ảnh, LiDAR, mask nằm trong output của notebook ingest trên Kaggle.

- `<khung>` là chỉ số 3 chữ số (`000`), `<camera>` là chỉ số camera của DriveStudio cho dataset đó.
- Cách lưu pose khác nhau giữa các dataset và **được giữ nguyên**, vì các dataset DriveStudio đọc bằng loader riêng (`drive2sim/recon/data/loaders/<dataset>.py`); KITTI-360 và PHENIKAA cùng dùng `standard.StandardPixelSource` và `kitti.KITTILiDARSource`: Waymo, Argoverse, KITTI, nuPlan lưu `ego_pose/<khung>.txt` và `extrinsics/<camera>.txt`; PandaSet lưu `ego_pose/` và `extrinsics/<khung>_<camera>.txt`; nuScenes lưu `extrinsics/<khung>_<camera>.txt` và `lidar_pose/`. Bảng đầy đủ ở `ARCHITECTURE.md` mục 2.2.
- Nguồn mới không có loader riêng: converter ghi theo đúng khung thư mục của một dataset có sẵn rồi dùng loader của dataset đó (`ARCHITECTURE.md` mục 2.4).
- `timestamps.txt`: **mọi converter phải ghi** (từ 28/11/2026). Dòng `i` là mốc thời gian của khung `i`, số nguyên micro giây theo đồng hồ của nguồn (không trừ mốc đầu), tăng ngặt; số dòng bằng số khung. Mốc của khung là mốc mà script dùng để chọn dữ liệu cho khung đó: nuScenes là mốc keyframe hoặc mốc nội suy giữa hai keyframe (`--interpolate-n`), Waymo `frame.timestamp_micros`, Argoverse 2 mốc LiDAR (nano giây, làm tròn), PandaSet mốc LiDAR (giây, đổi và làm tròn), nuPlan mốc `lidar_pc`, KITTI mốc OXTS (`pykitti`, đổi sang micro giây theo giờ UTC), KITTI-360, PHENIKAA, PhysicalAI như trước. Cảnh ingest trước ngày này không có file: `scene validate` cảnh báo `timestamps.missing`; ghi bù bằng `d2s scene timestamps <scene_id> --source <thư mục gốc>` khi dữ liệu gốc còn trên máy (chỉ ghi `timestamps.txt` và nâng `source.output_version` từ 1 lên 2 cho 6 converter `drivestudio.<dataset>`, vì đó là khác biệt duy nhất giữa hai phiên bản).
- **KITTI-360** (`drive2sim/ingest/kitti360.py`, `docs/datasets/kitti360.md`) ghi theo khung KITTI của DriveStudio: xe trùng hệ LiDAR Velodyne (x tới trước, y trái, z lên); `lidar/<khung>.bin` chép nguyên file Velodyne (`float32` x, y, z, cường độ); `ego_pose/<khung>.txt` là ma trận 4×4 Velodyne → world, world là hệ Velodyne ở khung đầu của cảnh; `extrinsics/<camera>.txt` là camera → Velodyne (trục OpenCV), cố định; ảnh `images/<khung>_<camera>.png` chép nguyên PNG của nguồn. Thêm `frame_ids.txt` (số hiệu khung gốc theo thứ tự khung), `timestamps.txt` (micro giây mỗi khung) và `raw_source.json` (`{"raw_dir", "sequence"}`: thư mục KITTI-360 gốc, để `prep.ncore` của Instant NuRec đọc lại dữ liệu gốc; cảnh cũ không có file này thì dùng biến `D2S_KITTI360_ROOT`). Khi nguồn có box 3D, thêm `instances/instances_info.json`, `instances/frame_instances.json` và `dynamic_masks/{all,human,vehicle}/<khung>_<camera>.png` theo đúng định dạng script KITTI của DriveStudio (`docs/datasets/kitti360.md` mục 3.1).
- **PHENIKAA** (`drive2sim/ingest/phenikaa.py`, `docs/datasets/phenikaa.md`) ghi cùng khung KITTI như KITTI-360, xe (`ego`) là hệ xe của PHENIKAA: `lidar/<khung>.bin` (`float32` x, y, z, cường độ 0–1, hệ xe, đổi từ `.laz`); `ego_pose/<khung>.txt` xe → world, world là hệ xe ở khung đầu; `extrinsics/<camera>.txt` camera → xe (trục OpenCV); ảnh `images/<khung>_<camera>.jpg`: camera mắt cá giữ ảnh gốc (`opencv_fisheye`, 8 số `fx fy cx cy k1..k4` Kannala–Brandt), camera pinhole được khử méo lúc ingest (`opencv_pinhole`, 9 số với méo bằng 0). Thêm `frame_ids.txt`, `timestamps.txt`, `reports/ingest.json` (nguồn, calib, camera bỏ, skew bị bỏ). Khi có nhãn nguồn, `phenikaa_tracking.py` nối box qua các khung, ghi `instances/instances_info.json`, `instances/frame_instances.json` và `dynamic_masks/{all,human,vehicle}/`; ID theo dõi do converter suy ra. Manifest phản ánh box đã xuất.
- **`intrinsics/<camera>.txt` và `intrinsics/<camera>.json` theo mô hình camera** ghi trong manifest (`cameras[].model`): `opencv_pinhole` là 9 số `fx fy cx cy k1 k2 p1 p2 k3` (như Argoverse, KITTI); `ideal_pinhole` nhận 9 số hoặc 4 số `fx fy cx cy` (không méo); `opencv_fisheye` là 8 số `fx fy cx cy k1 k2 k3 k4` (thứ tự của `cv2.fisheye`, `theta_d = θ·(1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)`); `ftheta` dùng file `intrinsics/<camera>.json` chứa từ điển hiệu chuẩn F-theta (`resolution`, `principal_point`, `reference_poly`, `pixeldist_to_angle_poly`, `angle_to_pixeldist_poly`, `max_angle`, `linear_cde`, cùng định dạng `scale_ftheta_calibration`). Bốn số đầu của file `.txt` luôn là `fx fy cx cy` (pixel, ảnh gốc). Các dạng phân biệt bằng `model`, không bằng số phần tử. Camera mắt cá KITTI-360 (Mei) được khớp sang `opencv_fisheye` trên miền 0–1,45 rad (`drive2sim/core/camera.py`); ngoài miền đó sai số tăng dần. Converter chuyển gần đúng mô hình ống kính như vậy thì ghi vào manifest góc lệch trục lớn nhất mà mô hình mới còn lệch mô hình gốc không quá `FIT_TOLERANCE_PX` (0,5 px), tính từ calib của từng camera: `cameras[].max_angle` (rad, không bắt buộc, trong (0, π]; thêm sau `d2s-manifest/1.1` mà không tăng phiên bản; KITTI-360 ghi từ đầu ra phiên bản 3). Chuỗi 0003: `image_02` 1,678 (96,1 độ), `image_03` 1,615 (92,5 độ). Loader che theo góc nhỏ nhất giữa trường này, vùng đen dò từ ảnh và giới hạn của renderer (3DGUT, 3DGEER: 88 độ, `drive2sim/stages/train/drivestudio.py` `RENDERER_MAX_ANGLE`); không có trường này là không giới hạn ngoài miền đa thức ống kính còn tăng. So sánh manifest giữa hai tài khoản Kaggle (mục 9.4) bỏ qua trường này.
- **Cảnh tự chuẩn hoá (`source.dataset: custom`):** người dùng có dữ liệu ngoài các bộ hỗ trợ sẵn có thể tự xuất ra đúng khung thư mục chuẩn phía trên (`manifest.yaml`, `images/`, `intrinsics/`, `extrinsics/`, `ego_pose/`, `lidar/`, tuỳ chọn `instances/`, `ego_masks/`), đặt vào `data/<scene_id>/` và kiểm tra bằng `d2s scene validate <scene_id>`. Khi train hoặc dựng SMPL, tool dùng `configs/datasets/standard.yaml` (`StandardPixelSource` + `KITTILiDARSource`), tự khớp độ dài `downscale_when_loading` theo số camera của split và nhận chỉ số camera pinhole từ manifest; không cần thêm loader hay file `<k>cams.yaml`.
- Thư mục cảnh chỉ chứa những gì có từ nguồn. Mask bầu trời và SMPL do stage `prep.*` sinh ra là artifact trong `cache/` (mục 5), không ghi vào đây.

Mask thân xe KITTI-360 là asset của loader trong package, không phải dữ liệu nguồn hay artifact `prep.masks_segformer`. `image_02.png` và `image_03.png` có kích thước 1400x1400: 255 là vùng bỏ qua, 0 là vùng giữ lại. Tên asset theo `camera_id` trong manifest, không theo chỉ số camera đã được ingest đánh lại. `available.egocar_mask` vẫn mô tả mask có từ nguồn.

### 2.2 `manifest.yaml`

```yaml
schema_version: d2s-manifest/1.1
scene_id: nuscenes_scene-0061
source:
  dataset: nuscenes               # waymo | nuscenes | nuplan | argoverse2 | pandaset | kitti | kitti360 | physicalai | carla | colmap | custom
  sequence_id: scene-0061
  converter: drivestudio.nuscenes # converter đã dùng: script tiền xử lý DriveStudio cho nuScenes
  converter_version: "0.1.0+96876ad"   # <phiên bản drive2sim>+<commit>[.dirty-<hash8>] lúc ingest
  output_version: 1               # phiên bản đầu ra của converter; tăng tay khi đầu ra đổi
  data_license: "CC BY-NC-SA 4.0"
track: pinhole                    # pinhole | fisheye; fisheye khi có ít nhất một camera mắt cá
cameras:
  - camera_id: CAM_FRONT
    model: opencv_pinhole         # opencv_pinhole | opencv_fisheye | ftheta | ideal_pinhole
    resolution: [1600, 900]
    shutter: GLOBAL
lidars: [LIDAR_TOP]
timeline:                         # dòng thời gian tham chiếu cho chỉ số khung
  reference_sensor: CAM_FRONT
  num_frames: 39
available:
  lidar: true
  cuboids: gt                     # gt | autolabel | none
  camera_labels: []               # nhãn theo ảnh có sẵn trong nguồn: depth, segmentation, ...
  egocar_mask: false
```

- `timeline`: khung thứ `i` là khung thứ `i` của `reference_sensor`. Ảnh của camera khác được ghép với khung gần nhất về thời gian.
- `available` là cơ sở để khoá approach (mục 4.2).
- Manifest `1.2` thêm `available.human_frames`: các đoạn `[đầu, cuối]` có box người, tính cả hai đầu. `[]` nghĩa là không có người; trường vắng hoặc `null` nghĩa là chưa biết. Với cảnh cũ có dữ liệu local, `Workdir` đọc lại `instances/` trong bộ nhớ. Nhãn hỏng giữ trạng thái chưa biết. Split không giao đoạn có người thì `smpl: auto` chọn `none`; chưa biết thì vẫn chọn stage SMPL.
- `cameras` xếp đúng thứ tự chỉ số camera của DriveStudio cho dataset đó, vì `images/<khung>_<camera>.jpg` và config dataset dùng chỉ số này; stage train đổi `camera_id` của split sang chỉ số theo thứ tự đó.
- `source.dataset` chọn loader và config dataset có sẵn của DriveStudio khi train.
- `source.converter_version`: `<phiên bản drive2sim>+<commit>`; khi mã converter (`drive2sim/ingest/`, `drive2sim/recon/preprocess/`, `drive2sim/core/`) có thay đổi chưa commit thì thêm `.dirty-<hash8>` (8 ký tự hex đầu của sha256 trên diff so với `HEAD` và các file mới chưa theo dõi), ví dụ `0.1.0+2867e48.dirty-5b0e1796`. Trường này nằm trong khoá cache của mọi stage nhận cảnh, nên hai lần ingest bằng hai bản code chưa commit khác nhau không dùng chung cache.
- `source.output_version` (thêm từ `1.1`, không bắt buộc): phiên bản đầu ra của converter lúc ingest, số nguyên ≥ 1 tăng tay **chỉ khi dữ liệu converter ghi ra đổi** (`drive2sim/ingest/manifest.py`: `KITTI360_OUTPUT_VERSION` hiện là `3`, `PHENIKAA_OUTPUT_VERSION` là `2`; `DRIVESTUDIO_OUTPUT_VERSION` tách thành dict theo từng dataset DriveStudio: `2` cho 6 converter gốc đã thêm `timestamps.txt` ngày 28/11/2026 gồm `nuscenes`, `waymo`, `argoverse`, `pandaset`, `nuplan`, `kitti`, và `1` cho `physicalai` vốn đã ghi `timestamps.txt` từ đầu). Manifest `1.0` không có trường này vẫn đọc được và được coi là `1` (riêng `converter_version` ghi commit `188fb9b`, đã có khớp Mei mới, được coi là `2` với KITTI-360). Cảnh có phiên bản khác phiên bản hiện tại của converter là **cảnh cũ**: `scene validate`, Studio, `approach check`, `run start` cảnh báo (không chặn), `kaggle ingest` dùng notebook mới (mục 9.4). Riêng với 6 converter `drivestudio.<dataset>` (nuScenes, Waymo, Argoverse 2, PandaSet, nuPlan, KITTI), vì khác biệt duy nhất giữa phiên bản 1 và 2 là `timestamps.txt`, lệnh `d2s scene timestamps` sau khi ghi bù và kiểm tra hợp lệ sẽ nâng `source.output_version` từ 1 lên 2 (chỉ ghi `timestamps.txt` và trường `source.output_version` của manifest), nhờ đó cảnh hết cảnh báo `converter.outdated`. Converter không do tool quản lý (cảnh tự làm) không có phiên bản, không bị xét. Trường này không nằm trong khoá cache (mục 5.2) hay tên dataset cảnh trên Kaggle (mục 10.1), để cache và dataset đã có vẫn dùng được.
- Thay đổi từ `0.1`: bỏ phần `ncore` (dữ liệu chuẩn không còn là NCore); file `0.x` không đọc được nữa.
- `cameras[].model` ghi đúng mô hình trong nguồn, nên có thể là `ideal_pinhole` (với nguồn NCore); approach chỉ khai báo nhận ba mô hình chuẩn (mục 10.3), và `ideal_pinhole` được coi là `opencv_pinhole` với hệ số méo bằng 0. Mỗi camera ghi mô hình riêng; một cảnh có thể có cả camera pinhole lẫn mắt cá (KITTI-360). `track` của cảnh là `fisheye` khi có ít nhất một camera thuộc track fisheye. Engine vẫn kiểm từng camera của split với mô hình approach nhận (mục 4.2), nên approach chỉ vẽ pinhole bị khoá trên split có camera mắt cá.
- Các giá trị trong ví dụ chỉ minh hoạ định dạng.

### 2.3 `map/lanes.json`: bản đồ làn

Làn đường của HD map do dataset cung cấp, quanh quỹ đạo của cảnh. Server CARLA dựng mạng đường (`map.xodr`) từ đây thay cho con đường một làn bám quỹ đạo (mục 7, `docs/drive2sim/SIM_PACKAGE.md` mục 7). Không bắt buộc; hiện chỉ nuPlan ghi (`drive2sim/ingest/maps/nuplan.py`): `scene ingest` ghi khi nguồn có `maps/` cạnh `nuplan-v1.1/`, cảnh có trước hoặc bản đồ tải sau thì ghi bằng `d2s scene map <scene_id> --source <thư mục gốc>`.

```json
{
  "schema_version": "d2s-map/0.1",
  "source": "nuplan",
  "map_version": "us-nv-las-vegas-strip/9.15.1915",
  "frame": "ego_pose",
  "lanes": [
    {"id": "63084", "group": "65621", "centerline": [[664453.8, 3996436.6], [664455.7, 3996436.6]], "width": 3.46},
    {"id": "63085", "group": "65621", "centerline": [[664453.8, 3996433.1], [664455.7, 3996433.1]], "width": 3.46}
  ],
  "connectors": [
    {"id": "63905", "from_lane": "63084", "to_lane": "67164", "intersection": "59988", "centerline": [[664455.7, 3996436.6], [664470.2, 3996440.0]], "width": 3.5}
  ]
}
```

- `frame`: `ego_pose` là hệ của `ego_pose/<khung>.txt` trong cảnh (nuPlan: UTM theo mã EPSG ở cột `ego_pose.epsg` của log, mét); `world` là hệ world của run (bản trong gói, mục 7). Điểm là `[x, y]` (bản đồ không có độ cao).
- `lanes[].centerline`: tâm làn theo chiều xe chạy. `group`: các làn cùng chiều cạnh nhau (nuPlan `lane_group_fid`); CARLA dựng mỗi nhóm thành một road nhiều làn. `width`: bề rộng (m). `speed_limit` (m/s, không bắt buộc) chỉ ghi khi bản đồ có số đúng.
- `connectors[]`: đoạn nối từ cuối làn `from_lane` sang đầu làn `to_lane` (nuPlan `lane_connectors`), `intersection` là ngã tư chứa nó nếu có.
- nuPlan: tâm từ `baseline_paths`, chiếu từ kinh độ, vĩ độ sang UTM bằng công thức Krüger (`ingest/maps/projection.py`, không cần pyproj); bề rộng là diện tích polygon (`lanes_polygons`, `gen_lane_connectors_scaled_width_polygons`) chia chiều dài tâm, giới hạn 2,5–6 m. Trường `width` (12) và `max_speed` (25) của `lanes_polygons` không dùng: mọi làn của Las Vegas, Singapore, Boston đều ghi đúng hai số đó, trong khi bề rộng đo từ polygon là 3,5–4,6 m (đo 04/12/2026). Giữ làn có điểm cách quỹ đạo của cảnh không quá 100 m.

## 3. Split và báo cáo kiểm tra

### 3.1 `splits/<split_id>.json`

```json
{
  "schema_version": "d2s-split/0.2",
  "split_id": "every8_allcams",
  "scene_id": "nuscenes_scene-0061",
  "strategy": "every_nth_frame:8",
  "frame_range": [0, 38],
  "cameras": ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"],
  "test_only_cameras": [],
  "train": [[0, "CAM_FRONT"], [0, "CAM_FRONT_LEFT"], [1, "CAM_FRONT"]],
  "test":  [[8, "CAM_FRONT"], [8, "CAM_FRONT_LEFT"], [8, "CAM_FRONT_RIGHT"]]
}
```

Mỗi phần tử là cặp `[frame_index, camera_id]`. Một cặp không được nằm ở cả `train` và `test`.

`test_only_cameras` (từ `d2s-split/0.2`, mặc định rỗng; file `0.1` vẫn đọc được): các camera chỉ có mặt ở `test`, không bao giờ train, để đo ảnh ở camera lệch khỏi quỹ đạo train (R2, ví dụ `image_01` của KITTI-360 so với `image_00`). Phải là tập con của `cameras` và không được bằng cả `cameras`. Tạo bằng `d2s split create ... --test-only-cameras image_01`.

`strategy` lấy một trong:
- `every_nth_frame:N`: các khung N, 2N, 3N… (tính từ khung đầu của `frame_range`) làm test cho mọi camera trong `cameras`; các khung còn lại, kể cả khung đầu, làm train. Trùng với `test_image_stride` của DriveStudio (`split_train_test` trong `drive2sim/recon/data/driving_dataset.py`).
- `custom`: danh sách `train` và `test` bất kỳ.

Approach khai báo các `strategy` mà codebase của nó hỗ trợ (`requires.split_strategies`, mục 4.1). Approach dòng DriveStudio hiện chỉ hỗ trợ `every_nth_frame`.

### 3.2 `reports/validation.json`

```json
{
  "schema_version": "d2s-report/0.1",
  "scene_id": "nuscenes_scene-0061",
  "created_utc": "2026-11-12T08:00:00Z",
  "summary": {"errors": 0, "warnings": 1},
  "checks": [
    {"check_id": "timestamps.camera_sync", "severity": "warning",
     "message": "Lệch thời gian giữa camera lớn hơn 5 ms", "camera_id": "CAM_BACK", "frame_index": 12,
     "details": {"max_offset_us": 6200}}
  ]
}
```

`severity` lấy một trong: `error` (không chạy được), `warning`, `info`.

`converter.outdated` (`warning`): cảnh được ingest bằng converter cũ (mục 2.2), `details` là `{"output_version", "current_output_version"}`; cảnh vẫn chạy được.

`timestamps.missing` (`warning`): cảnh chưa có `timestamps.txt` (mục 2.1); cảnh vẫn chạy được, renderer L2 dùng mốc giả nội bộ cho tới khi ghi bù bằng `d2s scene timestamps`.

`timestamps.invalid` (`error`): `timestamps.txt` không đọc được, có dòng không phải số nguyên, số dòng khác `timeline.num_frames`, hoặc mốc không tăng ngặt.

`ingest.camera_skipped`: converter bỏ một camera của nguồn, đọc từ `cameras_skipped` (`{camera: lý do}`) trong `reports/ingest.json` (hiện có ở PHENIKAA). `warning` khi camera có ảnh nhưng thiếu ở một số mốc (lý do dạng `27/200 ảnh`); `info` khi nguồn không có ảnh của camera đó (`không có thư mục ảnh`, `thư mục ảnh rỗng`) hoặc người dùng không chọn nó (`không chọn (--cameras)`). `details` là `{"camera", "reason"}`. `d2s scene ingest` in các mục này sau khi ingest.

### 3.3 `reports/rig.json`

Sơ đồ camera trên xe và quỹ đạo xe, nhìn từ trên xuống, cho Studio (SPEC mục 8A). Ghi bởi `drive2sim/recon/tools/scene_rig.py` (cần PyTorch): nó dựng `DrivingDataset` của DriveStudio ở chế độ viewer (đọc pose, calib, không đọc ảnh, LiDAR) và lấy pose camera, intrinsics mà loader của dataset đưa cho trainer, **không** tự đọc file pose của từng dataset (mỗi dataset lưu khác nhau), nên sơ đồ đúng bằng dữ liệu train và chạy được với cảnh ingest trên Kaggle. `d2s scene ingest` (và ingest trong Studio) ghi nó sau khi ingest; lỗi ở bước này chỉ là cảnh báo. Cảnh có trước: `d2s scene rig <scene_id>` hoặc nút tạo ở tab Camera của trang cảnh. Notebook ingest trên Kaggle chạy `d2s scene ingest`, và file nằm trong `reports/` nên được tải về cùng file nhỏ (mục 9.4).

Hệ toạ độ: `x` tới, `y` trái, `z` lên, mét; gốc là tâm các camera ở khung đầu. Trục lên là trung bình hướng lên (`-Y` của camera OpenCV) của mọi camera ở mọi khung. Trục tới là hướng xe chạy: trung bình (trên vòng tròn) góc giữa mỗi đoạn đường dài hơn 0,3 m và hướng nhìn của camera tham chiếu (`timeline.reference_sensor` nếu là camera, không thì camera đầu), nên đúng cả khi cảnh không có camera nhìn thẳng phía trước; sai số cỡ 2 độ (cảnh thật: camera trước nuScenes −1,2 độ, KITTI-360 `image_00` 1,8 độ). Xe đứng yên thì lấy hướng camera tham chiếu (`forward_source: "camera"`).

```json
{
  "version": 1, "scene_id": "nuscenes_scene-0061",
  "frame": "x forward, y left, z up (m); origin: camera centre at frame 0",
  "reference_camera": "CAM_FRONT", "forward_source": "motion",
  "cameras": [{"camera_id": "CAM_FRONT", "model": "opencv_pinhole", "position_m": [0.75, -0.01, -0.05],
               "yaw_deg": -1.2, "pitch_deg": -2.2, "hfov_deg": 64.6}],
  "trajectory": [{"frame": 0, "x": 0.0, "y": 0.0, "z": 0.0, "yaw_deg": 0.0}]
}
```

`yaw_deg` dương là sang trái; vị trí camera tính so với tâm các camera ở khung đầu. `hfov_deg`: pinhole từ tiêu cự; mắt cá, F-theta là góc giữa hai pixel hợp lệ xa nhất trên hàng giữa ảnh theo tia của loader (camera mắt cá KITTI-360: trong góc che của loader, ví dụ 191,8 độ với `image_02` của cảnh ghi `max_angle`). `trajectory`: tâm các camera và hướng xe theo từng khung.

### 3.4 `reports/lidar_check.json`, `reports/lidar_overlay/`

LiDAR chiếu lên ảnh để kiểm tra calib, pose (`drive2sim/recon/tools/lidar_overlay.py`, cần PyTorch và ảnh trên máy). Phép chiếu là của loader DriveStudio (`lidar_depth_maps`, đúng hình học khi train). Ghi sau ingest cùng `rig.json` (`drive2sim/ingest/reports.py`; notebook ingest trên Kaggle chạy nó, máy tải về `lidar_check.json` cùng file nhỏ, không có ảnh); cảnh có trước: `d2s scene lidar-check <scene_id>` hoặc nút ở tab Kiểm tra. Trên 3 khung (đầu, giữa, cuối):

- `lidar_overlay/<khung>_<camera>.jpg`: điểm LiDAR tô màu độ sâu (thang của `depth_visualizer`) trên ảnh loader nạp; LiDAR thưa (dưới 40 000 điểm mỗi megapixel) vẽ điểm to ra 1 pixel. Để người xem, **không** phải bước duyệt.
- `lidar_check.json`: `{"version", "scene_id", "frames", "cameras": [{"camera_id", "frames", "points_per_frame", "points_per_megapixel", "median_depth_m", "p95_depth_m"}], "overlays": [{"frame", "camera_id", "file"}]}`.

`validate_scene` đọc hai file này và `rig.json`: `projection.camera_sparse` (cảnh báo, mật độ dưới 2 % camera nhiều điểm nhất), `projection.depth_range` (cảnh báo, độ sâu trung vị ngoài 1–150 m), `projection.camera_tilt` (cảnh báo, `tilt_deg` của camera quá 60 độ), `projection.done` (thông tin); chưa có `lidar_check.json` thì `projection.not_run`. Không bắt được tự động: lệch nhỏ vài pixel, và calib hai camera bị đổi chỗ cho nhau; hai lỗi này chỉ thấy trên ảnh chồng (ARCHITECTURE mục 7.1).

## 4. Approach

### 4.1 File khai báo

`drive2sim/approaches/<approach_id>.yaml`. Mỗi file là một **phương pháp** (OmniRe, PVG...), thuộc một **hướng tiếp cận** ghi ở `kind` (SPEC mục 3); tên `approach` trong định danh, file và API được giữ vì lý do lịch sử. Approach là danh sách stage chạy lần lượt; các khâu thay thế được cho nhau là *mục cấu hình*, quyết định trước khi chạy (`ARCHITECTURE.md` mục 2.5).

```yaml
schema_version: d2s-approach/0.3
approach_id: omnire
name: "OmniRe"
version: 0.1.0
codebase: drivestudio              # drivestudio | external:<tên>
level: L1                          # L1 | L2 | L3 | L4
kind: per_scene                    # per_scene | feed_forward | hybrid | slam (tuỳ chọn, mặc định per_scene)
experimental: false                # true: chưa nghiệm thu, Studio gắn nhãn "thử nghiệm" (tuỳ chọn)
# disabled: "lý do"                # có: approach bị tắt, ẩn và không chạy được (tuỳ chọn)
dynamics: boxes                    # boxes | time | option | static (tuỳ chọn)
requires:
  camera_models: [opencv_pinhole, opencv_fisheye, ftheta]   # nhận được với ít nhất một tổ hợp lựa chọn
  cuboids: required                # required | optional | none
  split_strategies: [every_nth_frame]

groups:                            # nhóm mục cấu hình trên Studio, theo thứ tự hiện (tuỳ chọn)
  core: {label: "Cách dựng"}
  speedup: {label: "Thuật toán phụ trợ", help: "Thuật toán gắn thêm vào quá trình train"}

options:                           # mục cấu hình
  init:
    choices: [init.lidar, init.depth]
    default: auto                  # auto: có LiDAR → init.lidar, không có → init.depth
  renderer:
    choices: [3dgs, 3dgut, 3dgeer]
    default: 3dgs
    camera_models:                 # mô hình camera từng lựa chọn nhận, cùng thứ tự với choices (tuỳ chọn)
      - [opencv_pinhole]
      - [opencv_pinhole, opencv_fisheye, ftheta]
      - [opencv_pinhole, opencv_fisheye, ftheta]
  campose:
    choices: [false, true]
    default: false
    label: "CamPose"               # tên hiển thị trên Studio (tuỳ chọn)
    help: "Cho model tự chỉnh lại vị trí và hướng camera trong lúc train."   # icon (i) cạnh tên mục cấu hình
    labels: ["Tắt", "Bật"]         # tên của từng lựa chọn, cùng thứ tự với choices
    descriptions: ["Dùng nguyên pose của dataset", "Học thêm độ lệch pose cho từng ảnh"]
    group: core
  fastgs:                          # thuật toán phụ trợ: mỗi thuật toán là một mục bật/tắt riêng
    choices: [false, true]
    default: false
    group: speedup

constraints:                       # tổ hợp không hợp lệ
  - when: {renderer: 3dgeer}
    forbid: {campose: true}
    reason: "3DGEER không tối ưu được pose camera"

presets:                           # tổ hợp đặt sẵn; chỉ ghi các mục cấu hình khác giá trị mặc định
  paper: {init: init.lidar}
  no_lidar: {init: init.depth}
  fisheye: {renderer: 3dgeer}

preset_help:                       # mô tả ngắn của preset, hiện trên Studio (tuỳ chọn)
  paper: "Cấu hình gốc của DriveStudio"

stages:                            # chạy lần lượt; ${...} được thay trước khi chạy
  - {stage: prep.select, params: {downscale: 2}}
  - {stage: prep.masks_segformer, params: {dynamic: true}}
  - {stage: prep.smpl}
  - {stage: "${options.init}"}
  - stage: train.drivestudio
    params:
      method: omnire
      renderer: "${options.renderer}"
      campose: "${options.campose}"
      fastgs: "${options.fastgs}"
  - {stage: eval.standard}
  - {stage: export.ply_world}
  - {stage: eval.ply}
```

Ví dụ trên là dạng đích: stage `init.*` chưa có (ARCHITECTURE mục 4.3), nên `drive2sim/approaches/omnire.yaml` hiện chưa có mục `init`; video do `train.py` ghi, chưa có stage `render.videos`.

- Một stage dùng được artifact của bất kỳ stage nào đứng trước. Engine nối theo kiểu artifact: stage cần `points_init` nhận artifact `points_init` gần nhất phía trước.
- `${options.<tên mục>}` được thay bằng lựa chọn cụ thể trước khi chạy. Sau khi thay, danh sách stage là cố định; không có điều kiện, nhánh song song hay vòng lặp lúc đang chạy.
- `groups`, và `label`, `help`, `labels`, `descriptions`, `group` của mục cấu hình, và `preset_help` chỉ dùng để hiển thị (thêm từ `0.2`; file `0.1` vẫn đọc được). Studio hiện các mục cấu hình theo nhóm; giải thích của mục cấu hình, của từng lựa chọn, của preset và lý do một lựa chọn bị khoá nằm trong icon (i), không hiện thành dòng chữ trên trang. Thuật toán phụ trợ (FastGS, và sau này các thuật toán tăng tốc khác) đặt mỗi thuật toán thành một mục cấu hình bật/tắt riêng trong nhóm `speedup`; tổ hợp chưa có file config thì khai báo trong `constraints`. Viết tiếng Việt như `reason` của ràng buộc. Thêm approach hay lựa chọn mới không cần sửa Studio: thiếu các trường này thì Studio hiện tên mục cấu hình và giá trị thô.
- `kind` (tuỳ chọn, thêm sau `0.3` mà không tăng phiên bản; mặc định `per_scene`): loại phương pháp, chỉ để Studio chia nhóm danh sách approach ở trang Chạy mới; engine không đọc. `per_scene`: Per-scene Optimization-based Reconstruction — train riêng cho từng cảnh (OmniRe, PVG, Street Gaussians, DeformableGS, BezierGS); `feed_forward`: Feed-forward Reconstruction — suy ra cảnh bằng một lần chạy model đã học sẵn, không train theo cảnh (Instant NuRec); `hybrid`: Hybrid: Feed-forward and Optimization — khởi tạo Gaussian từ kết quả feed-forward (như Instant NuRec) rồi chạy huấn luyện tối ưu offline để tinh chỉnh thêm (`nurec_hybrid`: Instant NuRec + Refinement bằng gsplat; `nurec_hybrid_full`: Instant NuRec + NuRec của NVIDIA, chưa chạy thật). Approach `nurec` để `refine_iters` mặc định 0 (feed-forward thuần), giữ mục này để run cũ chạy lại được; `slam`: Online Incremental Reconstruction (SLAM-based) — vừa ước lượng pose camera vừa dựng bản đồ tăng dần (MCGS-SLAM). Loại này khác `codebase`: `codebase` nói code chạy ở môi trường nào, `kind` nói method hoạt động ra sao.
- `experimental` (tuỳ chọn, thêm sau `0.3` mà không tăng phiên bản; mặc định `false`): `true` khi approach đã nối vào tool nhưng chưa nghiệm thu, tức chưa có run train và eval đầy đủ chạy xong trên GPU (hiện là XSIM). Studio gắn nhãn "thử nghiệm" ở trang Chạy mới, `d2s approach list` ghi thêm cột. Chỉ để hiển thị; engine không đọc, run vẫn tạo và chạy bình thường. Bỏ trường này khi approach đã nghiệm thu.
- `disabled` (tuỳ chọn, thêm sau `0.3` mà không tăng phiên bản; mặc định không có): lý do approach bị tắt trong tool (hiện là XSIM, từ 28/11/2026). Approach bị tắt: không có trong danh sách (`list_approach_ids` mặc định bỏ; `GET /api/approaches`, `d2s approach list`, Trợ lý); `resolve` từ chối nên `approach check`, `run start` và `POST /api/runs`, `POST /api/approaches/{id}/check` trả lỗi `invalid_request` (mã thoát `2`); `GET /api/approaches/{id}`, `GET /api/approaches/{id}/environment` trả `400`; run đã có không chạy tiếp (`execute_run`, `POST /api/runs/{id}/resume`), không xuất lại (`POST /api/runs/{id}/export`, `d2s export`, kiểm trước khi sửa `run.json`), không đẩy lên Kaggle, Colab (`require_remote_codebase`); môi trường riêng chỉ approach bị tắt dùng (`xsim`) không cài qua `POST /api/environment/install`. Code, file approach và run cũ được giữ: run cũ vẫn xem, tải về được. Bỏ trường này để bật lại.
- `dynamics` (tuỳ chọn, thêm sau `0.3` mà không tăng phiên bản): cách approach dựng vật chuyển động (xe, người), Studio hiện thành nhãn trên thẻ approach ở trang Chạy mới. `boxes`: xe, người là node riêng đi theo box 3D của cảnh (OmniRe, Street Gaussians, BezierGS, XSIM); `time`: Gaussian đổi theo thời gian, không cần box, không tách riêng từng vật (PVG, DeformableGS); `option`: tuỳ một mục cấu hình, mặc định tắt (Instant NuRec, `include_dynamic`); `static`: bản đồ tĩnh (MCGS-SLAM). Chỉ để hiển thị; điều kiện về box vẫn do `requires.cuboids` quyết định, và Studio làm mờ approach có `cuboids: required` khi cảnh không có box (`available.cuboids: none`), cùng quy tắc với kiểm tra lúc tạo run.
- `retired_options` (tuỳ chọn, thêm sau `0.3` mà không tăng phiên bản): mục cấu hình đã gỡ khỏi approach, cùng dạng với `options`. Engine không đọc; Studio dùng nhãn và `default` cũ để hiện cấu hình của run cũ còn ghi mục đó (ẩn khi run dùng giá trị mặc định). Tên không được trùng mục trong `options`. Ví dụ `omnire.yaml` giữ `densify` (MCMC, gỡ 19/11/2026). Ô cấu hình trên Studio luôn hiện `renderer` đầu tiên, kể cả khi là mặc định, trừ khi preset của run đã đặt renderer.
- **Loại camera (track).** Approach không ghi track. Track suy ra từ mô hình camera: `opencv_pinhole`, `ideal_pinhole` là track `pinhole`; `opencv_fisheye`, `ftheta` là track `fisheye`. `requires.camera_models` là mọi mô hình approach nhận với **ít nhất một** tổ hợp lựa chọn. Lựa chọn chỉ nhận một phần thì ghi trong `camera_models` của mục cấu hình đó, mỗi lựa chọn một danh sách, chỉ dùng mô hình có trong `requires.camera_models` (thêm từ `0.3`). Ví dụ OmniRe: 3DGS gốc chỉ vẽ pinhole, 3DGUT và 3DGEER vẽ thêm fisheye, F-theta (`drive2sim/recon/trainers/base.py`, `camera_rasterization_kwargs`). Vậy track của từng preset suy ra từ lựa chọn của preset đó: `paper` chỉ pinhole, `geer` cả hai. API Studio (`GET /api/approaches`) và `d2s approach list`, `show` trả thêm `camera_support`: `{"tracks", "camera_models", "default": {...}, "presets": {tên: {...}}}` (`resolve.camera_support`). File `0.1`, `0.2` có trường `track` vẫn đọc được; trường đó bị bỏ qua.
- Preset chỉ là cách điền nhanh các mục cấu hình. `run.json` ghi tên preset (`approach.preset`) chỉ khi cấu hình cuối đúng bằng preset đó; người dùng chọn preset rồi chỉnh một mục cấu hình khác đi (Studio, hoặc `--preset` kèm `--set` ở CLI) thì `preset` là `null`. Studio làm mờ lựa chọn vi phạm ràng buộc với các mục cấu hình đang chọn, kèm mục cấu hình cần đổi và `reason`.
- Tham số cuối cùng của một stage được gộp theo thứ tự: mặc định của stage → `params` trong file → preset → lựa chọn của người dùng (Studio hoặc `--set` của CLI).
- `codebase`: `drivestudio` là trainer DriveStudio trong `drive2sim/recon/`, chạy trong môi trường chính. `external:<tên>` là codebase ngoài, môi trường riêng (mục 9). Thư viện `gsplat-geer` cung cấp renderer cho DriveStudio, không phải một codebase của approach.
- `train.drivestudio` chọn **một file config có sẵn** trong `drive2sim/configs/methods/` theo năm tham số `method`, `renderer`, `campose`, `fastgs`, `fastergs` (bảng `CONFIG_FILES` trong `drive2sim/stages/train/drivestudio.py`), không tự sửa tham số train. Ví dụ `streetgs` + `3dgeer` + `fastgs: true` dùng `streetgs_geer_fastgs.yaml`. Tham số `schedule` (`default` hoặc `long`, 04/12/2026) chọn lịch train dài 81.000 bước (`omnire_geer_fastgs_long.yaml`, bảng `LONG_SCHEDULE_FILES`), chỉ cho OmniRe, 3dgeer, FastGS. Tham số `trainer.fastgs.prune_opacity_exclude` (mặc định `[]`) loại lớp Gaussian khỏi luật prune theo opacity của FastGS. Tổ hợp chưa có file config bị từ chối khi kiểm tra tham số, và file approach khai báo `constraints` để Studio, CLI khoá sẵn các tổ hợp đó.

### 4.2 Điều kiện chạy

Engine kiểm tra trước khi chạy. Approach hoặc một lựa chọn bị khoá, kèm lý do, khi:
- lựa chọn cần LiDAR (ví dụ `init.lidar`) mà `available.lidar` là `false`;
- `cuboids: required` mà `available.cuboids` là `none`;
- mô hình camera trong split không nằm trong `requires.camera_models`, và danh sách stage không có `prep.undistort`;
- lựa chọn đang chọn có `camera_models` không chứa mô hình của một camera trong split, và danh sách stage không có `prep.undistort` (ví dụ renderer `3dgs` trên cảnh camera `ftheta`); lựa chọn đó bị khoá và `auto` bỏ qua nó;
- `strategy` của split không nằm trong `split_strategies`;
- tổ hợp lựa chọn vi phạm một mục trong `constraints`.

Studio và CLI dùng chung bước kiểm tra này (`drive2sim/engine/resolve.py`). Quy tắc chi tiết:
- Giá trị của mục cấu hình gộp theo thứ tự: `default` → preset → lựa chọn của người dùng. Mục còn `auto` lấy lựa chọn **đầu tiên** trong `choices` không bị khoá vì dữ liệu, nên thứ tự `choices` là thứ tự ưu tiên.
- Stage có `uses_lidar: true` nghĩa là **cần** LiDAR; lựa chọn là stage đó bị khoá khi `available.lidar` là `false`, và stage cố định (không do mục cấu hình chọn) cần LiDAR thì cả approach bị khoá trên cảnh không có LiDAR. `train.drivestudio` có `uses_lidar: true` vì mọi config OmniRe, Street GS hiện có khởi tạo Gaussian từ LiDAR (nền từ `model.Background.init.from_lidar`, xe và người từ điểm LiDAR trong box). Hỗ trợ cảnh không có LiDAR sẽ là approach hoặc preset riêng (SPEC mục 5).
- Ngoài LiDAR và camera, stage có thể tự khai báo điều kiện riêng bằng `Stage.unavailable_reason(manifest, split=None)` (trả lý do hoặc `None`): lựa chọn là stage đó bị khoá kèm lý do và `auto` bỏ qua nó; stage cố định không thoả thì cả approach bị khoá. Ví dụ `prep.smpl_release` chỉ chạy với cảnh có trong bản SMPL DriveStudio phát hành; mục `smpl` của OmniRe (`choices: [prep.smpl_release, prep.smpl, none]`, `default: auto`) nhờ đó lấy bản phát hành khi có, không thì tự tính.
- Một ràng buộc bị vi phạm khi mọi cặp trong `when` và mọi cặp trong `forbid` đều khớp với lựa chọn. So sánh cả kiểu: `1` không khớp `true`.
- Mô hình `ideal_pinhole` trong manifest được coi là `opencv_pinhole` khi so với `camera_models`.
- Engine gom **mọi** lý do bị khoá rồi báo một lần (mã lỗi `blocked`, mã thoát `3`). Preset, mục cấu hình, giá trị hay tham số stage không tồn tại, stage chưa đăng ký, hoặc một đầu vào artifact không có stage nào phía trước tạo ra, là lỗi yêu cầu (`invalid_request`, mã thoát `2`).
- Studio lấy danh sách lựa chọn bị khoá theo từng mục cấu hình để làm mờ, kèm lý do, trước khi người dùng bấm chạy.

### 4.3 Khai báo dùng LiDAR

Mỗi stage khai báo `uses_lidar`. Engine ghi danh sách stage dùng LiDAR vào `run.json`; Studio đọc để hiện "LiDAR dùng ở khâu nào".

## 5. Stage, artifact và cache

### 5.1 Interface của stage

```python
class Stage(ABC):                      # lớp gốc; lớp con khai báo thuộc tính và cài run
    stage_id: str                      # "<nhóm>.<tên>", ví dụ "init.depth" (mục 10.2)
    version: str                       # tăng khi đổi hành vi
    cacheable: bool                    # True: kết quả vào cache/ dùng chung; False: vào thư mục run
    uses_lidar: bool
    inputs: dict[str, str]             # tên đầu vào → loại artifact, hoặc "scene" / "split"
    optional_inputs: frozenset[str]    # tên trong inputs có thể thiếu (mặc định rỗng)
    outputs: dict[str, str]            # tên đầu ra → loại artifact
    keep_outputs: bool                 # mặc định False; True: chạy lại không xoá kết quả cũ (render.novel)
    affects_run_status: bool           # mặc định True; False: lỗi/huỷ không đổi run đã xong thành failed/cancelled
    Params: type[pydantic.BaseModel]

    def run(self, ctx: StageContext, inputs: dict[str, Path], params: BaseModel) -> dict[str, Path]:
        """Ghi đầu ra vào ctx.output_dir và trả về đường dẫn của từng đầu ra."""

class StageContext(Protocol):
    run_id: str
    output_dir: Path
    scene: Scene                       # thư mục dữ liệu chuẩn + manifest
    split: Split
    workdir: Path                      # thư mục làm việc (data/, cache/, runs/)
    def progress(self, fraction: float, message: str = "") -> None: ...
    def log_metric(self, name: str, value: float, step: int) -> None: ...
    def report_peak_vram(self, megabytes: int) -> None: ...  # stage chạy GPU ở tiến trình con báo VRAM đỉnh; engine ghi giá trị lớn hơn vào run.json
```

Stage đăng ký bằng `@register_stage("<stage_id>")`. Engine lo cache, file `done`, thư mục `.partial` và `artifact.json`; stage chỉ ghi file vào `output_dir`.

- `scene.root` có thể là thư mục cảnh ảo của run (`<workdir>/.runtime/<run_id>/scene_view/000`, khi run có bản chụp mask), nên stage cần thư mục làm việc thì đọc `ctx.workdir`, không suy ra từ `scene.root`.
- `inputs` của `run` chỉ chứa artifact: tên đầu vào → thư mục của artifact. Cảnh và split đọc từ `ctx`. Khai báo `"scene"` hoặc `"split"` trong `inputs` của lớp nghĩa là kết quả phụ thuộc cảnh hoặc split, nên `scene_id` hoặc `split_id` vào khoá cache.
- Decorator kiểm tra khai báo ngay lúc import và từ chối: tên lớp sai mẫu `<Nhóm><Tên>Stage`; `version` sai dạng `MAJOR.MINOR.PATCH`; `cacheable` khác quy tắc của nhóm (`true` với `prep`, `init`; `false` với nhóm khác, mục 5.2); loại artifact không có trong bảng mục 5.4; không có **đúng một** đầu ra (thư mục kết quả của stage là một artifact, `artifact.json` có một `artifact_type`); `Params` không phải lớp Pydantic; `stage_id` đã được lớp khác đăng ký.
- Cài trong `drive2sim/engine/stage.py` (interface) và `drive2sim/engine/registry.py` (đăng ký, nạp mọi stage trong `drive2sim/stages/`).
- `keep_outputs` (chỉ cho stage không cache): `reset_stage` (chạy lại một stage, `d2s export`, `d2s render`) chỉ xoá `done` và đặt lại thời gian, VRAM, không xoá thư mục stage, để stage ghi lần chạy mới vào thư mục con riêng mà các lần trước còn nguyên. `insert_stage` (model của run đổi) vẫn xoá cả thư mục. Hiện chỉ `render.novel` dùng.
- `affects_run_status` (mặc định `True`): đặt `False` cho stage phụ chạy trên run đã train xong (hiện chỉ `render.novel`). Khi stage này lỗi hoặc bị huỷ, bản thân stage vẫn ghi `status` (`failed` / `cancelled`) và `error`, nhưng trạng thái của cả run được tính lại từ các stage còn lại (mục 6.2).
- `optional_inputs`: đầu vào artifact có thể thiếu. Nếu không stage nào phía trước tạo ra loại artifact đó, engine bỏ qua thay vì báo lỗi, và `inputs` của `run` không có tên đó. Ví dụ `train.drivestudio` nhận `masks` và `smpl` khi approach có `prep.masks_segformer`, `prep.smpl`; thiếu thì tắt `load_sky_mask`, `load_smpl` của DriveStudio.

### 5.2 Nơi ghi kết quả

| Loại stage | Nơi ghi | Dùng lại khi |
|---|---|---|
| `cacheable: true` (`prep.*`, `init.*`) | `cache/<scene_id>/<stage_id>@<version>-<hash8>/` | Đã có thư mục cùng tên |
| `cacheable: false` (`train.*`, `eval.*`, `render.*`, `export.*`) | `runs/.../<run_id>/d2s/stages/<stage_id>/` | Có file `done` trong thư mục đó |

`<hash8>` là 8 ký tự hex đầu của sha256 trên JSON chuẩn hoá của {tham số đã gộp, khoá cache của các artifact đầu vào}. Không băm nội dung dữ liệu: dữ liệu chuẩn sau ingest không đổi, `scene_id` cùng `source.converter_version` trong manifest là đủ để nhận diện. Thư mục đang ghi mang hậu tố `.partial`, chỉ đổi tên khi ghi xong.

Stage `init.depth` khai báo `split_content_key: true`: khoá đầu vào split chứa SHA-256 của
nội dung split, gồm camera và các cặp train/test. Xoá rồi tạo lại cùng `split_id` với nội dung
khác phải tạo cache depth mới; không dùng cache theo tên split của bản cũ.

Gói job Kaggle/Colab có stage `init.depth` phải được cài worker qua `envs/install_depth.sh`
trước khi chạy run. Kaggle dùng thư mục mặc định của worker; Colab đặt `D2S_DEPTH_DIR` dưới
thư mục gốc của phiên, giữ venv và dấu băm script để dùng lại giữa các job trong cùng phiên.

Riêng `train.*`: chạy tiếp bằng `checkpoint_resume.pth` (model, optimizer, grad scaler) trong thư mục run, truyền qua `--resume_from`; file `done` chỉ ghi khi train xong. Checkpoint phải chứa mọi tensor mà train còn đọc: `SMPLNodes` lưu thêm `nn_ind` (và `on_mesh_x` khi bật `constrain_xyz_offset`), checkpoint cũ thiếu thì dựng lại lúc nạp. Node Gaussian bị xoá lúc khởi tạo vì không có điểm (ví dụ `SMPLNodes` ở cảnh không có người) thì checkpoint không có; khi chạy tiếp node đó cũng bị xoá khỏi trainer như lúc khởi tạo. Chạy tiếp một checkpoint đã ở bước cuối thì vòng train rỗng và đi thẳng tới đánh giá. `tests/drive2sim/recon/models/test_resume_state.py` kiểm mọi loại node giữ đủ tensor sau khi nạp lại.

### 5.3 `artifact.json`

```json
{
  "schema_version": "d2s-artifact/0.2",
  "artifact_type": "masks",
  "cache_key": "nuscenes_scene-0061/prep.masks_segformer@0.1.0-4f1c9a0e",
  "producer": {"stage_id": "prep.masks_segformer", "version": "0.1.0", "code_commit": "286ad9b"},
  "params": {"dynamic": true},
  "inputs": ["scene:nuscenes_scene-0061"],
  "created_utc": "2026-11-12T08:10:00Z",
  "files": ["sky_masks"],
  "meta": {"model": "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"},
  "duration_s": 810.4
}
```

- `duration_s`: thời gian stage chạy để tạo ra kết quả này. Run sau dùng lại kết quả từ cache chép số này vào `stages[].reused_duration_s` của `run.json` (mục 6.2), để tính tổng thời gian dựng cảnh. Thêm từ `0.2`; cache tạo trước đó không có trường này.

### 5.4 Loại artifact

| `artifact_type` | Nội dung |
|---|---|
| `scene_subset` | Kết quả của `prep.select`: danh sách camera, đoạn khung, độ phân giải đã chọn |
| `masks` | Thư mục có `sky_masks/<khung>_<camera>.png` và (khi `dynamic` bật) `fine_dynamic_masks/{all,human,vehicle}/<khung>_<camera>.png`, đúng tên DriveStudio. Do `prep.masks_segformer` ghi |
| `instances` | Thư mục có `instances/{instances_info.json, frame_instances.json}` và `dynamic_masks/` (cả camera `ftheta`), lưu trong `cache/` để giữ song song với nhãn gốc trong `data/<scene_id>/`. Do `prep.autolabel` (G3) ghi |
| `road` | Thư mục lớp đường `road/` (hình học mặt đường, tim làn, mép/vạch làn, `provenance.json`), lưu trong `cache/` tách khỏi pipeline train, dùng cho `map.xodr` (CARLA) và hiển thị BEV. Do `prep.road` (G4) ghi |
| `smpl` | Thư mục có `humanpose/smpl.pkl` (định dạng của `drive2sim/recon/preprocess/smpl/run.py`) cùng file trung gian trong `humanpose/temp/`, `humanpose/postprocess/`. Do `prep.smpl` ghi |
| `observations` | Gói quan sát `d2s-observations` v1 do `prep.observations` xuất từ `DrivingDataset` dựng đúng như `train.drivestudio` (cùng method config, config dataset, tham số dòng lệnh). `observations.json`: định dạng, split và `split_key`, `camera_indices`, `frames` (khung cảnh), `source_frames`, `timestamps_us`, `loader_test_frames`, mô tả camera (mô hình `pinhole`/`fisheye`, kích thước đã nạp, `fx, fy, cx, cy`, hệ số méo), `lidar_frames`, cờ `instances`, `smpl`, `data_config`. `images/<khung>_<camera>.png`: RGB 8 bit như loader giữ (hard link tới ảnh cảnh khi pixel trùng). `masks/train_<camera>.png`: pixel được giám sát (`egocar_masks` của loader); `masks/eval_<camera>.png`: pixel được chấm (`valid_masks`), không có thì chấm cả ảnh. `sky/`, `cameras.npz` (camera → world từng khung), `lidar/<khung>.npz` (điểm, gốc tia world, pose cảm biến), `instances.npz` (pose world, kích thước, khung thấy, loại node), `smpl.npz` (ma trận quay khớp). Gói không chứa mô hình SMPL: khi `smpl` bật, stage `train.xsim`, `eval.xsim` chuyển `SMPL_NEUTRAL.pkl` thành `<D2S_XSIM_DIR>/smpl/SMPL_NEUTRAL.pth` bằng `recon/tools/convert_smpl.py` và đặt `SMPL_PATH` cho worker. Pose ở hệ world của loader (pose xe ở khung đầu). |
| `ncore_clip` | Clip NCore V4 của đoạn khung trong split (Instant NuRec đọc): file `<sequence_id>.json` và các store `.itar` do converter ghi, cùng `clip.json` (`clip`, `frame_ids` của clip, `scene_frame_ids`, `scene_frames`, `sensors` (`camera_id` → tên sensor NCore), `fisheye_model`, `lidar`). Do `prep.ncore` ghi |
| `mcgs_input` | Đầu vào của MCGS-SLAM (`train.mcgs` đọc): `images/<camera_id>/<khung:06d>.<đuôi>` (symlink tới ảnh của cảnh, hoặc bản chép nếu không tạo được; mọi thư mục cùng danh sách khung, không có khung test khi `held_out`), `calib.yml` (`intrinsic`, `camera`, `baseline`, `T_cami_cam0`, `timescale`; bảy số SE3 `tx ty tz qx qy qz qw` biến điểm từ hệ camera tham chiếu sang hệ camera đó, theo trục camera OpenCV), `mcgs_prep.json` (`layout` thứ tự thư mục, một camera có thể lặp hai lần; `cameras`; `reference_camera`; `frames`; `dropped_frames` là khung thiếu ảnh ở một camera nên bỏ ở mọi thư mục; `held_out`). Do `prep.mcgs` ghi |
| `depth_prior` | Depth metric theo camera và khung, mỗi ảnh một file `.npy` `float32`, mét; kèm tên model trong `artifact.json` |
| `points_init` | `points_init.npz`: `points` `float32[M,3]` trong hệ `world`, `colors` `uint8[M,3]`, `track_ids` (tuỳ chọn) |
| `model` | Thư mục log của codebase; với DriveStudio có `checkpoint_final.pth`, `config.yaml`, `metrics/`, `videos/`, `train_stats.json`, `cameras.json` (mục 6.1). Codebase khác cung cấp kết quả qua định dạng chung của các stage sau |
| `eval_report` | Thư mục chứa `summary.json` (mục 6.3) và metric gốc của codebase; `eval.ply` cũng ghi `ply_gap.json` (mục 6.5) vào thư mục của nó với loại này, vì chưa stage nào đọc nó như đầu vào |
| `videos` | Video MP4 H.264 |
| `export_ply` | PLY 3DGS trong hệ `world` |
| `preview` | Gói xem trước cho Spark (mục 7) |

## 6. Run

### 6.1 Cấu trúc

Mỗi stage chỉ ghi vào thư mục của nó (mục 5.1). Thư mục log của DriveStudio vì vậy là thư mục của stage `train.drivestudio`: stage đặt `output_root`, `project`, `run_name` của `train.py` sao cho `os.path.join(output_root, project, run_name)` trùng thư mục đó.

```
runs/<scene_id>/<approach_id>/<run_id>/
└── d2s/
    ├── run.json
    ├── env.json
    ├── log.txt                          # log của engine, traceback của stage lỗi
    ├── pid                              # pid của tiến trình đang chạy run; xoá khi xong
    ├── cancel                           # có file này là có yêu cầu huỷ; engine xoá khi đã huỷ
    ├── kaggle.json                      # run chạy trên Kaggle: notebook, lần đẩy, dataset, commit (mục 9.2)
    ├── colab.json                       # run chạy trên Colab: phiên, job, lần đẩy, commit (mục 9.3)
    └── stages/
        ├── train.drivestudio/           # thư mục log của DriveStudio
        │   ├── scene_view/000/          # cảnh ảo bằng symlink: thư mục cảnh + mask, SMPL từ cache
        │   ├── config.yaml              # config đầy đủ sau khi gộp
        │   ├── metrics.json             # metric trong lúc train
        │   ├── metrics/images_test_*.json
        │   ├── videos/ images/ configs_bk/ backup/
        │   ├── checkpoint_<bước>.pth     # chỉ model, sau mỗi lần lưu; train.py xoá khi train xong (từ 21/11/2026), trừ khi tham số keep_step_checkpoints
        │   ├── metrics_steps/test_<bước>.json  # đo test giữa chừng (từ 21/11/2026, tham số eval_at; mặc định nửa số bước): psnr, ssim, lpips, per_camera (chỉ số camera như metrics/), num_gaussians, train_time_s
        │   ├── checkpoint_resume.pth    # model + optimizer + grad scaler; xoá khi train xong
        │   ├── checkpoint_final.pth
        │   ├── train_stats.json         # thời gian train thực, VRAM, số Gaussian, iteration; ghi cùng mỗi checkpoint
        │   ├── cameras.json             # pose và nội tham số camera gốc theo khung (mục 7)
        │   ├── log.txt                  # stdout và stderr của train.py
        │   ├── artifact.json
        │   └── done
        ├── eval.standard/               # summary.json, frames.jsonl, artifact.json, done
        ├── export.ply_world/            # scene.ply, scene.json, cameras.json, artifact.json, done
        ├── render.novel/<render_id>/    # mỗi lần render quỹ đạo mới (L2): novel.mp4, trajectory.json, novel.json, log.txt, novel_fixer.mp4 (khi fixer: true; fixer_frames/ chỉ có lúc đang chạy); xoá lần render thì xoá cả log.txt; render chính lỗi/huỷ thì chép log sang render.novel/failed-<render_id>.log rồi xoá thư mục dở; hậu xử lý lỗi/huỷ sau khi render chính xong thì giữ thư mục và video nguồn
        └── eval.ply/                    # ply_gap.json, background/scene.ply, artifact.json, done
```

Gốc thư mục run chỉ có `d2s/`, nên file của tool không trùng tên với file của codebase.

**Video trong `train.drivestudio/videos/`.** `train.py` gọi `do_evaluation` (`drive2sim/recon/tools/eval.py`) sau khi train xong; hầu hết video do model render ra, chỉ file đuôi `_gt_rgbs` là ảnh camera thật. Tên file có số bước, ví dụ `full_set_30000_rgbs.mp4`.

| Video | Camera đặt ở đâu | Là gì |
|---|---|---|
| `full_set_*` | Đúng vị trí camera thật, **mọi khung** (cả khung train lẫn khung test) | Model render lại toàn bộ đoạn lái xe |
| `test_set_*` | Đúng vị trí camera thật, **chỉ các khung test**: cứ 10 khung giữ lại 1 (`test_image_stride: 10`), model không được học các khung này | Đây là phần đo chất lượng thật: PSNR, SSIM, LPIPS tính trên các khung này |
| `novel/front_center_interp.mp4` | **Đường đi mới**: lấy 5 vị trí của camera trước (cách đều theo thời gian) rồi nối thành đường cong mượt, 24 khung/giây | Góc nhìn camera chưa từng chụp; **không có ảnh thật** để so |

| Đuôi | Nội dung |
|---|---|
| `_gt_rgbs` | **Ảnh camera thật** (ground truth), đã hạ cỡ như lúc train (nuScenes: 800×450) |
| `_rgbs` | Ảnh model render đầy đủ (nền, xe, người, trời ghép lại) |
| `_Background_rgbs` | Chỉ phần nền |
| `_RigidNodes_rgbs` | Chỉ xe |
| `_SMPLNodes_rgbs` | Chỉ người |
| `_DeformableNodes_rgbs` | Chỉ vật biến dạng |
| `_Dynamic_rgbs` | Mọi vật chuyển động (xe, người, vật biến dạng) |
| `_rgb_error_maps` | Sai khác giữa ảnh render (8 bit) và ảnh thật: trung bình trị tuyệt đối trên ba kênh màu, thang màu `inferno` **cố định** từ 0 tới `ERROR_MAP_MAX` = 0,25 (64/255) cho mọi khung, camera và run; điểm ảnh không tính metric (`valid_masks`: rìa mắt cá, thân xe) tô xám 0,35. Từ 20/11/2026; DriveStudio chuẩn hoá mỗi khung theo min, max riêng nên không so được giữa các khung |
| `_depths` | Độ sâu model vẽ ra, thang `turbo` theo log từ 4 tới 120 m (`depth_visualizer`), cố định cho mọi khung. Từ 20/11/2026; renderer 3DGUT, 3DGEER chỉ vẽ độ sâu khi train có depth loss |

**`<bộ>_<bước>_layout.json`** (từ 20/11/2026, `write_video_layout` trong `drive2sim/recon/rendering/videos.py`) nằm cạnh video của mỗi bộ: `width`, `height` (khung ghép, pixel), `fps`, `cameras` (`[{"name", "x", "y", "width", "height"}]`: khung của từng camera trong khung ghép, tìm bằng cách cho hàm ghép của dataset ghép ảnh dò, nên đúng với mọi bố cục, kể cả bố cục đổi cỡ ảnh như KITTI-360), `error_map` (`max`, `cmap`, `invalid_grey`) và `depth` (`min_m`, `max_m`, `curve`, `cmap`) để vẽ chú thích. Video MP4 bị imageio đổi cỡ cho chia hết 16 (ví dụ khung ghép 2399×449 thành video 2400×464), nên người đọc cắt camera theo **tỉ lệ** của khung ghép, không theo pixel của video. Run train trước đó tạo bù bằng `python -m drive2sim.scripts.video_layouts [<run_id> ...]` (đọc `cameras.json`, `config.yaml`); fps của bộ test là `TEST_VIDEO_FPS` = 2 (`recon/tools/eval.py`), bộ full là `render.fps`.

- **`full_set` trông đẹp hơn thực tế.** Khoảng 90 % khung trong đó model đã thấy lúc train, nên gần như "học thuộc".
- **Muốn biết model tốt đến đâu, xem `test_set`.** Đặt `test_set_..._rgbs` cạnh `test_set_..._gt_rgbs` để so cùng khung.
- **`novel` cho thấy chất lượng khi đi lệch khỏi đường xe đã chạy.** Đó là thứ cần cho mô phỏng, nhưng không đo được bằng số vì không có ảnh thật.
- Danh sách video theo `render_keys` trong `train.py`; đánh giá cuối luôn thêm `rgb_error_maps` và `depths` (từ 20/11/2026); bật `render.vis_lidar`, `render.vis_sky`, `render.vis_error` trong config thì có thêm `lidar_on_images`, `rgb_sky_blend`/`rgb_sky`, `rgb_error_maps`. Đường đi `novel` theo `render.render_novel.traj_types` (`front_center_interp`, `s_curve`, `three_key_poses`, `drive2sim/recon/utils/camera.py`).

Huỷ run (`d2s run cancel`, `POST /api/runs/{run_id}/cancel`) chỉ ghi file `cancel`, nên huỷ được từ tiến trình khác. Engine kiểm tra file này trước mỗi stage; stage đang chạy một tiến trình con thì kiểm tra mỗi giây, gửi SIGTERM cho cả nhóm tiến trình, chờ 10 giây rồi SIGKILL. Stage bị huỷ có trạng thái `cancelled` và chạy tiếp được bằng `run resume`. Run có trạng thái `running` mà không có tiến trình nào giữ `pid` (máy tắt giữa chừng) thì lệnh huỷ đổi ngay sang `cancelled`.

### 6.2 `d2s/run.json`

```json
{
  "schema_version": "d2s-run/0.4",
  "run_id": "20261112-081000-omnire-a1b2",
  "scene_id": "nuscenes_scene-0061",
  "split_id": "every8_allcams",
  "approach": {"approach_id": "omnire", "version": "0.1.0", "preset": "no_lidar", "quick": false,
               "options": {"init": "init.depth", "renderer": "3dgs", "campose": false, "fastgs": false}},
  "level": "L1",
  "executor": "kaggle",
  "status": "failed",
  "created_utc": "2026-11-12T08:10:00Z",
  "lidar_usage": [],
  "stages": [
    {"stage_id": "prep.masks_segformer", "status": "succeeded", "cache_hit": true,
     "cache_key": "nuscenes_scene-0061/prep.masks_segformer@0.1.0-4f1c9a0e", "duration_s": 0, "peak_vram_mb": 0,
     "params": {"dynamic": true}},
    {"stage_id": "train.drivestudio", "status": "failed", "cache_hit": false, "cache_key": null,
     "duration_s": 4380, "peak_vram_mb": 7400,
     "params": {"method": "omnire", "renderer": "3dgs", "campose": false, "fastgs": false},
     "error": {"code": "stage_failed", "message": "stage train.drivestudio lỗi: RuntimeError: CUDA out of memory",
               "details": {"log": "d2s/log.txt"}}}
  ]
}
```

- `status` lấy một trong: `pending`, `running`, `succeeded`, `failed`, `cancelled`. Quy tắc tính khi một stage dừng vì lỗi hoặc huỷ: với stage thường (`affects_run_status = True`), cả run chuyển sang `failed`/`cancelled`; với stage phụ (`affects_run_status = False`, ví dụ `render.novel`), stage đó vẫn ghi `failed`/`cancelled` và `error`, còn `status` của run được tính lại từ các stage còn lại — mọi stage khác đều `succeeded` thì run giữ `succeeded` (và sự kiện `status`/`done` phát trạng thái này), không thì giữ `failed`/`cancelled`.
- `approach.options` ghi lựa chọn đã quyết định cho mọi mục cấu hình, kể cả mục để `auto`. Studio lọc và so sánh run theo trường này.
- `stages[].params` ghi tham số đã gộp và đã điền mặc định của từng stage. `d2s run resume` chạy tiếp theo đúng các tham số này, không đọc lại file approach (file có thể đã bị sửa).
- `stages[].error` chỉ có khi stage `failed`, cùng hình dạng lỗi với API (mục 11.3). Traceback đầy đủ nằm trong `d2s/log.txt`.
- `duration_s` là thời gian máy thực sự chạy stage trong run này. Stage bị ngắt (huỷ, lỗi, hết phiên Kaggle) rồi chạy tiếp thì **cộng dồn** thời gian mọi lần chạy; `peak_vram_mb` lấy lớn nhất qua các lần. Stage đã `succeeded` từ lần trước giữ nguyên số đo cũ.
- Stage dùng lại kết quả cũ (cache hoặc file `done`) có `duration_s` và `peak_vram_mb` bằng 0. Khi dùng lại từ cache, `reused_duration_s` ghi thời gian của lần chạy gốc (đọc từ `artifact.json`, mục 5.3), để tổng thời gian dựng cảnh không phụ thuộc run nào chạy trước.
- `lidar_usage` liệt kê stage **dùng LiDAR để train** (`Stage.lidar_used(params)`), không phải stage chỉ nạp LiDAR. `train.drivestudio` với tham số `lidar=false` (ô A-0 của benchmark, mục 6.5; chỉ `pvg`, `deformablegs`) không có trong danh sách: nền khởi tạo từ điểm ngẫu nhiên, không có loss depth so với LiDAR, vùng cảnh (aabb) tính từ vị trí camera. LiDAR vẫn được nạp để đo depth lúc đánh giá nên cảnh phải có LiDAR (cảnh không LiDAR vẫn bị khoá). Đặt bằng `--set train.drivestudio.lidar=false`.
- `peak_vram_mb` do engine đo chỉ thấy bộ nhớ GPU của tiến trình engine, nên bằng 0 với stage chạy một tiến trình con (`prep.*`, `train.drivestudio`, `export.ply_world`). VRAM của train lấy từ `train_stats.json` qua `summary.json` (mục 6.3).
- `approach.quick` là `true` với run chạy thử nhanh (`--quick`): mọi stage có tham số `num_iters` train 3000 iteration, trừ khi người dùng tự đặt `num_iters` bằng `--set`. Run này để kiểm tra approach chạy hết từ đầu tới cuối; metric không so được với run đủ iteration, nên Studio gắn nhãn "thử nhanh" và không đưa run này vào bảng so sánh.
- Thay đổi từ `0.1`: thêm `created_utc`, `stages[].params`, `stages[].error`. Thay đổi từ `0.2`: thêm `approach.quick`, `stages[].reused_duration_s`; `duration_s` cộng dồn khi chạy tiếp. File `0.1`, `0.2` vẫn đọc được.
- `executor` là `local`, `kaggle` hoặc `colab` (cả trong `env.json`). Giá trị `colab` thêm sau mà không tăng phiên bản schema, vì file cũ vẫn đọc được như trước; chỉ bản tool trước đó không đọc được run Colab.

### 6.3 `summary.json`

Đánh giá tại các mốc trung gian (`metrics_steps/test_<step>.json`) chỉ giữ số đo: `render_images(retain_images=False)` giải phóng buffer ảnh từng frame. Giá trị và định dạng metric không đổi; đánh giá cuối vẫn xuất ảnh/video theo đường hiện có.

Tóm tắt metric theo protocol của SPEC mục 9, do stage đánh giá ghi vào `d2s/stages/<eval.stage>/summary.json`. Studio và report lấy stage `eval.*` thành công cuối cùng theo thứ tự pipeline trong `run.json`. Stage đang chạy lại chưa được dùng, kể cả khi còn file từ lần chạy trước. Run cũ thiếu danh sách stage dùng vị trí của `eval.standard`.

```json
{
  "schema_version": "d2s-summary/0.8",
  "protocol": {"version": "0.5", "image_dtype": "uint8", "resolution": "downscale_when_loading=[2, 2, 2], downscale=1",
               "lpips": {"net": "alex", "package": "torchmetrics", "package_version": "0.10.3"}},
  "split_id": "every8_allcams",
  "overall": {"psnr": 27.1, "ssim": 0.83, "lpips": 0.21,
              "human_psnr": 23.4, "vehicle_psnr": 24.0, "dynamic_psnr": 23.6, "occupied_psnr": 26.2},
  "per_camera": {"CAM_FRONT": {"psnr": 28.0, "ssim": 0.85, "lpips": 0.19}},
  "train_time_s": 4105,
  "peak_vram_mb": 7400,
  "num_gaussians": 1280000,
  "num_iters": 30000,
  "render_fps": 38.6,
  "render_resolution": "800x450",
  "speedups": ["fastgs", "fastergs.fused_adam", "fastergs.fused_ssim"],
  "depth": {"abs_rel": 0.12, "rmse": 3.4, "delta_1_25": 0.93},
  "shifted": {"cameras": ["image_01"], "num_images": 24, "psnr": 21.4, "ssim": 0.71, "lpips": 0.31,
              "psnr_cc": 23.1, "lpips_cc": 0.27}
}
```

Các con số trong ví dụ chỉ minh hoạ định dạng. Metric vùng người, vùng xe chỉ có khi cảnh có box.

- `shifted` (từ `d2s-summary/0.7`, protocol `0.5`): metric trên camera chỉ test của split (`Split.test_only_cameras`, mục 3.1), yêu cầu R2 của benchmark; để trống khi split không có camera chỉ test. `cameras` là `camera_id` của các camera đó, `num_images` số ảnh test đã đo; `psnr`, `ssim`, `lpips` là trung bình theo ảnh cùng cách đo như `overall`; `psnr_cc`, `lpips_cc` đo sau khi khớp cho **mỗi ảnh** một phép affine màu 3×4 (bình phương tối thiểu trên điểm hợp lệ, `drive2sim/recon/rendering/color_match.py`) giữa render và ảnh thật, vì camera chưa train không có ma trận chỉnh màu học được; ảnh có phép khớp suy biến (gần như một màu, dưới 100 điểm hợp lệ) bị bỏ khỏi trung bình sau chỉnh màu. Bản sau chỉnh màu là số để phân xử hoà (mục 6.5).
- `coverage` (từ `d2s-summary/0.8`, số trong [0, 1]): tỉ lệ điểm ảnh được chấm, trung bình trên mọi view test. Chỉ `eval.ncore` và `eval.mcgs` điền: `ncore_eval_render.py` chỉ chấm điểm ảnh ngoài mask thân xe và có `alpha > 0,9`, nên PSNR của hai stage này đo trên phần ảnh nhỏ hơn và cao hơn thực tế khi bản đồ chưa phủ hết; người đọc cần `coverage` để biết số đo trên bao nhiêu phần ảnh. `eval.standard` đo trên mọi điểm hợp lệ nên để trống. View không có điểm hợp lệ nào không có PSNR: `ncore_eval_render.py` ghi `null` (không ghi `NaN`) trong `per_view.json`, `frames.jsonl` bỏ view đó khỏi trung bình, và camera mà mọi view như vậy không có trong `per_camera`.
- Khi split có camera chỉ test, `overall.psnr`, `ssim`, `lpips` chỉ tính trên các ảnh test của **camera đã train** (R1), lấy từ `frames.jsonl`; các metric vùng (`human_psnr`, `vehicle_psnr`, `dynamic_psnr`, `occupied_psnr`) và `per_camera` giữ số của DriveStudio, gồm cả camera chỉ test. Split không có camera chỉ test thì `overall` y như protocol `0.4`. Thiếu `frames.jsonl` mà split có camera chỉ test là lỗi.
- Protocol `0.5` chỉ thêm `shifted` và ba khoá của `frames.jsonl` (`psnr_cc`, `lpips_cc`, `psnr_static`, bên dưới); cách tính PSNR, SSIM, LPIPS trên camera đã train không đổi so với `0.4`, nên số hai protocol so được với nhau. `eval.standard` coi file `frames.jsonl` không có `psnr_cc` là do code đo cũ và đo lại từ checkpoint nếu còn.

- `depth` (từ `d2s-summary/0.6`, protocol `0.4`): độ sâu render so với độ sâu LiDAR trên ảnh test, yêu cầu R4 của benchmark. Chỉ đo ở điểm ảnh có tia LiDAR trúng (`lidar_depth_map` của loader, cùng đại lượng với loss depth), hợp lệ và có độ sâu render dương; ảnh có dưới 50 điểm như vậy bị bỏ; mỗi ảnh có trọng số bằng nhau. `abs_rel` = trung bình `|pred − lidar| / lidar`, `rmse` tính bằng mét, `delta_1_25` = tỉ lệ điểm có `max(pred/lidar, lidar/pred) < 1,25`. Để trống khi cảnh không có LiDAR hoặc run đo bằng protocol cũ. Chưa chạy thật trên GPU (mục 7.1 của ARCHITECTURE).
- `d2s/stages/eval.standard/frames.jsonl` (từ protocol `0.4`): mỗi dòng một JSON là metric của một ảnh test: `frame_index` (khung trong timeline của camera), `camera_index` (vị trí camera trong manifest), `time` (thời gian chuẩn hoá, có thể `null`), `position` (toạ độ camera trong hệ thế giới của cảnh, mét), `psnr`, `ssim`, `lpips`, `psnr_cc` và `lpips_cc` (sau chỉnh màu affine, từ protocol `0.5`; `null` khi phép khớp màu suy biến), `psnr_static` (từ protocol `0.5`: PSNR trên vùng nền tĩnh = hợp lệ, không phải trời, ngoài hình chiếu box vật động; `null` khi không còn điểm nào; stage `eval.ply` dùng làm số của render gốc), `depth` (`abs_rel`, `rmse`, `delta_1_25`, `num_points`, hoặc `null`). `d2s benchmark` dùng file này để tìm đoạn đường hỏng. Run đo bằng protocol 0.3 trở xuống không có file này; `eval.standard` đo lại từ checkpoint nếu còn (mục 6.3 phía trên).
- Protocol `0.4` không đổi cách tính PSNR, SSIM, LPIPS so với `0.3`, chỉ thêm `depth` và `frames.jsonl`, nên số của hai protocol so được với nhau. `eval.ncore` (Instant NuRec) và `eval.mcgs` (MCGS-SLAM) ghi `protocol.version` là `ncore-0.3` vì SSIM và vùng hợp lệ của chúng khác (cùng script `ncore_eval_render.py`); `eval.mcgs` còn ghi `frames.jsonl` (không có `depth`, thêm `coverage` của từng ảnh; `psnr`, `ssim`, `lpips` là `null` khi view không có điểm hợp lệ); `d2s benchmark` cảnh báo khi một nhóm trộn các protocol khác nhau.

- Cách đo (`protocol.version` `0.3`): cuối `train.py`, sau bước train cuối, model vẽ lại mọi ảnh của tập test; ảnh render được làm tròn về 8 bit như ảnh gốc rồi so với ảnh camera từng ảnh một, sau đó lấy trung bình. PSNR là `−10·log10(MSE)`; SSIM dùng `skimage.metrics.structural_similarity`; LPIPS dùng `torchmetrics` với backbone `alex`. Khi loader đánh dấu điểm ảnh không hợp lệ (`valid_masks`: mắt cá ngoài vùng nhìn dùng được, thân xe), cả ba metric chỉ xét điểm ảnh hợp lệ: PSNR trên các điểm đó, SSIM lấy trung bình bản đồ SSIM trên các điểm đó, LPIPS đo trên khung bao vùng hợp lệ với ảnh gốc dán vào điểm không hợp lệ (điểm không hợp lệ còn lại trong khung, như góc ảnh mắt cá, vẫn làm LPIPS loãng đi một chút). Ảnh không có điểm hợp lệ nào bị bỏ qua. `eval.standard` chỉ đọc kết quả này, không đo lại. Thay đổi từ `0.1`: `0.1` so ảnh render ở dạng số thực. Thay đổi từ `0.2`: `0.2` tính SSIM, LPIPS trên toàn ảnh sau khi tô đen vùng không hợp lệ ở cả hai ảnh, nên vùng đó được tính là khớp hoàn toàn và SSIM, LPIPS của camera có `valid_masks` tốt hơn thực tế; thêm metric theo camera. Hai run khác protocol không so SSIM, LPIPS của các camera này với nhau.
- Metric theo vùng (lấy từ metric test của DriveStudio): `human_psnr` vùng người (gồm cả xe đạp, xe máy vì người ngồi trên đó đổi dáng), `vehicle_psnr` vùng xe, `dynamic_psnr` vùng mọi vật động (`masked_psnr` của DriveStudio), `occupied_psnr` vùng **không phải bầu trời** (`Non-Sky PSNR`, không phải vùng vật động). Vùng người, xe, vật động là hình chữ nhật bao quanh box 3D chiếu lên ảnh.
- `train_time_s`, `peak_vram_mb`, `num_gaussians`, `num_iters` đọc từ `train_stats.json` mà `train.py` ghi cùng mỗi checkpoint. `train_time_s` là **thời gian train thực**: chỉ tính các bước train (lấy batch, forward, backward, cập nhật), không tính lúc khởi động, nạp checkpoint, vẽ ảnh kiểm tra, lưu checkpoint hay đánh giá cuối; chạy tiếp từ checkpoint thì cộng tiếp từ số đã lưu cùng checkpoint đó, nên các bước bị làm lại sau khi ngắt không bị tính hai lần. `num_gaussians` là tổng mọi node của model (nền, xe, người, vật biến dạng).
- `render_fps`: số khung chia cho thời gian model vẽ ảnh tập test (chỉ tính lời gọi model, có đồng bộ GPU, bỏ 3 khung đầu), ở độ phân giải `render_resolution`. FPS phụ thuộc GPU; tên GPU nằm trong `env.json`.
- Các trường trên để trống (`null`) khi không có số liệu, ví dụ model train bằng `train.py` cũ chưa ghi `train_stats.json`.
- `per_camera`: `train.py` ghi khoá `image_metrics/test/per_camera/<chỉ số camera>/<psnr|ssim|lpips>` trong file metric test, với chỉ số là vị trí của camera trong `manifest.yaml` (cách `train.drivestudio` đánh số camera cho DriveStudio); `eval.standard` đổi chỉ số sang `camera_id`. Trainer khác có thể ghi thẳng `camera_id`. Model train bằng `train.py` cũ (protocol `0.2` trở về trước) không có khoá này nên `per_camera` để trống.
- `protocol.resolution` đọc từ `config.yaml` của DriveStudio; không có file này thì lấy trường `resolution` trong `train_stats.json` (ví dụ `downscale=2`).
- `speedups`: các thuật toán, kỹ thuật tăng tốc **thật sự** đã bật khi train, đọc từ `train_stats.json`: `fastgs` (`docs/methods/fastgs.md`), `fastergs.<kỹ thuật>` (`docs/methods/fastergs.md`). Rỗng khi không bật gì hoặc model train bằng `train.py` cũ. Mục cấu hình của run chỉ ghi công tắc; trường này ghi cái công tắc thật sự làm, để hai run cùng `fastergs: true` mà khác kỹ thuật (ví dụ ở hai phiên bản code) không bị coi là cùng cấu hình.
- Thay đổi từ `0.1`: `train_time_s`, `peak_vram_mb`, `num_gaussians` thành tuỳ chọn. Thay đổi từ `0.2`: thêm `dynamic_psnr`, `num_iters`, `render_fps`, `render_resolution`; `occupied_psnr` ghi đúng nghĩa là vùng không phải bầu trời. Thay đổi từ `0.3`: thêm `speedups`. Thay đổi từ `0.4`: thêm `eval_time_s`: thời gian đánh giá cuối trong stage train (vẽ ảnh test, tính metric, render video), `train.py` đo rồi ghi vào `train_stats.json`; trang run tách thời gian stage train thành train, khởi động và lưu checkpoint, đánh giá và render video. Stage `eval.standard` chỉ đọc kết quả nên gần như không tốn thời gian.

### 6.4 `d2s/env.json`

Môi trường và **máy** đã chạy run. Thời gian train, VRAM và FPS phụ thuộc phần cứng, nên chỉ so được giữa các run chạy trên cùng loại GPU; Studio hiện GPU ở trang run và trong bảng so sánh, và đánh dấu cảnh báo ở tiêu đề các cột thời gian, VRAM, FPS khi bảng có run trên nhiều GPU.

```json
{
  "schema_version": "d2s-env/0.2",
  "code_commit": "7851701",
  "python": "3.9.19",
  "pytorch": "2.0.0+cu117",
  "cuda": "11.7",
  "gsplat": "1.3.0",
  "gpu": "Tesla T4",
  "seed": 0,
  "executor": "kaggle",
  "machines": [
    {"cpu": "Intel(R) Xeon(R) CPU @ 2.00GHz", "cpu_cores": 4, "ram_gb": 31.4,
     "gpu": "Tesla T4", "gpu_count": 1, "gpu_memory_mb": 15360, "gpu_driver": "535.104.05",
     "os": "Linux 6.6.56+", "first_seen_utc": "2026-11-12T08:10:05Z"}
  ]
}
```

Các giá trị trong ví dụ chỉ minh hoạ định dạng. Trường nào không xác định được thì bỏ trống.

- Engine ghi file khi tạo run (`machines` rỗng) rồi cập nhật **mỗi lần bắt đầu chạy hoặc chạy tiếp**, trên đúng máy chạy. Với run Kaggle đó là máy của notebook, với run Colab là VM, không phải máy đã tạo run.
- `machines`: các máy đã chạy run theo thứ tự; chạy tiếp trên máy có cấu hình khác (ví dụ phiên Kaggle mới được cấp GPU khác) thì thêm một máy. `gpu` ở ngoài là GPU của máy chạy gần nhất.
- Cách đọc, không cần nạp PyTorch: CPU từ `/proc/cpuinfo`, RAM từ `/proc/meminfo`, GPU (tên, VRAM, driver, số GPU) từ `nvidia-smi`; phiên bản `pytorch`, `gsplat` từ metadata gói đã cài, `cuda` từ đuôi phiên bản PyTorch (`+cu117` → `11.7`).
- Thay đổi từ `0.1`: thêm `machines`; các trường phiên bản và `gpu` ghi lúc chạy thay vì lúc tạo run. Thay đổi từ `0.2`: mỗi máy có thêm `stages`, các stage đã thật sự chạy trên máy đó (stage dùng lại kết quả cũ không tính); `same_machine` bỏ qua trường này. Báo cáo lấy GPU của máy đã chạy stage `train.*` (run train trên Kaggle rồi xuất lại gói xem trước trên máy cá nhân không thành "nhiều GPU"); `env.json` cũ chưa có `stages` thì gộp mọi máy. Các trường cấp trên (`gpu`, `executor`, phiên bản) là của lần chạy gần nhất.

### 6.5 Benchmark: `benchmarks/<tên>.yaml` và kết quả

Benchmark so các run đã có kết quả (thiết kế ở báo cáo tuần 03 mục 4.2, yêu cầu R1–R8). File định nghĩa nằm trong thư mục làm việc, do người viết tay hoặc do nút "Lưu thành benchmark" của trang So sánh ghi (`POST /api/benchmarks/{name}/entries`, mục 11.1; `engine/benchmark.py`, `save_entry`): nhóm mới cùng `bench_track`, `cell`, `scene_id`, `split_id` với một nhóm đã có thì thay nhóm đó ở đúng vị trí, không thì thêm vào cuối; `calibration` và các nhóm khác giữ nguyên. File được ghi lại từ schema nên **chú thích viết tay bị mất**. Mỗi mục là một nhóm run được xếp hạng với nhau. `bench_track` là track của benchmark (`A` dựng từng cảnh, `B` quãng đường dài, `C` feed-forward), **không phải** loại camera pinhole hay fisheye. Track `A` bắt buộc có `cell`: `A-LB` (có LiDAR và box), `A-L` (chỉ LiDAR), `A-0` (không cả hai); track khác không có `cell`. Mọi run trong một mục phải cùng cảnh và split.

```yaml
schema_version: d2s-benchmark/0.3
calibration:                      # tuỳ chọn: một cấu hình train lặp theo seed, đo σ của PSNR
  scene_id: kitti360_drive-0003
  split_id: every10_front2
  runs: [20261124-090000-pvg-s0s0, 20261124-091500-pvg-s1s1, 20261124-093000-pvg-s2s2]
entries:
  - bench_track: A
    cell: A-L
    scene_id: kitti360_drive-0003
    split_id: every10_front2
    runs: [20261124-101500-pvg-a1b2, 20261124-103000-deformablegs-c3d4]
studies:                          # tuỳ chọn, từ 0.3: chuỗi run chỉ khác nhau một yếu tố
  - name: do-dai-duong-omnire
    kind: scalability             # scalability | sensitivity
    variable: distance_m          # distance_m, num_cameras, calib_rot_deg, calib_trans_m tự đọc từ run
    unit: m
    points:
      - {run: 20261201-090000-omnire-aaaa}
      - {run: 20261201-100000-omnire-bbbb}
  - name: so-iteration
    kind: sensitivity
    variable: train_iters         # biến khác: mọi điểm phải ghi value
    points:
      - {run: 20261201-110000-omnire-cccc, value: 7000}
      - {run: 20261201-120000-omnire-dddd, value: 30000}
```

Cảnh dài dựng theo chunk (từ `d2s-benchmark/0.3`): mỗi chunk là một run thường trên một split có `frame_range` chồng với chunk kề; mục `chunked` gom các run đó thành một lần dựng. `entries` có thể rỗng khi có `chunked` (file phải có ít nhất một trong hai).

```yaml
schema_version: d2s-benchmark/0.3
chunked:
  - bench_track: B
    label: "#11 OmniRe 3DGEER + FastGS, 2 chunk"
    scene_id: kitti360_0003_long
    chunks:
      - {split_id: every8_stereo_c1, run_id: 20261128-010000-omnire-c1c1}
      - {split_id: every8_stereo_c2, run_id: 20261128-020000-omnire-c2c2}
```

`d2s benchmark <file> [--out <kết quả.json>]` đọc các file kết quả đã có của run (không chạy GPU) và ghi `d2s-benchresult`:

```json
{
  "schema_version": "d2s-benchresult/0.5",
  "tie_threshold_db": 0.3,
  "tie_threshold_source": "default",
  "warnings": [],
  "groups": [
    {
      "bench_track": "A",
      "cell": "A-L",
      "scene_id": "kitti360_drive-0003",
      "split_id": "every10_front2",
      "winner_run_id": "20261124-103000-deformablegs-c3d4",
      "decided_by": "train_time",
      "rows": [
        {"run_id": "20261124-103000-deformablegs-c3d4", "approach_id": "deformablegs", "rank": 1,
         "tied_with_best": true, "psnr": 24.8, "ssim": 0.78, "lpips": 0.26, "avg_error": 0.0405,
         "psnr_pinhole": 24.8,
         "shift_psnr": 21.9, "shift_lpips": 0.31, "shift_psnr_cc": 23.4, "shift_lpips_cc": 0.27,
         "shift_cameras": ["image_01"],
         "depth": {"abs_rel": 0.12, "rmse": 3.4, "delta_1_25": 0.93},
         "export_gap_db": 0.4, "ply_psnr": 24.1, "export_static": true, "export_applicable": true,
         "ply_gaussians": 640000, "ply_size_mb": 151.2, "train_time_s": 5400, "recon_time_s": 6100,
         "peak_vram_mb": 6100, "render_fps": 41.0, "gpu": "NVIDIA GeForce RTX 4090",
         "distance_m": 480.0, "train_s_per_100m": null, "ply_mb_per_100m": null,
         "ate_rmse_m": null,
         "bad_segments": {"pinhole": [{"start_m": 60.0, "end_m": 100.0, "num_frames": 5,
                                       "min_psnr": 19.5}]},
         "frames_measured": 20, "coverage": null}
      ],
      "warnings": []
    }
  ],
  "studies": [
    {
      "name": "do-dai-duong-omnire",
      "kind": "scalability",
      "variable": "distance_m",
      "unit": "m",
      "points": [
        {"value": 120.0, "value_source": "run",
         "row": {"run_id": "20261201-090000-omnire-aaaa", "approach_id": "omnire", "rank": 1,
                 "tied_with_best": false, "psnr": 26.1, "train_time_s": 1500, "peak_vram_mb": 5200,
                 "distance_m": 120.0, "train_s_per_100m": 1250.0}},
        {"value": 480.0, "value_source": "run",
         "row": {"run_id": "20261201-100000-omnire-bbbb", "approach_id": "omnire", "rank": 2,
                 "tied_with_best": false, "psnr": 24.9, "train_time_s": 5400, "peak_vram_mb": 13800,
                 "distance_m": 480.0, "train_s_per_100m": 1125.0}}
      ],
      "warnings": []
    }
  ]
}
```

Các con số trong ví dụ chỉ minh hoạ định dạng. Quy tắc:
- **Xếp hạng trong nhóm** theo Avg của Mip-NeRF (mục 6.3; thấp là tốt). Run kém run có Avg tốt nhất dưới `tie_threshold_db` (mặc định 0,3 dB PSNR) được coi là **ngang** (`tied_with_best`, gồm cả chính run tốt nhất); tập run ngang xác định **một lần**, so với run có Avg tốt nhất. Trong tập ngang phân xử lần lượt: (1) R2, `shifted.psnr_cc` cao hơn, chênh dưới ngưỡng hoà coi như bằng; (2) R3, `ply_psnr` (PSNR của `.ply` nền tĩnh trên vùng nền tĩnh) cao hơn, chênh dưới 0,3 dB coi như bằng; bỏ qua (kèm `warnings`) khi `.ply` của một run trong tập chưa phải nền tĩnh (`export_static` `false`); (3) thời gian train ngắn hơn, **chỉ khi mọi run còn lại cùng GPU**. Một bước mà có run trong tập chưa đo hoặc không áp dụng thì bị bỏ qua cho cả tập (R3 không áp dụng cho method không xuất được `.ply`). `winner_run_id` là run thắng và `decided_by` là bước đã chọn nó (`avg` nếu chỉ một run ngang run tốt nhất, `r2`, `r3`, `train_time`); `winner_run_id` là `null` (kèm `warnings`) khi không run nào có kết quả, khi các run ngang nhau mà khác GPU hoặc thiếu thời gian train, hoặc khi các run đo bằng protocol không so được (`0.3`, `0.4`, `0.5` so được với nhau; `ncore-0.3` thì không), lúc đó chỉ liệt kê theo Avg. Lệch làn (KID) chưa đo nên chưa xét. R4, R6, R7 báo kèm, không đổi thứ hạng.
- **Ngưỡng hoà** (R8): mặc định 0,3 dB. Khối `calibration` của file định nghĩa (từ `d2s-benchmark/0.2`) liệt kê ít nhất hai run **cùng một cấu hình, chỉ khác `seed`** (tool không kiểm điều đó); ngưỡng là `max(0,3 dB, 2σ)` với σ là độ lệch chuẩn mẫu của PSNR các run đó, tính một lần và dùng cho mọi nhóm, `tie_threshold_source` là `calibration`. Dưới hai run có kết quả thì dùng 0,3 dB (`tie_threshold_source` là `default`) kèm cảnh báo ở `warnings` của kết quả, không lỗi; run hiệu chỉnh không tồn tại thì lỗi. Hiệu chỉnh một lần (một cấu hình × 3 seed trên KITTI-360 A1), không lặp mỗi benchmark.
- **R2** (`shift_*`, từ `d2s-benchresult/0.2`): đọc từ `summary.json` khối `shifted` (mục 6.3), trên camera chỉ test của split. `shift_psnr_cc` là số phân xử hoà thứ nhất. Để trống khi split không có camera chỉ test hoặc run đo bằng protocol dưới `0.5`.
- **Đoạn đường hỏng** (R7, chỉ chẩn đoán, không vào xếp hạng): PSNR một khung test là trung bình các camera của khung **trong cùng nhóm camera**; `bad_segments` có khoá `pinhole` và `fisheye` (nhóm theo `model` trong manifest; chỉ nhóm có ảnh), mỗi khoá là danh sách đoạn hỏng của nhóm. Đoạn hỏng là từ 5 khung test liền nhau trở lên, mỗi khung thấp hơn trung vị của nhóm quá 2 dB. Ảnh của camera chỉ test bị bỏ (PSNR thấp hơn hẳn và vị trí lệch khỏi quỹ đạo, sẽ làm lệch trung vị và quãng đường). `start_m`, `end_m` là quãng đường dọc đường gấp khúc qua vị trí camera của các khung test (giữa hai khung test liền nhau là khung train nên đường thực dài hơn một chút). Cần `frames.jsonl` (mục 6.3); `frames_measured` (số cặp khung-camera đã train có metric) bằng 0 nghĩa là chưa đo, không phải không có đoạn hỏng. Trước `0.2`, `bad_segments` là một danh sách chung cho mọi camera; file `0.1` vẫn đọc được, danh sách đó thành khoá `all`.
- `coverage` (từ `d2s-benchresult/0.3`): chép từ `summary.json` (mục 6.3), tỉ lệ điểm ảnh được chấm; chỉ run `eval.ncore`, `eval.mcgs` có. Chiều báo cáo kèm PSNR của run đó, không xếp hạng. Ảnh có `psnr` là `null` bị bỏ khỏi `frames_measured`, đoạn đường hỏng và quãng đường.
- `psnr_pinhole`, `psnr_fisheye`: trung bình PSNR theo camera **đã train**, nhóm camera theo `model` trong manifest (`opencv_fisheye`, `ftheta` là fisheye); camera chỉ test bị bỏ (số của nó nằm ở `shift_*`). Chiều báo cáo, không xếp hạng.
- `ply_psnr` và `export_gap_db` (R3) đọc từ `d2s/stages/eval.ply/ply_gap.json` nếu có; `ply_psnr` là số phân xử hoà (từ `d2s-benchresult/0.4`; trước đó là `export_gap_db` nhỏ hơn), `export_gap_db` báo kèm để chẩn đoán phần mất khi xuất. Lý do (26/11/2026): trong tập ngang PSNR gốc đã gần bằng nhau, nên so gap gần như so PSNR của `.ply`, nhưng gap còn thưởng run có render gốc kém; số phân xử nên là chất lượng tuyệt đối của file đưa sang mô phỏng. `export_static` (từ `0.4`) là `false` khi stage `train.drivestudio` của run train PVG hoặc DeformableGS (`TIME_VARYING_METHODS` trong `engine/benchmark.py`): `export_ply.py` ghi tham số gốc của node `Background`, với PVG là tâm chưa cộng dao động và độ đục chưa nhân suy giảm theo thời gian, với DeformableGS là tâm chưa qua mạng biến dạng, nên `.ply` không phải nền tĩnh của cảnh đã train; R3 của các run này báo kèm (bảng `d2s benchmark` đánh dấu `†`) nhưng không phân xử, tới khi có cách xuất nền tĩnh riêng cho hai method. PVG đã có (26/11/2026, chưa kiểm trên run thật nên vẫn `export_static: false`): `export_ply.py` chỉ giữ Gaussian nền có độ dài đời `exp(_betas) / time_interval` từ `--static_min_life_frames` khung trở lên (mặc định 20; `drive2sim/recon/tools/time_varying_export.py`); tham số gốc của PVG là mỗi Gaussian ở đúng thời điểm đỉnh của nó (tâm không lệch, độ đục đầy đủ), nên chỉ cần bỏ Gaussian sống ngắn. `scene.json` của `.ply` có khối `time_varying` (số giữ, số bỏ, phân vị độ dài đời) để chỉnh ngưỡng. Renderer chung của `eval.ply` (3DGUT cho mắt cá) là giả định về renderer phía mô phỏng; run train bằng 3DGEER bị chấm bằng 3DGUT. Stage `eval.ply` (`drive2sim/stages/eval/ply.py`; stage cuối của các approach xuất `.ply`, sau `export.ply_world` và `export.preview`, để một lỗi chưa gặp của stage mới không làm mất gói xem trước) xuất một `.ply` **chỉ nền tĩnh** (`export_ply.py --rigid_frame -1`, ở `eval.ply/background/scene.ply`), vẽ nó bằng renderer 3DGS chung (gsplat: 3DGS cho camera pinhole, 3DGUT cho camera còn lại, bất kể model train bằng renderer nào) ở các ảnh test của **camera đã train**, rồi so với ảnh thật trên **cùng mask** với render gốc: điểm ảnh hợp lệ, không phải trời, ngoài hình chiếu box vật động (không có box thì chỉ bỏ trời). PSNR của render gốc lấy từ `psnr_static` trong `frames.jsonl` (mục 6.3, protocol `0.5`; thiếu khoá này stage báo lỗi trước khi dùng GPU). `ply_gap.json`: `export_gap_db` = PSNR render gốc trừ PSNR render `.ply` (trung bình theo ảnh, trên các ảnh có cả hai; dương là `.ply` kém hơn), `native_psnr`, `ply_psnr`, `num_images`, `mask`, `per_group` (cùng bốn số cho `pinhole`, `fisheye`), `ply_gaussians`, `ply_size_mb`. Phần mất đi gồm Gaussian mờ bị lọc khi xuất, không có ma trận chỉnh màu từng ảnh (`AffineTransform`), và chênh lệch giữa renderer lúc train với renderer chung. Chưa chạy thật trên GPU. `export_applicable` là `false` khi danh sách stage của run (`run.json`) không có `export.ply_world` hay `export.nurec_ply`, tức method không xuất được `.ply` nền tĩnh (như SLAM dạng anchor và MLP): R3 **không áp dụng**, khác với chưa đo (`export_gap_db` trống, `export_applicable` `true`).
- **R6** (track B): `distance_m` là độ dài đường gấp khúc qua các khung test của camera đã train; `train_s_per_100m` và `ply_mb_per_100m` là thời gian train và dung lượng `scene.ply` chia cho `distance_m / 100`, chỉ điền ở track `B` khi `distance_m > 0`. `ate_rmse_m` là ATE do method tự báo (`mcgs_eval.json` cạnh `summary.json`), không tính lại.
- **Chunked** (từ `d2s-benchresult/0.5`, `drive2sim/engine/chunked.py`): kết quả có danh sách `chunked`, mỗi phần tử gộp một mục `chunked` của file định nghĩa, **không xếp hạng** cùng `groups`. Chỉ số khung trong `frames.jsonl` của mỗi chunk được đưa về chỉ số của cảnh (cộng `frame_range[0]` khi chỉ số tính từ khung đầu của split, như DriveStudio ghi; chọn cách đọc khớp tập test của split, không khớp thì cảnh báo); vị trí của khung lấy từ `ego_pose/` của cảnh (vị trí camera của mỗi chunk nằm trong hệ riêng của chunk). Đoạn chồng của hai chunk kề chia đôi: khung `≤ (đầu chunk sau + cuối chunk trước) // 2` thuộc chunk trước, còn lại thuộc chunk sau, nên mỗi ảnh test đếm một lần. Trường: `approach_ids`, `chunks` (mỗi chunk: `split_id`, `run_id`, `approach_id`, `frame_range`, `psnr`, `ssim`, `lpips`, `train_time_s`, `peak_vram_mb`, `ply_size_mb`, `gpu`), `psnr`, `ssim`, `lpips` (trung bình theo ảnh của camera đã train; `lpips` trống nếu có ảnh thiếu), `avg_error`, `shift_psnr`, `shift_psnr_cc` (trung bình theo ảnh của camera chỉ test), `distance_m`, `train_time_s` và `ply_size_mb` (tổng; trống nếu thiếu một chunk), `peak_vram_mb` (lớn nhất), `gpu` (khi mọi chunk cùng GPU), `train_s_per_100m`, `ply_mb_per_100m`, `frames_measured`, `bad_segments` (như trên, trên trục gộp), `seams`, `warnings`. Mỗi phần tử `seams` là một chỗ nối: `index` (chunk trước, từ 1), `overlap` (đoạn khung chung, `null` nếu hở), `at_m`, `window_frames` (24), `num_frames` và `psnr_near` (khung test đã gộp trong ±`window_frames` quanh giữa đoạn chồng), `drop_db` (trung vị PSNR theo khung của cả lần dựng trừ `psnr_near`, dương là chỗ nối kém hơn), `overlap_frames`, `overlap_psnr_before`, `overlap_psnr_after` (PSNR của từng chunk trên khung test chung của đoạn chồng). Cảnh thiếu `ego_pose` thì không tính quãng đường, đoạn hỏng và `at_m` (kèm cảnh báo). Gộp `.ply` các chunk chưa có (R3 của chunked để trống).
- **R8**: `train_time_s`, `recon_time_s` (tổng thời gian dựng cảnh tới khi xuất xong `scene.ply`), `peak_vram_mb`, `render_fps`, `gpu`. Chỉ so được giữa run cùng loại GPU; khác GPU thì bước phân xử thời gian train không chạy.
- Trường để trống nghĩa là **chưa đo**. Chưa đo: KID khi lệch làn (R2, hoãn), PSNR quanh chỗ nối chunk (R6). Chủ ý **không đo**: `ghost_ratio` (chưa có định nghĩa, chỉ có nghĩa với method tách lớp nền và vật động), `static_psnr` như tiêu chí xếp hạng (R3 dùng PSNR nền tĩnh nhưng chỉ để tính export gap), ATE tự tính (chỉ method tự ước lượng pose có; ghi số do method báo), "kết quả xác định" (thay bằng một lần đo dao động theo seed để đặt ngưỡng hoà). Lý do ở ARCHITECTURE mục 2.17.
- `warnings` nêu khi nhóm không so được trực tiếp: run chưa có kết quả, GPU khác nhau (thời gian, VRAM, FPS), protocol không so được, các run ngang nhau mà không phân xử được.
- **Study** (từ `d2s-benchmark/0.3`, `d2s-benchresult/0.5`; ARCHITECTURE mục 2.17): một chuỗi run chỉ khác nhau đúng một yếu tố, để xem metric thay đổi theo yếu tố đó; không xếp hạng, không có người thắng. `kind: scalability` xét chi phí khi cảnh lớn dần (thường `distance_m`; dòng có thêm `train_s_per_100m`, `ply_mb_per_100m` như track B); `kind: sensitivity` xét chất lượng nhạy với một yếu tố đầu vào. Các run của study có thể thuộc split khác nhau (scalability dùng các split cùng cảnh, đoạn khung dài dần), mỗi run một điểm, ít nhất hai điểm. `variable` là tên biến chữ thường; bốn biến engine tự đọc từ run khi điểm không ghi `value` (`value_source: run`): `distance_m` (quãng đường qua các khung test của camera đã train, cần `frames.jsonl`), `num_cameras` (số camera đã train của split, bỏ camera chỉ test), `calib_rot_deg`, `calib_trans_m` (tham số cùng tên của `train.drivestudio`, run không đặt là 0). Biến khác thì mọi điểm phải ghi `value` (`value_source: file`). Điểm trong kết quả xếp theo `value` tăng dần, `row` cùng trường với một dòng của nhóm (`rank` là thứ tự theo `value`, `tied_with_best` luôn `false`). `warnings` của study nêu khi các điểm khác nhau ở **thứ khác ngoài biến** (approach, cấu hình, GPU, số iteration, cỡ ảnh lúc train trừ khi biến là `resolution`, cảnh), có run chạy thử nhanh, run chưa có kết quả, hay hai điểm cùng giá trị: khi đó chênh lệch không chắc là do biến. Lỗi (không dựng được kết quả): run không có, hoặc biến tự đọc chưa đọc được ở một run (ví dụ chưa có `frames.jsonl`) mà điểm không ghi `value`.
- File định nghĩa cần ít nhất một mục `entries` hoặc `studies`; tên study không trùng trong file. Trang So sánh ghi study bằng nút "Lưu thành study" (`POST /api/benchmarks/{name}/studies`, mục 11.1; `save_study`): study cùng tên thì thay ở đúng vị trí; nhóm, `calibration` và study khác giữ nguyên.

## 7. Gói xem trước

Gói xem trước cho phép xem cảnh trong trình duyệt mà không cần GPU CUDA (`ARCHITECTURE.md` mục 2.13). Không bắt buộc.

```
runs/.../<run_id>/d2s/stages/export.preview/
├── artifact.json
├── preview.json
├── background.spz               # Gaussian của nền tĩnh, hệ world (gói 0.1: background.ply)
├── actors/<track_id>.spz        # Gaussian của từng xe (actor rigid), hệ của box hoặc hệ vật BezierGS
├── actor_poses.json
├── humans/<track_id>.spz        # Gaussian của từng người (SMPL) ở dáng gốc
├── humans/<track_id>.skin       # 4 xương và trọng số của mỗi Gaussian người
├── human_bones.bin              # ma trận 24 xương của mọi người theo khung
├── human_poses.json             # vị trí của từng người theo khung
├── sky_cube.jpg                 # cubemap trời của model, nếu có
├── sky_cube.npz                 # cùng cubemap ở float16, không kẹp (từ 0.3), nếu có
├── color_affine.bin             # ma trận chỉnh màu 3×4 của từng ảnh (khung, camera), nếu có
├── timeline.json                # mốc thời gian của từng khung (từ 0.3), nếu cảnh có mốc thật
├── boxes.json                   # box và pose box từng khung của xe, người (từ 0.3), nếu có
├── temporal/background.npz      # tham số thời gian của nền PVG (từ 0.3), nếu có
├── map_lanes.json               # bản đồ làn quanh quỹ đạo, hệ world (mục 2.3), nếu cảnh có
└── cameras.json                 # chép từ stage train, nếu có
```

- File Gaussian từ bản 0.2 là SPZ bản 3 (`drive2sim/recon/tools/spz.py`, chỉ cần numpy): header 16 byte (`magic` 0x5053474e, `version` 3, số Gaussian, bậc SH, số bit phần lẻ, `flags`, 1 byte dự trữ), rồi vị trí (3 số 24 bit, 12 bit phần lẻ, ít hơn khi cảnh rộng quá 2 km), độ đục, màu, kích thước, hướng ("smallest-three" 4 byte), SH (theo hệ số rồi theo kênh màu), nén gzip. Toạ độ giữ nguyên như PLY. Nền của run `f8a6` (388.408 Gaussian): PLY 96,3 MB, SPZ 8,7 MB; sai số vị trí tối đa 0,24 mm, hướng trung bình 0,08°; bố cục byte khớp file do `writeSpz` của Spark ghi từ cùng dữ liệu; ảnh vẽ bằng Spark từ SPZ so với từ PLY ở cùng camera: PSNR 35,7 dB.
- Người: `humans/<track_id>.skin` là uint16 little-endian, 4 số mỗi Gaussian theo đúng thứ tự trong `.spz`, mỗi số `trọng số 8 bit | (chỉ số xương << 8)` như `SplatSkinning.setSplatBones` của Spark. Trọng số lấy như `SMPLTemplate.forward` (lưới `voxel_deformer` tại vị trí gốc), giữ 4 xương lớn nhất rồi nhân để tổng bằng tổng gốc. `human_bones.bin` là float32 (F khung, H người, 24 xương, 12 số): 3 cột phần xoay rồi phần dời của ma trận xương (`batch_rigid_transform` của smplx trên góc khớp trong checkpoint, nhân `A0_inv`), không cần file mô hình SMPL. `human_poses.json`: `{"track_ids": [H tên], "T_object_world": [F][H]}`, mỗi phần tử là ma trận dời 4x4 (16 số theo hàng) cộng sau khi uốn, hoặc `null` khi người không có mặt. Trang Xem 3D uốn người bằng `SplatSkinning` chế độ dual quaternion: lệch so với linear blend của OmniRe trung bình 4 mm, 99% điểm dưới 3,3 cm (đo trên run `f8a6`); chế độ linear blend của Spark 2.4.0 cần `covSplats`, mà đường đó thiếu bộ sắp xếp độ sâu nên không vẽ được. SH của người chỉ có bậc 1; viewer giới hạn bậc SH của người ở 1.
- `color_affine.bin`: ma trận chỉnh màu của `AffineTransform` cho từng ảnh train, float32 (F khung, C camera, 12): ma trận 3×4 theo hàng, `rgb' = A·rgb + b` (đã cộng ma trận đơn vị); ảnh (khung f, camera c) có chỉ số `f × C + c` như `unique_img_idx` của loader, `c` theo thứ tự `cameras.json`. Trang Xem 3D áp ma trận của camera đang chọn (đường novel: camera đầu) ở khung đang xem lên ảnh đã ghép, bằng cách chép ảnh màn hình rồi vẽ lại qua một shader; frame server nhận cùng chỉ số camera (`camera` trong `render-frame`) nên ảnh chính xác dùng cùng ma trận. Đo ở run `f8a6`: ma trận gần đơn vị (đường chéo khoảng 0,995), Gói xem trước so với ảnh renderer gốc tăng 28,61 → 28,83 dB.
- `sky_cube.jpg`: `EnvLight.base` (6 mặt, thứ tự OpenGL +x, -x, +y, -y, +z, -z) xếp 3 cột × 2 hàng, mặt `i` ở cột `i % 3`, hàng `i // 3`; trong mỗi mặt hàng ảnh là toạ độ `t`, cột là `s` của bảng chọn mặt OpenGL, khớp `nvdiffrast.texture(boundary_mode="cube")` (đã so 100% điểm). Hướng tra là `EnvLight.to_opengl @ hướng nhìn world`. Viewer vẽ trời sau mọi splat, như OmniRe ghép `rgb + sky × (1 − opacity)`.

- File `.ply` theo định dạng PLY của 3DGS gốc: `x, y, z`, `f_dc_*`, `f_rest_*`, `opacity`, `scale_*`, `rot_*`. Mọi PLY do tool xuất (`scene.ply`, `background.ply`, `actors/*.ply`) có dòng header `comment drive2sim up=<trục> frame=drivestudio_world units=m`, ví dụ `up=-y`. Trục lên tuỳ dataset vì hệ world của DriveStudio lấy theo camera trước ở khung đầu (nuScenes, KITTI, PandaSet: `-y`; Waymo: `+z`), nên được suy từ pose camera (`cameras.json` cạnh checkpoint): cộng hướng lên (`-y` của camera OpenCV) của mọi camera, mọi khung rồi lấy trục gần nhất; không có `cameras.json` thì bỏ phần `up=`. Trang Xem 3D đọc dòng này khi kéo thả file; PLY xuất trước 16/11/2026 ghi cứng `up=+z`, sai với nuScenes. PLY từ nơi khác không có dòng này thì trang đoán trục lên từ mặt đường (mục 2.13 của ARCHITECTURE).
- `cameras.json`: `{"frame": "drivestudio_world", "convention": "opencv", "units": "metres", "cameras": [{"name", "width", "height", "c2w": [F khung][16 số theo hàng], "K": [F khung][9 số theo hàng]}]}`. `c2w` theo quy ước OpenCV (x phải, y xuống, z nhìn tới). Do `train.py` ghi ngay sau khi nạp dữ liệu; `export.ply_world` và `export.preview` chép sang thư mục của mình. Run train trước khi có file này thì không có; trang Xem 3D khi đó mở ở góc nhìn bao quát. Từ gói 0.3, `export.preview` ghi thêm vào bản trong gói: `model` của từng camera (như manifest) và, với `opencv_fisheye`, `distortion` = `{"k1", "k2", "k3", "k4"}` từ `intrinsics/<chỉ số>.txt` của cảnh (chỉ số là vị trí camera trong `manifest.cameras`); hệ số không có đơn vị nên đúng cả khi ảnh train đã co.
- `actor_poses.json`: `{"track_ids": [K tên], "T_object_world": [F khung][K xe]}`; mỗi phần tử là ma trận 4x4 viết thành 16 số theo hàng (đưa điểm từ hệ của xe sang `world`), hoặc `null` khi xe không có mặt ở khung đó. Khung đánh số theo thứ tự khung của DriveStudio (checkpoint không lưu mốc thời gian). Dùng JSON thay `.npz` để trình duyệt đọc thẳng, không cần numpy ở Studio; 200 khung × 30 xe khoảng 1 MB.
- `track_id` của xe là `rigid_<chỉ số>`, của người và vật biến dạng là `smpl_<chỉ số>`, `deformable_<chỉ số>`, của vật động BezierGS là `bezier_<chỉ số>`, theo thứ tự instance trong checkpoint.
- Vật động BezierGS (`BezierNodes`) không có pose box: mỗi Gaussian đi theo đường Bézier riêng. Gói ghi chúng như xe (`rigid_actors`, `actors/bezier_<k>.spz`, cột trong `actor_poses.json`): hệ vật là hệ world dịch về trọng tâm (theo opacity) của vật ở khung đầu vật hiện; pose mỗi khung là phép quay và dời khớp vị trí Gaussian thật ở khung đó (Kabsch có trọng số opacity, `drive2sim/recon/tools/bezier_export.py`), `null` ngoài khoảng xuất hiện. Phần chuyển động không cứng của từng Gaussian bị mất; `omitted` khi đó có `bezier_nonrigid_motion` và sai số RMS lớn nhất được in vào log của stage.
- Do stage `export.preview` ghi (`drive2sim/recon/tools/export_preview.py`); nằm trong danh sách stage mặc định của OmniRe, Street GS và BezierGS, sau `export.ply_world`; run cũ hoặc approach khác thì thêm bằng `d2s export preview <run_id>` hay nút trên trang run. `GET /api/runs/{run_id}/splats` trả đường dẫn các file này và `scene.ply`.

```json
{
  "schema_version": "d2s-preview/0.3",
  "source_run": "runs/nuscenes_scene-0061/omnire/20261112-081000-omnire-a1b2",
  "sh_degree": 3,
  "splat_format": "spz",
  "up_axis": "-y",
  "antialiased": false,
  "render_mode": "default",
  "near_plane": 0.1,
  "far_plane": 10000000000.0,
  "timeline": "timeline.json",
  "boxes": "boxes.json",
  "background_motion": "static",
  "temporal": {},
  "rigid_actors": ["rigid_0000", "rigid_0001"],
  "humans": ["smpl_0000"],
  "sky": "sky_cube.jpg",
  "sky_raw": "sky_cube.npz",
  "color_affine": "color_affine.bin",
  "box_only_actors": ["deformable_0000"],
  "omitted": ["fisheye", "DeformableNodes"]
}
```

- `splat_format`: đuôi file Gaussian (`spz`; gói 0.1 cũ không có trường này, coi là `ply`). `antialiased`: `trainer.render.antialiased` trong `config.yaml` của stage train (gói trước 0.3 đọc nhầm `render.antialiased` ở gốc nên luôn `false`; mọi config hiện có đều `false`); trang Xem 3D đặt `preBlurAmount` 0,3 và `blurAmount` 0 của Spark khi model train không chống răng cưa (như gsplat cộng 0,3 vào kích thước đốm mà không bù độ đục), ngược lại thì `blurAmount` 0,3. `humans`, `sky`: người và trời có trong gói.
- `box_only_actors`: actor chưa có Gaussian trong gói (vật biến dạng: chuyển động do mạng nơ-ron tính, trình duyệt không chạy lại); chưa hiện trong viewer.
- `omitted`: những phần của model không có trong gói. Nền DeformableGS (mạng nơ-ron dời nền theo thời gian) chỉ có ở vị trí gốc và ghi `background_deformation`.
- Từ bản 0.3 (để server sensorsim vẽ cảnh từ gói, `docs/drive2sim/SIM_PACKAGE.md`):
  - SH của mỗi file Gaussian là bậc model thực sự vẽ ở bước của checkpoint, `min(step // sh_degree_interval, sh_degree)` của node (run ngắn có thể chưa bật hết bậc), nên các file trong một gói có thể khác bậc; `sh_degree` là bậc của nền. Người đọc gói ghép nhiều phần thì thêm hệ số 0 cho phần bậc thấp.
  - `render_mode` (`default` | `ut` | `geer`), `near_plane`, `far_plane`: `trainer.render` trong `config.yaml` của stage train, thiếu thì `default`, 0,1 m, 1e10 như DriveStudio. Server vẽ đúng các giá trị này (mặt cắt gần 0,01 m của gsplat làm ảnh mắt cá lệch khoảng 5 dB).
  - `timeline.json`: `{"timestamps_us": [F số]}`, mốc của từng khung run như `timeline_us` của renderer (mục 8: `timestamps.txt` của cảnh từ `data.start_timestep`). Cảnh chỉ có mốc giả 10 Hz thì không ghi, `timeline` là `null`.
  - `background_motion`: `static`, hoặc `pvg` khi nền là `PeriodicVibrationGaussians`. Khi đó `temporal.background` trỏ tới `temporal/background.npz`: `taus [N]`, `betas [N]` (đã `exp`), `velocity [N,3]` theo đúng thứ tự Gaussian trong `background.spz`, và số `cycle_length` (T), `time_interval`. Ở khung `i`: `t = i · time_interval` (trainer đặt `normalized_timestamps = linspace(0, 1, F)`), vị trí `μ + v·sin(2π(t−τ)/T)/(2π/T)`, độ mờ `o·m` với `m = exp(−(t−τ)²/(2β²))`, bỏ Gaussian có `m ≤ 0,05`. Trang Xem 3D chưa dùng các file này (vẽ nền ở vị trí gốc).
  - `sky_raw`: `sky_cube.npz` chứa mảng `atlas` float16 cùng bố cục 3 cột × 2 hàng với `sky_cube.jpg` nhưng **không kẹp** `[0, 1]`, đúng giá trị `EnvLight` trả (trainer chỉ kẹp sau khi ghép trời và chỉnh màu). Server dùng file này; trang Xem 3D vẫn dùng JPEG. Đo (SIM_PACKAGE mục 6.3): PVG `f348` 30–32 → 49–50 dB, Street GS `d8df` 37–39 → 42–44 dB so với ảnh của run; thêm 13–32 MB mỗi gói.
  - `boxes`: `boxes.json` = `{"boxes": [{"track_id": "<tên node>_<chỉ số>", "node": "RigidNodes" | "SMPLNodes" | "DeformableNodes", "size": [dài, rộng, cao], "T_object_world": [F khung] 16 số theo hàng | null}]}`, box của mọi node vật có `instances_*` (cùng tensor mà đường `--run` đọc). Cùng `cameras.json` (có ống kính), `timeline.json` và `background.spz` (đo độ cao rig), file này đủ để dựng `scene.usdz` cho CARLA từ gói (`sim/carla_package.py`, `sensorsim --package --build-usdz`).
  - Gói 0.2 vẫn đọc được: thiếu trường thì lấy mặc định ở trên.
- `map_lanes.json` (stage `export.preview` 0.3.2, không thêm trường vào `preview.json`): `map/lanes.json` của cảnh (mục 2.3) đổi sang hệ world của run rồi cắt, giữ làn và đoạn nối có điểm cách vị trí camera trong `cameras.json` không quá `map_radius` (tham số của stage, mặc định 50 m: ảnh dựng lại chỉ đúng gần chỗ camera đã đi qua). Phép đổi là `inv(ego_pose[data.start_timestep])`, đúng với dataset mà loader DriveStudio lấy world là pose xe ở khung đầu của run (`WORLD_FROM_FIRST_EGO_DATASETS` trong `sim/road_map.py`, hiện là nuPlan: `recon/data/loaders/nuplan.py`); dataset khác chưa ghi file này. Có file thì `scene.usdz` dựng từ gói dùng mạng làn của bản đồ (`sim/opendrive_lanes.py`).

### 7.1 Kiểm hợp đồng trước khi dùng gói trong mô phỏng

`sim/package_validation.py::validate_package` được bộ chọn CARLA (và nhãn `drivable` của
Studio), bộ dựng USDZ và reader `PackageScene` dùng chung. Schema phải đúng loại/major theo
`VersionedFile`; không liệt kê cứng minor. Nội dung thực tế phải thuộc năng lực reader: SPZ,
nền static/PVG, vật cứng, người skinning; pose/nội tham số hữu hạn và hợp lệ, camera có số khung
khớp timeline/track, timestamp nguyên tăng ngặt, các file tham chiếu phải tồn tại trong gói.
Reader ưu tiên `sky_raw` nên không yêu cầu JPEG trời khi đã có trời float. Binary/Gaussian được
kiểm sâu lúc nạp. Thiếu chuyển động hoặc thành phần không biết trong `omitted`, hay
`box_only_actors` không rỗng, chặn đường mô phỏng từ gói. Ba giá trị `fisheye`, `sky`,
`per_camera_color` trong `omitted` là thiếu sót trình bày đã biết; hỗ trợ camera vẫn kiểm theo
`model` và hệ số thực tế. Gói cũ thiếu ống kính không dùng để dựng USDZ; run L2 còn checkpoint
có thể về đường `--run`. Không áp quy tắc mô phỏng này để cấm browser xem gói xấp xỉ.
Đường chọn tự động/dựng USDZ yêu cầu `render_mode`, `antialiased`, `near_plane`, `far_plane`
được ghi tường minh từ model; không đoán thiết lập chỉ dựa vào minor. Đường đọc legacy với USDZ
có sẵn vẫn giữ mặc định cũ. Với gói có timeline thật, reader kiểm cả giá trị timestamp trùng
USDZ, không chỉ số lượng khung.

### 7.2 Phiên bản chỉnh actor (`edit.json`, L3 MVP trên gói)

Phiên bản chỉnh actor trên gói xem trước nằm ở `d2s/edits/<edit_id>/edit.json` (schema
`ActorEdit`) cạnh `meta.json` (`ActorEditMeta`); nháp tự lưu ở `d2s/edits/draft.json`.

- `edit_id`: `YYYYMMDD-HHMMSS-<4 hex>`. Lưu tạo phiên bản mới trong thư mục `.partial`, sau đó
  đổi tên nguyên tử; không có API cập nhật phiên bản. `parent` giữ cây phiên bản; xoá cha không
  xoá con. Nháp có `base`, `name`, `updated_utc`, `edit`, được thay nguyên tử.
- `package.fingerprint`: SHA-256 metadata và pose của gói theo thứ tự `preview.json`,
  `actor_poses.json`, `human_poses.json`, `boxes.json` (file vắng bỏ qua). `track_ids` ghi danh
  sách actor lúc tạo. Vân tay này không băm toàn bộ SPZ, skin hoặc sky; không chứng nhận nội
  dung Gaussian bất biến. `meta.json` có `fingerprint` gói, `edit_fingerprint` SHA-256 byte của
  `edit.json`, `name`, `parent`, `created_utc`, `summary` (`hidden`, `deleted`, `moved`).
- Actor vắng trong `actors` giữ bản ghi. `state`: `visible`, `hidden` (bật lại được), `deleted`
  (loại khỏi cảnh chỉnh); không sửa/xoá SPZ gốc. `box_only_actors` chỉ đổi trạng thái.
- `keys` tăng dần, không trùng. `frame` tính từ 0 và actor phải có mặt; `T` gồm 16 số hữu hạn
  theo hàng, phép xoay SO(3) (không scale, shear hay phản chiếu), hàng cuối `0 0 0 1`.
  Tại mốc k, delta world `D_k = T_k · R_k⁻¹`. Giữa mốc, nội suy phần dời tuyến tính và phần
  quay bằng quaternion slerp đường ngắn nhất; ngoài dải mốc giữ delta gần nhất. Pose mới
  `P_f = D(f) · R_f`; bản ghi `null` vẫn vắng. Một mốc dời/xoay cả quỹ đạo. SMPL áp delta sau
  khi uốn xương; không sửa dáng. Python và TS chạy cùng fixtures.
- Lưu mới từ chối track lạ, mốc vắng và vân tay gói khác. Đọc bản cũ trả `fingerprint_ok` và
  `missing_tracks`; viewer/`PackageScene` cảnh báo khi vân tay lệch. Video CLI từ chối gói lệch
  và edit bị thay byte so với `meta.json`.

Video trình duyệt: `.webm` kèm JSON có `run_id`, `edit_id` (có thể null), `edit_fingerprint`
(null nếu nháp), `package_fingerprint`, `unsaved_changes`, nội dung `edit`, `camera_path`, FPS
và thời điểm quay. Đây là ghi canvas theo thời gian thực, không đảm bảo từng khung gói có một
khung video. Đổi phiên bản/chỉnh actor hoặc đường camera thì kết thúc clip đang quay.

Video server qua `d2s edit render`: thư mục đích mới chứa `video.mp4`, bản sao byte `edit.json`,
và `video.json` có `run_id`, `edit_id`, hai vân tay, `camera`, `camera_path: recorded`, `start`
(bao gồm), `stop` (không bao gồm), `num_frames`, `width`, `height`, `fps`, `created_utc`. Không
có `schema_version` vì đây là sidecar provenance, không phải artifact engine. Mặc định 640×360,
camera đầu theo tên, hết timeline, FPS theo trung vị bước timeline (một khung: 10 Hz); kích
thước chẵn dương. Ghi vào `<out>.partial`, lỗi thì dọn, xong đổi tên; không ghi đè output có
sẵn. CLI chạy tại chỗ trong môi trường GPU, không gửi Kaggle/Colab; chưa có route queue Studio,
chưa áp vào `render.novel` hoặc CARLA.

```json
{
  "schema_version": "d2s-actoredit/0.1",
  "package": {"fingerprint": "sha256:0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0", "track_ids": ["rigid_0003", "rigid_0007", "smpl_0000", "deformable_0001"]},
  "actors": {
    "rigid_0003": {"state": "deleted"},
    "deformable_0001": {"state": "hidden"},
    "rigid_0007": {"state": "visible", "keys": [{"frame": 12, "T": [1, 0, 0, 2.5, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]}]}
  }
}
```

## 8. Interface theo mức năng lực

```python
@dataclass
class CameraSpec:                  # cùng trường với một camera trong manifest + intrinsics
    model: str                     # opencv_pinhole | opencv_fisheye | ftheta
    width: int
    height: int
    intrinsics: dict               # fx, fy, cx, cy; opencv_fisheye thêm k1..k4; ftheta: calib F-theta
    shutter: str                   # GLOBAL | ROLLING_TOP_TO_BOTTOM | ...; như manifest
    source_camera_id: str | None = None   # camera của cảnh lấy chỉnh màu, bầu trời (L2)

@dataclass
class ActorState:
    track_id: str
    T_object_world_start: np.ndarray   # 4x4
    T_object_world_end: np.ndarray     # 4x4
    visible: bool = True

class Renderer(Protocol):              # L2
    world_frame: str                   # hệ của mọi pose vào, ra; dòng DriveStudio: drivestudio_world
    timeline_us: list[int]             # timestamp của từng khung của cảnh, tăng dần

    def camera(self, camera_id: str) -> CameraSpec: ...   # camera đã train, đúng kích thước đã train
    def render(self, camera: CameraSpec, T_camera_world_start: np.ndarray,
               T_camera_world_end: np.ndarray, timestamp_us: int,
               actors: list[ActorState] | None = None,
               outputs: tuple[str, ...] = ("rgb",)) -> dict[str, np.ndarray]:
        """rgb: uint8[H,W,3]; depth (nếu yêu cầu): float32[H,W], mét."""

class ActorEditor(Protocol):           # L3
    def list_actors(self) -> list[dict]: ...      # track_id, class, size_lwh, rigid, editable
    def get_trajectory(self, track_id: str) -> list[tuple[int, np.ndarray]]: ...
    def set_trajectory(self, track_id: str, poses: list[tuple[int, np.ndarray]]) -> None: ...
    def set_visible(self, track_id: str, visible: bool) -> None: ...
    def remove(self, track_id: str) -> None: ...
```

- `T_camera_world` đưa điểm từ camera sang `world` (quy ước mục 1), tương ứng `camtoworlds` của DriveStudio.
- **L2:** approach cung cấp `Renderer`. Khi `actors` là `None`, render theo quỹ đạo đã dựng.
- **Hệ của pose ở L2** (ARCHITECTURE mục 2.20): pose đi vào, ra `Renderer` ở hệ ghi trong `world_frame`, là hệ world gốc của run (`drivestudio_world` cho `codebase: drivestudio`, như `cameras.json` mục 7), chưa phải hệ `world` theo quy ước NCore ở mục 1. Đổi sang hệ NCore là việc của L4.
- **Thời gian:** `timestamp_us` được đổi sang khung gần nhất trong `timeline_us`; không nội suy giữa hai khung. `timeline_us` lấy từ `timestamps.txt` của cảnh (mục 2.1), cắt theo đoạn khung của run. Cảnh cũ chưa có file này: renderer dùng dòng thời gian giả 10 Hz (`khung × 100000`) **chỉ ở bên trong**, đặt `synthetic_timeline = True`, và `d2s render novel`, Studio báo cảnh báo kèm lệnh `d2s scene timestamps`; mốc giả không bao giờ được ghi ra file (mục 8.1).
- **Camera:** `source_camera_id` chọn camera của cảnh có chỉnh màu (`AffineTransform`) và bầu trời được dùng; `None` là camera đầu của split. `camera(id)` trả mô hình, kích thước, K, hệ số méo của camera đó như lúc train; đổi `model`, `width`, `height`, `intrinsics` để render bằng camera khác. Mô hình camera không vẽ được với renderer của run (fisheye, F-theta cần 3DGUT hoặc 3DGEER, ARCHITECTURE mục 2.15) làm `render` ném `ValueError` có lý do.
- **Rolling shutter:** `T_camera_world_end` chỉ có tác dụng khi `shutter` khác `GLOBAL` và renderer là 3DGUT hoặc 3DGEER; với 3DGS, pose ở giữa hai pose được dùng.
- **Đầu ra:** `rgb` `uint8[H,W,3]`, pixel ngoài vùng tia hợp lệ của ống kính là đen. `depth` chỉ có khi renderer của run trả độ sâu; không có thì `render` ném `ValueError`. `alpha` `float32[H,W]` trong `[0, 1]`: độ phủ của Gaussian trước khi cộng trời (`0` ở tia không hợp lệ); renderer không trả được thì ném `ValueError`. `actors` khác `None` ở L2 ném `NotImplementedError`.
- **L3:** approach cung cấp thêm `ActorEditor`. Với dòng DriveStudio, actor rigid sửa được qua `instances_trans`, `instances_quats`, `instances_fv` của RigidNodes.
- **L4:** `Renderer` xử lý đúng `actors` trong từng yêu cầu mà không giữ trạng thái giữa các yêu cầu, như yêu cầu của `DynamicObject` trong proto.

Ánh xạ sang proto `SensorsimService` ở mức L4:

| Proto | drive2sim |
|---|---|
| `CameraRenderRequest.camera_intrinsics` (`CameraSpec`) | `CameraSpec` (cùng ba mô hình) |
| `sensor_pose.start_pose` / `end_pose` | `T_camera_world_start` / `T_camera_world_end`, đổi theo quy ước `Pose` của proto bằng hàm trong `core` |
| `frame_start_us`, `frame_end_us` | `timestamp_us` lấy ở giữa; pose đầu và cuối dùng cho rolling shutter |
| `dynamic_objects` | `actors` |
| `get_dynamic_objects` | `list_actors` + `get_trajectory` |

### 8.1 `trajectory.json`: quỹ đạo camera cho render L2

Stage `render.novel` ghi quỹ đạo đã render vào `render.novel/<render_id>/trajectory.json`; `d2s render novel --trajectory <file>` và tham số `trajectory_file` đọc file cùng định dạng (viết tay hoặc lấy từ lần render trước).

`<render_id>` có dạng `YYYYMMDD-HHMMSS-<4 hex>` (giờ UTC lúc gửi). Cạnh đó, `novel.json` ghi: `render_id`, `name` (nhãn người dùng đặt, có thể rỗng), `created_utc`, `params` (tham số stage của lần render), `num_frames`, `width`, `height`, `model`, `camera`, `render_ms_mean`, `peak_vram_mb`, `synthetic_timeline`, `warnings`, `coverage` và `fixer` (tuỳ chọn, render cũ không có).

- `coverage` (`NovelCoverage`): phần ảnh splat không phủ. `frames`; `image_hole_frac`, `image_hole_frac_p90` (tỉ lệ pixel alpha < 0,5 của cả ảnh, kể cả trời); với camera pinhole và khi biết độ cao mặt đường: `ground_hole_frac`, `ground_thin_frac` (alpha < 0,5 và < 0,9 trên pixel nhìn xuống mặt đường trong `ground_range_m` = 40 m) cùng phân vị 90; `assumed_road_height` (`true` nếu độ cao mặt đường là giả định camera cao 1,6 m). `null` khi renderer không trả `alpha`.
- `fixer` (`NovelFixer`, khi `fixer: true`): `video` (`novel_fixer.mp4`), `mode` (`full` hoặc `holes`), `dtype` đã dùng (`bf16`, `fp16`, `fp32`), `timestep`, `frames`, `seconds_per_image`, `mean_delta_hole`, `mean_delta_covered` (thay đổi trung bình |Δ| thang 0–1 so với ảnh render, ở pixel trống và đã phủ).
- `postprocess_error` (`string`, tuỳ chọn): lý do bước hậu xử lý lỗi/huỷ sau khi render gốc đã hoàn tất. Video gốc và metadata vẫn được liệt kê, xem và tải; stage giữ `failed`/`cancelled`, `d2s render novel` trả lỗi. Chạy tiếp cùng `render_id` và tham số tái sử dụng nguồn; thành công thì xoá trường lỗi. Lỗi trước khi render chính hoàn tất vẫn dọn thư mục dở.
- Tham số `preset: "chase"` dựng pose chase camera từ quỹ đạo camera nguồn (ARCHITECTURE mục 2.20); không dùng cùng `trajectory_file` hay offset dời, xoay khác 0 (lỗi kiểm tham số). Mặc định `opencv_pinhole` 1024×576, `fov_deg` ngang tính từ FOV dọc 50°; `width`, `height`, `fov_deg` ghi đè được. `trajectory.json` của lần render ghi pose chase đã dựng, nên dùng lại được bằng `--trajectory`.

```json
{
  "schema_version": "d2s-trajectory/0.1",
  "frame": "drivestudio_world",
  "camera": {"source_camera_id": "CAM_FRONT", "model": "opencv_pinhole", "width": 800, "height": 450},
  "fps": 10,
  "poses": [
    {"frame": 0, "timestamp_us": 1532402927647951, "T_camera_world": {"translation": [1.0, 0.0, 0.0], "rotation_wxyz": [1.0, 0.0, 0.0, 0.0]}},
    {"frame": 1, "timestamp_us": 1532402927747951, "T_camera_world": {"translation": [1.0, 0.0, 0.9], "rotation_wxyz": [1.0, 0.0, 0.0, 0.0]}}
  ]
}
```

- `frame` phải trùng `world_frame` của renderer của run; khác thì báo lỗi.
- `camera`: camera ảo; `model`, `width`, `height` để trống thì lấy của `source_camera_id` như lúc train. `fov_deg` (tuỳ chọn) đặt góc nhìn khi đổi mô hình camera, như `prepare_novel_view_render_data` của DriveStudio.
- `poses` theo thứ tự phát. `frame` (bắt buộc) là chỉ số khung của **run** (0 là khung đầu của đoạn khung run đã train); renderer dùng nó để chọn thời điểm. `timestamp_us` chỉ có khi cảnh có `timestamps.txt` (mốc thật); cảnh cũ chưa có file thì bỏ trường này, không ghi mốc giả. Khi đọc file có cả hai trường, `frame` được dùng và `timestamp_us` chỉ để đối chiếu. `frame` không cần tăng dần (đứng yên một chỗ và quay camera là hợp lệ).

## 9. Worker, Kaggle và Colab

### 9.1 Worker

Script `envs/install_xsim.sh` dựng mã nguồn XSIM đã chốt và venv riêng trong `D2S_XSIM_DIR` (mặc định `~/.cache/drive2sim/xsim`); `D2S_XSIM_PYTHON` đặt thẳng Python của worker.


Dùng cho codebase ngoài (môi trường riêng) và cho tiến trình render của viewer và server:

```
d2s-worker --job job.json --result result.json
```

`job.json` do engine ghi, worker đọc:

```json
{
  "schema_version": "d2s-job/0.1",
  "job_id": "20261112-081000-omnire-a1b2/train.external",
  "kind": "stage",
  "stage_id": "train.external",
  "params": {"codebase": "nurec", "num_iters": 30000},
  "inputs": {"scene": "data/nuscenes_scene-0061", "points_init": "cache/nuscenes_scene-0061/init.depth@0.1.0-9b03c2d1"},
  "output_dir": "runs/nuscenes_scene-0061/omnire/20261112-081000-omnire-a1b2/d2s/stages/train.external",
  "env": "nurec"
}
```

- `kind` lấy một trong: `stage` (chạy một stage), `render` (giữ model trong bộ nhớ và render cho viewer hoặc server).
- `stage_id` và `params` chỉ có khi `kind` là `stage`. `inputs` ánh xạ tên đầu vào của stage sang đường dẫn.
- `env` là tên file môi trường trong `envs/` (không có đuôi `.yml`).
- Mọi đường dẫn tương đối với `D2S_WORKDIR` (mục 10.3).
- Stage `train.xsim` chạy worker bằng `drive2sim.external.xsim.xsim_python()` với đầu vào `observations`. Worker ghi `checkpoint.pt` vào thư mục model và báo VRAM qua `result.json`; fingerprint của checkpoint gồm revision và bản vá XSIM, config native, các module adapter quyết định model (`worker.MODEL_MODULES`), gói quan sát và tham số train trừ `num_iters`, `save_every`, `preload_images`, `num_workers`. Stage `eval.xsim` cho worker render: ảnh test 8 bit vào `renders/<khung>_<camera>.png`, video vào `videos/`, `renders.json`; rồi chấm bằng tiến trình con ở môi trường chính (`python -m drive2sim.external.xsim.scoring`, ghi `scores.json`) dùng ảnh thật và mask đánh giá của gói, `compute_image_metrics` và LPIPS torchmetrics như `eval.standard`, ghi `summary.json`. Trong `videos/`, hai bộ `full_set` và `test_set` có các kênh `rgbs` và `gt_rgbs` cùng layout. Trường `frames` trong layout ghi khung cảnh, khung nguồn, timestamp microsecond và camera có ảnh. Tốc độ phát là 10 khung/giây.

`result.json` do worker ghi khi xong, kể cả khi thất bại:

```json
{
  "schema_version": "d2s-result/0.1",
  "job_id": "20261112-081000-omnire-a1b2/train.external",
  "status": "failed",
  "outputs": {},
  "duration_s": 12.5,
  "peak_vram_mb": 0,
  "error": {"code": "env_missing", "message": "Không tìm thấy môi trường envs/nurec.yml"}
}
```

- `status` lấy một trong: `succeeded`, `failed`. Thành công thì `outputs` ánh xạ tên đầu ra sang đường dẫn và `error` là `null`.
- `error.code` là `snake_case`, dùng chung bảng mã với API (mục 11.3); `error.message` bằng tiếng Việt, hiện thẳng cho người dùng.
- Trong lúc chạy, worker in ra **stdout** mỗi dòng một JSON, trường `event` lấy một trong:

| `event` | Các trường | Nghĩa |
|---|---|---|
| `progress` | `fraction` (0–1), `message` | Tiến độ |
| `metric` | `name`, `value`, `step` | Một giá trị metric trong lúc train |
| `log` | `level` (`info` / `warning` / `error`), `message` | Dòng log cho người đọc |

  Dòng nào không phải JSON thì engine coi là `log` mức `info`. Log của thư viện ngoài đi ra **stderr**.
- Mã thoát: `0` thành công; khác `0` thất bại. Engine đọc `result.json` trước, mã thoát sau; không có `result.json` thì coi là lỗi `worker_crashed`.
- Worker nhận **SIGTERM** là yêu cầu dừng: ghi `result.json` với `status: failed`, `error.code: cancelled`, rồi thoát.

### 9.2 Gói job cho Kaggle

Kiểu lưu mask trong RAM/VRAM của loader không làm đổi gói job hoặc PNG: `CameraData`
giữ các mask nhị phân bằng boolean nhưng `get_image` vẫn trả mask float32 như trước,
kể cả sau resize. Không đổi tham số `preload_device`, độ phân giải, split hay khoá cache.
Khi khởi tạo vật, màu LiDAR đã lọc theo khung được dùng lại giữa các box; điểm, màu,
thứ tự và cách lấy mẫu vẫn như trước, không đổi checkpoint hoặc khoá cache.

Các ô cài môi trường và chạy pipeline chuyển từng dòng stdout/stderr của Bash sang log
notebook ngay khi nhận được, qua hàm Python `_run_shell`; không dùng `%%bash` vì IPython 7
giữ log tới cuối ô. Hai luồng của Bash được ghép thành một luồng; lỗi lệnh vẫn làm ô báo lỗi
theo mã thoát. Riêng ô chạy pipeline giữ quy tắc đóng gói output khi run lỗi như dưới đây.

Run được tạo trên máy (`executor: kaggle`) rồi đẩy lên Kaggle bằng `d2s kaggle push` (`d2s run start --executor kaggle` tự gọi). Gói job là vài file JSON nhỏ, nhúng thẳng vào notebook sinh từ `drive2sim/kaggle/templates/run.ipynb`:

```
bundle/
├── run.json          # run.json đã tạo trên máy: approach, lựa chọn, tham số từng stage
├── split.json        # split của run
├── scene_ref.json    # {"scene_id", "converter_version", "kaggle_dataset"}
└── resume.json       # {"kernels": các notebook của tối đa 5 lần đẩy trước, mới nhất trước; [] ở lần đầu}
```

- **Cảnh** được upload một lần thành dataset private `<người dùng>/d2s-scene-<cảnh>-<commit converter>` (mục 10.1, ví dụ `d2s-scene-nuscenes-0061-96876ad`); ingest lại bằng converter khác thì upload dataset mới. Dataset đặt theo tên cũ `d2s-<hash8 của scene_id@converter_version>` vẫn được dùng lại, không upload lại. Run có stage `prep.smpl` (OmniRe dựng người) cần file mô hình SMPL `SMPL_NEUTRAL.pkl`, có bản quyền nên không đi kèm repo: người dùng upload file thành dataset private tên `d2s-model-smpl` (mục 10.1). `kaggle push` gắn thêm dataset `<tài khoản đang đăng nhập>/d2s-model-smpl`, nên đổi tài khoản Kaggle không phải đổi cấu hình; biến `D2S_KAGGLE_SMPL_DATASET=<tài khoản>/<tên>` ghi đè, ví dụ để dùng dataset tài khoản khác chia sẻ. Tài khoản đang đăng nhập không thấy dataset đó thì `kaggle push` từ chối trước khi đẩy notebook. Trước khi đẩy notebook, `kaggle push` chờ dataset ở trạng thái `ready` (tối đa 15 phút), vì notebook chạy khi dataset còn đang xử lý sẽ không thấy cảnh.
- **Code**: notebook `git clone --branch <branch>` đúng repo (remote `origin`, hoặc biến `D2S_KAGGLE_REPO`) rồi checkout đúng commit, nên commit phải có trên **chính remote đó** và remote phải có nhánh `<branch>`; `kaggle push` từ chối nếu không (commit chỉ có trên remote khác, ví dụ `fork`, cũng bị từ chối). URL không thuộc remote nào của repo thì không kiểm tra được.
- **Notebook** `<người dùng>/d2s-<cảnh>-<approach>-<biến thể>-<4 hex của run>-<lần đẩy>` (mục 10.1, ví dụ `d2s-nuscenes-0061-omnire-3dgs-fastgs-453a-1`), private, có GPU (`machine_shape` mặc định `NvidiaTeslaT4`, đổi bằng `--accelerator`) và internet. Notebook in phiên bản GPU và PyTorch, clone đúng commit, cài môi trường chính bằng `envs/install_main.sh` (cài lại PyTorch 2.4.1 + CUDA 12.1, build gsplat-geer, nvdiffrast, pytorch3d cho đúng compute capability của GPU phiên đó), rồi chạy `d2s kaggle run bundle/ --workdir /kaggle/working --input-root /kaggle/input`. Các ô lệnh shell chạy bằng `%%bash` với `set -e`: clone hay cài lỗi thì notebook dừng và kết thúc với trạng thái `error`.
- `d2s kaggle run` tìm cảnh dưới `--input-root` theo `manifest.yaml` (không giả định đường dẫn gắn của Kaggle), dựng `data/<scene_id>/` bằng symlink tới từng mục của cảnh, ghi `splits/` mới, rồi chạy run như `run resume`. Kết quả ở `/kaggle/working/runs/` và `/kaggle/working/cache/` theo đúng cấu trúc mục 5 và 6; ô chạy run luôn xoá `data/` và mọi symlink sau khi run kết thúc, kể cả khi run lỗi, để output chỉ còn kết quả và lần đẩy sau chạy tiếp được; mã lỗi của run được trả lại sau khi dọn.
- **Chạy tiếp**: phiên bị ngắt thì `d2s kaggle pull` rồi `d2s kaggle push` lần nữa. Lần đẩy sau gắn output của tối đa 5 lần đẩy trước (`kernel_sources`) và ghi tên chúng vào `resume.json`, mới nhất trước; `d2s kaggle run` chọn lần mới nhất có `run.json` của run (lần gần nhất có thể lỗi trước khi ghi được gì, ví dụ lúc cài môi trường) rồi chép run và cache trong output đó vào thư mục làm việc trước khi chạy, nên stage đã xong không chạy lại và `train.drivestudio` chạy tiếp từ `checkpoint_resume.pth`. `d2s kaggle push --rerun <stage>` (lặp được) chạy lại stage đó dù lần trước đã xong, ví dụ `--rerun eval.standard` để đo lại bằng code mới mà không train lại: `resume.json` có thêm `rerun`, và `materialize` gọi `reset_stage` ngay sau khi chép run của lần trước (lần gọi sau, ví dụ `--prepare-only` rồi chạy, không đặt lại). Run chưa đẩy lần nào hoặc không có stage đó thì `push` từ chối. `d2s kaggle push --pytest` thêm một ô sau ô chạy run: cài `pytest`, `httpx` vào môi trường chính nếu thiếu, chạy toàn bộ pytest (như `make test-gpu`, cùng phiên GPU nên không cài môi trường lần nữa), in 60 dòng cuối vào log và chép log đầy đủ vào `d2s/pytest_gpu.log` của từng run; test lỗi không làm notebook lỗi.
- **Dùng lại cache của run khác**: mỗi lần đẩy, `push` tìm trong `run.json` trên máy (run đã tải về) các run Kaggle khác cùng cảnh, đẩy bằng cùng tài khoản, có stage cache (`prep.masks_segformer`, `prep.smpl`...) cùng `stage_id`, cùng tham số, đã xong; notebook mới nhất của các run đó (bỏ notebook đã xoá hoặc đang chạy, mỗi stage một run, mới nhất trước) được gắn thêm vào `kernel_sources`. `d2s kaggle run` chép mọi mục `cache/<cảnh>/<khoá>/` có `artifact.json` trong các output đã gắn mà thư mục làm việc chưa có (chép, không symlink, để output notebook này cũng có cache); engine so khoá cache đầy đủ như trên máy, khớp thì dùng lại, không thì chạy stage như thường. Với nuScenes `scene-0061` việc này bỏ được khoảng 1,6 giờ GPU (mask 27 phút, SMPL 72 phút ở run `b8a9`).
- **Hai run một notebook**: `d2s kaggle push RUN1 RUN2` (chỉ với máy `NvidiaTeslaT4`, có 2 GPU T4 15 GB) đẩy hai run vào một notebook `<người dùng>/d2s-<cảnh>-pair-<4 hex run 1>-<4 hex run 2>-<lần đẩy lớn nhất>`. Gói job nhúng dạng `{run_id: gói}`, mỗi run một thư mục `/kaggle/tmp/bundle/<run_id>/`. Ô chạy run gọi `d2s kaggle run <gói> --prepare-only` lần lượt cho từng run (dựng cảnh, chép cache và run chạy tiếp, không chạy; hai tiến trình dựng cùng lúc sẽ tranh nhau tạo symlink), rồi chạy hai run song song, run thứ i với `CUDA_VISIBLE_DEVICES=i`, log mỗi dòng có tiền tố 4 hex của run; mã lỗi là 1 nếu có run lỗi. Notebook đặt `D2S_CACHE_WAIT_S=43200`: run cần khoá cache mà run kia đang ghi thì chờ (kiểm tra 30 giây một lần) rồi dùng lại kết quả, thay vì lỗi `CacheBusyError` (không đặt biến thì engine báo lỗi ngay như trước). Quota GPU của Kaggle tính theo giờ phiên, nên hai run tốn giờ như một. Mỗi run giữ `kaggle.json` riêng trỏ cùng notebook; đẩy lại thì mỗi run chạy tiếp từ output của chính nó, riêng hay đôi đều được. `pull` một run tải output một lần và ghép luôn run kia (đánh dấu cả hai đã tải); `pull --light` vốn đọc kết quả nhỏ của mọi run trong log.
- **Cache cho tài khoản mới**: output notebook chỉ tài khoản đã chạy mới đọc được. Stage cache nào không notebook nào cùng tài khoản có (lần đẩy đầu, không phải chạy tiếp) mà máy có cache cùng tham số (`cache/<cảnh>/<khoá>/` có `artifact.json`, của run đã tải về) thì `push` upload các thư mục đó thành dataset private `<người dùng>/d2s-cache-<cảnh>-<8 hex băm các khoá>` (chép bằng hard link khi được) và gắn qua `dataset_sources`; `d2s kaggle run` chép sang như với output notebook. Dataset cùng tên đã có thì dùng lại, không upload lại.
- **Dùng lại môi trường đã build**: notebook đặt `D2S_WHEEL_SOURCES=/kaggle/input` và `D2S_WHEEL_CACHE=/kaggle/working/wheels` cho `envs/install_main.sh`. Mỗi gói build từ mã nguồn (gsplat-geer, nvdiffrast, fused-ssim, pytorch3d, detectron2, neural_renderer) có khoá = băm(gói kèm commit, bản PyTorch, `TORCH_CUDA_ARCH_LIST`, bản Python); có `wheels/<khoá>/*.whl` trong đầu vào thì cài thẳng, không thì build bằng `pip wheel` rồi cài; cả hai trường hợp đều chép wheel vào `wheels/<khoá>/` của output. Chỉ cài CUDA 12.8 riêng khi thật sự phải build. `push` gắn thêm notebook mới nhất đã xong của cùng tài khoản (thử tối đa 5 notebook, bỏ notebook đã xoá hoặc đang chạy) vào `kernel_sources` làm nguồn wheel. `pull` không tải `wheels/`. Ở run `90dd` lần 2, clone và cài môi trường mất 31 trong 61 phút của notebook.
- **Lệnh hỏi trạng thái** (`kaggle kernels status`, `kaggle datasets status`) dừng sau 5 phút và báo lỗi (đã gặp lệnh treo hơn 30 phút); lệnh khác dừng sau 6 giờ.
- **Kết quả nhỏ trong log**: ô cuối của notebook in `run.json`, `env.json`, các file `done`, `summary.json`, `*metrics*.json`, `train_stats.json`, `profile_step*.json`, `densify_stats.jsonl`, `pytest_gpu.log` của run (mỗi file tối đa 4 MB) vào stderr của tiến trình sau chữ `D2S_RUN_LIGHT` (base64 của JSON `{đường dẫn: nội dung}`). Run lỗi thì ô cuối chỉ in cảnh báo, không trả mã lỗi, nên notebook vẫn kết thúc `complete`: Kaggle âm thầm bỏ khỏi `kernel_sources` mọi notebook có lần chạy cuối lỗi (đã thử với notebook thật ngày 27/11/2026), và khi đó lần đẩy sau không gắn được output để chạy tiếp hay lấy wheel. Trạng thái thật của run nằm trong `run.json`; `d2s kaggle status` nhắc đọc nó bằng `pull --light` khi notebook `complete`. Chỉ lỗi ở bước clone, cài môi trường (ô `%%bash` có `set -e`) mới làm notebook kết thúc `error`. Nguồn wheel và nguồn cache lấy từ run khác chỉ chọn notebook `complete`. `d2s kaggle pull <run_id> --light` đọc chúng bằng một lệnh `kaggle kernels logs` và ghép như `pull`, không đánh dấu đã tải (`pulled_utc`), nên `pull` vẫn tải đủ sau; từ chối khi run đã tải đủ. Lý do: output đầy đủ có hàng nghìn file, tải mất cỡ một giờ và dễ bị 429.
- `d2s kaggle pull` tải output rồi ghép vào `d2s/` của run: mỗi stage có trong bản Kaggle thay stage cùng tên trên máy; stage chỉ có trên máy (ví dụ `export.preview` chạy trên máy sau lần tải trước) được giữ lại và nối vào cuối `run.json`; `env.json` lấy theo Kaggle cộng các máy chỉ có trên máy; `kaggle.json` giữ nguyên. Chép thêm các kết quả cache máy chưa có, không ghi đè cache đã có; cache máy đã có thì không tải (`--file-pattern` loại `cache/<cảnh>/<stage>@<khoá>/` đã có, vì lệnh `kaggle` tải từng file một và cache mask có hàng nghìn file). Từ chối khi run đang chạy trên máy.
- **Gói output** (`drive2sim/kaggle/packing.py`, từ 21/11/2026): ô cuối của notebook gói `runs/` thành `d2s-pack/runs.tar` và mỗi mục `cache/<cảnh>/<stage>@<khoá>/` thành `d2s-pack/cache/<cảnh>/<stage>@<khoá>.tar` (không nén, bỏ mục `.partial`); file rời vẫn giữ để notebook sau gắn output làm input đọc thẳng. `pull` tải `d2s-pack/` trước (bỏ gói của mục cache máy đã có), bung ra đúng cây `runs/`, `cache/` rồi ghép như trên; Nếu bước gói lỗi thì xoá toàn bộ gói đã tạo; output không có gói (notebook cũ, hoặc bước gói lỗi) thì tải file rời như trước. Gói từ chối đường dẫn hay link trỏ ra ngoài thư mục đích. Lý do: lệnh `kaggle kernels output` tải từng file một, khoảng 0,7 giây mỗi file; run `82bc` (cảnh mới, chưa có cache trên máy) tải 11.570 file mask (51 MB) mất 2 giờ 15 phút, còn gói của chúng là một file 47 MB, gói trong 1,9 giây.
- **Trạng thái lần hỏi gần nhất**: mỗi lần Studio (vòng theo dõi, tab Kaggle) hay `d2s kaggle status` hỏi được trạng thái notebook, `kaggle.json` ghi `remote_status` (`running`, `complete`...) và `checked_utc`. `run.json` trên máy vẫn `pending` tới khi tải về; Studio dựa vào `remote_status` để hiện "đang chạy", "xong trên Kaggle, chưa tải về", "chưa đẩy lên" (`frontend/src/runStatus.ts`). Run đẩy bằng tài khoản Kaggle khác không hỏi được nên hiện "trên Kaggle, chưa rõ trạng thái".
- **Tài khoản**: run dùng tài khoản mà lệnh `kaggle` đang đăng nhập (`kaggle config view`), ghi vào `kaggle.json` (`username`). Notebook, dataset đều private, nên đổi khoá API sang tài khoản khác thì `kaggle status`, `kaggle pull` báo rõ run đã đẩy bằng tài khoản nào để đổi lại khoá, và `kaggle push` không chạy tiếp run đó (tài khoản mới không đọc được notebook cũ); xoá `kaggle.json` của run để chạy lại từ đầu bằng tài khoản mới. `kaggle.json` ghi cả `kernels`: notebook của mọi lần đẩy, cũ trước mới sau, để lần đẩy sau gắn đúng output các lần trước; file ghi trước khi có trường này thì tên các lần trước dựng lại theo quy tắc cũ `d2s-<hash8 của run_id>-<lần đẩy>`.

Chưa chạy thật: cờ của lệnh `kaggle` đã kiểm với Kaggle CLI 2.2.5, còn ô cài phụ thuộc trong notebook phụ thuộc câu hỏi mở về phiên bản PyTorch (ARCHITECTURE mục 8).

### 9.3 Chạy trên Colab

Run được tạo trên máy (`executor: colab`) rồi đẩy lên một VM Google Colab bằng `d2s colab push` (`d2s run start --executor colab` tự gọi). Tool lái Colab qua lệnh `colab` (gói `google-colab-cli`, đọc cách dùng từ `colab --help` và mã nguồn bản 0.7.5); code ở `drive2sim/colab/`. Colab dùng **cùng gói job** như Kaggle (mục 9.2, `write_bundle`) và **cùng lệnh** `d2s kaggle run` trên VM, nên cùng một run cho ra cùng thư mục run và cache; chỉ khác cách đưa code, dữ liệu lên và lấy kết quả về:

```
/content/d2s/                    trên VM, mất khi phiên mất
├── repo/                        git clone --recurse-submodules --branch <branch> <url>, checkout <commit>
├── venv/                        Python 3.10 (uv venv), cài bằng envs/install_main.sh; env.done ghi khoá của lần cài
├── input/<tên dataset cảnh>/<scene_id>/   cảnh, cùng tên với dataset cảnh trên Kaggle (d2s-scene-<cảnh>-<commit>)
├── work/                        thư mục làm việc của job: data/, runs/, cache/, smpl_models/SMPL_NEUTRAL.pkl
├── bundles/<job>/               gói job: run.json, split.json, scene_ref.json ("kaggle_dataset": null), resume.json ({"kernels": []})
├── jobs/<job>.{sh,log,pid,exit} job.sh (từ drive2sim/colab/templates/job.sh), log, pid, mã thoát
├── upload/, out/<job>/          phần file đang upload; output đã gói chờ tải về
```

- **Phiên**: mặc định tên `d2s`, GPU `T4` (`--session`, `--gpu`: `T4`, `L4`, `G4`, `A100`, `H100`); phiên cùng tên đang có thì dùng lại (môi trường đã cài, cảnh đã upload), phiên đó phải có GPU. Một phiên chạy một job một lúc: `push` từ chối khi VM còn job đang chạy.
- **Code**: như Kaggle (mục 9.2), commit phải có trên remote VM clone (`origin`, hoặc biến `D2S_COLAB_REPO`). Môi trường cài vào venv Python 3.10 chứ không vào Python của Colab, vì `requirements.txt` chốt `numpy==1.23.5` chỉ có tới Python 3.11. Cài lại khi `envs/install_main.sh` hoặc `requirements.txt` đổi.
- **Cảnh**: gói thành tar (không nén, theo symlink), upload một lần cho mỗi phiên. **SMPL** (run có `prep.smpl`): `push` tìm `SMPL_NEUTRAL.pkl` trên máy như run trên máy (`D2S_SMPL_MODEL`, `<thư mục làm việc>/smpl_models/`, `<repo>/smpl_models/`) rồi upload thẳng vào `work/smpl_models/` của VM; file không đi qua git hay Drive; thiếu thì từ chối. Upload và download đi qua API nội dung của Jupyter (cả file trong một request), nên file được cắt thành phần 32 MiB, ghép lại trên VM (hoặc trên máy) và kiểm tra sha256; thư mục đích được tạo trước (API báo 500 khi thư mục chưa có). Khi `colab download` lỗi (đã gặp phiên mà API nội dung trả 500 cho mọi file, kể cả vài byte, trong khi `colab exec` vẫn chạy), phần đó được đọc trên VM qua `colab exec` và in ra base64 kèm MD5; các lần tải sau của cùng client đi thẳng đường này (`ColabClient.download`). Run không dùng Google Drive: `colab drivemount` cần người bấm đồng ý trên trang Google, không tự động được. Drive chỉ dùng để lấy dữ liệu gốc vào máy qua Studio (`drive2sim/colab/drive.py`, route `/api/colab/drive/...` ở mục 11.1): một phiên CPU mount Drive, người dùng đồng ý một lần, rồi file được đọc trên VM theo phần 32 MiB (kèm MD5) và tải về như trên.
- **Tài khoản Google**: lệnh `colab` giữ một token Google trong keyring; phiên Colab và Drive theo tài khoản đó. `drive2sim/colab/accounts.py` xem, chuyển và thêm tài khoản; phần đọc ghi token chạy trong `drive2sim/colab/account_helper.py` bằng Python của google-colab-cli (đường dẫn lấy từ dòng `#!` của lệnh `colab`), vì cần mã đăng nhập của gói đó (hàm nội bộ của bản 0.8.0; bản khác chưa kiểm tra). Token của các tài khoản đã đăng nhập lưu ở `~/.config/drive2sim/colab_accounts.json` (quyền `600`, không nằm trong thư mục làm việc). Thêm tài khoản: tool in đường dẫn đăng nhập Google, người dùng mở trong trình duyệt bất kỳ, đăng nhập và dán mã xác thực Google hiện ra; tool lưu token vào keyring của lệnh `colab` và chuyển sang tài khoản đó. Đổi tài khoản không ảnh hưởng run đang chạy trên phiên cũ, nhưng phiên đó không còn thấy được khi đã chuyển sang tài khoản khác.
- **Phiên bản google-colab-cli**: `colab version` và `colab update` (chỉ kiểm tra) cho bản đang cài và bản mới nhất; cập nhật bằng `uv tool upgrade google-colab-cli` (không có `uv` thì `colab update --install`).
- **Job** chạy **tách khỏi kết nối**: một đoạn Python gửi qua `colab exec` chép `job.sh` và gói job lên rồi chạy `bash job.sh ...` trong một session riêng, log ra `jobs/<job>.log`, mã thoát ghi vào `jobs/<job>.exit`. `job.sh` in GPU, clone, cài môi trường, chạy `d2s kaggle run bundles/<job> --workdir work --input-root input/<tên dataset cảnh>`, rồi xoá symlink trong `runs/` và `cache/` như notebook Kaggle. Tham số của job ghi thẳng vào lệnh, không dùng `colab exec --env` (biến giữ lại trong kernel cho mọi lần gọi sau). Tên job `<run_id>-<lần đẩy>`.
- **Theo dõi**: `d2s colab status` và Studio đọc trạng thái và 40 dòng log cuối bằng một `colab exec` ngắn; `d2s colab logs --follow` đọc log theo từng đoạn tới khi job xong, lần đọc lỗi thì thử lại (tối đa 20 lần liên tiếp), job vẫn chạy khi việc đọc dừng. Trạng thái job: `running`, `succeeded`, `failed` (mã thoát khác 0), `died` (tiến trình mất mà không ghi mã thoát), `lost` (phiên đã mất, hoặc phiên cùng tên là VM mới không có job này), `stopped` (tool đã tắt phiên sau khi tải kết quả về; không hỏi Colab nữa).
- `d2s colab pull` gói `runs/<...>/<run_id>` và các cache mà `run.json` trên VM dùng thành tar, cắt phần, tải về, kiểm tra sha256 rồi ghép **đúng như** `d2s kaggle pull` (mục 9.2, `drive2sim/engine/remote.py`); `colab.json` trên máy giữ nguyên. Từ chối khi job còn chạy hoặc run đang chạy trên máy. Run `succeeded` thì tắt phiên sau khi tải (trừ khi `--keep-session`, hoặc còn run khác của cùng phiên chưa tải về); run lỗi thì giữ phiên để chạy tiếp nhanh. `d2s colab stop` tắt phiên.
- **Mất phiên** (Colab thu hồi VM, hết giờ, bị tắt): mọi thứ trên VM mất, gồm kết quả chưa tải về. Lệnh nào gặp cũng báo rõ, ghi `lost_utc` vào `colab.json` và Studio thôi theo dõi run đó. Chạy tiếp: `d2s colab push` lần nữa tạo phiên mới, upload lại cảnh và **bản run trên máy** (thư mục run và cache nó dùng, nếu run đã có kết quả tải về), nên stage đã tải về không chạy lại. Phiên còn sống thì lần đẩy sau chạy tiếp từ bản trên VM (mới hơn), không upload run.
- `d2s/colab.json` trong thư mục run:

```json
{"session": "d2s", "gpu": "T4", "attempt": 1, "job": "20261112-081000-omnire-a1b2-1", "commit": "c0ffee...", "branch": "drive2sim", "pushed_utc": "2026-11-14T10:00:00+00:00", "pulled_utc": null, "lost_utc": null, "stopped_utc": null}
```

Chưa chạy thật: mọi đoạn mã chạy trên VM đã chạy trong test với một VM giả (thư mục tạm), nhưng chưa chạy trên Colab; giới hạn kích thước một request upload của Colab, thời gian cài môi trường trên VM và việc `uv venv --python 3.10` trên Colab chưa kiểm tra.

### 9.4 Ingest trên Kaggle

Dữ liệu gốc lớn (ví dụ KITTI-360 đủ khung, khoảng 8,8 GB một chuỗi) không cần nằm trên máy, và cảnh ingest từ nó không cần upload từ máy. Dữ liệu gốc là một dataset private hoặc output của một notebook trên Kaggle; `d2s kaggle ingest <nguồn> [--path <thư mục con>] [tuỳ chọn của scene ingest]` ingest ngay trên Kaggle (`drive2sim/kaggle/ingest.py`):

- **Notebook** `<người dùng>/d2s-ingest-<nguồn>[-<số của --sequence>]`, hoặc `d2s-ingest-<--scene>` khi đặt `--scene` (mục 10.1, ví dụ `d2s-ingest-nuscenes-mini-0061`), private, chỉ CPU, có internet, sinh từ `drive2sim/kaggle/templates/ingest.ipynb`. Chạy lại cùng lệnh thì dùng lại notebook: đang chạy thì chờ tiếp, đã xong thì chỉ tải về, lỗi hoặc chưa có thì đẩy (lại). Notebook ghi nguồn, `--path` và tuỳ chọn vào `ingest_result.json`; cùng tên mà khác tham số thì lệnh từ chối (đẩy lại sẽ ghi đè output mà run cũ đang dùng) và bảo đặt `--scene` khác.
- **Converter đổi đầu ra**: notebook đã xong mà `manifest.yaml` của nó là cảnh cũ (mục 2.2) thì lệnh **không** đẩy lại notebook đó (run cũ còn gắn output của nó) mà dùng notebook `<tên trên>-c<phiên bản đầu ra hiện tại>` (ví dụ `d2s-ingest-kitti360-0003-c2`), theo đúng luật dùng lại ở trên; chạy lại cùng lệnh thì đi đúng con đường đó. Notebook mới vẫn ra cảnh cũ (commit đẩy lên chưa có converter mới) thì báo lỗi. Hậu tố chỉ có khi phiên bản > 1, nên notebook đã có giữ tên. Cảnh cùng `scene_id` đã có trên máy mà là cảnh cũ thì lệnh không tự thay (split, cache, run cũ làm từ dữ liệu cũ): báo xoá cảnh cũ bằng `d2s scene delete` rồi chạy lại lệnh (notebook mới đã xong nên chỉ tải về), hoặc đặt `--scene` khác. Nguồn là dataset (`kaggle datasets` thấy nó) thì gắn qua `dataset_sources`, không thì coi là notebook và gắn qua `kernel_sources`.
- Notebook clone đúng commit như mục 9.2 (không cần submodule), cài môi trường nhẹ trong venv Python 3.10: tool, numpy 1.23.5, PyTorch 2.4.1 bản CPU (mã tiền xử lý import torch), `nuscenes-devkit` 1.2.0, OpenCV. Nó tìm thư mục nguồn theo tên dưới `/kaggle/input` (sâu tối đa ba mức), chạy `d2s scene ingest <nguồn>/<--path> --workdir /kaggle/working <tuỳ chọn>`, rồi chỉ giữ `data/<scene_id>/` và `ingest_result.json` (`scene_id`, `commit`, `exit_code`, `source`, `path`, `args`) trong output. Mã thoát 1 (báo cáo kiểm tra có lỗi) vẫn giữ cảnh để xem báo cáo.
- Lệnh chờ notebook xong (hỏi mỗi 60 giây, tối đa 6 giờ), đọc **chỉ** kết quả và **file nhỏ của cảnh** (`drive2sim/kaggle/scene_files.py`: file text ở cấp gốc như `manifest.yaml`, `frame_ids.txt`, cộng `reports/*.json`, `intrinsics/`, `extrinsics/`, `ego_pose/`, `lidar_pose/`; tối đa 32 MB) từ **log** của notebook (`kaggle kernels logs`): notebook ghi chúng vào stderr của tiến trình sau chữ `D2S_INGEST_LIGHT`, dạng base64 của JSON `{"result", "files"}` chia thành các dòng `D2S_INGEST_LIGHT <i>/<n> <đoạn>` dài tối đa 4000 byte, mỗi dòng một lần ghi (`write_log_lines`): ghi nguyên tử nên stdout không chen vào giữa; máy ghép theo số thứ tự, thiếu đoạn hoặc hỏng thì đẩy lại notebook. Log của notebook cũ (một dòng) vẫn đọc được. Không dùng `kaggle kernels output --file-pattern`, vì lệnh đó liệt kê mọi file của output trước khi lọc, và với cảnh lớn (KITTI-360 0003: khoảng 17 000 file) bị Kaggle trả 429. Notebook đã xong mà log không có dòng này (template cũ) thì đẩy lại. Ghi vào `data/<scene_id>/` cùng `kaggle_scene.json`; file đã có trên máy không bị ghi đè. Viewer ở chế độ renderer gốc (Render GPU, ảnh chính xác của Gói xem trước) không đọc ảnh, LiDAR, chỉ cần pose, calib, nên xem được model của cảnh này trên máy. Notebook private, nên mỗi tài khoản Kaggle cần notebook ingest của riêng nó: chạy lệnh bằng tài khoản thứ hai (dữ liệu gốc là dataset đã chia sẻ cho tài khoản đó) thì thêm một mục vào `kaggle_scene.json`, với điều kiện manifest giống cảnh đã có (bỏ qua phiên bản converter); cảnh cùng tên mà ingest trên máy, hoặc manifest khác, thì từ chối. Mã thoát 1 nếu báo cáo có lỗi.
- `kaggle push` của run trên cảnh có `kaggle_scene.json` không upload cảnh: notebook train gắn output của notebook ingest qua `kernel_sources` (trước các notebook chạy tiếp), `kaggle.json` ghi notebook đó ở trường `dataset`; `d2s kaggle run` tìm cảnh theo `manifest.yaml` như mục 9.2. `push` lấy notebook ingest của đúng tài khoản lệnh `kaggle` đang đăng nhập; tài khoản đó chưa ingest thì từ chối và chỉ lệnh cần chạy.
- Cảnh như vậy không chạy được trên máy hay Colab (máy không có ảnh): `run start` với `--executor local` hoặc `colab` báo lỗi, `scene validate` cũng vậy.
- **Lấy bù pose, calib** cho cảnh ingest trước khi notebook in chúng (máy chỉ có `manifest.yaml`, `reports/`): `d2s kaggle scene-files <scene_id>` đẩy notebook CPU `<người dùng>/d2s-files-<phần sau d2s-ingest->` (sinh từ `templates/scene_files.ipynb`) gắn output notebook ingest của tài khoản đang đăng nhập qua `kernel_sources`. Notebook tìm cảnh theo `manifest.yaml` dưới `/kaggle/input`, in file nhỏ sau chữ `D2S_SCENE_FILES` (base64 của JSON `{"scene_id", "files"}`), không ingest lại, không ghi output; lệnh đọc log rồi ghi file còn thiếu. Dùng lại notebook đã xong; cảnh đã đủ thì không đẩy gì. Render GPU thiếu pose, calib thì báo đúng lệnh này.

```json
{"kernels": [{"username": "alice", "kernel": "alice/d2s-ingest-nuscenes-mini-0061", "source": "alice/d2s-nuscenes-mini-raw", "commit": "c0ffee...", "pulled_utc": "2026-11-15T10:00:00+00:00"}]}
```

Đã chạy thật 15/11/2026 với nuScenes `scene-0061` (ô cài môi trường chạy được trên CPU Kaggle). Chưa train run nào từ cảnh ingest trên Kaggle.

## 10. Quy tắc đặt tên và CLI

### 10.1 Định danh

| Định danh | Mẫu | Ví dụ |
|---|---|---|
| `scene_id` | `<dataset>_<sequence_id>`; chỉ gồm `a-z 0-9 _ -`, chữ thường | `nuscenes_scene-0061`, `waymo_10017090168044687777` |
| `split_id` | `every<N>_<nhóm camera>` với chiến lược `every_nth_frame:N`; `custom_<tên>` với chiến lược `custom`. Nhóm camera: `allcams` (mọi camera trong manifest), `front1` / `front3` (camera trước và hai bên), hoặc `<k>cams` (k camera theo thứ tự trong manifest). Cảnh có cả camera pinhole lẫn mắt cá (theo `CAMERA_TRACK`, ví dụ KITTI-360) thì tên tự đặt ghi loại ống kính của các camera đã chọn và số camera: `pinhole<k>`, `fisheye<k>` hoặc `mixed<k>` (từ 16/11/2026; split đã tạo giữ tên cũ) | `every8_allcams`, `every10_front3`, `every8_pinhole2`, `every8_mixed4`, `custom_night_a` |
| `approach_id` | `snake_case`, tên method, không chứa lựa chọn của mục cấu hình | `omnire`, `streetgs` |
| Tên mục cấu hình | `snake_case`, danh từ ngắn | `init`, `renderer`, `campose`, `fastgs` |
| Tên preset | `snake_case`, mô tả mục đích | `paper`, `no_lidar`, `fisheye` |
| `stage_id` | `<nhóm>.<tên>`; nhóm là một trong `prep`, `init`, `train`, `eval`, `render`, `export`; tên là `snake_case` | `prep.masks_segformer`, `init.depth`, `export.ply_world` |
| `run_id` | `<YYYYMMDD-HHMMSS>-<approach_id>-<4 ký tự hex>` | `20261112-081000-omnire-a1b2` |
| `cache_key` | `<scene_id>/<stage_id>@<version>-<hash8>` | `nuscenes_scene-0061/init.depth@0.1.0-9b03c2d1` |
| Id camera, LiDAR | Giữ nguyên id của nguồn, không đổi tên | `CAM_FRONT`, `camera_front_wide_120fov` |
| `schema_version` | `d2s-<loại>/<major>.<minor>` | `d2s-run/0.1` |
| Notebook train trên Kaggle | `d2s-<cảnh>-<approach>-<biến thể>-<4 hex của run>-<lần đẩy>`. `<cảnh>` là `<dataset>-<số cuối của chuỗi gốc>`; `<biến thể>` là lựa chọn của mọi mục chọn (renderer luôn có) cộng các mục bật/tắt khác mặc định (bật: tên mục, tắt: `no-<tên>`), `base` nếu không có gì. Tối đa 50 ký tự (giới hạn của Kaggle): quá thì bỏ tiền tố `d2s-`, rồi bỏ nguyên từ ở cuối biến thể (`drive2sim/kaggle/names.py`) | `d2s-nuscenes-0061-omnire-3dgs-fastgs-453a-1`, `d2s-nuscenes-0061-omnire-3dgeer-fastergs-8d9c-2` |
| Dataset cảnh trên Kaggle, thư mục cảnh trên VM Colab | `d2s-scene-<cảnh>-<commit converter>` | `d2s-scene-nuscenes-0061-96876ad` |
| Notebook ingest trên Kaggle | `d2s-ingest-<nguồn bỏ d2s-, raw>[-<số của --sequence>]`, hoặc `d2s-ingest-<--scene>`; thêm `-c<phiên bản đầu ra>` khi notebook tên đó ingest bằng converter cũ (chỉ khi phiên bản > 1, mục 9.4) | `d2s-ingest-nuscenes-mini-0061`, `d2s-ingest-kitti360-0003`, `d2s-ingest-kitti360-0003-c2` |
| Dataset dữ liệu gốc trên Kaggle (người dùng tạo) | `d2s-raw-<dataset>-<phần>` | `d2s-raw-kitti360-0003`, `d2s-raw-nuscenes-mini` |
| Dataset mô hình trên Kaggle (người dùng tạo, có bản quyền riêng) | `d2s-model-<tên>` | `d2s-model-smpl` (tìm theo tài khoản đang đăng nhập; `D2S_KAGGLE_SMPL_DATASET` ghi đè) |

### 10.2 File và thư mục

- File người viết tay hoặc sửa tay dùng YAML: `manifest.yaml`, `<approach_id>.yaml`. File tool ghi ra dùng JSON: `run.json`, `summary.json`, `env.json`, `artifact.json`, `validation.json`, file split.
- Mảng số dùng NPZ; mask PNG; video MP4 H.264; Gaussian PLY.
- Tên file và thư mục: `snake_case`, chữ thường. Thư mục của một stage đặt đúng theo `stage_id`.
- Mã Python: module `snake_case`; lớp `PascalCase`; lớp stage đặt theo `<Nhóm><Tên>Stage`, ví dụ `PrepMasksSegformerStage` cho `prep.masks_segformer`. Quy tắc đặt tên đầy đủ cho module, lớp, hàm, biến, tham số ở `AGENTS.md` mục 4.2.
- Package Python có `__init__.py`; thư mục chưa có file giữ trong git bằng `.gitkeep`, xoá `.gitkeep` khi thư mục đã có file.
- File môi trường trong `envs/`: `main.yml` cho môi trường chính, `<codebase>.yml` cho codebase ngoài.
- Config method (`drive2sim/configs/methods/`): `<method>.yaml` là config gốc; biến thể là `<method>_<biến thể>[_<biến thể>].yaml`, các biến thể xếp theo thứ tự cố định **renderer → densify → tăng tốc → campose** (`geer`, `ut`; `fastgs`; `fastergs`; `nocampose`), ví dụ `streetgs_geer_fastgs.yaml`, `omnire_fastergs_nocampose.yaml`. Biến thể kế thừa file cha bằng `extends` và chỉ ghi phần khác (mục 10.5); `tests/drive2sim/core/test_config.py` (`VARIANTS`) ghi khoá nào mỗi biến thể được phép khác.
- Config dataset (`drive2sim/configs/datasets/<dataset>/`): `<k>cams.yaml`; biến thể `<k>cams_<biến thể>.yaml`, ví dụ `7cams_native.yaml` (giữ mô hình camera gốc, không khử méo).
- Mask thân xe: `drive2sim/assets/ego_masks/<dataset>/<chỉ số camera>.png`, chỉ số là vị trí camera trong danh sách `cameras` của manifest (bắt đầu từ 0). Mỗi dataset có một bảng chỉ số ↔ `camera_id` trong `drive2sim/recon/data/dataset_meta.py`, trừ KITTI-360: loader của nó lấy `camera_id`, mô hình và cỡ camera từ `manifest.yaml` (chỉ số là vị trí trong `cameras`); code mới dùng `camera_id`, chỉ đổi sang chỉ số ở biên với mã DriveStudio.
- File bên trong một artifact (mục 5.4): `videos/<camera_id>_<loại>.mp4` với loại `gt`, `render`, `diff`, `side_by_side`; `eval_report` gồm `summary.json` và metric gốc của codebase (`drivestudio_metrics.json` với DriveStudio); `masks` là PNG như DriveStudio, `depth_prior` là `.npy`; `smpl/<track_id>.npz`.
- Log: `d2s/log.txt` trong thư mục run là log của engine cho cả run, gồm traceback của stage lỗi. Stage chạy qua worker (mục 9.1) có thêm `log.txt` trong thư mục kết quả của stage, ghi stdout và stderr của worker.

### 10.3 Tên trường và tham số

- `snake_case` cho mọi khoá trong YAML, JSON và tham số stage.
- Hậu tố đơn vị bắt buộc khi trường có đơn vị: `_us` (micro giây), `_s` (giây), `_m` (mét), `_mb` (megabyte), `_px` (pixel). Góc lưu bằng radian, không hậu tố; độ chỉ dùng trong giao diện, hậu tố `_deg`.
- Phép biến đổi: `T_<a>_<b>` theo quy ước NCore (mục 1), ví dụ `T_camera_world`, `T_object_world`.
- Boolean: tính từ hoặc dạng `uses_`, `has_`: `cacheable`, `uses_lidar`, `has_cuboids`. Mục cấu hình bật/tắt dùng `true` / `false`.
- Giá trị liệt kê: chữ thường `snake_case`; mô hình camera: `opencv_pinhole`, `opencv_fisheye`, `ftheta`; renderer: `3dgs`, `3dgut`, `3dgeer` (engine đổi sang `render_mode` của DriveStudio: `default`, `ut`, `geer`).
- Định danh trong tham chiếu: `scene_id`, `split_id`, `approach_id`, `stage_id`, `run_id`, `cache_key`; không dùng `id` trơn trong file có nhiều loại định danh.
- Thời điểm tuyệt đối: chuỗi ISO 8601 theo UTC, kết thúc bằng `Z`, tên trường kết thúc bằng `_utc` (`created_utc`). Thời điểm trong dữ liệu cảm biến vẫn là số nguyên micro giây `_us` (mục 1).
- Đường dẫn trong file JSON/YAML do tool ghi: **tương đối với `D2S_WORKDIR`**, dùng dấu `/`, không bắt đầu bằng `/` hay `./` (`runs/nuscenes_scene-0061/...`). Nhờ vậy chép cả thư mục làm việc sang máy khác là dùng được (`ARCHITECTURE.md` mục 2.6). Đường dẫn tuyệt đối chỉ xuất hiện trong log.
- Giá trị `--set <khoá>=<giá trị>` và giá trị mục cấu hình từ CLI được phân tích như YAML: `true`/`false` thành boolean, `10` thành số nguyên, `0.5` thành số thực, `a,b,c` thành danh sách chuỗi, phần còn lại là chuỗi; muốn giữ chuỗi `"10"` thì đặt trong ngoặc kép. Sau khi phân tích, giá trị được kiểm tra theo `Params` của stage hoặc `choices` của mục cấu hình; sai kiểu là lỗi mã thoát `2`.
- Số thực trong metric ghi đủ độ chính xác của `float32` (tối đa 7 chữ số có nghĩa), không làm tròn thêm; giá trị không tính được ghi `null`, không ghi `NaN`.

### 10.4 CLI

Lệnh có dạng `d2s <nhóm> <hành động> [tuỳ chọn]`. Tuỳ chọn dài viết `kebab-case`; giá trị khớp với khoá `snake_case` tương ứng.

| Lệnh | Việc |
|---|---|
| `d2s source inspect <thư mục> [--calib DIR]` | Xem trước thư mục dữ liệu gốc: nhận ra dataset, báo có gì (PHENIKAA: camera có ảnh, số mốc có ảnh của từng camera, LiDAR, box đọc từ đĩa), chỉ in lệnh ingest khi không còn lỗi; khi thiếu calib, `suggested_args` chỉ ra `--calib` cần bổ sung; không ghi gì |
| `d2s scene ingest <nguồn> [--source-type <dataset>] [--version <phiên bản>] [--sequence <chuỗi gốc>] [--scene <scene_id>] [--interpolate-n <N>] [--workers <N>] [--start-frame <số hiệu>] [--num-frames <N>] [--cameras <id,...>] [--max-gap <N>]` | Chuyển một chuỗi của nguồn sang `data/<scene_id>/`, ghi manifest và báo cáo kiểm tra; bỏ `--source-type` thì tự nhận dạng như `source inspect`. `scene_id` mặc định `<dataset>_<chuỗi gốc>`. Mã thoát `1` nếu báo cáo có lỗi. Hỗ trợ nuScenes, Waymo, Argoverse 2, PandaSet, KITTI, nuPlan, PhysicalAI, KITTI-360; phiên bản và chuỗi được tự chọn khi chỉ có một. Bốn tuỳ chọn cuối chỉ dùng cho KITTI-360: số hiệu khung gốc nhỏ nhất, số khung tối đa (mặc định cả đoạn liền nhau dài nhất), camera cần ghi, khoảng cách lớn nhất giữa hai khung liền nhau (mặc định 5) |
| `d2s scene validate <scene_id>` | Kiểm tra lại, ghi `validation.json`; cảnh ingest bằng converter cũ có mục cảnh báo `converter.outdated` (mục 3.2) |
| `d2s scene list` / `d2s scene show <scene_id>` | Liệt kê cảnh; xem manifest và báo cáo |
| `d2s scene delete <scene_id>` | Xoá dữ liệu chuẩn, split, cache và run của cảnh; hỏi xác nhận |
| `d2s scene timestamps <scene_id> [--source <thư mục gốc>] [--force]` | Ghi bù `timestamps.txt` (mục 2.1) cho cảnh ingest trước 28/11/2026, bằng script tiền xử lý của dataset chỉ chạy bước mốc thời gian, kiểm tra hợp lệ trước khi chép vào cảnh rồi kiểm tra lại; cần dữ liệu gốc trên máy (`--source`, cảnh có `raw_source.json` thì lấy từ đó); `--force` ghi đè file đã có (kể cả khi file cũ hỏng); chỉ ghi `timestamps.txt` và trường `source.output_version` của manifest |
| `d2s scene map <scene_id> --source <thư mục gốc>` | Ghi `map/lanes.json` (mục 2.3) từ HD map của dataset cho cảnh đã ingest; chỉ đọc file log và bản đồ trong thư mục gốc; hiện hỗ trợ nuPlan |
| `d2s scene rig <scene_id>` | Ghi `reports/rig.json` (mục 3.3) cho cảnh đã ingest, rồi kiểm tra lại; cần PyTorch |
| `d2s scene lidar-check <scene_id>` | Chiếu LiDAR lên ảnh, ghi `reports/lidar_check.json`, `reports/lidar_overlay/` (mục 3.4) rồi kiểm tra lại; mã thoát 1 khi có cảnh báo `projection.*`; cần PyTorch và ảnh trên máy |
| `d2s split create <scene_id> --strategy every_nth_frame:8 [--cameras <id,...>] [--frame-range <đầu>,<cuối>] [--test-only-cameras <id,...>] [--split <split_id>]` | Tạo split; mặc định mọi camera và cả cảnh, tên theo mục 10.1. `--test-only-cameras` (từ `d2s-split/0.2`) là camera chỉ test, không train (mục 3.1), phải nằm trong cảnh; nên đặt `--split` riêng vì tên mặc định trùng split cùng camera mà train hết. API Studio (`POST .../splits`) chưa nhận trường này |
| `d2s split list <scene_id>` / `d2s split show <scene_id> <split_id>` / `d2s split delete <scene_id> <split_id>` | Liệt kê, xem, xoá split |
| `d2s approach list` / `d2s approach show <approach_id>` | Liệt kê approach; xem mục cấu hình, preset, ràng buộc |
| `d2s approach check <approach_id> --scene <scene_id> --split <split_id> [--preset <tên>] [--set <mục>=<giá trị>]... [--quick]` | Kiểm tra điều kiện và in danh sách stage sẽ chạy, stage nào dùng lại cache; cảnh ingest bằng converter cũ (mục 2.2) thì in cảnh báo ra stderr, không chặn (`run start` cũng vậy) |
| `d2s run start <approach_id> --scene <scene_id> --split <split_id> [--preset <tên>] [--set <mục>=<giá trị>]... [--quick] [--executor local\|kaggle\|colab] [--no-push]` | Chạy; `--quick` là chạy thử nhanh 3000 iteration (mục 6.2); `--no-push` (executor kaggle, colab) chỉ tạo run, đẩy sau, ví dụ hai run chung một notebook bằng `d2s kaggle push RUN1 RUN2` |
| `d2s run resume <run_id>` | Chạy tiếp từ stage dở |
| `d2s run status <run_id>` (bí danh `d2s run show <run_id>`) / `d2s run list [--scene <scene_id>]` / `d2s run cancel <run_id>` / `d2s run delete <run_id>` | Theo dõi, liệt kê, huỷ, xoá thư mục run |
| `d2s kaggle push <run_id> [<run_id>] [--branch <branch>] [--accelerator <GPU>]` / `d2s kaggle status <run_id>` / `d2s kaggle pull <run_id> [--light]` | Đẩy run lên Kaggle (lần sau chạy tiếp; hai run thì chung một notebook, mỗi run một GPU), xem trạng thái notebook, tải kết quả về (mục 9.2); `push` do `run start --executor kaggle` tự gọi |
| `d2s kaggle ingest <nguồn> [--path <thư mục con>] [--branch <branch>] [tuỳ chọn của scene ingest]` | Ingest một cảnh trên Kaggle từ dữ liệu gốc là dataset hoặc output notebook trên Kaggle; chờ xong rồi ghi file nhỏ của cảnh về `data/<scene_id>/` (mục 9.4) |
| `d2s kaggle scene-files <scene_id> [--branch <branch>]` | Tải pose, calib của cảnh ingest trên Kaggle về máy bằng notebook CPU, không ingest lại (mục 9.4), để xem model bằng Render GPU |
| `d2s kaggle run <gói> [--input-root <thư mục>] [--prepare-only]` | Chỉ dùng trên máy chạy (notebook Kaggle, job trên VM Colab): dựng thư mục làm việc từ gói job rồi chạy run; `--prepare-only` chỉ dựng (notebook hai run) |
| `d2s colab push <run_id> [--branch <branch>] [--gpu <GPU>] [--session <tên>]` / `d2s colab status <run_id>` / `d2s colab logs <run_id> [--follow]` / `d2s colab pull <run_id> [--keep-session]` / `d2s colab stop <run_id>` | Chạy run trên VM Colab (mục 9.3): đẩy và chạy job tách khỏi kết nối, xem trạng thái và log cuối, đọc log tới khi xong, tải kết quả về (run xong thì tắt phiên), tắt phiên; `push` do `run start --executor colab` tự gọi |
| `d2s colab account list` / `d2s colab account use <email>` / `d2s colab account forget <email>` / `d2s colab account login` / `d2s colab update` | Tài khoản Google của lệnh `colab` (mục 9.3): liệt kê (dấu `*` là tài khoản đang dùng), chuyển, bỏ khỏi danh sách, thêm (in đường dẫn đăng nhập Google rồi hỏi mã xác thực trong terminal); cập nhật google-colab-cli |
| `d2s report [<run_id>...] [--scene <scene_id>] [--split <split_id>] [--all] [--csv]` | Bảng so sánh nhiều run (kèm cột cảnh; mặc định chỉ lấy run đã `succeeded`, thêm `--all` hoặc nêu `run_id` để gồm cả run chưa xong/lỗi) |
| `d2s benchmark list` / `d2s benchmark <file.yaml\|tên> [--out <file.json>] [--allow-missing]` | Liệt kê file trong `benchmarks/` hoặc dựng bảng benchmark theo file định nghĩa (mục 6.5): xếp hạng từng nhóm run, chọn run thắng, liệt kê đoạn đường hỏng; chỉ đọc file kết quả của run, không chạy GPU; `--allow-missing` bỏ qua run thiếu trên máy và ghi cảnh báo |
| `d2s pack <run_id>... --output <file.tar> [--dry-run]` | Gói đầy đủ các run đã chọn, gồm mọi checkpoint, cảnh chuẩn và cache được tham chiếu. `--dry-run` chỉ kiểm kê đường dẫn và dung lượng. Không ghi đè file có sẵn, không gói run đang chạy. Kèm mô hình SMPL cần thiết tại smpl_models/SMPL_NEUTRAL.pkl; bỏ view/viewer tạm có thể dựng lại và thông tin đăng nhập; không lấy dữ liệu gốc ngoài cảnh chuẩn. |
| `d2s export ply <run_id>` / `d2s export preview <run_id>` | Chạy lại stage export cho một run; stage có cache đã xong (prep, init) mà cache đã bị dọn không được tính lại nếu không stage nào phía sau phải chạy và cần nó làm đầu vào |
| `d2s edit list <run_id>`; `d2s edit show <run_id> <edit_id>`; `d2s edit delete <run_id> <edit_id>` | Liệt kê, đọc, xoá phiên bản chỉnh actor; xoá hỏi xác nhận hoặc `--yes` |
| `d2s edit render <run_id> <edit_id> --out <thư_mục_mới> [--camera <id>] [--width <pixel>] [--height <pixel>] [--fps <Hz>] [--start <khung>] [--stop <khung>]` | Render camera ghi sẵn bằng PackageScene có edit; môi trường GPU; output và giới hạn ở mục 7.2 |
| `d2s render novel <run_id> [--name <nhãn>] [--camera <camera_id>] [--shift-right <m>] [--shift-up <m>] [--yaw <độ>] [--pitch <độ>] [--trajectory <file>] [--model opencv_pinhole\|opencv_fisheye\|ftheta] [--fov <độ>] [--size <rộng>x<cao>] [--frames <đầu>,<cuối>] [--fps <số>] [--preset chase] [--fixer] [--fixer-mode full\|holes] [--fixer-dtype auto\|bf16\|fp16\|fp32]` | Chạy `render.novel` (L2, ARCHITECTURE mục 2.20): video theo quỹ đạo mới vào `render.novel/<render_id>/`, các lần render trước giữ nguyên; in `render_id`. Mặc định quỹ đạo của camera `--camera` (camera đầu của split) qua mọi khung; `--shift-right`, `--shift-up` dời camera theo trục phải và trục lên của chính nó (mét), `--yaw` (dương quay trái), `--pitch` (dương ngẩng lên) xoay quanh tâm camera; `--trajectory` đọc `trajectory.json` (mục 8.1) thay cho các tuỳ chọn dời, xoay. `--preset chase` dựng camera bay sau xe (mục 8.1). `--fixer` vá từng khung bằng Fixer và ghi thêm `novel_fixer.mp4` (cần `envs/install_fixer.sh`, thiếu thì lỗi tham số); `--fixer-mode holes` chỉ thay chỗ splat phủ ít; `--fixer-dtype` chọn kiểu số (T4: `auto` hoặc `fp32`). Approach dưới L2 hoặc run chưa có checkpoint trên máy (run Kaggle, Colab chưa `pull`): mã thoát `3` |
| `d2s render list <run_id>` / `d2s render delete <run_id> <render_id>` | Liệt kê các lần render quỹ đạo mới của run (nội dung `novel.json`); xoá một lần render, hỏi xác nhận |
| `d2s cache list [--scene <scene_id>]` / `d2s cache gc [--scene <scene_id>]` | Xem, dọn cache |
| `d2s libraries list` / `d2s libraries install <id>... [--all] [--skip <id,...>]` | Bảng thư viện của máy này (như trang Thư viện, `drive2sim/engine/libraries.py`): trạng thái từng mục; cài các mục đã chọn, hoặc `--all` mọi mục còn thiếu trừ mục `bulk: False` (Waymo, nuPlan) và mục cài tay, như nút **Cài tất cả**. Log ra stderr và `<thư mục làm việc>/logs/install-<mục>.log`, bảng kết quả (`installed`, `present`, `skipped` kèm lý do, `failed`) ra stdout; mã thoát `1` khi có mục lỗi. Bộ cài một lệnh (`envs/install.sh --full`) gọi `--all` |
| `d2s studio [--host <địa chỉ>] [--allow-host <tên>] [--port <số>] [--viewer-port <số>] [--kaggle-watch-minutes <phút>] [--colab-watch-minutes <phút>]` | Bật Studio. `--host` (mặc định `127.0.0.1`) và `--allow-host` cho phép truy cập qua mạng riêng (như Tailscale); `--viewer-port` cố định cổng của viewer GPU (viser) để tiện chuyển tiếp cổng qua SSH (mặc định chọn cổng trống). Studio cứ `--kaggle-watch-minutes` phút (mặc định 5; `0` để tắt) hỏi trạng thái notebook của các run đã đẩy lên Kaggle mà chưa tải kết quả lần đẩy mới nhất; notebook xong (thành công, lỗi, huỷ) thì tự xếp việc `kaggle_pull` như nút "Tải kết quả về". Không có run nào cần theo dõi thì không gọi Kaggle; hỏi lỗi thì khoảng chờ nhân đôi, tối đa 1 giờ. `--colab-watch-minutes` (mặc định 5) làm như vậy với job trên Colab (việc `colab_pull` khi job `succeeded`, `failed` hoặc `died`; phiên mất thì thôi theo dõi run đó) |
| `d2s serve <run_id> [--port <số>]` | Bật server gRPC cho một run (L4) |

Quy tắc chung:
- Viewer SMPL dùng hướng SH đơn vị dự phòng cho điểm trùng camera (norm ≤ 1e-8); người vắng mặt vẫn có opacity 0, không sửa checkpoint hay giảm số Gaussian.
- Gói bàn giao là tar không nén, giữ đường dẫn tương đối với workdir, có `README.md` và `pack.json` (`format_version: 1`, `run_ids`, `scene_ids`, `cache_keys`, danh sách `files` gồm `path`, `size_bytes`, `sha256`). Symlink được đổi sang tương đối và chỉ được trỏ vào dữ liệu đã chọn trong gói. Ghi qua file tạm, kiểm dung lượng trước, chỉ xuất file cuối khi hoàn tất. Giải nén vào thư mục trống rồi dùng `--workdir` hoặc `make studio WORKDIR=...`.
- Lựa chọn stage `none` bỏ bước đó khỏi plan. `Stage.unavailable_reason(manifest, split=None)` có thể khoá stage theo split; khi chưa có split, điều kiện theo split chưa được xét. Train không nhận artifact SMPL thì tắt `load_smpl`.
- Run local thiếu môi trường trả CLI `3`, API `422`, mã `env_missing`; thông báo có hướng dẫn cài và executor từ xa. Source inspect trả thêm `errors`, `missing_sweeps`, `candidates`; ingest nuScenes nội suy bị từ chối nếu thiếu sweeps, nhưng `--interpolate-n 0` vẫn được phép.
- Mẫu lệnh là `d2s <nhóm> <hành động>`. Nhóm chỉ có một hành động thì là lệnh đơn (`report`, `studio`, `serve`); khi nhóm đó có hành động thứ hai thì tách thành `<nhóm> <hành động>` và giữ lệnh đơn cũ làm bí danh một phiên bản. `d2s-worker` là entrypoint riêng vì chạy trong môi trường khác (mục 9.1).
- Đối tượng chính đi theo vị trí (`<run_id>`, `<scene_id>`); các định danh khác đi theo tuỳ chọn (`--scene`, `--split`). Lệnh về split nhận `<scene_id> <split_id>` theo thứ tự cha trước con.
- Tuỳ chọn chung cho mọi lệnh: `--workdir <thư mục>` (ưu tiên hơn `D2S_WORKDIR`), `--json`, `--verbose` / `--quiet`, `--yes` (bỏ hỏi xác nhận), `--help`; viết **sau** tên lệnh (`d2s run list --json`). `d2s --version` in phiên bản tool.
- **Không dùng cờ ngắn** (`-s`, `-v`), trừ `-h` cho `--help`. Tuỳ chọn dài đọc là hiểu, không phải tra bảng; thêm cờ ngắn sau này không phá gì vì chỉ là bí danh.
- Tham số danh sách: một chuỗi cách nhau bằng dấu phẩy, không có khoảng trắng (`--cameras CAM_FRONT,CAM_BACK`). Chỉ `--set` lặp lại tuỳ chọn, vì mỗi lần là một cặp khoá và giá trị.
- `--set <mục>=<giá trị>` lặp lại được, dùng cho cả mục cấu hình và tham số stage (`--set train.drivestudio.num_iters=10000`). Kiểu giá trị theo mục 10.3.
- Lệnh xoá (`scene delete`, `split delete`, `run delete`, `cache gc`) hỏi xác nhận, in ra những gì sẽ xoá trước; `--yes` bỏ hỏi. Lệnh xoá không xoá gì ngoài `D2S_WORKDIR`.
- Kết quả có cấu trúc (bảng khi không có `--json`, JSON khi có) đi ra **stdout**; log, tiến độ và cảnh báo đi ra **stderr**. Nhờ vậy `d2s run list --json | jq` luôn nhận JSON sạch. `--json` in một đối tượng hoặc một mảng JSON, trường `snake_case`, cùng tên với file trong CONTRACTS.
- Thông báo lỗi bằng tiếng Việt (mục 10.6), một dòng đầu nói việc gì hỏng, các dòng sau nói vì sao và làm gì tiếp; kèm `error.code` như API (mục 11.3) khi có `--json`.
- Mã thoát: `0` thành công; `1` lỗi khi chạy; `2` sai cú pháp hoặc sai kiểu giá trị; `3` bị khoá vì không thoả điều kiện hoặc ràng buộc; `130` bị ngắt bằng Ctrl-C.
- Biến môi trường: `D2S_WORKDIR` (thư mục chứa `data/`, `cache/`, `runs/`, và `uploads/` khi có dữ liệu gốc tải lên qua Studio, `logs/` khi cài môi trường từ Studio, `compare/` khi ghép video ở trang So sánh; mặc định là thư mục hiện tại) và `D2S_DEVICE` (thiết bị chạy model trong stage, ví dụ `cuda:0`, `cpu`; mặc định `cuda:0`). `D2S_DEVICE` không phải tham số stage vì không được nằm trong khoá cache: mask sinh trên GPU hay CPU là như nhau. Riêng tiền xử lý Waymo có `D2S_WAYMO_PYTHON`: đường dẫn tới Python có thể import đúng mã `drive2sim`, TensorFlow và Waymo SDK. Biến này chỉ chọn executable của subprocess Waymo; không đặt hoặc đặt rỗng thì dùng `sys.executable`, không tác động dataset khác hay môi trường Studio. Tool không tự cài hoặc kiểm tra đầy đủ môi trường được chọn. Các cấu hình khác đi qua tuỳ chọn hoặc file.

### 10.5 Config và kế thừa

Áp dụng cho config method và config dataset trong `drive2sim/configs/` (file YAML người viết tay).

- Một config có thể khai báo `extends: <tên file>` ở cấp ngoài cùng; tên file tính tương đối với file đang đọc và chỉ được trỏ vào file **trong cùng thư mục** (`extends: streetgs.yaml`). Kế thừa được nhiều cấp; vòng lặp là lỗi.
- Gộp theo quy tắc: mapping gộp sâu theo khoá; mọi giá trị khác (số, chuỗi, boolean, **danh sách**) ở file con thay hẳn giá trị ở file cha; khoá có giá trị `null` ở file con là xoá khoá đó. Danh sách không gộp vì thứ tự và số phần tử của danh sách thường có nghĩa (ví dụ các mốc lịch learning rate).
- Engine gộp `extends` xong rồi mới đưa config cho DriveStudio (OmegaConf). Khoá `extends` bị bỏ khỏi config đã gộp; `config.yaml` ghi trong thư mục run là bản đã gộp, không còn `extends`.
- File con chỉ ghi phần khác với file cha. Lý do: sửa một tham số chung thì sửa ở một chỗ; đọc file con là thấy ngay biến thể khác gì.
- Lỗi khi đọc config (file cha không có, vòng lặp, YAML sai) báo kèm tên **cả hai** file và dừng ngay trước khi tạo thư mục run, để không để lại run rỗng.
- Config dataset vẫn chọn qua khoá `dataset: <dataset>/<k>cams` như DriveStudio; không dùng `extends` giữa config method và config dataset.
- Cài ở `drive2sim/core/config.py` (`load_config`). YAML được đọc giống hệt OmegaConf 2.3 (`1e-15` là số thực, không có kiểu timestamp, trùng khoá là lỗi), nên config gộp cho cùng giá trị như `OmegaConf.load`. `train.drivestudio` gộp sẵn, ghi bản đầy đủ vào `method_config.yaml` trong thư mục stage và đưa bản đó cho DriveStudio; config sai bị báo khi engine kiểm tra tham số, trước khi tạo run. `drive2sim/recon/tools/train.py` cũng đọc qua `load_config`, nên chạy tay với một file có `extends` vẫn được.

### 10.6 Ngôn ngữ

- **Tiếng Việt** cho mọi thứ người đọc: docstring, comment trong code và trong YAML mới, thông báo của CLI và của worker (`error.message`, `log`), tài liệu trong `docs/`, giao diện Studio mặc định.
- Ngoại lệ: thông báo của `ValueError` trong `drive2sim/core/` (identifiers, schema, files) là thông báo kỹ thuật cho lập trình viên, giữ tiếng Anh. CLI và API bắt các lỗi này và bọc thành `error.message` tiếng Việt kèm tên file và trường sai; không in thẳng `ValueError` cho người dùng.
- **Tiếng Anh** cho mọi thứ máy đọc hoặc chia sẻ với mã nguồn mở: tên biến, hàm, lớp, module, khoá YAML/JSON, `error.code`, tên sự kiện, tên lệnh và tuỳ chọn CLI, commit message, README gốc của DriveStudio và hướng dẫn dataset kế thừa từ upstream.
- File kế thừa từ DriveStudio (`drive2sim/recon/`, config method cũ, `docs/datasets/`) giữ comment tiếng Anh cho tới khi được sửa tới; phần sửa mới viết tiếng Việt.
- Studio có hai ngôn ngữ, mặc định tiếng Việt, chuyển sang tiếng Anh bằng nút trên giao diện; lựa chọn lưu trong trình duyệt. Chuỗi giao diện đặt trong `drive2sim/studio/frontend/src/locales/vi.json` và `en.json`, khoá dạng `<màn hình>.<thành phần>.<tên>` (`runs.table.status`); không viết chuỗi cứng trong component. Thông báo từ API (`error.message`) đi thẳng ra giao diện và chỉ có tiếng Việt; `error.code` là khoá để giao diện tra bản dịch khi đang ở tiếng Anh.

- Lựa chọn trình bày lưu trong localStorage: `d2s.appearance` nhận `classic` (mặc định) hoặc
  `workspace`; `d2s.theme` nhận `system` (mặc định), `light`, `dark`. Hai lựa chọn độc lập;
  khóa `d2s.theme` cũ tiếp tục dùng được. Giá trị lạ hoặc storage bị chặn thì dùng mặc định.
  Frontend đặt `data-appearance` trên `<html>`; `data-theme` chỉ có khi chọn sáng hoặc tối,
  chế độ hệ thống bỏ thuộc tính này và theo `prefers-color-scheme`. Đây là trạng thái UI,
  không gửi API và không ghi vào config/run.

## 11. API của Studio

FastAPI phục vụ REST và Server-Sent Events, chỉ nghe trên `127.0.0.1` (`ARCHITECTURE.md` mục 2.10). API chỉ là một lớp mỏng trên engine: mọi lệnh CLI ở mục 10.4 có một route tương ứng, cùng bước kiểm tra, cùng mã lỗi.

### 11.1 Route

- Tiền tố `/api/`. Nhóm route trùng nhóm lệnh CLI, viết **số nhiều**: `/api/scenes`, `/api/splits`, `/api/approaches`, `/api/runs`, `/api/cache`, `/api/kaggle`, `/api/colab`, `/api/report`. Định danh đi trong đường dẫn: `/api/runs/{run_id}`, `/api/scenes/{scene_id}/splits/{split_id}`.
- HTTP verb theo loại hành động:

| Hành động | Verb và đường dẫn | Ví dụ |
|---|---|---|
| Liệt kê, xem | `GET` | `GET /api/runs?scene_id=...`, `GET /api/runs/{run_id}` |
| Tạo | `POST` vào collection | `POST /api/runs` (thân là approach, scene, split, preset, options, executor) |
| Hành động trên một đối tượng | `POST /…/{id}/<hành động>` | `POST /api/runs/{run_id}/cancel`, `POST /api/runs/{run_id}/resume` |
| Kiểm tra trước khi chạy | `POST` vào `/check` | `POST /api/approaches/{approach_id}/check` (tương ứng `d2s approach check`) |
| Xoá | `DELETE` | `DELETE /api/runs/{run_id}` |
| File tĩnh (video, ảnh, PLY, gói xem trước) | `GET /files/<đường dẫn tương đối với D2S_WORKDIR>` | `GET /files/runs/.../videos/CAM_FRONT_render.mp4` |

- Không dùng `PUT` hay `PATCH`: tool không sửa tại chỗ file nào ngoài qua một hành động có tên.
- Tham số lọc của `GET` đi theo query string, tên `snake_case` trùng tên trường (`?scene_id=`, `?status=`).
- Frontend tĩnh phục vụ ở `/`. Viewer GPU (viser) nghe `127.0.0.1` ở cổng riêng (`GET /api/gpu-viewer` trả `port`, `url`), nhưng trang Xem 3D nhúng nó qua Studio: iframe trỏ `/api/gpu-viewer/proxy/?run=<run_id>&port=<cổng>` (query chỉ để iframe nạp lại khi viewer bật lại). Studio chuyển `GET /api/gpu-viewer/proxy/{đường dẫn}` (file tĩnh của viser) và websocket `/api/gpu-viewer/proxy` (trang viser tự lấy địa chỉ websocket từ URL trang) tới viewer, nên mở Studio từ máy khác (IP Tailscale, đường hầm SSH) vẫn dùng được mode Render GPU. Websocket không qua middleware HTTP nên route tự kiểm `Host` và `Origin` (`Origin` phải là máy được phép), sai thì đóng mã 1008; viewer chưa chạy thì HTTP `409`, websocket đóng mã 1013.

Route đã có (`drive2sim/studio/api/routes/`):

| Route | Việc | Tương ứng CLI |
|---|---|---|
| `GET /api/scenes`, `GET /api/scenes/{scene_id}` | Liệt kê cảnh; manifest, `validation` (báo cáo kiểm tra hoặc `null`), `readiness` (bảng độ sẵn sàng của từng method từ `engine/readiness.py`), `splits` (danh sách `split_id`), `split_cameras` (camera của từng split, `{split_id: [camera_id]}`; giao diện hiện loại ống kính và xét approach theo camera của split, như engine), `kaggle` (danh sách notebook nạp cảnh trong `kaggle_scene.json` khi cảnh được nạp trên Kaggle, máy không có ảnh; ngược lại `null`), `converter_outdated` (`{"output_version", "current_output_version"}` khi cảnh được ingest bằng converter cũ, mục 2.2; ngược lại `null`) | `scene list`, `scene show` |
| `GET /api/scenes/{scene_id}/lidar`, `POST` cùng đường dẫn | `{"check": nội dung lidar_check.json | null, "overlays": [{"frame", "camera_id", "file", "url"}]}`; `POST` chiếu lại rồi kiểm tra lại (`409` với cảnh chỉ có trên Kaggle hoặc không có LiDAR) | `scene lidar-check` |
| `GET /api/scenes/{scene_id}/rig`, `POST` cùng đường dẫn | `{"rig": nội dung reports/rig.json | null}`; `POST` tạo lại file (vài chục giây, `500` kèm log khi lỗi) | `scene rig` |
| `GET /api/scenes/{scene_id}/frames/{frame_index}` | `{"frame_index", "images": [{"camera_id", "url"}]}` cho lưới ảnh đồng bộ; `url` là `null` khi thiếu ảnh | |
| `GET`, `POST /api/scenes/{scene_id}/splits`, `GET .../splits/{split_id}` | Liệt kê, tạo, xem split; thân của `POST`: `strategy`, `cameras`, `frame_range`, `split_id` | `split list`, `split create`, `split show` |
| `GET /api/approaches`, `GET /api/approaches/{approach_id}` | Đọc file approach | `approach list`, `approach show` |
| `POST /api/approaches/{approach_id}/check` | Thân: `scene_id`, `split_id`, `preset`, `options`, `stage_params`, `quick`. Trả `quick`, `options` đã quyết định, `lidar_usage`, `stages` (kèm `cache_hit`) và `blocked_choices` (mục → lựa chọn bị khoá kèm lý do) để giao diện làm mờ | `approach check` |
| `POST /api/runs` | Thân như `check` cộng `approach_id`, `executor`; tạo run, xếp vào hàng đợi chạy nền (`local`), đẩy lên Kaggle ở nền (`kaggle`) hoặc đẩy lên Colab ở nền với phiên `d2s`, GPU T4 (`colab`) | `run start` |
| `GET /api/runs`, `GET /api/runs/{run_id}` | Liệt kê (lọc `scene_id`, `status`; `?include_assets=1` gắn thêm `assets: {preview, ply, video, checkpoint, drivable, sky}` chỉ kiểm tra tồn tại file trên máy; `sky`: run Instant NuRec có `*.sky.npz` trong `train.nurec`/`train.nurec_refine`); `run.json` cộng `remote`, `train_params`, `summary`, `run_dir` và `drivable` (chạy được trong CARLA: run NuRec có PLY, approach L2 có checkpoint, hoặc có gói xem trước 0.3 có ống kính, nên cả run PVG; `assets.drivable` cùng quy tắc). `train_params`: tham số stage train khác mặc định mà cấu hình approach không nói lên (bỏ `method`, `num_iters`, tên trùng lựa chọn của approach, cờ đo đạc `densify_stats`, `profile_at`, `profile_steps`; `overrides` trải ra từng khoá), ví dụ `{"refine_interval": 50}`; giao diện hiện cạnh cấu hình để hai run cùng cấu hình approach phân biệt được. `remote` chỉ có ở run Kaggle chưa tải kết quả của lần đẩy mới nhất (trừ khi đã tải bản nhẹ `--light` và biết run `failed`/`cancelled` của chính lần đẩy đó; ngược lại `null`): `{"pushed", "status", "checked_utc"}`, trong đó `status` là trạng thái notebook lần hỏi gần nhất (`kaggle.json`, `remote_status`), để Studio hiện run chưa đẩy, đang chạy hay đã xong trên Kaggle | `run list`, `run status` |
| `POST /api/runs/{run_id}/resume` | Chạy tiếp; `409` nếu run đang chạy | `run resume` |
| `GET /api/runs/{run_id}/events`, `GET /api/events` | Sự kiện SSE (mục 11.4) | |
| `GET /api/runs/{run_id}/log` | `{"engine": <d2s/log.txt>, "stages": {stage_id: <200 dòng cuối log.txt>}}` | |
| `GET /api/runs/{run_id}/videos` | Video MP4 trong thư mục run: `{"name", "stage_id", "url", "preview_url", "ready"}`; `url` là video gốc qua `/files/`, `preview_url` là bản xem trước (dòng dưới), `ready` là `false` khi video còn đang được ghi (chưa có hộp `moov`, ví dụ `train.py` đang render cả đoạn sau bước cuối) | |
| `GET /api/runs/{run_id}/videos/preview` | Query: `stage_id`, `name` (như ở danh sách video). Bản trình duyệt phát được: H.264 `yuv420p`, rộng tối đa 1920 điểm ảnh, chỉ mục ở đầu file; tạo lần đầu bằng ffmpeg (`ffmpeg` trên `PATH` hoặc của `imageio-ffmpeg`) và lưu ở `d2s/previews/<stage_id>/<name>`, dùng lại khi video gốc không đổi. Không có ffmpeg thì trả video gốc. Video đang ghi hoặc ffmpeg lỗi: `409`. Lý do: video ghép mọi camera (KITTI-360 bốn camera: 4224x2304) vượt mức H.264 trình duyệt giải mã được, thẻ `<video>` hiện khung đen | |
| `GET /api/runs/{run_id}/video_sets` | Video đánh giá gom theo bộ: `{"id", "stage_id", "set" (test_set, full_set), "step", "postfix", "channels" (kênh → url, theo thứ tự `CHANNELS`), "layout" (nội dung `layout.json` hoặc null)}` (`drive2sim/engine/videos.py`) | |
| `GET /api/runs/{run_id}/artifacts` | Nơi lưu kết quả của từng stage: `{"run_dir", "run_dir_abs", "files" (file của tool trong `d2s/`), "stages": [{"stage_id", "status", "location": "run" \| "cache", "path", "path_abs", "size_bytes", "files": [{"name", "is_dir", "size_bytes", "path"}]}]}`; `path` tương đối với thư mục làm việc. Run chạy trên Kaggle sau `kaggle pull` cũng nằm ở đây (mục 9.2) | |
| `GET /api/runs/{run_id}/curve` | Đường cong train đọc từ `metrics.json` của stage `train.*` (mục 6.1): `{"stage_id", "series": {"psnr", "loss", "gaussians": [[bước, giá trị], ...]}}`; PSNR trên ảnh train, tổng các loss, tổng số Gaussian; tối đa 400 điểm mỗi đường | |
| `POST /api/reveal` | Thân: `path` (tương đối với thư mục làm việc). Mở thư mục đó (với file: thư mục chứa file) trong trình quản lý file của máy chạy Studio; đường dẫn ra ngoài thư mục làm việc, không tồn tại, hoặc máy không có giao diện đồ hoạ thì `409` kèm lý do | |
| `POST /api/pick-folder` | Thân: `start` (tuỳ chọn, thư mục mở sẵn). Mở hộp thoại chọn thư mục của hệ điều hành trên máy chạy Studio (Linux: `zenity` hoặc `kdialog`; macOS: `osascript`; Windows: PowerShell) và chờ người dùng chọn; trả `{"path"}` là đường dẫn tuyệt đối, hoặc `null` nếu người dùng đóng hộp thoại. Máy không có giao diện đồ hoạ hoặc thiếu công cụ thì `409` kèm lý do; giao diện tự chuyển sang `GET /api/sources/browse` để duyệt thư mục ngay trên web | |
| `GET /api/sources/browse[?path=&show_hidden=false&include_files=false]` | Duyệt thư mục trên máy chạy Studio (chỉ đọc, tối đa 500 thư mục con và 500 file khi `include_files=true`), dùng làm dự phòng tự động cho `/api/pick-folder` và chọn file/thư mục bổ sung trong bảng kiểm ingest; bỏ trống `path` thì mở thư mục làm việc. Trả `{"path", "parent", "dirs": [{"name", "path"}], "files": [{"name", "path"}], "truncated", "shortcuts": [{"label", "path"}]}`; đường dẫn không có trả `404`, không có quyền đọc trả `403` | |
| `GET /api/sources/uploads`, `POST /api/sources/uploads`, `POST /api/sources/uploads/{name}/chunk`, `DELETE /api/sources/uploads/{name}` | Tải dữ liệu gốc từ máy người dùng lên `uploads/<name>/` của thư mục làm việc, cho Studio chạy trên máy khác (GPU thuê, server lab qua port forward), nơi `/api/pick-folder` mở hộp thoại trên server. `POST /api/sources/uploads` (thân: `name` theo mẫu `[A-Za-z0-9][A-Za-z0-9_.-]{0,79}`, `files: [{"path", "size"}]` với `path` tương đối trong thư mục người dùng chọn) trả kế hoạch `{"name", "path", "path_abs", "files": [{"path", "size", "offset", "done"}], "skipped", "needed_bytes", "free_bytes"}`: file đã đủ thì `done`, file dở (`<file>.part`) tải tiếp từ `offset`; bỏ file rác của hệ điều hành; đường dẫn tuyệt đối, có `..`, sâu quá 12 cấp hoặc không đủ chỗ trống (chừa 5 GiB) thì `400`. `.../chunk?path=&offset=&total=` nhận thân là byte thô (tối đa 64 MiB, Studio gửi 8 MiB), nối vào `<file>.part`, đủ `total` byte thì đổi tên; khối không nối tiếp phần đã có thì `409` (lập kế hoạch lại rồi gửi tiếp). Danh sách: `{"name", "path", "path_abs", "files", "size_bytes", "partial"}`. Tải xong, ô nạp cảnh gọi `POST /api/sources/inspect` với `path_abs` | Không có lệnh riêng: trên máy chạy tool, chép thư mục rồi dùng `source inspect` |
| `GET /api/runs/{run_id}/splats` | `{"preview", "ply", "cameras"}`: gói xem trước (`preview.json` cộng `background_url`, `actor_urls`, `poses_url`) nếu đã chạy `export.preview`, url của `scene.ply`, và url của `cameras.json` (lấy ở `export.preview`, rồi `export.ply_world`, rồi `train.*`; `null` nếu không có), `chunk_group`: nhóm chunk gộp xem được hoặc `null` | |
| `POST /api/chunk-groups/{group_id}/merge` | `{"ply", "cameras"}`: gộp nền tĩnh các chunk vào `chunk_groups/<group_id>/` (hệ world của chunk đầu, mỗi Gaussian thuộc một chunk); dùng lại nếu chunk không đổi; 409 nếu còn chunk chưa có `scene.ply` | |
| `GET /api/runs/{run_id}/render-check` | `{"ready", "checks": [{"id", "ok", "value"}]}`: máy chạy Studio có render được run này bằng GPU không. `id` theo thứ tự: `gpu` (nvidia-smi; kèm `memory_mb`), `pytorch` (gói đã cài), `cuda` (PyTorch thấy GPU, hỏi trong tiến trình con), `gsplat`, `checkpoint` (`checkpoint_final.pth` của stage `train.*`), thêm `smpl_model` khi config có người SMPL và bật `load_smpl`; `value` là thứ đã thấy hoặc lý do lỗi. Chỉ kiểm tra, không nạp model | |
| `GET /api/approaches/{approach_id}/environment?stages=` | Môi trường Python của máy chạy Studio có đúng môi trường approach cần không (theo `codebase`; dòng DriveStudio cần `main`): `{"env", "file", "install", "install_env", "level": "ok" \| "warn" \| "missing", "checks": [{"id", "level", "found", "expected"}]}` (`install` là lệnh cài phần đang thiếu, `install_env` là môi trường mà nút cài chạy qua `POST /api/environment/install`; với `nurec` khi Instant NuRec đã đủ và chỉ thiếu NuRec đầy đủ thì `install_env` là `nurec_full` và `install` là `bash envs/install_nurec_full.sh`) với `id` là `gpu`, `pytorch`, `cuda`, `gsplat`, và `smpl_model` khi run có stage làm ra SMPL: `stages` (stage đã giải theo cảnh, split, cấu hình, từ `POST .../check`, cách nhau bởi dấu phẩy) có thì xét đúng các stage đó như lúc tạo run; không có thì xét mọi stage approach có thể chạy và thiếu file SMPL chỉ là `warn` (SMPL `auto` bỏ bước này khi split không có người); approach `nurec` (`codebase: external:nurec`, môi trường `nurec`) có `gpu`, `nurec_source` (mã nguồn ở `D2S_NUREC_DIR`, mặc định `~/.cache/drive2sim/instant-nurec`, đúng commit chốt), `nurec_env` (venv Python 3.11 có torch CUDA, `nvidia-ncore`), `nurec_checkpoint`, thêm `nurec_full` khi plan có `train.nurec_full` (mã nguồn NuRec, Docker daemon dùng được với tài khoản này, image `nurec_dev:local`); approach `xsim` (`codebase: external:xsim`, môi trường `xsim`) có các mục của môi trường `main` (vì chuẩn bị dữ liệu và chấm điểm chạy ở đó), `gpu` kèm VRAM (`warn` dưới 24 GB), `xsim_source`, `xsim_env` (file `SMPL_NEUTRAL.pkl` tìm theo biến `D2S_SMPL_MODEL`, `<thư mục làm việc>/smpl_models/`, `<repo>/smpl_models/`, rồi dataset gắn dưới `/kaggle/input`). `warn`: khác phiên bản, vẫn chạy được nhưng kết quả có thể lệch; `missing`: run sẽ lỗi. Chỉ cho run chạy trên máy này; notebook Kaggle tự cài. `env` là `null` khi codebase không cần môi trường GPU | `approach check` (khoá `environment`) |
| `GET /api/environment/install`, `POST /api/environment/install`, `POST /api/environment/install/cancel` | Cài môi trường ngay từ Studio: chạy `envs/install_<env>.sh --python <Python đang chạy Studio> --from <bước>` trong nhóm tiến trình riêng, log ở `<thư mục làm việc>/logs/install-<env>.log`. Thân của `POST`: `env` (`main`; `nurec`: `envs/install_nurec.sh`, venv riêng Python 3.11 do uv dựng nên không kiểm Python của Studio; `nurec_full`: `envs/install_nurec_full.sh`, từ chối ngay nếu không dùng được Docker, ví dụ tài khoản chưa thuộc nhóm `docker`; `xsim`, `fixer`, `carla`), `from_step` (1 là từ đầu; cài tiếp từ bước lỗi). Trả `{"state", "env", "python", "step", "steps", "label", "from_step", "started_at", "step_started_at", "finished_at", "log", "log_path"}`; `state`: `idle`, `running`, `succeeded`, `failed`, `cancelled`; `step`/`steps`/`label` đọc từ dòng `=== hh:mm:ss N/M ...` của script; `log` là phần cuối. Không có GPU NVIDIA, Python khác bản `envs/<env>.yml` chốt (main: 3.10) hoặc không thấy script (cài drive2sim không từ mã nguồn) thì `400`. Mỗi lúc một lần cài; không đi qua hàng việc nền (`/api/jobs`); tắt Studio thì lần cài dở bị dừng. Cài xong mở lại Studio để nạp gói mới | `bash envs/install_main.sh` |
| `GET /api/environment/nurec/notebook/{platform}` | Notebook Instant NuRec cho `colab` hoặc `kaggle` (`drive2sim/external/nurec/tools/nurec_notebook.py`, như Fisheye Fusion Lab): tự cài NuRec rồi dựng cảnh từ một clip NCore và checkpoint có trên máy đó; trả file `.ipynb`. Run của approach codebase ngoài không đẩy được lên Kaggle, Colab (`POST /api/runs` với `executor` khác `local` trả `400`) | Không có lệnh riêng |
| `GET /api/libraries[?refresh=true]`, `POST /api/libraries/{item_id}/install` | Bảng thư viện (`drive2sim/engine/libraries.py`): `{"groups", "items": [{"id", "group", "name", "desc", "links", "size", "minutes", "requires", "dataset", "installable", "status": "ok" \| "partial" \| "missing", "found"}], "install"}` (`install` như `GET /api/environment/install`). Cài: mục của môi trường chính, NuRec chạy script môi trường từ một bước (`renderers` từ bước 4, `smpl-tools` từ bước 8); mục khác chạy một lệnh (pip vào Python đang chạy Studio, tải weight SegFormer, `uv tool install`) qua cùng `InstallFlow`: mỗi lúc một việc, log `<thư mục làm việc>/logs/install-<id>.log`. Mục cài tay (Node.js) hoặc mục lạ `400` | Không có lệnh riêng |
| `POST /api/libraries/install-all` | **Cài tất cả**: cài lần lượt mọi mục còn thiếu theo `libraries.bulk_ids()` (bỏ mục `bulk: False`, mục cài tay). Mỗi mục hỏi lại trạng thái khi tới lượt (mục có nhờ mục trước là `present`); mục cần mục chưa có, hoặc máy không cài được (không GPU, Python khác bản, không phải Linux, thiếu công cụ hệ thống ở `needs`) là `skipped` kèm `reason`; mục lỗi không dừng cả hàng. Tiến độ ở khoá `all` của `GET /api/environment/install`: `{state, current, items: [{id, name, result: waiting\|running\|installed\|present\|skipped\|failed\|cancelled, reason}]}`; dừng bằng `POST /api/environment/install/cancel`. Mọi lệnh pip của bảng chạy với file ràng buộc ghim gói đã có (`pip_constraints`), dùng `uv pip` khi Python không có pip; sau mỗi lần cài, package `tests/` mà gói cài nhầm vào site-packages bị xoá | `d2s libraries install --all` |
| `POST /api/compare/videos`, `GET /api/compare/videos/{name}` | Ghép video của hai run thành một MP4 (`studio/api/video_compare.py`): thân `{"a": {"run_id", "stage_id", "name"}, "b": {...}, "layout": "vstack" | "hstack"}` (video như `GET /api/runs/{id}/videos`); trả `{"url", "name", "layout"}`. ffmpeg co về cùng rộng 1280 px (trên dưới) hoặc cùng cao 480 px (cạnh nhau), nhãn là `run_id` (không vẽ được chữ thì ghép không nhãn), H.264, dừng ở video ngắn hơn; lưu ở `<thư mục làm việc>/compare/<khoá>_<layout>.mp4`, khoá theo hai file nguồn và thời điểm sửa. Không có video `404`; video đang ghi, thiếu ffmpeg, ffmpeg lỗi `409`; hai bên là một video `400` | Không có lệnh riêng |
| `GET /api/scenes/{scene_id}/frames/{frame_index}/panorama?width=`, `GET /api/scenes/{scene_id}/frames/{frame_index}/lidar?camera=` | Công cụ kiểm tra dữ liệu (`studio/api/frame_tools.py`, như Fisheye Fusion Lab). `panorama`: PNG equirectangular rộng `width` (512 tới 4096, mặc định 2048), cao một nửa, ghép mọi camera của khung bằng phần xoay của `extrinsics/<camera>.txt` và mô hình ống kính của `intrinsics/<camera>.txt`, giữa ảnh là trục tới của xe; header `X-D2S-Coverage`. `lidar`: PNG ảnh của `camera` có điểm `lidar/<khung>.bin` (dạng KITTI, hệ xe) chiếu lên, tô theo độ sâu cùng thang với video độ sâu và ảnh chồng của mục 3.4 (turbo theo log, 4–120 m), điểm rơi lên thân xe (mask ego của dataset) tô xám; header `X-D2S-Points`, `X-D2S-Source: fast`. Phép chiếu này được test trùng phép chiếu của loader (`tests/drive2sim/studio/test_frame_tools.py`; trên KITTI-360 thật mọi pixel loader chiếu đều trùng). Cảnh mà cách nhanh không đọc được (calib theo khung như nuScenes, LiDAR dạng khác): trả JPEG ảnh chồng do loader tạo sẵn (`reports/lidar_overlay/`, mục 3.4) nếu khung đó có, header `X-D2S-Source: loader`; không có thì `400` kèm danh sách khung có sẵn. Camera lạ, thiếu file: `400` | Không có lệnh riêng |
| `GET /api/assistant/config`, `POST /api/assistant/config`, `GET /api/assistant/models`, `POST /api/assistant/chat` | Trợ lý hỏi đáp (`studio/api/assistant.py`). Cài đặt: `{"provider", "base_url", "model", "has_key", "key_hint", "providers"}`; `provider` là `anthropic` (SDK `anthropic`, gói tuỳ chọn; thiếu thì `400` kèm lệnh cài), `openai`, `gemini`, `openrouter` hoặc `custom` (endpoint chuẩn OpenAI, `base_url` dạng `https://host/v1`). `POST .../config` (thân: `provider`, `base_url`, `model`, `api_key`, `clear_key`, bỏ trống thì giữ) lưu ở `~/.config/drive2sim/assistant.json` (quyền 600, `D2S_ASSISTANT_STORE`), mỗi nhà cung cấp một key; key không bao giờ trả về, chỉ `key_hint` 4 ký tự cuối; `D2S_ASSISTANT_KEY` thay key. `models` trả `{"models": [id]}`. `chat` (thân: `messages: [{"role": "user"|"assistant", "content"}]`, `page`) gửi 12 câu gần nhất kèm dữ kiện Studio lúc hỏi (cảnh và split, approach với preset, tuỳ chọn và `camera_support`, 15 run gần nhất, kiểm tra môi trường, GPU; không có key, đã rút gọn) và trả `{"reply", "apply", "model"}`; `apply` là khối `d2s-apply` cuối câu trả lời (`scene_id`, `split_id`, `approach_id`, `preset`, `executor`, `quick`) hoặc `null`. Claude dùng `claude-opus-5-5` mặc định, effort `low`, và `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`) với model nhận nó; bị từ chối (`refusal`), thiếu key, model, URL hoặc nhà cung cấp lỗi thì `400` kèm câu báo | Không có lệnh riêng |
| `POST /api/runs/{run_id}/gpu-viewer`, `POST /api/runs/{run_id}/frame-server`, `POST /api/runs/{run_id}/render-frame`, `GET /api/gpu-viewer`, `DELETE /api/gpu-viewer[?kind=viewer\|frames]`, `GET /api/gpu-viewer/proxy/{path}`, websocket `/api/gpu-viewer/proxy` | Bật, xem, tắt tiến trình GPU của một run: viewer GPU (`drive2sim/recon/tools/viewer.py --host 127.0.0.1`, mode Render GPU) hoặc frame server (`drive2sim/recon/tools/frame_server.py`, mode Kết hợp: nạp model một lần, `render-frame` nhận JSON `{"c2w": 16 số theo hàng OpenCV hệ world, "K": 9 số, "width", "height", "frame"}` và trả JPEG vẽ bằng đúng hàm của viewer GPU, header `X-Render-Ms`). Mỗi lúc một tiến trình cho cả Studio (GPU nhỏ không giữ nổi hai bản model); bật cái khác thì cái cũ tắt; bật lại frame server cùng run thì giữ nguyên. Trang Xem 3D gọi `DELETE ...?kind=` khi rời mode, rời trang hay đóng tab; `kind` chỉ tắt nếu tiến trình đang chạy đúng loại đó. Trạng thái có thêm `kind`; trang Xem 3D chỉ nhúng viewer khi `kind` là `viewer` (frame server cùng run không phải viewer). Trang Xem 3D nhúng viewer qua `/api/gpu-viewer/proxy/` (mục 11, đoạn về frontend tĩnh), không nhúng `url` trực tiếp. Trước khi bật, Studio dựng lại cảnh ảo trong `d2s/viewer/scene_view/` từ thư mục cảnh và cache trên máy (mask, SMPL), và ghi `d2s/viewer/config.yaml` là `config.yaml` của stage train với `data.data_root` trỏ vào đó (run tải từ Kaggle có đường dẫn Kaggle). Trạng thái `{"state": "stopped" \| "starting" \| "running" \| "exited", "run_id", "host", "port", "url", "exit_code", "log"}`; viewer nghe trên địa chỉ của Studio (`--host`) và cổng `--viewer-port` (hoặc cổng trống), còn frame server luôn nghe `127.0.0.1`; máy chưa đủ điều kiện hoặc run chưa có checkpoint thì `409` | |
| `GET /api/kaggle/setup/status` | Kiểm tra trước khi chạy trên Kaggle: `cli` (lệnh `kaggle` đã cài, phiên bản), `credentials` (`source`: nguồn khoá đứng đầu theo thứ tự Kaggle CLI đọc: `env`, `access_token`, `kaggle.json`, `oauth`; `active`: nguồn CLI thật sự dùng, theo `kaggle config view`; `warning`: khác `null` khi hai nguồn khác nhau, tức token sai hoặc đã thu hồi bị CLI bỏ qua và run sẽ chạy bằng tài khoản khác; thư mục cấu hình), `account` (đăng nhập được không, tên), `gpu` (giờ GPU đã dùng, còn lại, tổng, lúc làm mới; từ `kaggle quota`), `code` (commit đã push chưa, có thay đổi chưa commit không), và `ready` | |
| `POST /api/kaggle/setup/token` | Thân: `token`, `username` (chỉ với khoá kiểu cũ), `replace`. Ghi khoá vào đúng chỗ Kaggle CLI đọc, quyền `600`: token `KGAT_...` vào `~/.kaggle/access_token` (CLI không theo `KAGGLE_CONFIG_DIR` với token mới), khoá cũ vào `kaggle.json` của thư mục cấu hình (`KAGGLE_CONFIG_DIR`, `~/.kaggle`, hoặc `~/.config/kaggle` trên Linux khi chưa có `~/.kaggle`). Trả `kind`, `path`, `note` (khác `null` khi biến `KAGGLE_API_TOKEN` hoặc token mới được CLI đọc trước khoá vừa lưu). Không trả lại khoá; khoá sai dạng `400`, đã có khoá mà `replace` là `false` thì `409` | |
| `GET /api/studio` | `{"workdir", "demo"}`: thư mục làm việc, và `demo` là `true` khi đó là thư mục dữ liệu mẫu (có file `DEMO`, do `drive2sim/scripts/make_demo.py` tạo); Studio hiện nhãn "Dữ liệu mẫu" | |
| `GET /api/report` | Bảng so sánh (lọc `scene_id`, `split_id`, `run_id` lặp lại được); mỗi dòng có `train_params` (như `GET /api/runs`), `preset` (tên preset của run, hoặc `null`), metric của `summary.json`, `avg_error` (chỉ số gộp của Mip-NeRF: trung bình nhân của `10^(−PSNR/10)`, `√(1 − SSIM)`, LPIPS; thấp là tốt), cờ `quick`, `num_iters`, `train_resolution` (cỡ ảnh lúc train và đánh giá, `render_resolution` của `summary.json`, ví dụ `800x450`), `source_resolution` (cỡ ảnh gốc của camera trong split theo manifest, ví dụ `1600x900`; nhiều cỡ nối bằng ` / `), `train_images`, `test_images` (số ảnh, tức cặp khung–camera, của phần train và test trong split), `test_every` (N của split `every_nth_frame:N`, `null` với split khác), `train_time_s` (train thực), `recon_time_s` (tổng thời gian các stage từ đầu tới khi xuất xong `scene.ply`, stage dùng lại cache tính thời gian gốc), `render_fps`, `num_gaussians` (cả model), `ply_gaussians` và `ply_size_mb` (của `scene.ply`), `preview_gaussians` và `preview_size_mb` (tổng mọi file của gói xem trước), `occupied_psnr`, `gpu`, `software` (phiên bản PyTorch và gsplat từ `env.json`, ví dụ `PyTorch 2.4.1+cu121, gsplat 1.5.3`), và `stage_times` (`stage_id` → `{"seconds", "reused"}`, stage dùng lại cache tính thời gian gốc; không có trong CSV); `?format=csv` để xuất | `report` |
| `GET /api/benchmarks`, `GET /api/benchmarks/{name}[?strict=true]` | Liệt kê file định nghĩa `benchmarks/<tên>.yaml` trong thư mục làm việc (`{items: [{name}], total}`, rỗng khi chưa có thư mục); xem một benchmark: trả `d2s-benchresult` (mục 6.5) do `run_benchmark` dựng, giống `d2s benchmark` nhưng không ghi file. Chỉ đọc file kết quả, không chạy GPU, tính lại mỗi lần gọi. Mặc định (`strict=false`) bỏ qua run thiếu trên máy và ghi cảnh báo vào nhóm/study/chunked tương ứng để Studio vẫn hiển thị phần có dữ liệu; truyền `strict=true` để báo `400` khi thiếu run. `name` không có đuôi `.yaml`, chỉ gồm chữ, số, `_`, `-`, `.` và không bắt đầu bằng `.` (sai thì `400`); không có file thì `404`; file sai schema thì `400` kèm thông báo | `benchmarks` |
| `POST /api/benchmarks/{name}/entries` | Thân là một mục `entries` (`{bench_track, cell?, scene_id, split_id, runs}`, mục 6.5); ghi vào `benchmarks/<name>.yaml` (tạo nếu chưa có; nhóm cùng track, ô, cảnh, split thì thay). Trả `{name, path, replaced, entries}`. Tên sai, thân sai schema (thiếu `cell` ở track A), run không có hoặc không thuộc cảnh, split: `400`, không ghi gì | viết tay file định nghĩa |
| `POST /api/benchmarks/{name}/studies` | Thân là một mục `studies` (`{name, kind, variable, unit?, points: [{run, value?}]}`, mục 6.5); ghi vào `benchmarks/<name>.yaml` (tạo nếu chưa có; study cùng tên thì thay). Trả `{name, path, replaced, studies}`. Tên sai, thân sai schema, run không có, biến không đọc được từ run mà điểm thiếu `value`: `400`, không ghi gì | viết tay file định nghĩa |
| `POST /api/sources/inspect` | Thân `{"path", "calib"?, "role_overrides"?}` (`calib`: thư mục calib PHENIKAA khi không nằm cạnh các chuỗi; `role_overrides`: ánh xạ `vai_trò → đường_dẫn` cho file/thư mục người dùng chọn bổ sung để đọc lại và kiểm định); kết quả nhận dạng như `source inspect --json`, gồm `errors`, `suggested_args` và `probe` (kèm `checklist` 12 vai trò và `method_readiness`); `404` nếu không có thư mục | `source inspect` |
| `POST /api/sources/ingest` | Thân `path`, `source_type`, `version`, `sequence`, `scene_id`, `interpolate_n`, và như tuỳ chọn cùng tên của `scene ingest`: `calib` (PHENIKAA), `cameras` (danh sách, KITTI-360 và PHENIKAA), `start_frame`, `num_frames` (KITTI-360), `extrinsics_direction`, `coordinate_convention`, `camera_model`, `role_overrides` (nguồn `custom`); Studio hiện các ô này theo dataset nhận ra và khoá nút Nạp khi calib đã sửa mà chưa kiểm tra lại hoặc kết quả nhận dạng còn `errors` (trừ nuScenes thiếu `sweeps/` khi tắt nội suy); Studio cho nhập tên ngắn, chuẩn hoá ký tự như tên mặc định và thêm tiền tố dataset nếu thiếu, hiển thị tên đầy đủ rồi gửi `scene_id`; chọn chuỗi và kiểm tra `scene_id` ngay (`400` nếu yêu cầu sai, `409` nếu tên cảnh đã tồn tại hoặc đang được nạp), rồi ingest nền; trả `202` kèm việc. Lỗi kiểm tra không tạo job; có thể sửa tên và gửi lại | `scene ingest` |
| `GET /api/jobs`, `GET /api/jobs/{job_id}` | Việc nền (ingest, đẩy và tải Kaggle, Colab): `job_id`, `kind` (`ingest`, `kaggle_push`, `kaggle_pull`, `colab_push`, `colab_pull`, `colab_update`, `colab_session`, `drive_pull`), `label`, `status` (`queued`, `running`, `succeeded`, `failed`), `result` (`scene_id` hoặc `run_id`; `drive_pull` là thư mục đã tải), `error`, `progress` (`null` hoặc `{"done", "total", "detail", "at", "first"}` với việc biết tiến độ, hiện là `drive_pull` tính theo byte; `first` là phần đã có lúc bắt đầu, giao diện tính tốc độ và thời gian còn lại từ `started_at`, `at` và phần làm thêm), `created_at`, `started_at`, `finished_at`; giữ trong bộ nhớ tới khi tắt Studio. Tắt Studio (Ctrl+C) thoát ngay: lệnh `kaggle`, `colab` đang chạy bị dừng (việc thành `failed`, lỗi "dừng vì tắt Studio"; tải dở không ghép gì vào run), run đang chạy trên máy bị huỷ như nút huỷ (chạy tiếp được), ingest đang chạy vẫn chờ xong | |
| `GET /api/kaggle/{run_id}` | `kaggle.json` của run cộng `status` của notebook | `kaggle status` |
| `POST /api/kaggle/{run_id}/push`, `POST /api/kaggle/{run_id}/pull` | Đẩy, tải ở nền; trả `202` kèm việc | `kaggle push`, `kaggle pull` |
| `GET /api/colab/setup/status` | Kiểm tra trước khi chạy trên Colab: `cli` (lệnh `colab` đã cài, phiên bản), `account` (đăng nhập được không, `error`, `hint` khi thiếu keyring), `gpu` (`sessions`: các phiên GPU đang có, `balance` và `rate_per_h` compute unit từ `colab usage`, `choices`: GPU chọn được), `smpl` (`found`, `path` của `SMPL_NEUTRAL.pkl` trên máy), `code` (như Kaggle), và `ready` (cài, đăng nhập, code đã push). Colab không cho biết trước còn GPU không, nên `gpu` không tính vào `ready`. Đăng nhập và đổi tài khoản làm ngay trên Studio (các route tài khoản bên dưới) | |
| `GET /api/colab/accounts`, `POST /api/colab/accounts/{email}/use`, `DELETE /api/colab/accounts/{email}` | Tài khoản Google của lệnh `colab` (mục 9.3): `{"accounts": [email], "active": email hoặc null}`; `use` chuyển sang tài khoản đã đăng nhập, `DELETE` bỏ khỏi danh sách (token đang dùng giữ nguyên). Email sai dạng `400`; chưa lưu tài khoản đó hoặc lệnh lỗi `502 colab_failed` | `colab account list`, `use`, `forget` |
| `GET /api/colab/login`, `POST /api/colab/login`, `POST /api/colab/login/code`, `POST /api/colab/login/cancel` | Thêm tài khoản: `POST /api/colab/login` bắt đầu và trả `{"state", "url", "email", "error"}` với `url` là trang đăng nhập Google (`https://accounts.google.com/...`); `POST .../code` (thân: `code`, mã Google hiện ra) chờ lệnh `colab` lưu token. `state`: `idle`, `waiting_code`, `checking`, `succeeded`, `failed`. Mỗi lúc một lần đăng nhập cho cả Studio; mã sai dạng hoặc không có lần nào chờ mã `400` | `colab account login` |
| `GET /api/colab/cli`, `POST /api/colab/cli/update` | Phiên bản google-colab-cli: `{"version", "latest", "up_to_date"}`; `update` xếp việc nền `colab_update` (`202`) | `colab update` |
| `GET /api/colab/drive/sessions`, `POST /api/colab/drive/session`, `POST /api/colab/drive/session/stop`, `GET /api/colab/drive/mount`, `POST /api/colab/drive/mount`,`POST /api/colab/drive/mount/confirm`, `POST /api/colab/drive/mount/cancel`, `GET /api/colab/drive/browse`, `POST /api/colab/drive/pull` (`include`: chỉ tải file có đường dẫn bắt đầu bằng một tiền tố) | Lấy dữ liệu gốc từ Google Drive. Thân chung: `session` (mặc định `d2s-drive`). `session` xếp việc nền `colab_session` tạo phiên CPU nếu chưa có (`202`); `session/stop` tắt phiên. `mount` chạy `colab drivemount` và trả `{"state", "session", "url", "log"}`; `state`: `idle`, `needs_consent` (mở `url` của Google, đồng ý, rồi `mount/confirm`), `running`, `succeeded`, `failed`; mỗi lúc một lần mount. `browse?session=&path=` (đường dẫn trong `MyDrive`, không có `..`) trả `{"path", "mounted", "exists", "dirs", "files": [[tên, byte]], "truncated"}` (tối đa 500 mục). `pull` (thân: `path`, `name` như tên lần tải ở `/api/sources/uploads`) xếp việc `drive_pull` (`202`, có `progress` theo byte) tải thư mục hoặc file về `uploads/<name>/`: file đã đủ bỏ qua, file dở (`<file>.part`) tải tiếp; không đủ chỗ (chừa 5 GiB), Drive chưa mount hoặc hơn 50000 file thì việc lỗi; `result` là đường dẫn tuyệt đối để `POST /api/sources/inspect` | Không có lệnh riêng |
| `GET /api/colab/drive/inspect?session=&path=` | Nhận dạng dataset ở một thư mục trong `MyDrive` (`colab/drive.py: inspect`): quét tên và kích thước (sâu 7 cấp, tối đa 600 thư mục), dựng lại cây với file rỗng trong thư mục tạm rồi chạy `inspect_source` như `d2s source inspect`. Trả `{path, mounted, exists, truncated, report, sequence_bytes, pull_sets}`; `report` có đường dẫn tương đối trong `MyDrive`, `pull_sets` là tiền tố file của từng chuỗi KITTI-360 cho `include` của `/drive/pull` | Không có lệnh riêng |
| `GET /api/colab/{run_id}` | `colab.json` của run (mục 9.3) cộng `status` (`running`, `succeeded`, `failed`, `died`, `lost`, `stopped`, hoặc `null` khi không hỏi được), `exit_code`, `log_tail` (40 dòng log cuối), `status_error` | `colab status` |
| `POST /api/colab/{run_id}/push`, `POST /api/colab/{run_id}/pull` | Đẩy (thân tuỳ chọn `gpu`, `session`), tải ở nền; trả `202` kèm việc | `colab push`, `colab pull` |
| `POST /api/colab/{run_id}/stop` | Tắt phiên Colab của run; trả `colab.json` | `colab stop` |
| `POST /api/scenes/{scene_id}/validate` | Kiểm tra lại, ghi và trả báo cáo | `scene validate` |
| `DELETE /api/scenes/{scene_id}`, `DELETE /api/scenes/{scene_id}/splits/{split_id}` | `{"removed": [...]}`; `409` khi run đang chạy hoặc split còn run dùng | `scene delete`, `split delete` |
| `POST /api/runs/{run_id}/cancel` | Ghi yêu cầu huỷ (mục 6.1); trả `run.json` hiện tại | `run cancel` |
| `DELETE /api/runs/{run_id}` | `{"removed": [...]}`; `409` khi run đang chạy | `run delete` |
| `POST /api/runs/{run_id}/export` | Thân `{"kind": "ply" \| "preview"}`; đặt lại stage export rồi xếp run vào hàng đợi | `export ply`, `export preview` |
| `GET /api/runs/{run_id}/renders` | Các lần render quỹ đạo mới của run, mới nhất trước: nội dung `novel.json` kèm `video_url` (`/files/...novel.mp4`), `fixer_video_url` (khi có vòng Fixer) và `trajectory_url` (`/files/...trajectory.json`) cho viewer phát lại | `render list` |
| `GET /api/runs/{run_id}/actors` | Actor gói: `fingerprint`, `schema_version`, `num_frames`, `items`, `total`; mỗi item có track, loại, khoảng khung, editable |
| `GET/POST /api/runs/{run_id}/edits` | GET: `items`, `total`, `fingerprint`, từng meta có `fingerprint_ok`, `parent_missing`. POST: `{name, parent, edit}`, trả meta (`201`); vân tay lệch `409`, nội dung sai `400` |
| `GET/DELETE /api/runs/{run_id}/edits/{edit_id}` | GET: `meta`, `edit`, `fingerprint_ok`, `missing_tracks`; DELETE: `removed`; không có edit `404` |
| `GET/PUT/DELETE /api/runs/{run_id}/edits/draft` | GET: `draft` hoặc null, `fingerprint_ok`; PUT: `{base, name, edit}`, trả `draft`; DELETE: `removed`. Khai báo route trước `{edit_id}`. Các route actor/edit yêu cầu gói có `done`, thiếu trả `409` |
| `POST /api/runs/{run_id}/renders` | Thân `{"name": "...", "params": {...}}` với `params` cùng tên tham số của `render.novel` (`camera`, `shift_right_m`, `shift_up_m`, `yaw_deg`, `pitch_deg`, `model`, `fov_deg`, `width`, `height`, `frames`, `fps`, `preset`, `fixer`, `fixer_mode`, `fixer_dtype`, `keep_frames`, `chase_distance_m`, `chase_elevation_deg`, `chase_shift_right_m`; ba tham số `chase_*` chỉ dùng với `preset: chase`); tạo `render_id`, đặt lại stage rồi xếp run vào hàng đợi; trả `{"render_id"}` (`202`). Approach dưới L2 hoặc run chưa có checkpoint trên máy (run Kaggle, Colab chưa `pull`): `422 level_too_low`; run đang chạy hoặc đang render: `409` | `render novel` |
| `DELETE /api/runs/{run_id}/renders/{render_id}` | Xoá một lần render; `409` khi run đang chạy | `render delete` |
| `GET /api/cache[?scene_id=&refresh=false]`, `POST /api/cache/gc` | Liệt kê (kèm `size_bytes`, `used_by`; đệm ngắn hạn 20 giây để tránh quét đĩa lặp lại trên ổ lớn, truyền `refresh=1` hoặc sau khi dọn/xoá/xong run sẽ tính lại ngay); dọn, thân `scene_id`, `dry_run` | `cache list`, `cache gc` |
| `GET /files/<đường dẫn>` | File trong `D2S_WORKDIR`; đường dẫn ra ngoài thư mục làm việc trả `404` | |

Run chạy nền **lần lượt từng run** trong một luồng (`drive2sim/studio/api/jobs.py`): một người, một máy, hai run train cùng lúc sẽ tranh GPU. Việc nền dài (ingest, Kaggle, Colab) chạy ở luồng riêng, nên không phải chờ run train xong.

### 11.2 Thân và kết quả

- JSON, trường `snake_case`, **cùng tên và cùng kiểu với file trong CONTRACTS**: `GET /api/runs/{run_id}` trả đúng nội dung `run.json` cộng thêm `summary` (nội dung `summary.json`, nếu có) và `run_dir` (tương đối với `D2S_WORKDIR`). Frontend không đổi sang `camelCase`; kiểu TypeScript sinh từ JSON Schema của `drive2sim/core/schema.py` (`d2s schema export`), nên không có bảng ánh xạ tên nào phải giữ tay.
- Danh sách trả về `{"items": [...], "total": <n>}`; không phân trang trong bản đầu (một người dùng, vài trăm run).
- Tạo run và hành động trên run trả `202` kèm `run.json`; việc thật chạy nền, theo dõi qua SSE. Tạo split trả `201` vì xong ngay.
- Frontend bỏ qua trường lạ trong kết quả (thêm trường ở server không làm hỏng giao diện cũ); server từ chối trường lạ trong thân yêu cầu (bắt lỗi gõ sai), cùng quy tắc với file (phần đầu tài liệu).

### 11.3 Lỗi

Mọi lỗi trả về cùng một hình dạng, HTTP status theo loại:

```json
{"error": {"code": "blocked", "message": "Approach omnire bị khoá: cảnh không có LiDAR mà mục cấu hình init là init.lidar", "details": {"option": "init", "choice": "init.lidar"}}}
```

| HTTP | `error.code` | Khi nào | Mã thoát CLI tương ứng |
|---|---|---|---|
| 400 | `invalid_request` | Thân hoặc query sai cú pháp, sai kiểu, trường lạ | 2 |
| 403 | `forbidden` | Request không đến từ chính máy này: `Host` không phải `127.0.0.1`/`localhost`, hoặc lệnh ghi có `Origin` lạ (chống DNS rebinding và request chéo trang) | – |
| 404 | `not_found` | `scene_id`, `run_id`... không tồn tại | 1 |
| 409 | `conflict` | Đối tượng đã tồn tại, hoặc run đang chạy mà bị yêu cầu xoá | 1 |
| 422 | `blocked` | Không thoả điều kiện dữ liệu hoặc `constraints` (mục 4.2) | 3 |
| 422 | `level_too_low` | Tính năng cần mức năng lực cao hơn mức của file approach hiện tại, ví dụ `render novel` (L2) với approach L1 (mục 8) | 3 |
| 500 | `internal` | Lỗi không lường trước; `message` không lộ traceback, traceback vào log | 1 |
| 502 | `kaggle_failed` | Lệnh `kaggle` lỗi: chưa cài, chưa có khoá API, commit chưa push, notebook trước còn chạy, vẫn bị giới hạn 429 sau 3 lần chờ (60, 180, 600 s) | 1 |
| 502 | `colab_failed` | Lệnh `colab` lỗi: chưa cài, chưa đăng nhập, commit chưa push, thiếu file SMPL, VM đang chạy job khác, phiên đã mất | 1 |
| 503 | `worker_unavailable` | Worker render chưa sẵn sàng hoặc đã chết | 1 |

Mã lỗi của worker (mục 9.1) và của run (mục 6.2) dùng cùng bảng, thêm `env_missing`, `worker_crashed`, `cancelled`, và `stage_failed` (một stage ném lỗi khi chạy; ghi trong `run.json`, mã thoát CLI `1`). `code` là `snake_case`, thêm mã mới thì ghi vào bảng này. `message` tiếng Việt, viết cho người dùng, không phải cho lập trình viên.

### 11.4 Server-Sent Events

- Endpoint: `GET /api/runs/{run_id}/events` (một run) và `GET /api/events` (mọi run đang chạy, cho màn hình tổng quan).
- Mỗi sự kiện SSE có `event:` là tên và `data:` là một JSON. Tên sự kiện và trường trùng với sự kiện của worker (mục 9.1) cộng thêm `run_id` và `stage_id`:

| `event` | `data` | Khi nào |
|---|---|---|
| `status` | `run_id`, `stage_id` (hoặc `null`), `status` | Run hoặc stage đổi trạng thái (giá trị như `run.json`) |
| `progress` | `run_id`, `stage_id`, `fraction`, `message` | Tiến độ trong stage |
| `metric` | `run_id`, `stage_id`, `name`, `value`, `step` | Metric trong lúc train |
| `log` | `run_id`, `stage_id`, `level`, `message` | Dòng log |
| `done` | `run_id`, `status` | Run kết thúc; sau sự kiện này server đóng kết nối |

- Khi client kết nối, server gửi ngay một `status` cho trạng thái hiện tại rồi mới phát tiếp, để giao diện mở muộn vẫn đúng.
- Mỗi sự kiện có `id:` tăng dần trong một run; client gửi `Last-Event-ID` để nhận lại những gì bỏ lỡ (server giữ 1000 sự kiện gần nhất trong bộ nhớ, ngoài ra có `d2s/log.txt`).
- Nhịp `: keepalive` mỗi 15 giây để kết nối không bị proxy hoặc port forward cắt.
- Studio ước lượng thời gian còn lại của stage đang chạy từ chuỗi `progress` của stage đó (lần báo đầu và lần mới nhất của `fraction`, `frontend/src/eta.ts`), không cần trường riêng; vì vậy `fraction` nên tăng đều theo khối lượng việc (ví dụ bước train đã xong / tổng bước).

### Provider XSIM

`BundleScene` chỉ đọc gói quan sát. Phần train mở ảnh, mask bầu trời của các cặp train; phần
test chỉ dùng pose camera của cặp test để render, ảnh thật lấy từ gói. LiDAR theo
`lidar_policy`: `all` dùng mọi sweep loader giữ (như DriveStudio khởi tạo từ LiDAR cả đoạn),
`train` chỉ sweep ở khung train. Mỗi sweep đặt vào ảnh cầu của `SphericalCamera`: dải góc nâng
đo trên các sweep của cảnh, nới nửa bước, bước mặc định 0,2°, 2048 cột, phương vị 0 tại +y tăng
về +x trong hệ cảm biến. Ô giữ điểm gần nhất; ô trống có điểm và gốc tia bằng 0 nên XSIM không
coi là có đo. Worker in số sweep, kích thước lưới và tỉ lệ điểm giữ được. Box lấy loại node của
DriveStudio: node cứng → VEHICLE, SMPL → PEDESTRIAN, biến dạng → CYCLIST; người gồm cả hai loại
sau. SMPL đổi sang `SMPLData` bằng `toast.Quat.from_matrix` và `toast.sample_trajectory` như
`xsim.data.utils.smpl`.


### Công cụ mask thân xe trong Studio

`POST /api/scenes/{scene_id}/egomask/{camera}/erase` nhận `points` là danh sách
`[x, y]` theo pixel ảnh gốc và `radius` là bán kính cọ, từ 1 đến 256 pixel.
Tẩy trên mask nháp nếu có, nếu không thì lấy mask đã lưu của cảnh. Tạo mask nháp mới,
trả `{"coverage": <tỉ lệ diện tích bị che>}`. Thiếu mask hoặc điểm ngoài ảnh trả lỗi
qua cơ chế lỗi hiện có của công cụ. `POST .../save` xác nhận mask nháp như luồng chọn điểm.
Camera đang xử lý bị khoá chuyển để kết quả không gắn nhầm camera. Chọn điểm SAM2 sau khi
tẩy sẽ tạo lại dự đoán từ các điểm đã chọn; giao diện thông báo điều này khi tẩy.


Khi split có `test_only_cameras`, gói observations vẫn xuất quan sát của mọi camera được chọn.
XSIM dùng các cặp `train` tường minh để khởi tạo và train; `overall` chỉ chấm ảnh test của camera
có train. Camera chỉ test được ghi vào `shifted`, gồm metric thô và metric khớp màu khi phép
khớp hợp lệ. `per_camera` giữ số đo của cả hai nhóm. Báo cáo đánh giá phụ chỉ có file riêng như
`ply_gap.json` không thay thế `summary.json` của stage đánh giá chính.


### Sửa tính nhất quán của mask và đánh giá (26/11/2026)

Run mới lưu `scene_mask_digest` (SHA-256, không bắt buộc với run cũ) trong `run.json` và bản
chụp mask hiệu lực ở `d2s/scene_masks/`. Khoá đầu vào cảnh thêm digest này; mask nháp không tham gia.
Worker dựng cảnh ảo với bản chụp, kể cả khi chạy remote. Thiếu bản chụp của run đã có digest là lỗi.
Run cũ thiếu digest dùng cảnh hiện tại, giữ khả năng đọc dữ liệu lịch sử.

Mask hiệu lực ưu tiên file cảnh, xác nhận `none`, rồi asset mặc định. Mask cảm biến theo khung
vẫn được giữ. NuRec rectify mask theo ảnh; MCGS khử méo ảnh pinhole và mask theo cùng K.
Camera `test_only_cameras` không vào context hoặc refinement của NuRec; metric ghi ở `shifted`.

Từ `train.nurec` 0.4.0, tham số `rectify_front` (mặc định tắt; bật mặc định từ 0.5.0, split không có `image_00` thì bỏ qua) ghi clip rectify của `image_00` vào `<model>/rectified_clip/` (cùng tên file JSON, itar khác symlink); chỉ lệnh `nurec_predict.py` đọc clip này. `train_stats.json` có thêm `rectify_front`. Intrinsics đích ở `external/nurec/tools/nv_front_wide_120.json`.

Từ `prep.ncore` 0.3.0 (tham số `rig_frame`, mặc định `pose`), clip KITTI-360 có hệ rig lấy trục của hệ pose GPS/IMU (FLU, nằm ngang theo thân xe), gốc vẫn ở camera `image_00`; world đặt gốc ở vị trí rig khung đầu, `+x` theo hướng xe khung đầu và `+z` là trục lên của world KITTI-360 (trọng lực). Trước 0.3.0 trục rig theo camera `image_00` (chúc xuống khoảng 5°), nên `+z` của world nghiêng theo và công cụ coi `+z` là trục lên (`ncore_render_chase.py`) dựng Reality View nghiêng 4–8°. `official_infos.json` có thêm khoá `LIDAR_TO_POSE` (Velodyne → hệ pose, 4×4); đường ROSA đọc `calibration/calib_cam_to_pose.txt` và `calib_cam_to_velo.txt`. Hàm hình học ở `external/nurec/tools/kitti360_rig.py`. Từ 0.3.1 ma trận xoay rig được chiếu về SO(3) (SVD): calibration KITTI-360 làm tròn 7 chữ số nên 0.3.0 lệch trực chuẩn cỡ 1e-6, và Instant NuRec so `T_world_base` giữa các đoạn với `atol` 1e-3 nên báo `T_world_base must be the same` trên clip 864 khung (đã kiểm bằng run thật ngày 06/12/2026: sau khi chiếu về SO(3), `train.nurec` ghép xong 7 đoạn trên clip 864 khung).

Từ `train.nurec` 0.3.0, stage ghi `context_frames.json` trong thư mục model: ánh xạ tên sensor
NCore sang danh sách timestamp micro giây được phép lấy làm context. Danh sách là giao của
`split.train` với các khung thực có trong clip; mốc 0 vẫn là khung gốc đầu tiên của clip,
nhịp 10 Hz theo converter KITTI-360. Wrapper nội bộ `nurec_predict.py` nhận
`--context-frames <file>` và bỏ cờ này trước khi gọi CLI NuRec. Bộ lấy mẫu tìm ảnh gần nhất
trong danh sách cho phép rồi đổi chỉ số về clip đầy đủ; camera không có ảnh train thì báo
lỗi, không dùng ảnh test thay thế. `train_stats.json` có thêm `context_frames_per_camera`.
Clip của `prep.ncore` và dữ liệu đánh giá giữ nguyên. Đây là thay đổi chọn đầu vào suy luận,
không biến các kết quả lịch sử thành kết quả đã loại ảnh test; cần chạy lại trên máy đủ VRAM.

Các route `egomask` khi thiếu OpenCV, NumPy hoặc Pillow trả `422 env_missing` kèm hướng dẫn
cài thư viện xử lý ảnh hoặc dùng môi trường chính, thay vì lỗi 500. Các thao tác sai dữ liệu
vẫn trả `400 invalid_request`; lỗi lập trình khác không bị chuyển thành thiếu môi trường.
Protocol chung mới `0.6` chuẩn hoá pixel ngoài mask trong hàm metric dùng chung. NuRec protocol
`0.5` được phân biệt khi benchmark đọc run lịch sử; kết quả cũ giữ nguyên.

`DELETE /api/scenes/{scene_id}/egomask/{camera}/draft` bỏ riêng nháp. Thân yêu cầu tẩy có thêm
`source` (`saved` hoặc `draft`, không bắt buộc với client cũ); server dùng đúng bản được chọn.

`scene_ref.json` của gói Kaggle/Colab có thêm `scene_masks`: mapping tên PNG theo camera hoặc
`status.json` sang nội dung base64 của snapshot. Gói cũ không có trường này vẫn đọc được cho
run thiếu digest. Chỉ nhận tên camera trong manifest và `status.json`, kiểm lại digest khi chạy.
Snapshot theo mỗi run, nên sửa mask không bắt upload lại toàn bộ dataset cảnh trên remote.
Cảnh ảo được dựng lại ở `<workdir>/.runtime/<run_id>/scene_view/000/`, không đóng gói cùng run.
`prep.ncore` tạo bản mask hiệu lực ở thư mục output của stage rồi truyền `--ego-masks` cho
converter. `train.nurec_refine` ghi `train_views.json` (sensor → chỉ số khung clip → tên mask)
và truyền `--views-json` cho exporter để giữ đúng từng cặp train, kể cả split trộn camera.
Với `fixer: true` (mặc định tắt), stage ghi thêm `fixer.json` và thư mục `fixer_views/` (`render/`, `fixed/`: ảnh góc lệch làn trước và sau Fixer, `render/views.npz`, `render/pseudo.json`); `refine.json` có mục `fixer`. Xem docs/methods/fixer.md.

Trạng thái editor thêm `draft_coverage` và `revision` (SHA-256) cho mỗi camera. Route mutation
nhận query `revision` không bắt buộc cho client cũ; revision khác hiện tại trả HTTP 409 theo
mã lỗi chung hiện có, không ghi đè. Segment, erase và discard trả revision mới cùng kết quả.
Studio gửi revision, tải lại trạng thái khi đổi camera hoặc gặp 409; nháp còn trên server được
hiện lại. Khi xoá hết điểm, server bỏ nháp và thao tác tẩy tiếp theo dùng mask đã lưu.
PNG được thay bằng rename nguyên tử; khoá trong tiến trình Studio bao quanh kiểm revision và
đọc-sửa-ghi. Cơ chế này phục vụ nhiều tab trên một Studio, không cung cấp khoá nhiều server.

### Điều hướng và trạng thái Studio workspace (01/12/2026)

- Giữ mọi route REST, schema, sự kiện và định danh hiện có. `readiness` là đánh giá toàn cảnh;
  tạo run vẫn kiểm tra đúng split, camera, preset và options qua `/api/approaches/{id}/check`.
  Frontend không dùng kết quả check của cấu hình trước khi người dùng đã đổi lựa chọn.
- Hash URL của trang cảnh/run nhận `?tab=<tên>`; tab không hợp lệ về tab mặc định. Các tên cảnh:
  `frames`, `splits`, `cameras`, `checks`, `runs`; các tên run: `result`, `metrics`, `stages`,
  `artifacts`, `videos`, `logs`, `kaggle`, `colab`. URL cũ không có query tiếp tục hoạt động.
- Trạng thái nối SSE chỉ thuộc UI: `connecting`, `connected`, `reconnecting`, không thêm sự kiện
  API. Lỗi polling jobs hiện riêng, không biến thành run lỗi hoặc dừng thí nghiệm.
- UI hiển thị `chunked` từ `d2s-benchresult/0.5` thành phần riêng; Avg thấp là tốt,
  `drop_db` dương là PSNR quanh chỗ nối thấp hơn trung vị toàn tuyến. Không xếp hạng chunked.
- Nguồn nạp dữ liệu chỉ tổ chức lại UI server/upload/Drive; báo cáo probe, lựa chọn xác nhận
  (`extrinsics_direction`, `coordinate_convention`, `camera_model`) và kiểm tra backend giữ nguyên.


### Quy ước cho tầng cảm biến universal và artifact G1–G4 (05/12/2026; Pha 1 đã cài, Pha 2–5 chưa cài)

- **Đầu vào cảm biến chuẩn hoá (`CanonicalSensorReader`, đã cài ở `drive2sim/core/sensors.py`):** mọi stage G1–G4 đọc dữ liệu qua cùng
  giao diện dựa trên `manifest.yaml`, không phụ thuộc tên dataset:
  - *LiDAR:* trả `LidarFrame` (`points_xyz`, `intensity`, `has_intensity`, `T_sensor_world`, `z_ground`, `num_columns`, `pose_source`) trong hệ
    sensor và hệ world cho mỗi khung; tự đọc được bố cục 4/5/6 cột và 14 cột (Waymo), tự chọn
    `lidar_pose/` hoặc `ego_pose/`, chuẩn hoá `intensity` về `[0, 1]`, ước lượng `z_ground` cục bộ
    và hỗ trợ gộp `sweep_window` khung liên tiếp khi mật độ tia thưa.
  - *Camera:* trả `CameraCalibration` (`image_path`, `size_wh`, `model`, `K`, `distortion`, `ftheta`, `T_cam_world`) thống nhất cho cả bốn
    mô hình ống kính (`opencv_pinhole`, `ideal_pinhole`, `opencv_fisheye`, `ftheta`) và cả hai kiểu
    lưu extrinsics (cố định hoặc theo từng khung).
- **Làm giàu cấp cảnh (`SceneEnricher`, đã cài ở `drive2sim/engine/enrich.py`):** chạy stage `prep.*`/`init.*` độc lập theo `scene_id` không cần `RunRecord`, dùng chung `CacheStore` và `mask_digest` với `engine/run.py` để run sau tái sử dụng 100% cache.
- **Giao diện backend & khoá cache (Pha 2–5 chưa cài):** lựa chọn nguồn nhãn ở cấp approach/run dùng giá trị tường
  minh `LabelSource = "gt" | "autolabel" | "none"` (đã khai báo ở `drive2sim/core/schema.py`, không dùng `auto`). Mỗi stage G1–G4 nhận tham số `backend` là
  tên backend cụ thể đã đăng ký trong registry và `seed` cố định. Mỗi backend khai báo
  `BackendCapabilities` (cảm biến bắt buộc, cần `intensity` hay không, mật độ điểm hỗ trợ, độ cao
  gốc mong đợi); stage tự khoá qua `unavailable_reason` nếu cảnh thiếu cảm biến phù hợp. Backend
  có phụ thuộc nặng chạy qua giao thức `d2s-worker` (mục 9).
- **Checklist kiểm tra & gắn file thủ công khi ingest (đã cài ở `ingest/checklist.py`, `ingest/probe.py`, `/api/sources/inspect`, `/api/sources/ingest`, `IngestDrawer.tsx`):**
  - `ProbeReport` bổ sung trường `checklist` liệt kê đầy đủ 12 vai trò dữ liệu chuẩn (`images`,
    `intrinsics`, `extrinsics`, `ego_pose`, `timestamps`, `lidar`, `ego_masks`, `sky_masks`,
    `instances`, `dynamic_masks`, `smpl`, `road`), mỗi mục gồm `role`, `required`, `status`
    (`ok` | `missing` | `invalid`), `path`, `detail`, `can_override`, `override_kind`
    (`dir` | `file` | `any`), `auto_hint` (tên tính năng và bước có thể tạo tự động về sau nếu
    thiếu; tính năng chưa cài ghi "sắp có"), `auto_hint_key` (khoá i18n
    `ingest.probe.hint.<role>` để Studio hiện đúng ngôn ngữ) và `overridden`.
  - `/api/sources/inspect` và `/api/sources/ingest` nhận thêm `role_overrides` (`dict[str, str]`,
    ánh xạ `role → path`) để kiểm chứng lại file người dùng chọn, nối vào danh sách nạp và cập nhật
    lại `method_readiness`; vai trò ngoài 12 vai trò trên trả `400`. `/api/sources/browse` thêm
    `include_files=true` để chọn file trực tiếp.
  - **Mục `ok` nghĩa là ingest thực sự đưa vào cảnh.** Nguồn tự do (`unstructured`) nhận mọi vai
    trò. Nguồn bố cục chuẩn (`canonical`) chỉ nhận thêm `instances` (thư mục `instances/` chuẩn),
    `sky_masks`, `dynamic_masks`, `smpl`, `road`; COLMAP, nerfstudio, `scene_spec` không nhận mục
    bổ sung nào. Vai trò không áp dụng có `can_override=false`, lựa chọn thủ công cho nó báo
    `invalid` kèm lý do, thư mục tự phát hiện mà không nạp được báo `missing` kèm lý do.
  - Nguồn bố cục chuẩn phải có `extrinsics/<chỉ số camera>.txt` cố định và `ego_pose/<khung>.txt`
    (loader `standard` cần); bố cục nuScenes/Waymo đã chuyển đổi (extrinsics theo từng khung,
    `lidar_pose/`) bị báo `insufficient` kèm hướng dẫn nạp bằng nguồn gốc.
  - Mask có sẵn của nguồn tự do được đổi tên về `<khung>_<chỉ số camera>.png` theo camera và khung
    đã ghép (tên đã chuẩn, hoặc thư mục theo tên camera và trùng tên ảnh; chỉ PNG); mask vật động
    giữ nhóm `all/`, `human/`, `vehicle/` (không có nhóm thì vào `all/`). Không khớp ảnh nào thì
    mục đó `invalid` và không chép.
  - Cảnh có box 3D: `dynamic_masks/` luôn chiếu từ box như tiền xử lý DriveStudio (hình chữ nhật
    bao 8 góc, mọi box thuộc lớp động, không lọc tốc độ như KITTI/nuScenes upstream); thư mục mask
    vật động có sẵn bị bỏ qua và bảng kiểm ghi rõ điều đó.
  - SMPL chọn một file thì chỉ chép đúng file đó vào `humanpose/`. Bản đồ đường phải đọc được nội
    dung: OpenDRIVE (`<OpenDRIVE`), OSM (`<osm`) hoặc GeoJSON (`FeatureCollection`/`Feature`).
- **Artifact `instances` (G3, `prep.autolabel`) và `road` (G4, `prep.road`)** đã được bổ sung vào
  `ArtifactType` trong `drive2sim/core/schema.py` và lưu trong `cache/` theo cùng cơ chế khoá cache
  mục 5.2, không ghi đè `data/<scene_id>/`. Đường nối artifact `instances` từ cache vào
  `resolve.py`, `prep.masks_segformer`, `prep.smpl`, `train.drivestudio` và phép chiếu `ftheta` cho
  `write_dynamic_masks` đã cài; các stage backend `prep.autolabel`, `init.depth`,
  `init.slam` thuộc Pha 2–5 chưa cài.
- **Quy tắc ưu tiên nguồn nhãn & cấu trúc đầu ra G3:** mặc định dùng `data/<scene_id>/instances/`
  (nhãn gốc từ dataset) nếu có; khi cảnh chưa có box gốc hoặc người dùng chọn bật `prep.autolabel`,
  engine truyền artifact `instances` từ `cache/` vào `prep.masks_segformer`, `prep.smpl` và gắn vào
  `scene_view` của `train.drivestudio` (tương tự `sky_masks/`). Thư mục artifact gồm
  `instances/{instances_info.json, frame_instances.json}`, `dynamic_masks/` (đủ mọi mô hình camera
  kể cả `ftheta`), `provenance.json` (`source: "autolabel"`, hoặc `"fixture"` với `gt_noise`;
  `backend`, `backend_version`, `params`, `sensor_summary`), `detections_raw.json` (box thô của
  backend), `detections_tracked.json` (box sau tracking, có độ tin cậy) và `report.json`.
  `report.json` có `metrics` khi cảnh có ground truth: AP theo lớp ở ngưỡng khoảng cách tâm
  0,5/1/2/4 m (`center_distance_101point_envelope_v1`, không phải số chính thức của devkit
  nuScenes), `mAP`, `tracking` (`id_switches`, `match_rate`), `jitter`, `max_range_m` và
  `gt_filter`. Backend chỉ camera (`requires_cameras` mà không `requires_lidar`, như `fcos3d`) chỉ
  được chấm trên GT có tâm chiếu vào ảnh của camera nó dùng (`camera_id`, không có thì mọi camera
  pinhole); `gt_filter` ghi `cameras:<danh sách>`, backend LiDAR ghi `null`. Bộ lọc chỉ xét tâm box
  rơi vào ảnh, không xét bị che.
- **Lớp đường (`road/`, G4):** đầu ra của `prep.road` trong `cache/` (cảnh có sẵn HD map gốc đặt ở
  `data/<scene_id>/road/`), gồm hình học mặt đường, đường tim làn, mép/vạch làn, chiều, topology,
  `provenance.json` và báo cáo đối chiếu; dùng chung cho `sim/carla_scene.py` (`map.xodr`), gói mô
  phỏng và hiển thị BEV trên Studio (xem [ROAD_DATA.md](ROAD_DATA.md)).
- **Cảnh thuần camera (G2):** khi mở hỗ trợ cảnh không có `lidar/`, `TrainDrivestudioStage` cho
  phép chạy khi `lidar_source` là `None` và bỏ qua các metric độ sâu LiDAR trong `summary.json`
  thay vì yêu cầu file LiDAR tồn tại trên đĩa.


### Artifact đường G4 (d2s-road/0.1, 05/12/2026)

`prep.road` tạo `road.json`, `map.xodr`, `report.json` trong artifact cache (không ghi data).

Khi CARLA dựng `scene.usdz`, thứ tự nguồn đường là `map_lanes.json` (HD map dataset),
artifact `prep.road` được chọn bằng `road_cache_key`, rồi đường bám quỹ đạo.
`data_info.json.road_source.backend` tương ứng là `dataset_hd_map`, backend của artifact,
hoặc `trajectory_assumption`; chỉ nguồn artifact mới ghi thêm `road.json` vào USDZ.
RoadFile chứa scene_id, driving_side, reference_line, lane_offset, lanes, provenance, quality,
validation. Lane.source là observed/assumed/surface; quality.lane_width_source là data/default.
Provenance.geometry_source là lidar/depth/trajectory. Schema nằm core/schema.py; chi tiết ở
ROAD_DATA.md. Params: backend=lidar_traj, step=2.0 m, frame_stride=1, default_lane_width=3.5 m,
driving_side=right, assume_opposite_lane=false. Inputs scene, instances tuỳ chọn, depth tuỳ chọn
(loại init_points). GET /api/scenes/{scene_id}/road trả RoadFile hoặc null khi chưa có.

Ví dụ đường một làn chỉ có quỹ đạo (không khẳng định có mặt đất đo được):

```json
{
  "schema_version": "d2s-road/0.1",
  "scene_id": "custom_test",
  "driving_side": "right",
  "reference_line": [
    {"s": 0.0, "x": 0.0, "y": 0.0, "z": 0.0, "heading": 0.0},
    {"s": 10.0, "x": 10.0, "y": 0.0, "z": 0.0, "heading": 0.0}
  ],
  "lane_offset": 1.75,
  "lanes": [{"id": -1, "kind": "driving", "direction": "forward", "offset": 0.0,
             "width": 3.5, "source": "observed", "support": 2}],
  "provenance": {"backend": "lidar_traj", "geometry_source": "trajectory", "version": "0.1.0"},
  "quality": {"length_m": 10.0, "driving_lanes": 1, "forward_lanes": 1,
              "lane_width_m": 3.5, "lane_width_source": "default"}
}
```

### Điểm nối artifact, road CARLA và FCOS3D (05/12/2026)

- `POST /api/scenes/{scene_id}/prepare` thêm `input_keys: {tên_đầu_vào: cache_key}`, mặc định `{}`.
  Với `prep.road`, tên hợp lệ gồm `instances` (artifact `instances`) và `depth` (`points_init`).
  Sai tên/loại/cảnh hoặc artifact chưa hoàn tất trả 400 trước khi xếp job. Stage cần split chạy
  trong run, không được xếp như stage cấp cảnh. Đầu vào đã chọn tham gia khoá cache, không dùng
  lựa chọn mới nhất ngầm. `GET .../preparation` có trạng thái `points_init.cached` để chọn hình học.
- CLI tương ứng: `d2s scene prepare <scene_id> prep.road --input instances=<cache_key>
  --input depth=<cache_key>`; `--input NAME=CACHE_KEY` lặp được nhưng không lặp NAME.
- `render.carla` thêm `road_cache_key: Optional[str] = None`, là artifact road của cảnh của run.
  `sensorsim --road-cache-key <key> --workdir <root>` truyền lựa chọn cho cả nguồn `--run` và
  `--package`. File `road.json` trong USDZ đã đổi sang world của run; provenance.params ghi
  `source_cache_key`, `T_scene_run`, `alignment_max_error_m`. Camera kiểm ở ba mốc cho mọi camera
  chung của split; sai vị trí > 0,05 m, sai ma trận quay > atol 1e-3 hoặc phép căn không giữ z-up
  bị từ chối. Không chọn road giữ `road_source.backend: trajectory_assumption`.
- Video L3: `video.json` thêm `render_settings`, `render_settings_source`, `omitted`,
  `box_only_actors`, `synthetic_timeline`. Gói cũ thiếu metadata lấy từ config/render lựa chọn và
  manifest của chính run; thiếu nguồn gốc thì báo xuất lại gói. Không sửa preview.json hoặc
  fingerprint của edit. K và pose camera lấy từng khung, không giả định K bất biến.
- Worker FCOS3D: `D2S_AUTOLABEL_CAM_DIR` chứa `checkpoints/<FCOS3D_CKPT_NAME>` và
  `configs/<FCOS3D_CONFIG_NAME>` cùng cây `_base_` gốc; Python lấy từ `D2S_AUTOLABEL_CAM_PYTHON`.
  Nhắm MMDetection3D 1.4.0; không dùng định dạng annotation COCO của API 0.x. Một ảnh được truyền
  bằng `data_list[0].images.CAM_FRONT` có `img_path` và K `cam2img` 3×3; API mono trả một
  Det3DDataSample. Camera lấy `intrinsics=[fx,fy,cx,cy,...distortion]`; distortion khác 0 bị từ
  chối, ảnh phải khử méo trước. Kích thước camera box `[dx,dy,dz]` đổi thành `[dài,rộng,cao]`
  `[dx,dz,dy]`; tâm đáy được nâng nửa chiều cao theo trục camera -y rồi đổi sang world.

Nguồn kiểm contract FCOS3D:
[API MMDetection3D 1.4.0](https://github.com/open-mmlab/mmdetection3d/blob/v1.4.0/mmdet3d/apis/inference.py),
[CameraInstance3DBoxes](https://github.com/open-mmlab/mmdetection3d/blob/v1.4.0/mmdet3d/structures/bbox_3d/cam_box3d.py).
Mã MMDetection3D theo Apache-2.0; điều khoản weights/dataset phải kiểm riêng, không suy từ
license mã và không phân phối weights trong package. Suy luận model thật chưa kiểm trong đợt này.

### Trình bày bản chỉnh trong viewer

Ảnh GPU từ checkpoint không chứa `ActorEdit`. Viewer không phủ ảnh đó khi tab Actor đang mở
hoặc phiên bản đang áp có actor ẩn, xoá, hay có điểm mốc (kể cả bản đã lưu). Quay WebM ghi
canvas trình duyệt và sidecar như trước; xuất MP4 của bản chỉnh vẫn qua CLI, chưa có route UI.

### Kiểm chứng môi trường sau cài và quét lại

`GET /api/libraries?refresh=true` bỏ cache kiểm tra môi trường và import. Cả nút quét lại
và refresh toàn trang gọi đường này. Trạng thái `ok` nghĩa là đạt các phép kiểm được mô tả
ở từng mục, không chứng nhận chất lượng train. Mục model kiểm cả config, processor và weights.
Sau khi cài một mục hoặc hàng đợi, bộ cài quét lại đúng mục; chỉ báo thành công khi `status=ok`.
Mục bị bỏ qua làm kết quả hàng đợi là `failed` với lý do, không báo thành công toàn bộ.
Danh mục bổ sung `env-mcgs`, `env-sam2`, `slam`, `autolabel`, `autolabel-camera`, `smpl-model`.
Các mục chưa có bộ cài tự động hiển thị hướng dẫn cài tay, đường dẫn weights và config cần có.
Preflight kiểm Python, nền tảng, GPU, git/bash, uv cho worker cần uv và ít nhất 2 GiB trống
ở ổ thư mục người dùng. Đây chỉ là ngưỡng file tạm, không bảo đảm đủ dung lượng toàn bộ model;
dung lượng ước lượng vẫn hiển thị ở từng mục. SMPL kiểm theo workspace đang mở.

### Ghi chú proxy viewer khi bind IP cụ thể (08/12/2026)

HTTP và websocket `/api/gpu-viewer/proxy` kết nối tới địa chỉ trong trạng thái tiến trình
`GpuViewers`, không nhận host/cổng upstream từ trình duyệt. `0.0.0.0` được đổi thành
`127.0.0.1`, `::` thành `::1`; IP cụ thể được giữ nguyên. Chỉ trạng thái
`kind=viewer, state=running` được chuyển tiếp. Frame server không phải trang viewer.

### Tham số xuất mẫu tia LiDAR của `train.nurec_full` (08/12/2026)

- `export_lidar_firing_patterns: bool = true`: yêu cầu ghi mẫu tia LiDAR trong artifact. Với
  KITTI-360 qua converter hiện tại, `use_lidar=true` và clip có LiDAR thì từ chối trước khi
  chạy NuRec vì nguồn chỉ giữ điểm có phản hồi.
- Đặt `false` tường minh qua option cùng tên của `nurec_hybrid_full` hoặc tham số stage sẽ
  truyền `++checkpoint.artifact.firing_patterns.enabled=false` tới NuRec. `use_lidar` và
  danh sách LiDAR train không bị thay đổi. Artifact này không render được LiDAR không có mô
  hình cảm biến. Phạm vi được lưu trong `train_stats.json`. Clip có LiDAR mà không có mô hình
  cảm biến train bằng preset `car2sim_6cam_unstructured_lidar` (stage 0.2.0+, `config` ghi
  trong `train_stats.json`).
- Chỉ áp kiểm tra sớm cho nguồn KITTI-360 mà converter của repo đã xác định là returns-only;
  nguồn khác vẫn cần kiểm chứng hợp đồng LiDAR của NVIDIA. Run cũ và cache không bị sửa.

### Trình bày chi tiết cảnh (08/12/2026)

Thay đổi bố cục cảnh không đổi API, payload prepare, split hay tham số run. Phần chuẩn bị
dùng details/summary, mặc định thu gọn và điều khiển được bằng bàn phím. Trạng thái dữ liệu
được dịch qua khoá `scene.prepare.data.*` ở cả vi/en; lựa chọn backend và cache vẫn gửi
nguyên định danh. Tab tiếp tục lưu trong URL theo hợp đồng hiện hành.

Trong báo cáo kiểm tra, details.count là số khung bị ảnh hưởng của một mục, không phải số
lỗi. Giao diện mở tab checks sau validate, giữ báo cáo gốc và hiển thị hướng dẫn khi có
images.missing hoặc lidar.missing. Tooltip hỗ trợ chuột, bàn phím và chạm qua InfoTip chung.
