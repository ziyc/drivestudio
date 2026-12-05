# OmniRe: tách node, gom Gaussian thành vật và dữ liệu đầu vào cần có

Tóm lại: OmniRe không tự phân loại hay tự gom nhóm gì cả. Mọi phân tách đều được quyết định trước khi train, dựa trên nhãn có sẵn của dataset: box 3D theo thời gian, lớp đối tượng, và mask trời. Trong lúc train, mỗi Gaussian bị khoá vào một node và một instance ngay từ đầu, và không bao giờ đổi chủ. Chi tiết như sau (mình đọc từ code trong `drive2sim/recon`).

## 1. Phân loại node: tra bảng theo nhãn box của dataset

Mỗi loader có một bảng `OBJECT_CLASS_NODE_MAPPING`. Ví dụ với nuScenes (`drive2sim/recon/data/loaders/nuscenes.py:21`):

- `vehicle.car`, `bus`, `truck`, `vehicle.motorcycle` → `RigidNodes`
- `vehicle.bicycle`, `stroller`, `wheelchair`, `animal` → `DeformableNodes`
- `human.pedestrian.*` → `SMPLNodes` (nếu có tư thế SMPL đã ước lượng ở bước tiền xử lý; nếu không thì rơi về Deformable)

Vì vậy xe đạp và xe máy không bao giờ bị lẫn: người gán nhãn của nuScenes đã phân biệt sẵn hai lớp đó, còn bảng tra chỉ quyết định thêm rằng xe máy được coi là vật cứng, còn xe đạp là vật biến dạng. Không có bước học hay phân loại nào trong mô hình. Nếu dataset không có nhãn, ví dụ dữ liệu riêng chỉ có ảnh, thì phương pháp này không có gì để tách.

## 2. Gom Gaussian thành một vật: khởi tạo trong box, rồi khoá id

`get_init_objects` (`drive2sim/recon/data/driving_dataset.py:319`) xử lý như sau:

1. Ở mỗi khung, với mỗi instance đang xuất hiện: đổi đám mây LiDAR sang hệ toạ độ của box bằng pose box ở khung đó (`w2o = inverse(o2w)`).
2. Giữ các điểm nằm trong box (kiểm |x|, |y|, |z| < kích thước/2), rồi cộng dồn qua mọi khung. Kết quả là đám điểm của vật trong hệ toạ độ riêng của nó.
3. `RigidNodes.create_from_pcd` tạo Gaussian từ đám điểm đó. Mỗi Gaussian được gán `point_ids` = id của instance (`rigid.py:66`).
4. Khi densify (tách hoặc nhân bản Gaussian), Gaussian con thừa kế id của Gaussian cha (`rigid.py:186, 289, 305`).
5. Gaussian chạy ra ngoài box của chính instance đó sẽ bị xoá (`get_out_of_bound_mask`, `rigid.py:310`; cấu hình `cull_out_of_bound: true`).
6. Lúc render, Gaussian của mỗi instance được đặt theo pose box của khung t, nên cả vật di chuyển như một khối.

Còn Background thì lấy mẫu từ LiDAR của toàn cảnh, rồi bỏ các điểm nằm trong box của mọi actor (`filter_pts_in_boxes`, `scene_graph.py:160`). Nhờ vậy nền và actor không dùng chung điểm khởi tạo.

Như vậy, việc một nhóm Gaussian "thành một vật chung" không do mô hình học ra. Nó là hệ quả của box 3D theo thời gian (tracking) cộng LiDAR. Gradient chỉ tối ưu hình dạng và màu bên trong cái khuôn đó.

## 3. Trời và nền: mask trời cộng loss độ phủ

- Trời không phải là Gaussian. Nó là một cubemap (`EnvLight`), được ghép ở phía sau theo công thức `rgb_gaussians + sky × (1 − opacity)`.
- Bước tiền xử lý sinh sky mask cho từng ảnh bằng mô hình phân đoạn (SegFormer). Khi train, `sky_loss_opacity` (`trainers/base.py`) ép độ phủ của Gaussian về 0 ở pixel trời và về 1 ở pixel không phải trời. Vì vậy Gaussian của nền không được phép "vẽ trời", còn cubemap thì lấp phần còn lại.
- Mask trời mà sai, ví dụ ngọn cây lẫn với trời, thì đúng vùng đó sẽ bị lẫn giữa trời và nền.

## Giới hạn rút ra

| Trường hợp | Kết quả |
|---|---|
| Vật không có box trong dataset | Bị nướng vào Background, không tách được |
| Xe đỗ, khi `only_moving: true` | Bị nướng vào Background (KITTI dùng ngưỡng di chuyển 5 m) |
| Box lệch hoặc tracking nhảy id | Gaussian của vật bị cắt mất hoặc nhòe; id nhảy thì một xe bị tách thành hai vật |
| Phần vật nằm ngoài box (gương xe, xe kéo) | Bị cull, hoặc rơi vào nền |
| Lớp gần nhau nhưng nhãn đúng | Không bị lẫn, vì đã tách ngay từ nhãn |

## 4. Nguồn box 3D

OmniRe (và Street GS) bắt buộc có box 3D theo thời gian kèm ID theo dõi: mỗi vật một ID, mỗi khung một pose box. Thiếu cái đó thì mọi thứ rơi vào Background. Box có thể đến từ ba nguồn:

| Nguồn | Ví dụ | Chất lượng | Chi phí |
|---|---|---|---|
| Người gán nhãn | Waymo, nuScenes, KITTI-360, Argoverse đều kèm box 3D có track ID | Tốt nhất: box chặt, ID ổn định | Đắt; chỉ có sẵn với dataset công khai |
| Auto-label bằng LiDAR: detector 3D (CenterPoint, PV-RCNN…) rồi tracker (AB3DMOT, SimpleTrack…) | Pipeline auto-label của các hãng xe tự lái | Khá với xe; kém hơn với người, xe đạp và vật ở xa. Hay nhảy ID khi bị che khuất | Rẻ, scale được, nhưng cần kiểm tra lại |
| Auto-label chỉ từ camera: detector 3D đơn hoặc đa camera, hoặc mask 2D theo thời gian (SAM 2) kết hợp nâng lên 3D | Khi không có LiDAR | Độ sâu và kích thước box kém chính xác, nên Gaussian của vật dễ bị cắt hoặc nhòe | Rẻ nhất, kém nhất |

### Trong repo hiện tại

- Waymo, nuScenes, KITTI-360 dùng box do người gán, có sẵn trong dataset.
- PHENIKAA là trường hợp ở giữa. Dữ liệu chỉ có box theo từng khung nhưng không có ID theo dõi, nên teammate đã viết `drive2sim/ingest/phenikaa_tracking.py` để nối box qua các khung và tự gán ID (`drive2sim/ingest/phenikaa.py:26`). Tức là box vẫn do người gán hoặc nguồn bên ngoài cung cấp, còn bước tracking là tool tự làm.
- Detector tự động chưa có. `SPEC.md` mục 6.3 có liệt kê "box từ detector" trong nhóm stage "sinh thêm", nhưng chưa được cài đặt.

### Hệ quả với mục tiêu của mentor

Nếu mentor muốn chạy trên log tự thu, ví dụ xe của nhóm chạy quanh một khu vực, thì gần như chắc chắn sẽ không có người gán nhãn. Khi đó cần thêm một stage auto-label 3D: detector cộng tracker trên LiDAR, có thể dùng camera để bổ sung. Stage này là điều kiện để:

- tách actor (L3) và
- có quỹ đạo các xe khác để suy ra làn cho road layer.

## 5. Luồng thực tế trong drive2sim

```text
Dataset thô
   │  (1) converter / ingest: drive2sim/ingest/<dataset>.py
   ▼
Thư mục cảnh canonical + manifest.yaml
   ảnh, LiDAR, ego_pose, intrinsics/extrinsics, instances/ (box 3D + track ID + class), dynamic_masks/
   │  (2) stage chuẩn bị (prep), chạy một lần rồi cache: drive2sim/stages/prep/
   ▼
   sky_masks/ (masks_segformer), SMPL cho người (prep.smpl), ...
   │  (3) loader lúc train: drive2sim/recon/data/loaders/<dataset>.py
   ▼
   class → node (OBJECT_CLASS_NODE_MAPPING), gom LiDAR trong box → khởi tạo từng node → train OmniRe
```

### Chỗ cần lưu ý

- Không cần mask "background". Background là phần còn lại sau khi trừ actor (điểm trong box) và trời. Các mask thực sự cần là:
  - sky mask: bắt buộc để tách trời khỏi nền. Sinh ở bước prep bằng SegFormer, không phải do dataset cung cấp.
  - dynamic mask: vùng ảnh của vật động. Vẽ ra từ box 3D lúc ingest, dùng cho loss và để đánh giá riêng vùng động.
  - ego mask (tuỳ chọn): che phần thân xe ego lọt vào ảnh.
- Box 3D, tracking và class là phần dữ liệu phải có từ nguồn: người gán, hoặc auto-label (mục 4). Converter chỉ đọc và chuẩn hoá về `instances/`. Nếu nguồn không có track ID như PHENIKAA, ingest tự nối box qua các khung.
- Class → loại node (rigid, deformable, SMPL) không nằm trong dataset hay canonical. Nó được quyết định lúc loader tra bảng `OBJECT_CLASS_NODE_MAPPING`. Canonical chỉ lưu tên lớp gốc, nên cùng một cảnh có thể train với cách chia node khác nhau.
- SMPL không gắn sẵn trong dữ liệu. Stage `prep.smpl` ước lượng nó từ ảnh và box đã track của người. Người không ước lượng được SMPL thì rơi về `DeformableNodes`.
- LiDAR gần như bắt buộc. Nó dùng để khởi tạo Gaussian cho cả nền lẫn từng actor (điểm LiDAR trong box). Ngoài ra còn cần ego pose và calibration chính xác. Sai pose thì mọi thứ đều lệch.
- Loader không "tiền xử lý thêm" gì. Ngay trước khi train, nó chỉ đọc các thông tin trên, tra class thành node, gom điểm trong box, rồi trainer khởi tạo các node.

### Tóm lại, với một log tự thu cần có

1. Ảnh, LiDAR, ego pose và calibration (từ xe thu).
2. Box 3D có track ID và class: người gán hoặc auto-label. Đây là phần còn thiếu.
3. Converter sang canonical. Đã có khung sẵn, mỗi nguồn mới cần một file trong `drive2sim/ingest/`.
4. Các stage prep đã có sẵn: sky mask, SMPL.
5. Train OmniRe.

## 6. Dữ liệu có bắt buộc phải có LiDAR không

Không bắt buộc về nguyên tắc, nhưng với tool hiện tại thì gần như bắt buộc nếu muốn dùng OmniRe. Có hai tầng cần tách riêng:

### 6.1 OmniRe trong tool hiện tại: cần LiDAR

- Trong `drive2sim/approaches/omnire.yaml:8` có ghi rõ: "Chưa có mục cấu hình 'init' (LiDAR hay depth): DriveStudio vẫn tự khởi tạo từ LiDAR bên trong trainer".
- Nền được khởi tạo bằng `from_lidar`, cộng thêm điểm ngẫu nhiên. Không có LiDAR thì nền chỉ còn điểm ngẫu nhiên, hội tụ chậm và hình học kém.
- Actor được khởi tạo bằng điểm LiDAR nằm trong box (`get_init_objects`). Không có điểm thì instance rỗng, và trainer xoá node rỗng (`empty_classes` trong `scene_graph.py`). Kết quả là mất hết xe và người.
- Stage `init.*` dùng depth thay cho LiDAR đang nằm trong kế hoạch (ARCHITECTURE mục 7.4 bước 4, và "depth prior" trong SPEC mục 6.3), chưa được cài đặt.

Mình kết luận như trên từ việc đọc code. Mình chưa chạy thử một run OmniRe không có LiDAR.

### 6.2 Khi không có LiDAR thì cần thay bằng gì

| Phần | Dùng LiDAR | Thay bằng camera | Đánh đổi |
|---|---|---|---|
| Khởi tạo nền | Điểm LiDAR | Điểm SfM (COLMAP), stereo hoặc depth đơn mắt (depth prior) | Tỉ lệ và độ chính xác kém hơn, nhất là ở xa và trên mặt đường ít vân |
| Khởi tạo actor | LiDAR trong box | Depth trong box chiếu từ ảnh | Xe ít điểm, dễ sai hình dạng |
| Auto-label box 3D | MS3D, CenterPoint… | Detector 3D từ camera (đơn hoặc đa camera) | Sai số độ sâu và kích thước box lớn hơn, nên Gaussian bị cắt hoặc nhòe |
| Road layer | Mặt đất và cường độ LiDAR | Phân đoạn ảnh cộng depth | Mặt đường và vạch làn kém chính xác |

### 6.3 Hệ quả cho mục tiêu của mentor

- Log có LiDAR: đi được trọn luồng hiện có, cộng thêm auto-label. Đây là đường ít rủi ro nhất.
- Log chỉ có camera: rẻ và dễ scale hơn, nhưng phải làm thêm ba thứ: stage khởi tạo bằng depth, auto-label từ camera, và road layer từ ảnh. Chất lượng ở cả ba chỗ đều thấp hơn.
