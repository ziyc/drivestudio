# Bàn giao: chuẩn bị cảnh universal (Pha 1–5) và L3 (06/12/2026)

Tài liệu này tóm tắt phần việc trên nhánh `feat/universal-scene-prep` (đã push lên `origin`, chưa
gộp vào `drive2sim`): đã làm gì, kiểm chứng tới đâu, chạy thế nào, còn thiếu gì. Chi tiết thiết kế ở
[SPEC.md](SPEC.md), [ARCHITECTURE.md](ARCHITECTURE.md), [CONTRACTS.md](CONTRACTS.md),
[ROAD_DATA.md](ROAD_DATA.md), [SIM_PACKAGE.md](SIM_PACKAGE.md).

## 1. Tóm tắt trạng thái

Code của L3 và năm pha đã gộp, có test tự động và chạy được. Mức kiểm chứng khác nhau theo phần:
phần nào chỉ "chạy được" thì chưa nên coi là đạt chất lượng.

| Phần | Làm gì | Đã kiểm chứng | Còn thiếu |
|---|---|---|---|
| Pha 1: bảng kiểm khi nạp cảnh | 12 vai trò dữ liệu, chọn file bổ sung (`role_overrides`), `SceneEnricher`, bộ đọc cảm biến chuẩn | Giả lập người dùng trên nhiều kiểu nguồn, sửa lỗi, có test | Xong |
| L3: chỉnh actor | Liệt kê, chọn, ẩn, xoá, kéo và sửa quỹ đạo theo điểm mốc trên gói xem trước; phiên bản (`d2s/edits/`); quay video trình duyệt; render video từ gói (`d2s edit render`) | Thử giao diện sau đợt gộp (06/12): danh sách 70 actor, chọn có gizmo, ẩn/xoá, lưu phiên bản (API trả đúng 1 ẩn, 1 xoá), xoá phiên bản qua hộp xác nhận trong trang, không lỗi console | Gói trên máy đều là 0.2 (không có `boxes.json`): hộp chọn lấy từ Gaussian, nhãn theo loại node; chưa thử kéo quỹ đạo bằng chuột thật; chưa áp phiên bản vào CARLA |
| Pha 2: tự gán nhãn 3D (`prep.autolabel`) | Backend `centerpoint` (LiDAR), `fcos3d` (chỉ camera), `gt_noise` (kiểm thử); tracker; chấm AP, đổi ID, độ rung | FCOS3D chạy hết đường ống trên GPU thật (Colab T4); số đo và clip ở mục 3 | Chất lượng thấp; xe hai bánh gần như không bắt được; ID nhảy nhiều; **CenterPoint chưa chạy trên GPU thật lần nào**; chưa đo trên KITTI-360, PHENIKAA |
| Pha 3: lớp đường (`prep.road` → `map.xodr`) | Mặt đường từ LiDAR, làn từ quỹ đạo các xe, xuất OpenDRIVE, nối vào xuất CARLA, xem BEV trên trang Cảnh | Chạy thật trên KITTI-360, file kiểm cấu trúc hợp lệ | Chưa nạp `map.xodr` vào CARLA thật; chưa có vạch kẻ, ngã tư, topology đầy đủ |
| Pha 4: train không LiDAR (`init.depth`) | Độ sâu từ ảnh (worker riêng), ghép thành điểm khởi tạo cho OmniRe/Street GS | `init.depth` chạy trên GPU (32.400 điểm, 9 ảnh, 17 s); khoá cache theo nội dung split; cài worker tự động trên Kaggle/Colab | Chưa train hết một lượt để so chất lượng với bản có LiDAR |
| Pha 5: ước lượng pose (`d2s source slam`) | COLMAP trên thư mục nguồn thô trước khi nạp; nút trong bảng kiểm khi thiếu `ego_pose`; chấm ATE/RPE (`d2s source evaluate-poses`) | Agent báo ghép được 40/40 khung KITTI-360, sai số chiếu lại 0,57 px | **Chưa có số ATE**: cảnh KITTI-360 trên máy chỉ còn camera mắt cá, lệnh cần nguồn thô có camera pinhole; chỉ có backend COLMAP |
| Đường ống cũ (LiDAR + box GT) | Không đổi | Kế hoạch và khoá cache giữ nguyên trên 3 cấu hình; train 1.000 bước trước/sau đợt gộp chênh −0,001 dB; run `44c1` đi trọn train → eval → export | Ổn |

## 2. Lỗi đã sửa trong đợt kiểm chứng cuối

- Chạy tiếp từ checkpoint (đều có từ DriveStudio gốc, chỉ lộ khi chạy tiếp): `SMPLNodes` không
  lưu `nn_ind` (run `1f43` dừng ở bước 15000); node rỗng bị xoá lúc khởi tạo vẫn còn khi chạy tiếp;
  chia cho 0 khi checkpoint đã ở bước cuối. Có test cho mọi loại node
  (`tests/drive2sim/recon/models/test_resume_state.py`).
- Worker FCOS3D đọc sai nội tham số camera (`cal.K`).
- `init.depth` dùng nhầm cache khi nội dung split đổi mà tên giữ nguyên.
- Bộ chấm tự gán nhãn chấm backend một camera trên GT cả vòng 360°: nay lọc GT theo vùng nhìn camera
  (`gt_filter` trong `report.json`).

## 3. Số đo đã có

**OmniRe, KITTI-360 0003** (run `20261205-162515-omnire-829c`, 3DGUT + FastGS + FasterGS, 500 bước,
GPU Quadro T2000): PSNR test 17,73 dB, SSIM 0,524, LPIPS 0,462; train 162 s, VRAM đỉnh 2,3 GB.
Run ngắn để kiểm đường ống, không phải số chất lượng.

**FCOS3D, nuScenes 0061** (Colab T4, tracker `greedy`, GT lọc theo camera):

| | Camera trước | 6 camera |
|---|---|---|
| mAP | 0,086 | 0,107 |
| Ô tô / xe tải / người | 0,276 / 0,120 / 0,121 | 0,246 / 0,206 / 0,123 |
| Xe máy / xe đạp | 0 / 0 | 0,021 / 0 |
| Tỉ lệ GT được khớp | 29% | 29% |
| Đổi ID | 115 trên 45 vật | 445 trên 83 vật |

- Checkpoint FCOS3D train trên nuScenes, cảnh 0061 có thể nằm trong tập train: số có thể cao hơn
  thực tế (chưa kiểm).
- Nguyên nhân đổi ID (đo trên lượt camera trước, 121 lần): 70 lần do hai track song song cho cùng
  vật (FCOS3D ra box trùng), 29 lần do độ sâu nhảy quá ngưỡng ghép, 22 lần do mất box quá 3 khung.
- Clip so sánh box tự sinh với GT:
  `cache/nuscenes_scene-0061/prep.autolabel@0.1.0-c5574fac/viz/fcos3d_vs_gt_CAM_FRONT.mp4`
  (artifact nằm đúng khoá cache, run hoặc thao tác chuẩn bị cảnh cùng tham số dùng lại được).

## 4. Chạy thế nào

```bash
# Studio (trang Cảnh: "Chuẩn bị cảnh"; trang Xem 3D: tab Actor cho L3)
d2s studio --port 8000

# Tự gán nhãn / dựng đường / độ sâu ở cấp cảnh (kết quả vào cache/)
d2s scene prepare <scene_id> prep.autolabel --params '{"backend": "fcos3d", "camera_id": "CAM_FRONT"}'
d2s scene prepare <scene_id> prep.road --input instances=<cache_key>
d2s scene prepare <scene_id> init.depth

# Ước lượng pose trên thư mục nguồn thô trước khi nạp
d2s source slam <thư_mục_nguồn> --camera <camera> --output <thư_mục> [--gt <pose_gt>]

# Phiên bản chỉnh actor (L3)
d2s edit list <run_id>; d2s edit render <run_id> <edit_id>
```

Môi trường worker riêng: `envs/install_autolabel.sh` (CenterPoint), `envs/install_depth.sh`
(độ sâu). FCOS3D cài MMDetection3D 1.4.0 trên Python 3.10 với torch 2.1.2 cu118 (bộ phiên bản đã chạy
được trên Colab). GPU máy local là Quadro T2000 4 GB, chỉ hợp việc nhẹ; việc cần GPU chạy qua Kaggle
(`d2s kaggle push`) hoặc Colab. Notebook Kaggle/Colab clone code từ `origin`, nên phải push trước.

## 5. Việc nên làm tiếp (theo thứ tự)

1. Sửa tracker: gộp box trùng trước khi tracking, Kalman, `max_age` lớn hơn cho backend camera (sửa
   phần lớn ID nhảy, không cần chạy lại detector vì artifact có `detections_raw.json`).
2. Đo tự gán nhãn trên KITTI-360 và PHENIKAA (số đo chính); chạy CenterPoint trên GPU thật lần đầu.
3. Cân nhắc backend camera mạnh hơn (Sparse4D v3, StreamPETR: nhiều camera, nhiều khung, tracking
   end-to-end); kiểm giấy phép và VRAM trước.
4. Nạp `map.xodr` vào CARLA thật; train một lượt Pha 4 để so với bản có LiDAR; lấy số ATE của Pha 5
   trên nguồn thô có camera pinhole.
5. Gộp `feat/universal-scene-prep` vào `drive2sim`.
