# Instant NuRec trong drive2sim

Instant NuRec (NVIDIA, `nvidia/instant-nurec`, commit `f2ecafc`) dựng cảnh 3DGS bằng một mạng feed-forward: không train lại theo cảnh, chỉ suy luận vài chục giây. drive2sim chạy nó như một **codebase ngoài** (`codebase: external:nurec`, ARCHITECTURE mục 2.9), lấy lại phần đã làm ở Fisheye Fusion Lab (converter KITTI-360 → NCore, script chấm điểm, cài đặt, notebook).

## Cài

- `bash envs/install_nurec.sh` (hoặc nút "Cài trên máy này" ở ô môi trường của trang Chạy mới khi chọn Instant NuRec): mã nguồn đúng commit chốt, venv riêng Python 3.11 bằng `uv sync --frozen` (có `nvidia-ncore`), checkpoint `pa-multiview` (khoảng 0,7 GB). Model khác: `--models pa-front`.
- Nơi cài: `D2S_NUREC_DIR`, mặc định `~/.cache/drive2sim/instant-nurec`. Bản đã cài ở chỗ khác (ví dụ `fisheye-fusion-lab/backends/instant-nurec`) thì trỏ biến này tới đó.
- Bước chấm điểm vẽ PLY bằng gsplat của **môi trường chính**, nên môi trường chính cũng phải có.

## Đường dữ liệu

| Stage | Làm gì |
|---|---|
| `prep.ncore` | Đoạn khung và camera của split → clip NCore V4, bằng `external/nurec/tools/kitti360_to_ncore.py` chạy trong môi trường NuRec. Đọc dữ liệu KITTI-360 gốc (bộ ROSA: `ImageSets-rosa-6class/`, `data_poses.zip`, tar ảnh, LiDAR) ở `raw_source.json` của cảnh (ingest ghi) hoặc `D2S_KITTI360_ROOT`. Camera mắt cá resample về camera F-theta 120° của NVIDIA (`rectify120`, mặc định) hoặc giữ cả vòng (`ftheta`). Từ 0.3.0 hệ rig nằm ngang theo hệ pose GPS/IMU và `+z` của world là trục lên thật (`rig_frame: pose`, mặc định); `camera` giữ cách cũ (rig theo camera `image_00`, world nghiêng khoảng 5°). Cache theo cảnh và split |
| `train.nurec` | `run_inference.py --merge` với camera ngữ cảnh theo thứ tự chuẩn của NuRec: `pa-multiview` dùng `image_00` (trước), `image_02`, `image_03` (chéo trái, phải); `pa-front` dùng `image_00`. Số đoạn thời gian tự tính để phủ hết clip (18 khung mỗi đoạn, tối đa 8) |
| `eval.ncore` | Xuất pose, ảnh thật, mask thân xe của các khung test từ clip; vẽ PLY bằng gsplat (3DGUT cho mắt cá); PSNR, SSIM trên vùng hợp lệ (ngoài mask, alpha > 0,9), LPIPS (alex, torchmetrics) với pixel ngoài vùng hợp lệ lấy theo ảnh thật → `summary.json` |
| `export.nurec_ply` | Đổi PLY từ hệ world của clip NCore (rig FLU ở khung đầu, gốc ở `image_00`) sang hệ world của DriveStudio (Velodyne ở khung đầu của split): `extrinsics/0.txt · R(FLU→camera)`. PLY của NuRec chỉ có SH bậc 0 nên chỉ xoay vị trí và quaternion |

Bước tối ưu tiếp (`train.nurec_refine`) có vòng Fixer tuỳ chọn (`fixer`, mặc định tắt): render góc lệch làn, vá bằng Fixer của NVIDIA, tối ưu thêm trên ảnh vá. Xem `docs/methods/fixer.md`.

## Giới hạn

- Chỉ có đường KITTI-360 (như Fisheye Fusion Lab); dataset khác bị khoá ở `prep.ncore`.
- `pq-front` không chọn được: NuRec cố định model này vào camera `camera_front_wide_120fov`, clip KITTI-360 không có tên đó.
- Không đẩy được lên Kaggle, Colab như approach khác (máy từ xa chỉ cài môi trường chính); dùng notebook NuRec tải ở trang Chạy mới.
- Từ `train.nurec` 0.3.0 (30/11/2026) context của NuRec và `train.nurec_refine` chỉ lấy ảnh `split.train` (`context_frame_timestamps`, `restrict_context_sampler`), nên ảnh test không vào model; clip NCore vẫn chứa khung test để `eval.ncore` chấm. Ghi chú trong `nurec_eval.json` của `eval.ncore` ("kể cả khung test theo thời gian") có vẻ đã lỗi thời so với giới hạn này; chưa sửa, chưa kiểm bằng run thật.
- Bầu trời NuRec ghi riêng (`*.sky.npz`), không nằm trong PLY; ảnh render có trời đen, vùng trời bị loại khỏi PSNR nhờ alpha nhưng vẫn vào LPIPS.

## Chạy thật (máy lab, 20/11/2026)

Cảnh `kitti360_0005_nurec`: KITTI-360 `2013_05_28_drive_0005_sync`, 120 khung từ khung 102 (bộ này chỉ có ảnh mỗi 5 khung gốc, nên 0,5 giây một ảnh), 4 camera, LiDAR, không có box 3D. Split `every8` (424 ảnh train, 56 ảnh test). RTX 6000 Ada.

| Lần | Đoạn | Gaussian | Dựng | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| `max_chunks=1` (như mặc định cũ) | 1 | 458 987 | 10 s | 11,9 | 0,38 | 0,14 |
| tự tính (`7`) | 7 | 454 703 | 20,5 s | 13,1 | 0,42 | 0,30 |

Với một đoạn, 8/14 khung test của camera trước không có Gaussian nào (vùng dựng phủ 0%), nên số đoạn nay tự tính. Ảnh render khớp hình học với ảnh thật (đường, dãy nhà, hàng rào cùng chỗ) nhưng mờ.

Mốc so sánh trên cùng cảnh, split `every8_pinhole` (hai camera pinhole `image_00`, `image_01`; 212 ảnh train, 28 ảnh test), vì Street Gaussians và OmniRe cần box 3D mà cảnh này không có:

| Approach | PSNR | SSIM | LPIPS | Thời gian | Gaussian |
|---|---|---|---|---|---|
| PVG, thử nhanh (3000 iteration) | 13,8 | 0,35 | 0,73 | 167 s train | 2 217 749 |
| Instant NuRec `pa-multiview` (1 camera ngữ cảnh) | 14,7 | 0,41 | 0,41 | 11 s | 494 125 |

PVG train riêng cho cảnh cũng chỉ đạt khoảng 14 dB, nên PSNR thấp đến từ dữ liệu (ảnh cách nhau 0,5 giây, khung test xa khung train), không phải từ bản chuyển NuRec. Hai cách đo không giống hệt: `eval.standard` chấm ở nửa độ phân giải, cả ảnh; `eval.ncore` ở độ phân giải gốc, vùng hợp lệ. Cần thử lại trên chuỗi KITTI-360 có đủ khung 10 Hz.

## Cảnh Waymo (04/12/2026, thí nghiệm ngoài stage)

`prep.ncore` vẫn chỉ nhận KITTI-360. Để thử NuRec trên Waymo, `envs/waymo_nurec/convert_waymo_ncore.sh` chuyển một tfrecord sang clip NCore V4 bằng converter chính thức của NCore v18.7.0 (venv Python 3.11 riêng có TensorFlow; chi tiết và các chỗ phải sửa trong script), rồi `run.sh` (held-out, chấm toàn ảnh) và `full.sh` (full data: context và refine mọi khung trừ khung cuối) chạy trên máy thuê. Kết quả: `docs/experiments/long_drive_fullopt_results.md` mục 5. Chưa nối vào stage: cần quyết định cách chọn khung test và mặt nạ thân xe cho Waymo (clip Waymo không có mặt nạ).

## Hybrid (06/12/2026)

Stage `train.nurec` chạy Instant NuRec (feed-forward), dù tên bắt đầu bằng `train.`. Hướng tiếp cận
Hybrid có hai phương pháp, cùng nhận PLY của Instant NuRec làm điểm khởi tạo:

- `nurec_hybrid` (Instant NuRec + Refinement): tối ưu tiếp bằng gsplat (`train.nurec_refine`), sau
  đó chấm, xuất và render như NuRec (`eval.ncore`, `export.nurec_ply`, `render.nurec_video`).
- `nurec_hybrid_full` (Instant NuRec + NuRec): NuRec của NVIDIA (github.com/NVIDIA/NuRec,
  `release/26.10`, chạy trong Docker) khởi tạo lớp nền từ PLY rồi train theo cảnh
  (`train.nurec_full`), chấm bằng `mode=val` (`eval.nurec_full`, giao thức `nurec-val`) và render
  từ USDZ (`render.nurec_full_video`). Khung test của split không vào train: sampler `holdout`
  của NuRec (đọc từ mã nguồn `release/26.10`, `nurec/datasets/samplers/holdout.py`) loại chúng,
  `val` chấm đúng chúng ở độ phân giải gốc, bật SSIM, LPIPS (preset mặc định chấm khung đã train,
  chỉ PSNR, nửa độ phân giải). Chưa chạy thật: runbook mục E.

Approach `nurec` để `refine_iters` mặc định 0 (feed-forward thuần).

