# Kết quả: tối ưu đầy đủ cảnh dài KITTI-360, Instant NuRec và Reality View + Fixer (04/12/2026)

Kết quả của plan `docs/experiments/long_drive_fullopt_vast.md`, chạy trên một RTX 4090 thuê ở vast.ai (offer 61088899, instance 63997665, 0,575 USD/giờ khi chạy). Cảnh `kitti360_0003_long` (864 khung, 10 Hz, stereo `image_00` + `image_01`). Số liệu lấy từ `stages/eval.*/summary.json` của từng run trừ khi ghi khác. Run nằm ở `runs/kitti360_0003_long/{omnire,nurec}/`, video ở `runs/kitti360_0003_long/reality_view/` (không commit).

Chưa commit gì: toàn bộ code của nhánh `feat/long-drive-fullopt` còn trong cây làm việc, chờ K cho phép (AGENTS.md mục 6: tài khoản `awun0105`, mỗi commit một phạm vi).

## 1. Tóm tắt

- **F1 (81k bước, lịch dài, bản sửa xe)** PSNR 21,66 so với F0 20,74 (+0,92 dB) trên cả cảnh, và `RigidNodes` còn 13.637 Gaussian lúc cuối (F0 về 0; chưa xem ảnh để xác nhận xe nằm đúng chỗ). Train 89,8 phút.
- **Chia chunk vẫn tốt nhất ở camera gốc:** C3 (c1 + c2 + c3, 30k bước mỗi chunk, 464 khung) PSNR 25,16; F1 trên cùng 464 khung 22,39. Chunk đắt hơn 1,7 lần thời gian train (153 phút so với 90).
- **NuRec thua train riêng cảnh ở camera gốc:** tốt nhất 19,2 dB (refine 30k–81k), chưa refine chỉ 8–11 dB. Thêm Gaussian (2M) gần như không giúp. Ghép bầu trời từ cubemap giúp bản chưa refine (+3,6 đến +5,7 dB) nhưng làm giảm điểm bản đã refine (−0,6 đến −1,2 dB).
- **Reality View:** C3 gộp sắc hơn F1 gấp đôi ở rig mặc định; F1 ít lỗ mặt đất hơn. Fixer làm mềm ảnh ở mọi trường hợp. Chỗ nối chunk không tệ hơn phần còn lại (96 khung quanh chỗ nối trong 464).
- **Waymo:** NuRec chạy được trên cảnh Waymo bằng converter chính thức của NCore; sau refine 30k đạt khoảng 21,8 dB toàn ảnh (khung cuối, 5 view).

## 2. Camera gốc: model train riêng cảnh

Split `every8_stereo_long` (107 khung test × 2 camera, độ phân giải của `eval.standard`). Kết quả `d2s benchmark benchmarks/long_fullopt.yaml`:

| Run | Mô tả | PSNR | SSIM | LPIPS | Gaussian | Train (phút) |
|---|---|---|---|---|---|---|
| `938c` F0 | 30k bước cả cảnh (run #11); `RigidNodes` về 0 | 20,74 | | | | 24,7 |
| `aed6` F1 | 81k bước, `omnire_geer_fastgs_long`, `clamp_rigid_oob`, `prune_opacity_exclude=[RigidNodes]` | **21,66** | 0,689 | 0,372 | 121.382 (Background 107.460, Rigid 13.637, Deformable 285) | 89,8 |

Mốc giữa chừng của F1 (PSNR test): 18,37 ở bước 15k, 21,39 ở 40,5k, 21,66 ở 81k. Tổng Gaussian giảm từ 880.178 (bước 25k; Rigid 38.099) xuống 121.382 sau khi FastGS cắt từ bước 40,5k.

Chia chunk, mỗi chunk 30k bước, `renderer=3dgeer fastgs=true`, không có bản sửa xe:

| Chunk | Run | Khung | PSNR | Train (phút) | Gaussian |
|---|---|---|---|---|---|
| c1 | `3e21` | 0–175 | 28,26 (SSIM 0,862, LPIPS 0,093) | 40,7 | 310k |
| c2 | `8229` | 144–319 | 23,65 (SSIM 0,797, LPIPS 0,159) | 62,1 | 325k |
| c3 | `038c` | 288–463 | 23,14 (SSIM 0,795, LPIPS 0,176) | 50,4 | 244k |
| **C3 gộp** | c1 + c2 + c3 | 0–463 | **25,16** (SSIM 0,820, LPIPS 0,141) | 153,2 | |

Quãng đường 682 m. Hai chỗ nối: 1|2 (khung 144–175) PSNR quanh nối 26,19, kém trung vị −1,90 dB; 2|3 (khung 288–319) 21,33, hơn trung vị +2,96 dB. Không có đoạn xấu.

So cùng khung (trung bình PSNR hai camera, tính từ `frames.jsonl`):

| Khung | F0 | F1 | C3 gộp |
|---|---|---|---|
| 0–319 | 22,35 | 23,10 | |
| 0–463 | 21,68 | 22,39 | 25,16 |
| 0–863 | 20,55 | 21,38 | |

Cách tính của `d2s benchmark` (C3 gộp) và phép lấy trung bình trên `frames.jsonl` khác nhau nên chỉ so trong cùng một cột. Chưa chạy bước chấm chung ba mức mặt nạ (`scripts/compare_long.py`, T9): `eval.standard` và `eval.ncore` không ghi ảnh render của khung test, cần bước xuất ảnh riêng trên máy thuê. Chưa làm.

## 3. Mất xe (`RigidNodes`)

Chẩn đoán và bản sửa nằm ở T2 (log lý do cull theo lớp), T4 (`prune_opacity_exclude`) và cờ `clamp_rigid_oob` (kẹp tâm Gaussian vào box thay vì cull). Bằng chứng đo được:

- 1000 bước trên cảnh dài: không có bản sửa (`05d3`) `RigidNodes` còn 85.692, có bản sửa (`b2de`) 150.615, PSNR như nhau (18,76 và 18,75).
- 30k bước không có bản sửa: `RigidNodes` cuối c1 và c3 chỉ khoảng 10k.
- F1 có bản sửa: 38.099 ở bước 25k, 13.637 ở bước 81k; log cull của `RigidNodes` chỉ vài Gaussian mỗi lần (opacity, màn hình), không có Gaussian bị cull vì vượt box (`oob 0`); lần log cuối ghi 500 Gaussian vượt box, tối đa 4,3 cm.

Còn phải kiểm: F1 có xe đúng chỗ hay không (chưa xem ảnh từng khung có xe); `RigidNodes` giảm từ 38k xuống 13,6k sau bước 25k chưa được giải thích (FastGS prune từ bước 40,5k cho các lớp khác; lớp `RigidNodes` đã loại khỏi prune theo opacity nhưng các cơ chế khác vẫn có thể cắt).

## 4. Instant NuRec trên KITTI-360

Chạy với tấm calibration chính thức của KITTI-360 (converter của repo, `--infos`), vì dữ liệu Kaggle thiếu `ImageSets-rosa-6class` của bộ ROSA. PSNR toàn ảnh trên vùng hợp lệ của `eval.ncore`, hai camera (`image_00`, `image_01`), không ghép trời → ghép trời (cubemap + ma trận affine ISP của NuRec, công thức `A·(rgb + (1 − alpha)·sky) + b`):

| Run | Model | Split | Gaussian cấu hình | Refine | PSNR không trời → có trời | Vùng trời (PSNR) |
|---|---|---|---|---|---|---|
| `c86d` N0 | pa-front | every8_stereo_long | 500k | 0 | 10,74 → 14,41 | 2,58 → 10,67 |
| `1691` | pa-front | every8_stereo_long | 2M | 0 | 10,92 → 14,51 | |
| `10db` | pa-multiview | every8_mixed3 | 2M | 0 | 8,00 → 13,71 | |
| `eeaf` N1 | pa-front | every8_stereo_long | 500k | 30k | 18,82 → 17,63 | |
| `fdcf` N2 | pa-front | every8_stereo_long | 500k | 81k | 19,09 → 18,11 | |
| `46a4` | pa-multiview | every8_mixed3 | 2M | 30k | 19,18 → 18,24 | |
| `cae4` | pa-front | alldata_stereo_long (khung test duy nhất: 863, 2 view) | 2M | 30k | 19,29 → 18,67 | 24,71 → 23,90 |

Giá trị trong `summary.json` của `eval.ncore` (không ghép trời) lệch nhẹ so với cột trên (ví dụ N1 18,93, N2 19,19, `cae4` 19,32) vì hai lần chấm dùng hai đường chạy khác nhau của cùng công cụ; kết luận không đổi.

Kết luận:
- Ghép trời giúp PLY chưa refine (trời không nằm trong PLY) và làm hại PLY đã refine (refine đã nướng màu trời vào Gaussian, cubemap cộng thêm lần hai).
- 2M Gaussian chưa refine chỉ tăng PSNR 0,1–0,2 dB so với 500k, tăng độ phủ (0,48 → 0,73).
- Refine 30k → 81k: +0,26 dB (18,93 → 19,19). Gần hết lợi ích ở 30k.
- pa-multiview chưa refine kém pa-front chưa refine (8,00 so với 10,9, khác split nên không so thẳng); sau refine ngang nhau. Chưa kiểm số học việc hiệu chỉnh camera mắt cá, nên chưa loại trừ lỗi calibration.
- Mọi NuRec trên cảnh này đều dưới F1 (21,66) và C3 (25,16); PSNR cao nhất 19,3 dB.

## 5. Instant NuRec trên Waymo

Cảnh `waymo_segment-11839652018869852123_2565_000_2585_000_with_camera_labels` (198 khung, 5 camera pinhole, 20 giây). Chuyển bằng converter Waymo chính thức của NCore v18.7.0 (`envs/waymo_nurec/convert_waymo_ncore.sh`; cần venv riêng có TensorFlow, xem ghi chú trong script). Chưa nối vào `prep.ncore`: các script ở `envs/waymo_nurec/` chạy tay trên máy thuê. Chấm toàn ảnh (không mặt nạ), tập test = khung chia hết cho 8 (24 khung × 5 camera) trừ full data (khung cuối).

Held-out (context chỉ khung train), 500k Gaussian trừ khi ghi khác, không refine:

| Model | Gaussian | PSNR không trời | PSNR có trời | LPIPS (có trời) | Độ phủ alpha > 0,9 |
|---|---|---|---|---|---|
| pa-front | 494.961 | 14,58 | 18,43 | 0,663 | 0,74 |
| pa-front 2M | 1.958.766 | 14,61 | 17,87 | 0,666 | 0,87 |
| pa-multiview 3 camera | 453.787 | 14,02 | 19,29 | 0,675 | 0,45 |
| pa-multiview 5 camera | 461.551 | 12,94 | 19,01 | 0,679 | 0,28 |

PSNR chỉ trên pixel đã phủ (alpha > 0,9) chênh nhau ít (18,3–19,4) nhưng không so được giữa các run vì độ phủ khác nhau; số trong bảng đã tính cả pixel trống.

Full data (context và refine dùng mọi khung trừ khung cuối; test = khung cuối, 5 view; 2M Gaussian cấu hình, refine 30k, 985 view, 205 giây):

| Model | Chưa refine không trời / có trời | Refine không trời / có trời | LPIPS (refine, không trời) | Train PSNR (refine) |
|---|---|---|---|---|
| pa-multiview 3 camera | 15,56 / 20,67 | **21,86** / 21,63 | 0,536 | 19,26 → 24,77 |
| pa-multiview 5 camera | 15,26 / 20,62 | 21,84 / 21,16 | 0,536 | 19,52 → 24,60 |

Chỉ 5 view test nên số rất nhiễu; không kết luận được mv3 hơn mv5. Chưa chạy full data cho `pa-front`.

## 6. Reality View + Fixer

Render chase (1024×576, FOV dọc 50°, 464 khung 0–463, `fixer_mode: full`). Hai rig: mặc định (`ChaseRig`: 16,2 m, nâng 16,9°) và "chưa thấy" (lùi 12 m, nâng 24°, dời phải 1,5 m). F1 và C3 qua `d2s render novel --preset chase` (thêm `--keep-frames`, `--chase-distance`, `--chase-elevation`, `--chase-shift-right` trong lần làm này); NuRec N2 (`fdcf`) qua `ncore_render_chase.py`. Số đo của `scripts/novel_metrics.py` (không cần ảnh thật):

| Model, rig | Lỗ mặt đất | Mặt đất mỏng | Alpha < 0,9 | Độ sắc trước Fixer | Sau Fixer | PSNR(render, Fixer) |
|---|---|---|---|---|---|---|
| F1, mặc định | 8,4 % | 26,2 % | 27,0 % | 6,73 | 5,23 | 20,99 |
| C3 gộp, mặc định | 10,3 % | 23,9 % | 27,3 % | 12,73 | 7,41 | 20,65 |
| N2, mặc định | 7,1 % | 31,8 % | 21,0 % | 1,84 | 2,51 | 21,70 |
| F1, chưa thấy | 9,0 % | 30,4 % | 23,7 % | 5,20 | 4,56 | 20,06 |
| C3 gộp, chưa thấy | 10,6 % | 26,6 % | 23,6 % | 6,31 | 4,72 | 20,17 |
| N2, chưa thấy | 7,1 % | 32,1 % | 24,0 % | 1,64 | 2,42 | 21,35 |

Lưu ý khi đọc: (a) F1 và C3 dùng mặt đất xấp xỉ bằng nửa dưới của ảnh (render.novel không ghi mặt nạ mặt đất), N2 dùng mặt nạ mặt đất thật từ `ncore_render_chase.py`, nên cột "lỗ" và "mỏng" của N2 không so thẳng với F1, C3; (b) độ sắc |Laplace| cao cũng có thể là ảo giác hoặc nhiễu, phải xem ảnh; (c) Fixer làm giảm độ sắc ở F1 và C3 nhưng tăng ở N2 (ảnh N2 rất nhoè lúc chưa vá).

Chỗ nối chunk của C3 gộp (rig mặc định, ±24 khung quanh hai chỗ nối, 96 khung): lỗ mặt đất 3,3 % so với 12,1 % ở xa chỗ nối, độ sắc 8,24 so với 13,90, PSNR(render, Fixer) 20,43 so với 20,70. Hai chỗ nối chưa đủ để kết luận. Video lưới: `runs/kitti360_0003_long/reality_view/grid_def_F1_C3_N2_top_render_bottom_fixer.mp4` (cột: F1 | C3 gộp | N2; hàng trên chưa Fixer, hàng dưới đã Fixer; hai rig và hai bản Fixer của từng model ở các thư mục cùng cấp). Xem bằng mắt một khung (giây 20 của video lưới): F1 mềm, C3 sắc nhưng có hạt nhiễu ở bìa cây, N2 vệt dọc; Fixer dọn hạt nhiễu và làm mềm cây.

Chưa làm: Reality View cho F0 và F1 ở khung 0–863, `render.nurec_video` với `preset: chase` ngay trong stage (chạy qua công cụ thủ công), ghép trời cubemap cho chase của NuRec.

## 7. Lỗi đã gặp và cách xử lý

- `prep.ncore` thiếu `ImageSets-rosa-6class`: thêm đường calibration chính thức (`stages/prep/ncore.py`, `tools/official_infos.py`, `kitti360_to_ncore.py --infos`).
- Plan dùng `--set train.drivestudio.overrides.<khoá>` nhưng CLI không hỗ trợ: thêm tham số stage `clamp_rigid_oob`, `prune_opacity_exclude`.
- Kaggle token không copy lên máy thuê qua agent (bị chặn): K tự chạy `bash envs/week04_vast.sh creds`.
- `envs/vast.sh setup` đồng bộ cả `.venv-waymo` (3,1 GB): thêm `--exclude '.venv*'`.
- Script hàng đợi coi stage `fail` là xong và dừng máy sớm: các script sau kiểm trạng thái.
- Máy dừng rồi `vastai start` có thể phải chờ GPU: lần này chờ vài phút; không đảm bảo (GPU có thể bị người khác thuê).
- GPU nằm không khoảng 1,3 giờ sau khi F1 xong vì lệnh khởi động hàng đợi thiếu quyền chạy (`Permission denied`) mà không kiểm tra; mất khoảng 0,75 USD.
- Converter Waymo: bản clone HEAD không khớp wheel `nvidia-ncore` 18.7.0 (phải dùng tag v18.7.0); `tools.debug` cần `debugpy`; protobuf mới từ chối `bytearray` (sửa thành `bytes`); `--store-type` phải đặt sau `waymo-v4`.
- `ncore_eval_render.py` chấm toàn ảnh (`--views-json`) cần khoá `protocol_version` trong file plan; không có thì chấm xong mới `KeyError` và mất metrics.
- `ncore_render_chase.py` kiểm `render_id` đúng định dạng `YYYYMMDD-HHMMSS-<4 hex>` sau khi đã vẽ xong video: dùng id sai thì mất cả lượt vẽ (đã chạy lại).
- Lỗi test: cần numpy/torch ở `.venv` nhẹ; dùng venv tạm có thư viện hệ thống.

## 8. Chi phí

Giá chạy 0,575 USD/giờ; giữ máy ở trạng thái dừng tính khoảng 0,148 USD/giờ (đĩa 200 GB); máy đã huỷ nên hết khoản này. Số dư vast.ai quan sát: 5,86 → 2,43 USD sau khoảng 5 giờ đầu (3,43 USD); sau đó K nạp thêm; 6,18 → 3,51 USD trong phần còn lại của lần làm này (2,67 USD, gồm 1,3 giờ GPU nằm không). Ước tổng khoảng 7 USD, dưới trần 12 USD (chưa đối chiếu hoá đơn vast.ai; các lần nạp tiền của K giữa hai đoạn không có ghi chép).

## 9. Việc chưa xong

- Commit (chờ K): cây làm việc gồm code T1–T9, đường calibration chính thức, ghép trời, `render.novel` thêm `keep_frames` và `chase_*`, `envs/waymo_nurec/`, docs, benchmark `benchmarks/long_fullopt.{yaml,json}`.
- T9 chấm chung ba mức mặt nạ (cần bước xuất ảnh render của khung test).
- Reality View của F0, và khung 0–863 cho F1; `preset: chase` ngay trong stage `render.nurec_video`; ghép trời cho chase của NuRec.
- NuRec Waymo chưa nối vào `prep.ncore` và chưa chạy `pa-front` full data.
- Máy vast.ai đã huỷ ngày 05/12/2026 theo yêu cầu của K (`vastai show instances` rỗng; số dư còn 3,16 USD), nên không còn tính phí đĩa. Mọi dữ liệu cần dùng đã pull về trước khi huỷ.

## 10. Kiểm tra trạng thái framework và video (05/12/2026)

Đối chiếu `d2s run list` và `d2s report` với thư mục `runs/` và với bản sao kết quả `Phase 3/results/long_drive_fullopt_0412/` (video, metric từng run, biểu đồ).

- `d2s report` khớp số trong tài liệu này: F1 21,66; F0 20,74; chunk 28,26 / 23,65 / 23,14; NuRec N2 19,19, N1 18,93, `46a4` 19,18, `cae4` 19,32, `1691` 10,86, `c86d` 10,69, `10db` 8,00. Cột "không trời" ở mục 4 là số chấm lại bằng `nurec_sky_eval.py`, lệch nhẹ so với `summary.json` (đã ghi ở mục 4).
- Run `cae4` còn ghi `running` dù tiến trình (pid 12793 trên máy thuê) đã chết khi huỷ máy; stage `render.nurec_video` dở lúc đó. Đã chạy `d2s run cancel` → `cancelled`. Metric (`eval.ncore`, `summary.json`) và `flythrough.mp4` 864 khung vẫn đủ.
- Hai run chẩn đoán 1000 bước `05d3` và `b2de` chỉ là thư mục rỗng ở local (không có `run.json`, không hiện trong `d2s run list`); số `RigidNodes` 85.692 và 150.615 ở mục 3 lấy từ log trên máy thuê, giờ không kiểm lại được.
- Chunk 3 `038c`: thư mục `videos/` của `train.drivestudio` chỉ có thư mục rỗng `novel_30000` (log ghi đã lưu `front_center_interp.mp4` nhưng file không về máy). Mất khi huỷ máy. Còn `render.novel` (Reality View) và mọi metric.
- `render.novel` của F1 còn hai thư mục `fixer_frames/` lẻ (3 khung, từ phép đo độ sắc, không có `novel.json`); `d2s render list` bỏ qua chúng, không ảnh hưởng.
- Số khung đã kiểm bằng `ffprobe`: toàn cảnh 864 (full_set, flythrough NuRec), test 107 (21 cho chunk), Reality View 464 (F1, N2, C3 gộp), 160/144/160 cho ba chunk; lưới 3072×1152. Khung mẫu xem bằng mắt khớp mô tả mục 6 (F1 mềm, C3 sắc nhưng có hạt ở bìa cây, N2 vệt dọc, Fixer làm mềm).
- Video Waymo NuRec không được giữ (chỉ metric ở `runs/waymo_nurec/`).
