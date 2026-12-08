# Kết quả đợt chạy đêm 06–07/12/2026 (vast.ai, một RTX 4090)

Plan: `overnight_rerun_vast.md`. Log từng bước: `overnight_rerun_log.md`. Máy 64416488, thuê 21:52 ngày 06/12, huỷ 04:12 ngày 07/12 (`vastai show instances` rỗng). Số dư 5,93 USD lúc đầu, 1,06 USD lúc huỷ: **chi 4,87 USD** (giá thuê 0,463 USD/giờ + phí băng thông tải xuống 0,053 USD/GB, tốn khoảng 1 USD vào conda, pip, KITTI raw 8 GB, Waymo, checkpoint). Dữ liệu đã kéo về `Phase 3/results/Week05/overnight/` và `runs/`; video chiếu ở `Phase 3/Demo_trinh_bay/moi/` (không ghi đè file cũ).

## Slide cần sửa

Cột "số cũ" lấy từ plan và các run cũ trong repo, không đọc slide thật; kiểm lại với slide trước khi sửa.

| Slide | Mã | Số cũ | Số mới | Câu đề xuất |
|---|---|---|---|---|
| 2 | E4, E1 | thẻ +3,3 dB (21,64 so với 18,34) | **+3,24 dB** (R 21,62 ± 0,02 với 4 run, B 18,39 với 2 run) | "Rectify camera trước cho NuRec: +3,2 dB PSNR (21,6 so với 18,4), lặp lại 4 và 2 lần; độ lệch giữa các lần refine ≤ 0,1 dB" |
| 10 | E6 | OmniRe + FastGS 25,92; PVG có LiDAR 24,01; PVG không LiDAR 25,02 | seed 1: OmniRe **25,87**, PVG có LiDAR **23,99**; không LiDAR **chưa chạy lại** | "Hai seed lệch ≤ 0,06 dB (OmniRe 25,92 / 25,87; PVG 24,01 / 23,99), khoảng cách giữa các method lớn hơn nhiều so với dao động seed (≈1,9 dB)" |
| 13 | E7 | ATE 3,59 m, tỉ lệ 5,4× | 3,59 m **là ATE sau căn Sim(3)** (có tỉ lệ 5,37); sau căn SE(3) là **140,8 m** (lần chạy lại) và 164,4 m (lần đầu, Sim(3) 78,6 m) | "ATE 3,59 m chỉ sau căn Sim(3) với scale 5,37; quỹ đạo MCGS-SLAM không có thang mét (SE(3): 141 m trên 575 m)" |
| 14 | E3, E2 | cảnh dài: F1 so với chunk | compare_long, 57 khung test 0–463: **F1 23,41 / 0,777 / 0,213; C3 26,07 / 0,862 / 0,068** (PSNR / SSIM / LPIPS). Vùng xe (7 khung): F1 19,00, C3 20,67 | "Ghép chunk hơn một khối 2,7 dB trên cùng ảnh test (0–463); xe là điểm yếu của cả hai (≈19–21 dB so với 23–26 cả ảnh)"; xem giới hạn của E2 bên dưới |
| 15 | E4, E1 | NuRec KITTI 21,64 (rectify) và 18,34 (không) | R 21,611 / 21,633 / 21,596 / 21,644; B 18,331 / 18,438 (clip mới, `prep.ncore` 0.3.1) | Số cũ giữ nguyên trong ±0,03 dB; thêm "đã lặp lại, dao động ≤ 0,1 dB". SSIM R 0,700 so với B 0,613 và 0,616; LPIPS 0,370 so với 0,462 và 0,459 |
| 16 | E1 | Reality View nghiêng | R0 trên clip `rig_frame: pose`, 464 khung 1024×576, Fixer full, hai rig (xem bảng Q2) | Dùng video `R0_RealityView_*` ở `Demo_trinh_bay/moi/`; Fixer làm ảnh nét hơn (độ nét mặt đất 3,47 lên 3,74 ở rig mặc định, 3,09 lên 3,60 ở rig chưa thấy); số này đo độ nét, không đo độ đúng so với thực tế |
| 17 | E5 | (chưa có số cũ trong repo để đối chiếu) | Waymo 83, 4000 bước: test base 25,87 → control 26,20 → fixer 26,15; chase: lỗ mặt đất 4,8% → 3,9% → **2,6%**, độ nét mặt đất 0,0057 → 0,0071 → **0,0122** | "Fixer sửa mặt đất ở góc chưa thấy tốt hơn fine-tune thường (−32% lỗ, nét ×1,7) mà không mất độ chính xác trên ảnh test (±0,05 dB)"; 1 seed, 1 cảnh |
| 18 | E1 | "camera chase nghiêng" | clip `prep.ncore` 0.3.1: `up_axis: +z`, rig theo hệ pose GPS/IMU nằm ngang | Có thể bỏ dòng "nghiêng" cho NuRec; độ thẳng đứng của `+z` kiểm theo cách dựng, **chưa đo bằng số** trên clip (log của `prep.ncore` nằm trong cache đã mất cùng máy) |
| 22 | E6 | mốc không LiDAR (PVG `5267`, 25,02) | **chưa chạy lại** (bỏ vì hết ngân sách) | Giữ số cũ, ghi "1 seed" |

## Việc không chạy hoặc khác kế hoạch

| Mục | Kế hoạch | Thực tế | Lý do |
|---|---|---|---|
| Q4 PVG không LiDAR | chạy | **bỏ** | còn khoảng 0,17 USD trước trần 5,0 khi PVG có LiDAR xong |
| Q2 cho B0 (`q2_b0`) | chạy | **bỏ** | như trên |
| Q6 NuRec Waymo rectify | tuỳ chọn, chi < 3,5 USD | **bỏ** | chi đã vượt 3,5 USD từ 23:30 |
| Q7 Reality View F1 864 khung | tuỳ chọn, chi < 4,0 USD | **bỏ** | như trên |
| B0, B1 | không rectify | chạy lại lần hai | lần đầu dùng nhầm `rectify_front=True` (mặc định đổi từ `train.nurec` 0.5.0); run nhầm giữ làm bản lặp thứ tư của R |
| E2 | chiếu box 3D | dùng mặt nạ động của cảnh | không có thời gian viết phép chiếu box; chỉ 7 khung có xe đủ lớn |
| `D2S_PULL_LIGHT` | không dùng | bản nhẹ cho R1/R2/R3/B1 và PVG (không train.nurec, refine, ply, checkpoint) | giữ băng thông và phí; R0, B0, OmniRe `07d4` kéo đủ |

## Q1 · NuRec KITTI trên clip mới (E4, E1)

Clip `kitti360_0003_long` dựng lại bằng `prep.ncore` 0.3.1 (`rig_frame: pose`); options như `82db`/`92e8` (2M, refine 30k, `pa-front`).

| Tên | Run | `rectify_front` | PSNR | SSIM | LPIPS | Gaussians | PSNR image_01 (chỉ test) |
|---|---|---|---:|---:|---:|---:|---:|
| R0 | `20261206-163516-nurec-cf0d` | true | 21,611 | 0,6998 | 0,3698 | 1.812.741 | 21,223 |
| R1 | `…170736-nurec-37b3` | true | 21,633 | 0,6999 | 0,3697 | 1.812.741 | 21,236 |
| R2 | `…172543-nurec-c738` | true | 21,596 | 0,6998 | 0,3697 | 1.812.741 | 21,208 |
| R3 (B0 nhầm) | `…174409-nurec-05c1` | true | 21,644 | 0,6999 | 0,3696 | 1.812.741 | 21,242 |
| B0 | `…180543-nurec-648b` | false | 18,331 | 0,6129 | 0,4618 | 1.839.434 | 18,24 |
| B1 | `…182428-nurec-748a` | false | 18,438 | 0,6161 | 0,4591 | 1.839.434 | |

R: trung bình 21,621, độ lệch chuẩn 0,02 (4 run). B: trung bình 18,385 (2 run). R − B = +3,24 dB. Số cũ: `82db` 21,643, `92e8` 18,342 (chênh +0,00 và −0,01 dB). Mỗi run mất 18–22 phút.

## Q2 · Reality View + Fixer của R0 (E1)

464 khung (0–463), 1024×576, Fixer full; mã `novel_metrics.py`. Rig mặc định 16,2 m / 16,9°; "chưa thấy" 12 m / 24° / +1,5 m phải.

| Rig | alpha < 0,9 | ground_hole | ground_thin | PSNR render so với đã vá | độ nét sau vá | độ nét trước vá |
|---|---:|---:|---:|---:|---:|---:|
| Mặc định | 20,4% | 8,4% | 31,9% | 23,60 | 3,74 | 3,47 |
| Chưa thấy | 22,9% | 8,0% | 31,5% | 23,17 | 3,60 | 3,09 |

## Q3 · Chấm chung trên ảnh test (E3) và kiểm xe (E2)

`export_test_frames.py` ghi 214 ảnh F1 (aed6) và 114 ảnh của c1–c3 ghép theo `owner_ranges`; `compare_long.py` trên 57 khung test, hai camera.

| Model | Tập | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| F1 | 0–319 (39 ảnh) | 24,38 | 0,807 | 0,174 |
| C3 | 0–319 | 26,97 | 0,876 | 0,057 |
| F1 | 0–463 (57 ảnh) | 23,41 | 0,777 | 0,213 |
| C3 | 0–463 | 26,07 | 0,862 | 0,068 |

PSNR theo 100 m: F1 28,4 → 24,0 → 23,5 → 20,9 → 19,0 …; C3 31,6 → 26,3 → 26,2 → 23,0 → 22,4 → 24,2 → 24,5 (chunk c3 đến 700 m). Camera chỉ test (R2): F1 21,66 (107 ảnh); C3 24,76 (57 ảnh, khác tập khung nên không so trực tiếp).

E2 (giới hạn): chỉ 7 khung có xe đủ lớn nên số liệu chỉ để minh hoạ. PSNR vùng xe F1 19,00 và C3 20,67 (+1,67 dB). Số Gaussian xe của F1 giảm từ 150.520 xuống 13.637 (−91%) theo log train; chunk mất 72–82% trong 30k bước. Log không ghi lý do cull, nên **chưa chứng minh cull là nguyên nhân F1 kém C3**. Ảnh ghép: `F1-vs-C3_vung-xe_khung208-448.jpg`.

## Q4 · Lặp seed Waymo 83 (E6)

| Run | Seed | PSNR | SSIM | LPIPS | Xe PSNR | AbsRel | Gaussians | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OmniRe + FastGS `182d` | 0 | 25,922 | 0,799 | 0,381 | 23,747 | 0,0421 | 208.920 | 1120 |
| OmniRe + FastGS `07d4` | 1 | 25,867 | 0,795 | 0,388 | 23,675 | 0,0429 | 198.909 | 1715 |
| PVG có LiDAR `c88f` | 0 | 24,008 | 0,755 | 0,470 | 15,012 | 3,047 | 1.920.399 | 1741 |
| PVG có LiDAR `a966` | 1 | 23,989 | 0,755 | 0,469 | 15,021 | 2,705 | 1.921.183 | 2638 |

PVG seed 1 dùng `campose: true`, `lidar: true` như `c88f`. Thời gian seed 1 dài hơn vì chia GPU với Q3/Q5. Không có AbsRel và số seed 1 cho PVG không LiDAR.

## Q5 · Fine-tune bằng ảnh Fixer trên Waymo 83 (E5)

Từ checkpoint `07d4`, 4000 bước, 432 pseudo view (khung chẵn, trừ khung test), L1 trọng số 0,5 mỗi 2 bước; mỗi biến thể ≈4 phút.

| | PSNR test | SSIM | LPIPS | hole (odd / alt) | thin (odd / alt) | sharp (odd / alt) |
|---|---:|---:|---:|---|---|---|
| base | 25,867 | 0,795 | 0,388 | 4,8% / 4,0% | 25,3% / 27,4% | 0,0057 / 0,0045 |
| control | 26,204 | 0,796 | 0,383 | 3,9% / 3,2% | 20,9% / 22,5% | 0,0071 / 0,0056 |
| fixer | 26,153 | 0,800 | 0,374 | 2,6% / 1,8% | 17,6% / 18,1% | 0,0122 / 0,0096 |

Control tăng 0,34 dB test so với base, nên phần tăng của fixer so với base không riêng do pseudo view. Một seed, một cảnh.

## Lỗi gặp và cách xử lý

| # | Lỗi | Nguyên nhân | Xử lý |
|---|---|---|---|
| 1 | micromamba của MCGS treo > 20 phút, chặn cài NuRec | mạng chậm; MCGS không thuộc Q1–Q7 | thêm `SKIP_MCGS=1` vào `week04_remote.sh`, chạy lại extras (commit `25dfdbe`) |
| 2 | `q1_r0` lỗi: thiếu checkpoint `pa-front` | extras chỉ cài `pa-multiview` | `install_nurec.sh --from 3 --models pa-front` |
| 3 | `T_world_base must be the same` khi ghép 7 đoạn | ma trận xoay rig lệch trực chuẩn 1e-6 (calibration 7 chữ số), NuRec nghịch đảo SE(3) bằng chuyển vị và so với atol 1e-3 | chiếu về SO(3) bằng SVD, `prep.ncore` 0.3.0 → 0.3.1 (commit `afddbfe`); sau sửa merge qua. Nguyên nhân là kết luận từ đo (1e-6 → 4e-16) và run thật, chưa thử nghiệm đối chứng khác |
| 4 | `d2s export video` ghi đè `render.nurec_video` | mỗi lần xuất thay thư mục của stage | sao lưu từng rig; thêm `q2_keep` vào queue |
| 5 | rig `def` xuất lại trùng byte với `unseen` | export thừa hưởng tham số của lần xuất trước trong cùng run | đặt rõ `distance_m=null`, `elevation_deg=null`, `shift_right_m=0` |
| 6 | B0 và B1 chạy nhầm có rectify | `rectify_front` mặc định `True` từ `train.nurec` 0.5.0; bảng P2 của tôi bỏ sót | thêm `--set rectify_front=false`, chạy lại |
| 7 | smoke Q3/Q5 không nạp được checkpoint OmniRe | cache mask (key khác) và `prep.smpl` không có trên máy thuê | symlink mask `cb28d4be` sang `4821f608` (chưa so nội dung từng ảnh) và đẩy `prep.smpl` 32 MB |
| 8 | đẩy checkpoint và code chậm | uplink 40–60 KB/s | loại docs, benchmarks khỏi rsync; máy tự tải KITTI từ Kaggle và Waymo từ GCS |
| 9 | gcloud không cài được qua `!` (cần terminal thật) | stdin không có | chạy `gcloud auth login` qua FIFO, K dán mã trong chat |

## Chưa kiểm hoặc cần lưu ý

- `make check` hỏng ở bước thu thập test (thiếu omegaconf trong `.venv` nhẹ) và 14 test lỗi do môi trường, đã như vậy trước khi sửa; ruff sạch.
- `pseudoview_finetune.py` và `export_test_frames.py` chỉ chạy trên GPU trong đêm này (smoke và Q3/Q5); chỉ có test cho các hàm thuần.
- PSNR của R/B so với số cũ khớp trong ±0,03 dB, nên clip `prep.ncore` 0.3.1 không đổi chất lượng; chưa so từng ảnh.
- Run seed 0 chạy ở lượt trước, seed 1 trên 4090 vast.ai (máy của seed 0 chưa kiểm); thời gian train không so được với nhau.
