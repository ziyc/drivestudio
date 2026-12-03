# Benchmark tuần 05: tổng hợp mọi run đến 03/12/2026

File định nghĩa: [`benchmarks/week05.yaml`](../../benchmarks/week05.yaml). Gộp `week04.yaml` (đợt 3) và `week04_a2.yaml`, thêm các run mới hoặc chưa có trong file nào.

## Nguồn kết quả

- `runs/` của repo. Ba gói `d2s-bench-week04-20261127T091201Z-1-00{1,2,3}` trong Downloads đã có đủ ở `runs/` (4272 file, cùng kích thước), không cần chép lại.
- Mới chép vào `runs/` ngày 03/12:
  - `waymo_segment-11839…/mcgs/20261202-033251-mcgs-0ad6`: MCGS-SLAM chạy lại run 8 trên Kaggle (`run8_rerun`). File tóm tắt của notebook giữ ở `kaggle_result.json` cạnh `d2s/`.
  - `kitti360_2013_05_28_drive_0003_sync/omnire/20261127-045255-omnire-7a64/d2s/stages/render.novel/`: 4 lần render chase, có và không có Fixer (`render_chase_output`, code `992e31f`).
- Không phải output của framework nên không đưa vào `runs/`: `dir345_output_1`, `dashsplat_fixer_output`, `mcsplat_output`. Các thư mục này nằm trong `Phase 3/Claude outputs/` và `Phase 3/results/MCSplat/`.

## Thay đổi so với tuần 04

| | Run | Lý do |
|---|---|---|
| Thêm | `mcgs-0ad6` (B, W1) | Chạy lại run 8: PSNR 13,23 → 19,72, ATE 78,6 m → 3,59 m |
| Thêm | 4 run W1 cũ `2e85`, `c40a`, `8355`, `76e9` | Giữ để tham khảo; khác cảnh với W1 mới nên không so trực tiếp |
| Thêm | `mcgs-3902` (B, KITTI-360 dài, `every8_pinhole2`) | Có trong runs nhưng tuần 04 bỏ khỏi bảng chính |
| Thêm | BezierGS `5f5d`, `283b` (A-LB, `waymo_017_campose`) | Nhóm A-LB và `calibration` (cùng cấu hình, seed 1 và 2) |
| Thêm | study `kitti360-long-omnire-distance` | 320 khung (`85bd`) so với cả cảnh (`938c`); khác nhau cả ở SMPL |
| Bỏ | `omnire-393f` (A2 A-LB) | Đã được `7a64` chạy lại cùng cấu hình thay thế |
| Bỏ | Run `quick` và run `failed` | Không đủ bước hoặc không có kết quả |

## Metric từng run

Lấy từ `stages/eval.*/summary.json`. Phút là thời gian train, VRAM là đỉnh lúc train (MB). ATE của MCGS lấy từ `kaggle_result.json` (0ad6, 9b77) và `docs/experiments/benchmark_week04.md` (3902). Cột cuối cho biết `data/<cảnh>` có trên máy local không: thiếu thì `d2s benchmark` không dựng được nhóm đó.

| Nhóm | Cảnh | Split | Run | Method | PSNR | SSIM | LPIPS | Phút | VRAM | ATE m | data local |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A A-LB | W1 (waymo 11839) | `every8_5cams` | `20261127-151558-omnire-182d` | omnire (3dgs, FastGS) | 25,92 | 0,799 | 0,381 | 18,7 | 2819 |  | chưa |
| A A-L | W1 (waymo 11839) | `every8_5cams` | `20261127-155423-pvg-c88f` | pvg (3dgs) | 24,01 | 0,755 | 0,470 | 29,0 | 6074 |  | chưa |
| A A-L | W1 (waymo 11839) | `every8_5cams` | `20261127-164106-deformablegs-95e6` | deformablegs (3dgs) | 24,04 | 0,764 | 0,442 | 81,8 | 22129 |  | chưa |
| A A-0 | W1 (waymo 11839) | `every8_5cams` | `20261127-215609-pvg-5267` | pvg (3dgs) | 25,02 | 0,767 | 0,402 | 27,0 | 5573 |  | chưa |
| A A-LB | W1 cũ (waymo 10455) | `every8_5cams` | `20261126-153553-omnire-2e85` | omnire (3dgs, SMPL, FastGS) | 33,37 | 0,951 | 0,056 | 88,8 | 4353 |  | chưa |
| A A-L | W1 cũ (waymo 10455) | `every8_5cams` | `20261126-153553-pvg-c40a` | pvg (3dgs) | 29,79 | 0,911 | 0,126 | 138,0 | 4209 |  | chưa |
| A A-L | W1 cũ (waymo 10455) | `every8_5cams` | `20261126-180532-deformablegs-8355` | deformablegs (3dgs) | 26,94 | 0,916 | 0,119 | 95,8 | 13068 |  | chưa |
| A A-0 | W1 cũ (waymo 10455) | `every8_5cams` | `20261127-075005-pvg-76e9` | pvg (3dgs) | 29,02 | 0,909 | 0,131 | 19,5 | 2382 |  | chưa |
| A A-LB | A2 KITTI-360 0003 sync | `every8_stereo_fisheye2` | `20261126-185145-omnire-f4be` | omnire (3dgut, FastGS) | 23,17 | 0,792 | 0,191 | 30,8 | 3017 |  | có |
| A A-LB | A2 KITTI-360 0003 sync | `every8_stereo_fisheye2` | `20261127-045255-omnire-7a64` | omnire (3dgeer, FastGS) | 22,61 | 0,793 | 0,165 | 27,3 | 3315 |  | có |
| A A-L | A2 KITTI-360 0003 sync | `every8_stereo_fisheye2` | `20261127-033252-pvg-fa62` | pvg (3dgeer) | 19,24 | 0,703 | 0,303 | 70,8 | 6912 |  | có |
| A A-LB | KITTI-360 0003 dài | `every8_stereo_a3` | `20261127-191729-omnire-67b7` | omnire (3dgeer, SMPL, FastGS) | 27,45 | 0,852 | 0,126 | 49,2 | 2523 |  | chưa |
| A A-LB | waymo_017_campose | `every4_3cams` | `20261130-031636-beziergs-5f5d` | beziergs (3dgs, FastGS) | 27,12 | 0,858 | 0,153 | 183,7 | 5433 |  | có |
| A A-LB | waymo_017_campose | `every4_3cams` | `20261130-031636-beziergs-283b` | beziergs (3dgs, FastGS) | 27,26 | 0,858 | 0,151 | 176,5 | 5539 |  | có |
| B | W1 (waymo 11839) | `every8_5cams` | `20261127-150833-mcgs-9b77` | mcgs (full) | 13,23 | 0,648 | 0,771 | 6,8 | 402 | 78,57 | chưa |
| B | W1 (waymo 11839) | `every8_5cams` | `20261202-033251-mcgs-0ad6` | mcgs (full) | 19,72 | 0,711 | 0,550 | 19,4 | 405 | 3,59 | chưa |
| B | KITTI-360 0003 dài | `every8_stereo_long` | `20261127-225543-omnire-938c` | omnire (3dgeer, SMPL, FastGS) | 20,74 | 0,651 | 0,417 | 24,7 | 2714 |  | chưa |
| B | KITTI-360 0003 dài | `every8_stereo_t320` | `20261127-181810-omnire-85bd` | omnire (3dgeer, FastGS) | 25,03 | 0,804 | 0,199 | 54,4 | 2597 |  | chưa |
| B | KITTI-360 0003 dài | `every8_pinhole2` | `20261127-072153-mcgs-3902` | mcgs (full) | 10,25 | 0,388 | 0,638 | 25,6 | 176 | 21,1 | chưa |

## Kết quả `d2s benchmark` trên các nhóm có data local

Ngưỡng hoà lấy từ `calibration` (2 seed BezierGS); σ nhỏ nên ngưỡng giữ mức sàn 0,30 dB.

```
ngưỡng hoà: 0.30 dB (calibration)

track A, ô A-LB: kitti360_2013_05_28_drive_0003_sync, every8_stereo_fisheye2
#   run_id                       approach  PSNR   Avg     pinhole  fisheye  R2 cc  AbsRel  R3 .ply  gap dB  đoạn xấu  phút  VRAM
1   20261127-045255-omnire-7a64  omnire    22.61  0.0744  25.37    21.23    24.59  0.058   18.95    4.21    0         27.3  3315
2*  20261126-185145-omnire-f4be  omnire    23.17  0.0748  25.04    22.24    24.65  0.061   18.90    4.24    0         30.8  3017
thắng: 20261127-045255-omnire-7a64, quyết định bởi train_time  (* = ngang run tốt nhất; † = .ply chưa phải nền tĩnh, R3 không phân xử)

track A, ô A-L: kitti360_2013_05_28_drive_0003_sync, every8_stereo_fisheye2
#  run_id                    approach  PSNR   Avg     pinhole  fisheye  R2 cc  AbsRel  R3 .ply  gap dB  đoạn xấu  phút  VRAM
1  20261127-033252-pvg-fa62  pvg       19.24  0.1254  20.92    18.39    22.83  0.497   11.89†   9.53    0         70.8  6912
thắng: 20261127-033252-pvg-fa62, quyết định bởi avg  (* = ngang run tốt nhất; † = .ply chưa phải nền tĩnh, R3 không phân xử)

track A, ô A-LB: waymo_017_campose, every4_3cams
#   run_id                         approach  PSNR   Avg     pinhole  fisheye  R2 cc  AbsRel  R3 .ply  gap dB  đoạn xấu  phút   VRAM
1   20261130-031636-beziergs-283b  beziergs  27.26  0.0474  27.26    –        –      0.030   –        –       –         176.5  5539
2*  20261130-031636-beziergs-5f5d  beziergs  27.12  0.0482  27.12    –        –      0.030   –        –       –         183.7  5433
thắng: 20261130-031636-beziergs-283b, quyết định bởi train_time  (* = ngang run tốt nhất; † = .ply chưa phải nền tĩnh, R3 không phân xử)
```

## Bảng đầy đủ

Ba cảnh máy vast từng giữ (W1, W1 cũ, KITTI-360 dài) đã được dựng lại trên máy local bằng `envs/fetch_week05_scenes.sh` (03/12/2026):

- KITTI-360 dài: `d2s kaggle ingest`, 864 khung.
- Hai segment Waymo: tải bằng `gsutil`, ingest trên máy local.
- Split tạo lại như tuần 04. Thêm 2 split đã bị bỏ khỏi `setup_benchmark_week04`: W1 cũ khung 0–149 và `every8_pinhole2`.

Số ảnh test của các split khớp với run: W1 cũ 90, `every8_pinhole2` 214.

```bash
d2s benchmark week05 --out benchmarks/week05.json   # kết quả: benchmarks/week05.txt
```

Bảng chạy không cờ `--allow-missing`. Các nhóm có trong tuần 04 ra cùng số với `benchmark_final.txt` (PSNR, Avg, pinhole, R2, R3, đoạn xấu, run thắng), mục chunked #16 cũng vậy. Chỉ có một khác biệt: `.ply MB/100 m` của #16 là `–`, vì hai run chunk trên máy được kéo bản nhẹ, không có `scene.ply`.

Còn một cảnh báo hợp lệ: track B trên W1, `0ad6` chạy trên T4 còn `9b77` trên RTX 4090, nên thời gian và VRAM không so được.

Khi ingest lại W1 đã lộ một lỗi của `ingest/validate.py` (commit `d944d79f`, 01/12): nó đòi LiDAR 4 float32 mỗi điểm, trong khi Waymo của DriveStudio ghi 14. Đã sửa để số float theo dataset (Waymo 14, PandaSet 5, nuPlan 6, còn lại 4).
