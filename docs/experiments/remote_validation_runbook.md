# Runbook kiểm chứng trên máy thuê (06/12/2026)

Các việc dưới đây cần checkpoint hoặc chạy GPU thật, không làm được trên máy local (Quadro T2000
4 GB, không có checkpoint c1/c2/c3, chưa cài môi trường NuRec). Code phục vụ chúng đã có và có test
bằng dữ liệu giả; runbook này nói chạy gì trên máy thuê và mang artifact nào về.

Chung cho mọi mục:

- Máy và đồng bộ code, dữ liệu: như `docs/experiments/long_drive_fullopt_vast.md` mục 3 (`envs/vast.sh`).
- Trước khi chạy: `nvidia-smi` (loại GPU, VRAM còn trống); mọi vòng chờ có timeout.
- Ghi manifest tái lập cho mọi run dùng tới, rồi mang về cùng kết quả:
  `python -m drive2sim.scripts.repro_manifest <run_id>... --out manifests/<mục>.json`.
  Manifest ghi commit code, băm `manifest.yaml` của cảnh, file split, checkpoint và lệnh
  `d2s run start` dựng lại plan.
- Kéo về bằng `bash envs/vast.sh pull`; ghi số vào `docs/experiments/long_drive_fullopt_results.md`.

## A. Chỗ nối chunk trên model thật

Mục đích: biết hai chunk kề nhau lệch nhau do màu, do pose/hình học hay do chi tiết, trước khi chọn
cách nối (cắt cứng như hiện nay hay trộn). Trộn chỉ giúp khi lệch là màu.

Cần: checkpoint của c1, c2, c3 (`20261127-201027-omnire-2f64`, `20261127-205220-omnire-f7f0`, c3
theo `benchmarks/long_fullopt.yaml`).

```bash
python -m drive2sim.scripts.chunk_seam plan \
  --chunk 0-175 --chunk 144-319 --chunk 288-463 --run <c1> --run <c2> --run <c3>
# chạy 4 lệnh "d2s render novel ... --frames ... --keep-frames" mà plan in ra
python -m drive2sim.scripts.chunk_seam compare \
  --a runs/.../<c1>/d2s/stages/render.novel/<render_id> \
  --b runs/.../<c2>/d2s/stages/render.novel/<render_id> --out seams/c1_c2.json
python -m drive2sim.scripts.chunk_seam compare --a <c2 render> --b <c3 render> --out seams/c2_c3.json
```

Mang về: `seams/*.json` (kết luận `verdict` và số từng khung), bốn thư mục render đoạn chồng
(`fixer_frames/render`, `alpha`), manifest.

## B. Instant NuRec từ đầu tới cuối: rectify, rig mới, ghép trời, chase

Mục đích: chạy thật đường NuRec mà teammate thêm (calibration chính thức, rig từ pose GPS/IMU,
`rectify_front`), chấm có và không ghép trời, và dựng Reality View có trời.

Cần: GPU có ít nhất 24 GB (như lần chạy N2), môi trường NuRec (`bash envs/install_nurec.sh` hoặc nút
Cài của mục Instant NuRec ở trang Môi trường), weights `pa-multiview`, `pa-front`.

```bash
d2s run start nurec --scene kitti360_0003_long --split every8_stereo_long
python -m drive2sim.scripts.nurec_sky_eval runs/kitti360_0003_long/nurec/<run_id>
d2s export video <run_id> --set preset=chase --set sky=true --set keep_frames=true
d2s export video <run_id> --set preset=chase --set name=chase_unseen --set sky=true \
  --set distance_m=12 --set elevation_deg=24 --set shift_right_m=1.5
```

Kiểm tra: `train.nurec/train_stats.json` có `rectify_front: true`;
`eval.ncore/sky/sky_comparison.json` có hai cột; `render.nurec_video/chase/novel.json` có
`params.sky: true`; xem video, trời không đen.

Mang về: `eval.ncore/` (gồm `sky/`), `render.nurec_video/chase*/` (`novel.mp4`, `novel.json`,
`chase_views.npz`, `chase_sky.npz`), `train_stats.json`, manifest. Không cần mang PLY nếu đã có bản
cũ cùng commit.

## C. Chất lượng Reality View của DriveStudio trên cả đoạn

Mục đích: lượt thử local chỉ vẽ 3 khung (`f8a6`), thấy vùng thiếu dữ liệu và hình kéo nhòe khi camera
ra khỏi góc quay gốc; cần cả đoạn để đánh giá theo thời gian.

```bash
d2s render novel <F1 run> --preset chase --frames 0,463 --keep-frames --fixer
python -m drive2sim.scripts.novel_metrics <thư mục render>/fixer_frames --out novel_metrics.json
```

Mang về: `novel.mp4`, `novel_fixer.mp4`, `novel.json`, kết quả `novel_metrics`, manifest.

## D. Cài môi trường từ đầu trên máy sạch (bàn giao mentor)

Mục đích: xác nhận trang Môi trường cài được và báo đúng trên máy chưa có gì, không chỉ trên máy
đã cài sẵn.

1. Máy mới, chỉ có driver NVIDIA. Làm theo README (cài môi trường chính), mở `d2s studio`.
2. Trang Môi trường: bấm "Quét lại môi trường", chụp trạng thái; "Cài tất cả"; quét lại.
3. Với mỗi mục: ghi trạng thái trước, sau khi cài, thời gian cài, lỗi nếu có.
4. Chạy thử một run nhanh (`--quick`) để chắc trạng thái "OK" nghĩa là dùng được.

Mang về: bảng kết quả từng mục (ghi vào tài liệu), log cài của các mục lỗi.

## Code liên quan

| Việc | Code | Test |
|---|---|---|
| Ghép trời vào chase NuRec | `render.nurec_video` (`sky`), `external/nurec/tools/ncore_render_chase.py` (`--export-views`, `--sky-views`), `ncore_sky_views.py` | `tests/drive2sim/stages/render/test_nurec_chase.py` |
| Đo chỗ nối chunk | `drive2sim/scripts/chunk_seam.py` | `tests/drive2sim/scripts/test_chunk_seam.py` |
| Manifest tái lập | `drive2sim/scripts/repro_manifest.py` | `tests/drive2sim/scripts/test_repro_manifest.py` |
| Đặt tham số khi xuất lại | `d2s export ... --set KHOÁ=GIÁ_TRỊ` | `tests/drive2sim/cli/test_export_sets.py` |
