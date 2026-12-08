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

Chạy một lần cả đợt tuần 05 (mục A phần train chunk, B, E và một run Instant NuRec có vật chuyển
động để viết scene graph sau): `envs/week05_experiments.sh`, trên máy thuê.

```bash
bash envs/vast.sh exec 'nohup bash envs/week05_experiments.sh all > logs/week05.log 2>&1 &'
bash envs/vast.sh exec 'bash envs/week05_experiments.sh status'
bash envs/vast.sh pull        # run về đúng runs/<scene>/<approach>/<run_id>/ ở máy mình
```

Mỗi bước bỏ qua phần đã xong, chạy lại được sau khi sửa lỗi. Mỗi run có `d2s/repro.json` (manifest
tái lập) ngay trong thư mục run; danh sách run của đợt: `logs/week05_runs.txt`.

Máy: bước `full` (NuRec của NVIDIA) chạy trong Docker, nên cần **máy ảo**, không phải container:
trên vast.ai lọc `vms_enabled=true` và chọn template VM Ubuntu có CUDA và Docker; instance thường
của vast.ai và pod GPU của RunPod không chạy Docker bên trong. GPU 48 GB (RTX A6000, L40S, A100).
Bốn bước còn lại chạy được trên cùng máy.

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

## E. Hybrid "Instant NuRec + NuRec" (NuRec của NVIDIA)

Mục đích: chạy lần đầu nhánh `nurec_hybrid_full`. Instant NuRec dựng PLY gộp, rồi NuRec
(github.com/NVIDIA/NuRec, `release/26.10`) khởi tạo lớp nền từ PLY đó và train theo cảnh. Code viết
theo tài liệu NVIDIA; đã chạy thật một lần bằng Apptainer (kết quả cuối mục).

Cần: GPU > 24 GB (khuyến nghị 48 GB: A100, L40S, H100…), driver R580+, môi trường Instant NuRec
(mục B), và một trong hai: Docker 23.0.1+ có Buildx và NVIDIA Container Toolkit 1.13.5+ mà tài
khoản dùng được, hoặc user namespace không đặc quyền để cài Apptainer không cần root (ARCHITECTURE
mục 2.23; bộ cài tự chọn, cần khoảng 40 GB trống khi dựng). Build NuRec lần đầu khoảng 25 phút
trên 16 nhân.

```bash
bash envs/install_nurec_full.sh
d2s run start nurec_hybrid_full --scene kitti360_0003_long --split every8_stereo_long
```

Những chỗ phải kiểm tra, vì tài liệu không nói rõ:

1. Clip NCore của `prep.ncore` có đúng định dạng NuRec cần không (tài liệu chỉ nói NCore V4 cho
   Instant NuRec). Nếu `ncore-aux-data` hay train báo lỗi định dạng, ghi lại lỗi.
2. Tên LiDAR `lidar_velodyne` và tên camera của clip được NuRec nhận không.
3. Preset `car2sim_6cam.yaml` dùng được với 2–4 camera của KITTI-360 không.
4. `eval.nurec_full/nurec_metrics.json` có những khoá nào. Nếu thiếu `test/ssim` hoặc `test/lpips`
   thì không có `summary.json`; ghi lại khoá thực tế để sửa `make_summary`.
5. `render.nurec_full_video`: lệnh `render --export-video` ghi video ở đâu.

6. Holdout: trong `nurec_run/config/parsed.yaml`, `camera_frame_sampler.name` là `holdout`,
   `exclude_frames_start`/`exclude_every_n_frames` khớp `holdout` trong `train_stats.json`, và
   `val_camera_frame_start/step` giống vậy. Chỉ số khung của NuRec tính theo từng camera trong clip;
   kiểm tra nó trùng chỉ số khung của clip (`clip.json`, `frame_ids`) bằng cách đối chiếu mốc thời
   gian của vài ảnh `val` với khung test của split. Lệch thì holdout loại nhầm khung.
7. Mang về danh sách công cụ export của NuRec (`nurec_dev bazelisk run //:run -- --help` và
   `--help` của từng công cụ export) cùng một `last.usdz`, `last.ckpt`: để viết bộ đổi Gaussian ra
   PLY, chấm bằng `eval.ncore` cùng giao thức với các phương pháp khác.

Điểm `nurec-val` là điểm trên khung chưa thấy (holdout), đủ PSNR, SSIM, LPIPS, độ phân giải gốc;
còn khác `eval.ncore` ở vùng chấm và cách tính LPIPS.

Mang về: log của ba stage (`train.nurec_full`, `eval.nurec_full`, `render.nurec_full_video`),
`train_stats.json`, `nurec_metrics.json`, `nurec_run/config/parsed.yaml`, video, manifest. USDZ và
checkpoint chỉ mang về nếu cần render lại.

**Lần chạy đầu (08/12/2026, máy lab RTX 6000 Ada 48 GB, Apptainer, không có quyền Docker).** Run
`20261208-044557-nurec_hybrid_full-3ed6`, KITTI-360 `2013_05_28_drive_0002_sync`, split
`every8_mixed4` (4 camera, 584 khung, holdout bắt đầu khung 8, bước 8), 1 epoch: đi trọn
`prep.ncore` → `train.nurec` → `train.nurec_full` → `eval.nurec_full` → `render.nurec_full_video`
trong 41 phút (Instant NuRec 56 s; `ncore-aux-data` khoảng 6 phút; train và val phần còn lại).
Điểm `nurec-val` trên khung test chưa thấy: PSNR 16,50 dB, SSIM 0,635, LPIPS 0,569. So tham khảo,
khác giao thức nên không so thẳng: run `nurec_hybrid` `4baa` cùng cảnh, cùng split (Instant NuRec
+ tinh chỉnh của drive2sim, chấm bằng `eval.ncore`) 15,05 dB. Trả lời các mục trên:

1. Clip của `prep.ncore` dùng được sau khi ghi pose float32 (`prep.ncore` 0.3.2); clip float64 làm
   train dừng ở "expected scalar type Float but found Double".
2. `lidar_velodyne` và tên camera được nhận.
3. `car2sim_6cam.yaml` không dùng được khi có LiDAR: clip không có thông số cấu tạo LiDAR. Dùng
   `car2sim_6cam_unstructured_lidar.yaml`, góc nhìn dọc −24,8°…+2,0°, tắt `firing_patterns` khi
   xuất USDZ (`train.nurec_full` 0.2.0).
4. Khoá thật: `aggregated_metrics/test/psnr/value` (và `ssim`, `lpips`, các biến thể `_max`,
   `_min`, `_std`, `_var`, `cpsnr/<lớp>`); `eval.nurec_full` 0.1.1 đọc được. Run `3ed6` chạy với
   0.1.0 nên `summary.json` của nó được ghi sau bằng chính `read_metrics`/`make_summary` 0.1.1.
5. `render --export-video` ghi một video mỗi camera vào thư mục stage.
6. `parsed.yaml` có sampler `holdout` khớp `train_stats.json`; chưa đối chiếu mốc thời gian ảnh val
   với khung test.
7. Chưa làm.

## Code liên quan

| Việc | Code | Test |
|---|---|---|
| Ghép trời vào chase NuRec | `render.nurec_video` (`sky`), `external/nurec/tools/ncore_render_chase.py` (`--export-views`, `--sky-views`), `ncore_sky_views.py` | `tests/drive2sim/stages/render/test_nurec_chase.py` |
| Đo chỗ nối chunk | `drive2sim/scripts/chunk_seam.py` | `tests/drive2sim/scripts/test_chunk_seam.py` |
| Manifest tái lập | `drive2sim/scripts/repro_manifest.py` | `tests/drive2sim/scripts/test_repro_manifest.py` |
| Hybrid Instant NuRec + NuRec | `drive2sim/external/nurec/full.py`, `tools/nurec_dev.sh`, `envs/install_nurec_full.sh`, stage `train.nurec_full`, `eval.nurec_full`, `render.nurec_full_video`, `approaches/nurec_hybrid_full.yaml` | `tests/drive2sim/stages/test_nurec_full.py` |
| Đặt tham số khi xuất lại | `d2s export ... --set KHOÁ=GIÁ_TRỊ` | `tests/drive2sim/cli/test_export_sets.py` |
