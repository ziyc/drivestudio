# Log chạy đêm 06–07/12/2026 (vast.ai)

Plan: `docs/experiments/overnight_rerun_vast.md`. Một dòng mỗi lần kiểm: giờ (UTC+7), bước, số dư vast.ai.

## Ghi chú trước khi chạy

- 21:41 06/12: nhánh `feat/overnight-rerun` tách từ `drive2sim` @ `b82afb1`. `origin/drive2sim` đã đi trước 47 commit (`cb46fb6`, merge PR #6 `feat/universal-scene-prep`); local không có commit riêng. **K quyết (22:3x): nhánh `feat/overnight-rerun` fast-forward lên `cb46fb6`** (không đụng `drive2sim` local). Cơ sở: version mọi stage giống hệt (`prep.ncore` 0.3.0, `train.nurec` 0.5.0, `train.drivestudio` 0.3.0, `eval.*`), và `d2s approach check` của cả 5 lệnh hàng đợi cho cùng stage, cùng tham số ở `b82afb1` và `cb46fb6` (so bằng diff), nên cache và số cũ vẫn so được. Khác biệt đáng chú ý ở remote: `approaches/nurec.yaml` đổi mặc định `refine_iters` 30000 → 0 (plan luôn đặt `refine_iters` rõ ràng nên không ảnh hưởng); `recon/` chỉ thêm sửa lỗi biên (stride Adam, k-NN ít điểm, resume khi node rỗng); thêm `nurec_full`, `init.depth`, sky cho chase NuRec (`render.nurec_video sky`).
- `make check` trên máy K không sạch sẵn ở `b82afb1`, **trước khi sửa gì**: `tests/drive2sim/recon/models/test_cull_reasons.py` cần `omegaconf` (`.venv` nhẹ không có; chạy bằng `make test-gpu`); ngoài ra 14 test fail do môi trường (colab, drive, gpu_viewer, make_demo, `test_rig`). `ruff format` và `ruff check` sạch.
- Số dư vast.ai 21:41: 5,93 USD (credit). `vastai show instances` rỗng; khoá SSH `vast` (ed25519) có trên tài khoản.

## P2: lệnh tương đương của các run cũ

Chỉ `--set` khác mặc định được liệt kê. Lệnh dưới là `bash envs/vast.sh run <approach> ...`.

| Run cũ | Cảnh, split | Options đã dùng | Lệnh |
|---|---|---|---|
| `82db` (R0) | `kitti360_0003_long`, `every8_stereo_long` | nurec: `pa-front`, `fisheye_model=rectify120`, `n_gaussians=2000000`, `refine_iters=30000`, `rectify_front=true`, `fixer=false`, `include_dynamic=false` | `run nurec --scene kitti360_0003_long --split every8_stereo_long --set model=pa-front --set n_gaussians=2000000 --set refine_iters=30000 --set rectify_front=true` |
| `92e8` (B0) | như trên | như `82db`, không `rectify_front` | như trên, bỏ `rectify_front` |
| `182d` | `waymo_segment-11839652018869852123_2565_000_2585_000_with_camera_labels`, `every8_5cams` | omnire: `renderer=3dgs`, `fastgs=true`, `campose=false`, `smpl=none`, `seed=0`, lidar | `run omnire --scene <waymo83> --split every8_5cams --set fastgs=true --set smpl=none --set train.drivestudio.seed=1` |
| `c88f` | như trên | pvg: `renderer=3dgs`, `campose=true`, lidar | `run pvg --scene <waymo83> --split every8_5cams --set train.drivestudio.seed=1` |
| `5267` (A-0, không LiDAR) | như trên | pvg như `c88f` + `train.drivestudio.lidar=false` (`lidar_usage` rỗng) | `run pvg --scene <waymo83> --split every8_5cams --set train.drivestudio.lidar=false --set train.drivestudio.seed=1` |

`c88f` là PVG có LiDAR; `5267` là PVG không LiDAR. Đã kiểm bằng `d2s approach check`: `seed=1`, `lidar=false` ra đúng tham số `train.drivestudio` (chưa chạy train).
- 21:52 thuê instance 64416488 (offer 64351761, Vietnam, RTX 4090, 126 GB RAM, 64 lõi, rel 0,999); giá thật 0,463 USD/giờ (gồm đĩa 200 GB). Số dư trước khi thuê 5,93 USD.
- 22:25 K cho phép dùng quyền rồi đi ngủ. `creds` (token Kaggle) đã chép lên máy thuê. Chép cấu hình gcloud lên máy thuê (thay `waymo-auth`) bị bộ phân loại quyền của Claude Code chặn (Sensitive Information Leakage): không lách. Hệ quả: dữ liệu Waymo không tải được trên máy thuê nếu K không chạy `bash envs/week04_vast.sh waymo-auth`; Q4, Q5, Q6 chạy nếu K làm trước khi hàng đợi tới đó, không thì bỏ và ghi lý do. Upload từ máy K ~40–60 KB/s (đo: 20 MB mất 338 s) nên không đẩy được cảnh Waymo 2 GB; KITTI raw cũng tải từ Kaggle trên máy thuê.
- 22:35 Commit bị chặn (quy tắc chung của K: không commit khi chưa hỏi; bộ phân loại quyền cũng chặn). Thay đổi giữ ở dạng chưa commit trên nhánh `feat/overnight-rerun`: `envs/vast.sh` (loại docs, benchmarks khỏi rsync code: docs/ 45 MB video làm setup chậm ~10 phút ở 50 KB/s), `envs/overnight_queue.sh`. K commit khi dậy.

## E7: ATE của MCGS-SLAM sau căn SE(3) và Sim(3) (22:55, máy K, CPU)

Script tạm (không commit): `Umeyama` của `drive2sim/external/mcgs/align.py` trên vị trí camera `FRONT` của keyframe trong `traj_mcgs.txt` so với `ego_pose @ extrinsics` của cảnh, đúng cách `views.fit_alignment` làm (khung ghép theo timestamp, `frames_per_stamp=1`).

| Run | keyframe | quãng đường thật | ATE SE(3) (không tỉ lệ) | ATE Sim(3) (có tỉ lệ) | hệ số tỉ lệ Sim(3) | số đã ghi (`mcgs_eval.json`) |
|---|---:|---:|---:|---:|---:|---|
| `9b77` (lần đầu) | 57 | 563,6 m | 164,39 m | **78,57 m** | 31,65 | 78,571 m, tỉ lệ 31,655, `with_scale: true` |
| `0ad6` (chạy lại) | 67 | 575,4 m | 140,81 m | **3,589 m** | 5,369 | 3,590 m, tỉ lệ 5,369, `with_scale: true` |

Kết luận: **số 3,59 m trên slide là ATE sau căn Sim(3)** (`ate_rmse_m` luôn dùng `with_scale=True`, "như evo `-as`", xem docstring `fit_alignment`), không phải SE(3); plan giả định ngược lại. Hệ số tỉ lệ 5,37 (slide ghi 5,4×) khớp. Sau căn SE(3) (giữ tỉ lệ mét) ATE là 140,8 m, quỹ đạo SLAM sai tỉ lệ hoàn toàn so với quãng đường thật 575 m; hai run lệch nhau 78,6 m → 3,59 m khi tỉ lệ ổn định hơn (31,7 → 5,4). Tái lập đúng cả hai số đã ghi nên phép tính đáng tin. Câu cho slide 13: "3,59 m là sau căn đồng dạng (có tỉ lệ 5,4×); không có tỉ lệ mét thì 140,8 m".

## E8: khác biệt cấu hình BézierGS gốc (run 29,91 dB) và trong tool (22:50, máy K, không GPU)

Nguồn so: mã gốc `Phase 3/BezierGS/configs/base.yaml` cộng `configs/waymo/017.yaml` (config notebook 13: `kascnte/beziergs`, `make_nb13_beziergs.py`, commit `6df0a36`, cảnh 017 khung 61–109, 3 camera) với `drive2sim/configs/methods/beziergs.yaml` và `docs/methods/beziergs.md` (run 1–7 trên `waymo_017_campose`). Đã đọc file cấu hình; **chưa chạy gì và chưa đọc mã loader/optimizer của hai bên**, nên mục "chưa kiểm" bên dưới là chỗ còn nghi.

Giống nhau (đã đối chiếu giá trị): 30.000 bước; `densify_grad_threshold` 0,00017; densify tới bước 15.000 và bắt đầu ở 500 (`warmup_steps`); mỗi 100 bước; reset opacity mỗi 3000; `sh_increase_interval` 2000; `sh_degree` 3; ngưỡng cull opacity 0,005; lr SH 0,0025 (DC) và 0,000125 (phần còn lại); `scaling_lr` 0,005; `rotation_lr` 0,001; trọng số loss `lambda_dssim` 0,2, `lambda_sky_opa` 0,05, `lambda_inv_depth` 0,1, `lambda_lidar` 1,0, `lidar_decay` 1, `lambda_velocity` 1,0, `lambda_dynamic_render` 0,1, `lambda_icc` 0,01; color correction theo sensor 5e-4 → 5e-5; không pose correction; `EnvLight` 1024, lr 0,01; lr vị trí quy ra mét (1,6e-3 → 0,0268 m; 1,6e-5 → 2,68e-4 m); lr đường đi bằng 1/100 lr vị trí.

| Mục | Gốc (017.yaml + base.yaml) | Tool (`beziergs.yaml`) | Ghi chú |
|---|---|---|---|
| `opacity_lr` | 0,005 | 0,05 | tool ghi lý do: run 3 (0,005, trần 5M điểm) kém hơn run 2 (27,27 so với 27,76 dB); nhưng run 3 đổi hai thứ cùng lúc |
| Rasterizer | diff-gaussian-rasterization (fork SuLvXiangXin), `neg_fov`, `undistort` | gsplat | đã ghi trong `beziergs.md` |
| Điểm khởi tạo nền | `num_pts` 600.000 + `random_init_point` 200.000 (cầu) | 263.000 LiDAR + 100.000 ngẫu nhiên gần + 100.000 xa | tool cố khớp 252.912 điểm LiDAR thật |
| Lịch độ phân giải | `resolution_scales [1,2,4,8,16]`, ảnh 640×960 | `res_schedule`: bắt đầu 1/4, gấp đôi mỗi 250 bước | **chưa kiểm** gốc có train đa độ phân giải theo bước không |
| Cull Gaussian lớn | `prune_big_point 1`, `size_threshold 20`, `big_point_threshold 0,1` | `cull_scale_thresh 0,5`, `cull_screen_size 0,15`, `split_screen_size 0,05` (DriveStudio) | khác cơ chế, không cùng thang |
| Chu kỳ prune | `prune_interval 200` | cull theo `refine_interval 100` | khác |
| Ngưỡng split | `densify_grad_t_threshold 0,002`, `no_time_split`, `time_split_frac` | không có (không có trục thời gian riêng) | PVG-time không còn trong Bézier |
| Giới hạn điểm | `densify_until_num_points 5.000.000` | chưa đặt trong config (run 3 thử trần 5M) | **chưa kiểm** |
| `position_lr_delay_mult` | 0,01 | không có | **chưa kiểm** |
| Mask động, box | Grounded-SAM + `bbox_frame_interval 6`, `refined_bbox` | mask SegFormer + box mỗi khung | đã ghi trong `beziergs.md` |
| Hệ toạ độ, thời gian | PCA chuẩn hoá, [−0,5; 0,5] | mét, [0; 1] | đã ghi |
| Split, metric | `eval: true`, `testhold 4`, `evaluate.py` của gốc | `every4_3cams`, 8-bit, `valid_masks`, metric của `eval.standard` | **chưa kiểm** có cùng ảnh test, cùng mask hợp lệ, cùng mạng LPIPS |
| Dữ liệu | cảnh 017 do tác giả xử lý sẵn | cảnh 017 chuyển sang DriveStudio bằng script dùng một lần (`waymo_017`, `waymo_017_campose`) | pose camera khác ở bản không `campose` |
| Số Gaussian cuối | 1,87 triệu | 3,9–4,7 triệu (không FastGS) | nghi cull/densify khác (hai dòng trên) |

Kết luận ngắn: không có hyperparameter nào trong bảng giải thích riêng 2,5 dB (run 2, 3, 5 đã đổi lr mà không quá 0,5 dB); ứng viên đáng thử trước là (1) cách cull Gaussian lớn và prune mỗi 200 bước (số Gaussian cuối gấp đôi gốc cho thấy khác biệt ở đây), (2) metric và split khác nhau (đo lại bản gốc bằng `eval.standard` trên cùng ảnh test), (3) lịch độ phân giải. Chưa làm thí nghiệm nào.
- 22:31 | cài môi trường (requirements, chưa SETUP_DONE); prepare chain đã chạy nền; đẩy checkpoint 12% | số dư 5,47 USD
- 22:45 | SETUP_DONE; extras (conda, MCGS, NuRec) đang cài; prepare chain chờ/chạy | số dư 5.32
- 22:53 | gcloud đăng nhập trên máy thuê (K dán mã qua chat); KITTI raw đang tải | 
