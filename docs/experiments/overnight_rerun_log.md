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
- 22:55 | CKPT_aed6 lên máy; KITTI raw vẫn đang tải | số dư 4,88 (đã chi 1,05 từ 5,93). Giá thuê 0,463/giờ cộng băng thông tải xuống 0,053 USD/GB (conda, pip, KITTI 8 GB, Waymo): chi tiêu nhanh hơn giá giờ; ngưỡng Q6 (<3,5) và Q7 (<4,0) có thể không đạt
- 23:05 | CKPT_3e21, CKPT_8229 lên máy; raw KITTI 8,4 GB trên máy; mamba MCGS đang cài | số dư 4,53
- 23:12 | KITTI ingest xong (864 khung), splits tạo; micromamba MCGS treo >20 phút và chặn NuRec: dừng, thêm SKIP_MCGS=1 vào week04_remote.sh, chạy lại extras từ NuRec (MCGS không thuộc Q1–Q7)
- 23:18 | q1_r0 bắt đầu (prep.ncore xong, masks chạy, GPU 49%); EXTRAS_DONE, PREP_FIXER_DONE; Waymo 83 bắt đầu tải | số dư 3.55
- 23:26 | Q1/Q2 fail ngay: thiếu checkpoint NuRec pa-front (extras chỉ cài pa-multiview). Cài pa-front (install_nurec.sh --from 3 --models pa-front) song song; hàng đợi đã sang q4_omnire (Waymo). Phải chạy lại Q1/Q2 bằng bước tên | số dư 3.49
- 23:30 | khởi động lại queue (xoá STEP_*_FAIL): q1_r0 chạy train.nurec (pa-front, rectify) | số dư 3.42
- 23:30 | q1_r0: rectify xong, nurec_predict (pa-front) bắt đầu | số dư 3,42 (giảm 0,57 trong 15 phút: tải Waymo, venv Waymo, pa-front; kiểm tra lại tốc độ khi không còn tải)
- 23:40 | Q1 lỗi lần 2: NuRec 'T_world_base must be the same' khi ghép 7 đoạn trên clip rig_frame=pose. Nguyên nhân (đo): ma trận xoay cam0_to_rig lệch trực chuẩn 1e-6 (calibration 7 chữ số), nhân quãng ~1 km vượt atol 1e-3 của NuRec. Sửa: chiếu SVD về SO(3) trong kitti360_rig.level_cam0_to_rig (4e-16 sau sửa), prep.ncore 0.3.0 → 0.3.1. Sau sửa train.nurec ghép xong, q1_r0 đang refine | số dư 3.34
- 23:55 | q1_r0 xong (18 phút, run 20261206-163516-nurec-cf0d, prep.ncore 0.3.1): front-left PSNR 21,61, SSIM 0,700, LPIPS 0,370; front-right (test-only) 21,22; gaussians 1,81 M; coverage 0,904. Số cũ của 82db: 21,64 (lệch -0,03 dB, trong ngưỡng 1 dB). Hàng đợi sang q2 (video chase + Fixer) | số dư 3,22
- 00:08 | q2_r0_unseen xong; phát hiện export video ghi đè render.nurec_video (chase_def mất): sao lưu chase_unseen (638 MB) sang /workspace/overnight/q2/r0_unseen, xuất lại def bằng q2_def_again.sh rồi đo novel_metrics; sửa queue (q2_keep) cho lượt sau (q2_b0). Queue đang chạy q1_r1 | số dư 3.11
- 00:29 | R1 xong: PSNR 21,633 (R0 21,611). Phát hiện: d2s export video thừa hưởng tham số rig của lần xuất trước trong cùng run, nên def xuất lại sau unseen cho khung trùng byte với unseen; xuất lại def với distance_m=null elevation_deg=null shift_right_m=0 (đã thấy cờ mặc định trong log); r0_unseen (bản gốc 17:00) giữ nguyên | số dư 2,97
- 00:37 | Q2 R0 xong (464 khung chase 1024x576, Fixer full; rig mặc định và unseen khác nhau sau khi sửa): novel_metrics rig mặc định alpha<0,9 20,4%, ground_hole 8,4%, ground_thin 31,9%, PSNR render-vs-fixed 23,60, sharp_fixed 3,74; rig unseen 22,9%, 8,0%, 31,5%, 23,17, 3,60. Ở /workspace/overnight/q2/r0_def, r0_unseen. q1_r2 đang chạy | số dư 2.89
- 00:46 | q1_r2 xong; q1_b0 chạy. Cache mask của các run OmniRe (key 4821f608) chưa có trên máy thuê: symlink sang cb28d4be (cùng SegFormer, cùng cảnh; chưa so nội dung) và đẩy prep.smpl d2ceb208 (32 MB) để Q3/Q5/Q7 nạp được checkpoint | số dư 2.82 (đã chi 3,10; Q6, Q7 bỏ theo ngưỡng 3,5/4,0 — Q7 xét lại nếu còn trước 05:30)
- 01:06 | LỖI P2: B0 đầu (05c1) chạy với rectify_front=True vì từ train.nurec 0.5.0 mặc định là True (92e8 cũ chạy khi mặc định False) nên ra 21,644 = như R; coi là bản lặp thứ 4 của R (R3). R: 21,611 / 21,633 / 21,596 / 21,644 (trung bình 21,621, lệch chuẩn 0,02). Dừng q1_b1 (chạy sai), sửa queue thêm --set rectify_front=false, chạy lại q1_b0 và q1_b1 (+40 phút). Đã đẩy xong prep.smpl; smoke pseudoview_finetune trên aed6 đang chạy | số dư 2.67
- 01:25 | q1_b0 (rectify_front=false) xong: PSNR 18,331 / SSIM 0,613 / LPIPS 0,462 / 1,839 M gaussians (92e8 cũ: 18,342; lệch -0,01). Smoke pseudoview_finetune trên aed6: prep ra 432 pseudo view, finetune bắt đầu (step 81001, loss hợp lý). q1_b1 chạy | số dư 2,52
- 01:30 | smoke pseudoview_finetune xong trên aed6 (prep 432 pseudo view, finetune control 20 bước + đo chase_odd/chase_alt ra result.json, fixer 0,15 s/ảnh). Biến thể fixer của finetune chưa smoke riêng; Q5 dùng cùng mã | số dư 2.48
- 01:39 | q1_b1 xong: PSNR 18,438 / SSIM 0,616 / LPIPS 0,459. Q1 đủ: R (4 run) 21,621 ± 0,02; B (2 run) 18,385 (18,331; 18,438); R − B = +3,24 dB. Queue sang q4_omnire (Waymo 83, seed 1, fastgs) | số dư 2,41, đã chi 3,52; trần 5,0 chi tức dư 0,93 ≈ 04:50 nếu không có chi phí tải thêm
- 02:37 | q4_omnire (Waymo 83, FastGS, seed 1, run 20261206-183942-omnire-07d4) xong: PSNR 25,867 / SSIM 0,795 / LPIPS 0,388, vehicle 23,675, 198.909 gaussians, train 1715 s. Seed 0 (182d): 25,922 / 0,799 / 0,381 / 208.920. Chênh seed -0,055 dB; trung bình 2 seed 25,895. Queue sang q5_finetune | số dư 1,96 (chi 3,97)
- 02:58 | q5_finetune xong (Waymo 83, từ checkpoint 07d4, 4000 bước, 432 pseudo view; ~4 phút mỗi biến thể + 1,5 phút đo). Test (ảnh thật): base 25,867 / SSIM 0,795 / LPIPS 0,388; control 26,204 / 0,796 / 0,383; fixer 26,153 / 0,800 / 0,374. Chase (hai rig; hole = ground_hole, thin = ground_thin, sharp = ground_sharpness): base odd 4,8% / 25,3% / 0,0057, alt 4,0% / 27,4% / 0,0045; control odd 3,9% / 20,9% / 0,0071, alt 3,2% / 22,5% / 0,0056; fixer odd 2,6% / 17,6% / 0,0122, alt 1,8% / 18,1% / 0,0096. Kết luận: fixer tốt hơn control trên ảnh chase (hole -32%, thin -16%, sharp x1,7 so với control) và ngang control trên ảnh test (-0,05 dB PSNR, +0,004 SSIM, -0,010 LPIPS); fine-tune thêm 4000 bước của control đã tăng 0,34 dB test so với base, nên phần tăng của fixer so với base không riêng do pseudo view. 1 seed, 1 cảnh. Queue sang q4_pvg (params khớp c88f, seed 1) | số dư 1,80 (chi 4,13)
- 02:58 | bắt đầu kéo về máy K ở nền (không đợi hết hàng đợi): R0 và B0 đủ, R1/R2/R3/B1 bản nhẹ (không train.nurec, refine, ply, video), omnire 07d4, q5, video và metric q2. Đích tạm: drivestudio_plus/results_overnight (ngoài git? chưa ignore, sẽ chuyển sang Phase 3/results/Week05/overnight). Ước ~3,6 GB (~0,19 USD phí tải xuống, ~18 phút ở 3,4 MB/s)
- 03:20 | kéo xong lượt 1 về máy K (R0, B0 đủ; R1/R2/R3/B1 nhẹ; omnire 07d4; q5; q2) tại drivestudio_plus/results_overnight (chuyển sau). Để tiết kiệm giờ máy: dừng queue (q4_pvg vẫn chạy độc lập, tiến trình d2s 42747, marker STEP_q4_pvg sẽ ghi tay sau khi kiểm), chạy q3 song song (nạp dữ liệu CPU). Q4 pvg_nolidar và q2_b0 chỉ chạy nếu còn ngân sách | số dư 1.47
- 03:36 | q3_export + compare_long xong (15 phút; 214 ảnh F1, 114 ảnh c1–c3 ghép theo owner_ranges; GT và mặt nạ từ F1). compare_long, 57 khung test image_00+image_01 trong 0–463: F1 PSNR full 23,41 / SSIM 0,777 / LPIPS 0,213; C3 26,07 / 0,862 / 0,068 (0–319: F1 24,38, C3 26,97). q4_pvg đang ở 18.500/30.000 (chậm vì chia GPU với q3). Số dư 1,35 (chi 4,58): còn ~0,42 trước trần 5,0 chi, tức ~55 phút máy. Quyết định: bỏ q4_pvg_nolidar, q2_b0, Q6, Q7 (không đủ ngân sách); chờ pvg xong (~04:10), kéo pvg và huỷ máy trước 04:30 | 

## E2: xe ở F1 so với C3 (03:37, từ ảnh Q3 và log train cũ; chưa chạy box 3D chiếu)

- Vùng xe dùng mặt nạ động của cảnh (`dynamic/`, không phải box 3D chiếu), nên chỉ phủ những khung có xe đủ lớn (≥2000 pixel ở 1/2 độ phân giải): 7 khung (3 ở 160–320, 4 ở 320–464; 0 khung ở 0–160). Quá ít để kết luận thống kê.
- PSNR trong vùng xe (7 khung, image_00): F1 19,00, C3 20,67 (+1,67 dB); 160–320: 18,29 so với 20,03; 320–464: 19,54 so với 21,16. Cả hai kém nhiều so với PSNR cả ảnh (F1 23,41 và C3 26,07 trên 0–463), tức xe là chỗ yếu của cả hai, F1 yếu hơn.
- Ảnh `results_overnight/q3/montage_e2.jpg` (GT | F1 | C3, khung 208 và 448): ở khung 448 xe tải trắng, F1 nhoè thành một khối sáng, C3 giữ được thân xe và rơ-moóc nhưng còn lốm đốm; ở khung 208 ba xe nhỏ bên phải, cả F1 và C3 đều không dựng xe đỏ.
- Log train của F1 (aed6, 81k bước): số Gaussian RigidNodes giảm đều từ 150.520 (bước 540) xuống 68.935 (bước 10k), 33.204 (20k), 25.049 (30k), 18.737 (40k), 14.793 (60k), 13.637 (cuối): mất 91%, không có đoạn phẳng. Giữa bước 25k và 41k mất khoảng 25% (≈33k xuống ≈25k). Chunk c1/c2/c3 cũng cull mạnh trong 30k bước (37.722 xuống 10.509; 29.840 xuống 5.340; 49.952 xuống 9.734, tức 72–82%). Log chỉ ghi số điểm, không ghi lý do cull (opacity, scale hay ra ngoài box), nên chưa tách được nguyên nhân.
- Kết luận có thể nói: F1 có ít Gaussian xe hơn rất nhiều so với lúc khởi tạo và PSNR vùng xe thấp hơn C3 khoảng 1,7 dB trên 7 khung; chưa chứng minh được cull là nguyên nhân làm F1 kém C3 (F1 cũng kém ở nền, 23,41 so với 26,07 cả ảnh).
- 04:12 | HUỶ MÁY 64416488 (vastai show instances rỗng). Số dư cuối 1,06 USD, đã chi 4,87 USD (5,93 đầu). Đã kéo: R0, B0 đủ; R1/R2/R3/B1, pvg a966 bản nhẹ (không checkpoint, ply); omnire 07d4 đủ; q2, q3, q5, state, log. Không chạy: q4_pvg_nolidar, q2_b0, Q6, Q7 (hết ngân sách)
