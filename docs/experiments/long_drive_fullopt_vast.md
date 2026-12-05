# Plan cho Claude Code: tối ưu đầy đủ cảnh dài KITTI-360, chunk c3, Instant NuRec và Reality View + Fixer trên vast.ai

Plan này giao cho Claude Code chạy trên máy của K (có mạng, `vastai`, `ssh`, khoá SSH). Mọi run GPU chạy trên **một RTX 4090 thuê ở vast.ai**, không dùng Kaggle. Trước khi làm, Claude Code đọc hết file này, `AGENTS.md`, `docs/experiments/benchmark_week04_wave3.md` (cách dùng `envs/vast.sh`, `envs/week04_vast.sh`) và project doc `claude/kitti360-long-full-optimization-vs-nurec.md` (lý do của từng nhánh), rồi làm lần lượt từng mục.

Tài liệu liên quan: `docs/experiments/benchmark_week04_wave3_results.md` (lỗi `RigidNodes`, run #11, #15, #16), `docs/methods/nurec.md`, `docs/methods/fixer.md`, project doc `claude/dir345-roadflat-pseudoview-experiment.md` (notebook 19: cách đo chase view, rig chưa thấy).

## 0. Quy tắc

- **Tiền:** máy tính tiền từ lúc `rent` tới lúc `destroy`. Một máy duy nhất, 1 × RTX 4090. Không để máy ngồi không quá 1 giờ; phải chờ K quyết thì báo K ngay. **Trần 12 USD** cho cả plan; chạm 8 USD thì báo K số còn lại và việc còn lại.
- **Hỏi K trước khi:** thuê máy (đưa 2–3 offer), huỷ máy, sửa code ngoài danh sách mục 2, push.
- **Bí mật:** không in, không ghi vào repo, không commit token Kaggle, token Hugging Face, khoá SSH, file SMPL. `.vast.env` đã trong `.gitignore`.
- **Dữ liệu có license riêng** (KITTI-360, SMPL): chỉ trên máy thuê ở chế độ riêng tư; huỷ máy khi xong.
- **Code:** nhánh mới `feat/long-drive-fullopt` tách từ `drive2sim` (HEAD lúc giao: `ff3c0f0`). Mỗi thay đổi có test, `ruff` sạch, commit riêng kèm lý do. Không commit `runs/`, `cache/`, `data/`, `.vast.env`.
- **Pull về:** `bash envs/vast.sh pull <run_id>` **không** đặt `D2S_PULL_LIGHT=1` cho run trong plan này: cần `checkpoint_final.pth` để render Reality View sau. (Run #16 cũ đã kéo bản nhẹ nên mất checkpoint, xem mục 1.)
- **Theo dõi** bước nền bằng `bash envs/week04_vast.sh status` hoặc `bash envs/vast.sh status`, cách nhau 10–20 phút. Không poll liên tục.

## 1. Trạng thái lúc giao (04/12/2026)

- Repo `~/Projects/Phase 3/drivestudio_plus`, nhánh `drive2sim` (`ff3c0f0`), cây sạch trừ file chưa track.
- Không còn máy vast.ai nào (tuần 04 đã huỷ). Cần thuê mới.
- Cảnh `data/kitti360_0003_long` có ở máy mình (dùng `push-scene`, khỏi tải raw và ingest lại).
- Run cũ trên cảnh dài (`runs/kitti360_0003_long/omnire/`):

| Run | Vai trò | PSNR | Ghi chú |
|---|---|---:|---|
| `20261127-225543-omnire-938c` | F0 = #11, 30k bước cả cảnh | 20,74 | `RigidNodes` về 0 |
| `20261127-181810-omnire-85bd` | #15 một khối 0–319 | 25,03 | |
| `20261127-201027-omnire-2f64` | c1, khung 0–175 | 28,00 | **không có checkpoint ở máy mình** |
| `20261127-205220-omnire-f7f0` | c2, khung 144–319 | 23,73 | **không có checkpoint ở máy mình** |

- **Checkpoint c1, c2:** thư mục run ở máy mình chỉ có `frames.jsonl`, metrics, config (kéo bằng `D2S_PULL_LIGHT=1`). Gộp PSNR của C3 vẫn làm được, nhưng **Reality View của chunk gộp cần `checkpoint_final.pth` của c1, c2**. Trước khi thuê máy, hỏi K: checkpoint có ở Google Drive (thư mục rclone của `vast_autopull.sh`) không. **Đã kiểm 04/12/2026:** thư mục `~/Downloads/d2s-bench-week04-20261127T091201Z-1-00{1,2,3}` (chụp 27/11 09:12 UTC) không có run `2f64`, `f7f0` và không có `checkpoint_final.pth` nào của cảnh dài. **K quyết (a): chạy lại c1, c2** (bước 2'). Ghi cũ: nếu không có thì K quyết (a) chạy lại c1, c2 cùng cấu hình chỉ để lấy checkpoint (~1,8 giờ 4090, ~1 USD; PSNR mới thay số cũ), hay (b) bỏ Reality View của chunk gộp, chỉ render c3.

## 2. Việc code trước khi thuê máy (trên máy mình, chỉ CPU)

Làm theo thứ tự; mỗi việc một commit. Test chạy được không cần GPU.

| # | Việc | Nơi sửa | Test |
|---|---|---|---|
| T1 | Split c3 `every8_stereo_t464_c3`: khung 288–463 (176 khung), `STEREO`, test-only `image_01`, như `TRIAL_CHUNK_SPLITS`. Thêm mục `chunked` C3 (`c1 2f64`, `c2 f7f0`, `c3 <run mới>`) vào file định nghĩa benchmark mới `benchmarks/long_fullopt.yaml` (không sửa `week05.yaml`) | `drive2sim/scripts/setup_benchmark_week04.py` (hoặc script mới `setup_long_fullopt.py` nếu gọn hơn) | split có 176 khung, khung test = 288 + 8k, 3 khung test chung với c2 |
| T2 | Log lý do cull theo lớp: opacity, out-of-bound, quá lớn, màn hình, FastGS; một dòng mỗi lần cull, như `Cull: N (opacity a, oob b, big c, screen d, fastgs e)` | `drive2sim/recon/models/nodes/rigid.py`, `gaussians/vanilla.py` (cùng chỗ `cull_gaussians`), `deformable.py` nếu có `cull_gaussians` riêng | unit test với lớp nhỏ, mỗi lý do một Gaussian |
| T3 | `omnire_geer_fastgs_long.yaml` (`extends: omnire_geer_fastgs.yaml`), lịch 81k bước nhân 2,7 (bảng mục 2.1); `eval_at: [15000, 40500, 81000]` | `drive2sim/configs/methods/`; nếu approach chưa chọn được config theo tên thì thêm lựa chọn `schedule: long` vào `approaches/omnire.yaml` | test nạp config: mọi khoá ở bảng 2.1 ra đúng giá trị sau `extends` |
| T4 | Tham số `trainer.fastgs.prune_opacity_exclude: [RigidNodes]` (mặc định `[]`, run cũ không đổi) | `drive2sim/recon/speedups/fastgs.py`, `fastgs_rules.py` | test: lớp bị loại không có Gaussian nào trong mask prune theo opacity |
| T5 | **Bỏ (K quyết 04/12/2026):** context và refine của NuRec đã chỉ lấy ảnh `split.train`; lệnh bước 4–6 không dùng `held_out`. ~~`prep.ncore held_out: true`~~ (mặc định `false` để run cũ không đổi): bỏ khung test của split khỏi clip NCore, như `prep.mcgs` | `drive2sim/stages/prep/ncore.py`, `approaches/nurec.yaml` (`--set held_out=true`) | test: clip không chứa chỉ số khung test; `eval.ncore` vẫn tìm được khung test để chấm |
| T6 | Reality View cho NuRec: `render.nurec_video` thêm `preset: chase` (dùng hàm rig của `drive2sim/sim/chase.py`, cùng tham số mặc định với `render.novel`), `shift_right_m`, `shift_up_m`, `pitch_deg`, `fixer`, `fixer_mode`; ghép trời từ `*.sky.npz` trước Fixer; ghi `novel.mp4` / `novel_fixer.mp4` cùng tên với `render.novel` | `drive2sim/stages/render/nurec_video.py`, tool render NCore, dùng lại `build_fixer_commands` của `render/novel.py` | test dựng câu lệnh; test rig chase ra cùng pose với `render.novel` cho cùng quỹ đạo |
| T7 | Script nối Reality View của chunk: render từng chunk trên phần lõi (c1 0–159, c2 160–303, c3 304–463, cắt giữa đoạn chồng như `engine/chunked.py`), nối bằng ffmpeg, ghi `seams.json` (chỉ số khung video của chỗ nối) | `drive2sim/scripts/chunked_novel.py` | test chia lõi từ danh sách chunk |
| T8 | Script đo Reality View không cần GT, lấy từ `Claude outputs/kaggle_dir345/dir345.py`: mặt đất trống / mỏng (%), độ sắc \|Laplace\| mặt đất, % pixel alpha < 0,9, PSNR(render, render đã Fixer) và \|Δ\| trên mặt đất; với chunk thêm số trong ±24 khung quanh chỗ nối | `drive2sim/scripts/novel_metrics.py` | test trên ảnh tổng hợp |
| T9 | Script chấm chung camera gốc: cùng khung test `every8_stereo_long`, độ phân giải 1/2, cùng GT; ba mức (cả ảnh / bỏ trời và thân xe bằng mask SegFormer / vùng box); PSNR, SSIM, LPIPS, độ phủ, R2 `image_01`; PSNR theo ô 100 m; tập con 0–319 và 0–463. Đọc ảnh render của `eval.standard` (F, chunk) và `eval.ncore` (NuRec, sau khi ghép trời) | `drive2sim/scripts/compare_long.py` | test trên vài ảnh tổng hợp |

T2–T4 thay hành vi train chỉ khi bật cờ hoặc chọn config mới: run cũ phải ra như trước. Chạy `make check` trước khi thuê máy.

Bản sửa mất xe cuối cùng (ngoài T4) phụ thuộc kết quả chẩn đoán mục 4 bước 1, nên viết trong lúc máy chạy c3 (mục 4).

### 2.1 Lịch F1 (T3)

```yaml
trainer.optim.num_iters: 81000              # lr scheduler max_steps tự lấy num_iters (trainers/base.py:240)
trainer.gaussian_ctrl_general_cfg.stop_split_at: 40500        # 15000
trainer.gaussian_ctrl_general_cfg.stop_screen_size_at: 10800  # 4000
trainer.gaussian_ctrl_general_cfg.reset_alpha_interval: 8100  # 3000
trainer.gaussian_ctrl_general_cfg.sh_degree_interval: 2700    # 1000
trainer.gaussian_ctrl_general_cfg.refine_interval: 135        # 50 (omnire_geer)
model.RigidNodes.ctrl.stop_split_at: 54000                    # 20000
model.RigidNodes.ctrl.stop_screen_size_at: 81000              # 30000
model.DeformableNodes.ctrl.stop_split_at: 54000
model.DeformableNodes.ctrl.stop_screen_size_at: 81000
model.DeformableNodes.ctrl.use_deformgs_after: 8100           # 3000
model.DeformableNodes.reg.out_of_bound_loss.stop_after: 81000
model.SMPLNodes.optim.w_dc_vox.opt_after: 27000               # 10000
trainer.fastgs.prune_from: 40500                              # 15000
logging.saveckpt_freq: 5000                                   # checkpoint_resume.pth để resume
```

## 3. Máy

| Mục | Kiểm bằng |
|---|---|
| Code | nhánh `feat/long-drive-fullopt`, `make check` qua |
| vastai, SSH | `vastai show user` (số dư ≥ 12 USD), `vastai show ssh-keys` có khoá trùng `~/.ssh/id_ed25519.pub`, `vastai show instances` rỗng |
| Token | Kaggle chỉ cần nếu phải tải raw (không cần khi `push-scene`); Hugging Face nếu `install_nurec.sh` / `install_fixer.sh` đòi (kiểm script, không in token) |
| SMPL | `SMPL_PKL` trỏ tới đúng một file `*neutral*.pkl` |
| Checkpoint c1, c2 | câu trả lời của K (mục 1) |

1. Tìm máy:
   ```bash
   vastai search offers 'gpu_name=RTX_4090 num_gpus=1 verified=true rentable=true reliability>0.98 cpu_ram>=64 cpu_cores_effective>=16 disk_space>=150 inet_down>=500 cuda_max_good>=12.1' -o dph_total
   ```
   Đĩa ≥ 150 GB (env chính, env NuRec, venv Fixer ~5,5 GB weights, cảnh dài, checkpoint ~2M Gaussian). Bỏ máy ở Trung Quốc. **Dừng: đưa K 2–3 offer (id, nơi, giá/giờ, RAM, lõi, độ tin cậy), chờ K chọn.**
2. `bash envs/week04_vast.sh rent <offer>`, `bootstrap`, `setup` (nền: env drive2sim rồi MCGS, NuRec, venv Waymo; MCGS và Waymo không cần nhưng script cài chung, để nguyên), `SMPL_PKL=<file> bash envs/week04_vast.sh creds`.
3. Fixer: `bash envs/vast.sh exec 'bash envs/install_fixer.sh'` (nền nếu lâu), sau khi `setup` xong.
4. Cảnh: `bash envs/vast.sh push-scene kitti360_0003_long`. Nếu `cache/kitti360_0003_long/` ở máy mình có `prep.masks_segformer`, `prep.smpl` thì rsync lên luôn (prep.smpl mất ~22 phút nếu làm lại).
5. Split: tạo `every8_stereo_t464_c3` trên máy thuê (lệnh của T1). Kiểm `every8_stereo_long` có sẵn.
6. Xong khi `status` có `SETUP_DONE`, `EXTRAS_DONE`, Fixer cài xong, `bash envs/vast.sh exec 'd2s scene show kitti360_0003_long'` thấy đủ split.

## 4. Hàng đợi trên máy thuê

Một GPU, chạy tuần tự. Thứ tự đặt để có kết quả sớm và để GPU không ngồi không trong lúc viết bản sửa.

| Bước | Việc | Lệnh (kiểm cú pháp `--set` với `d2s run start --help` và `approaches/*.yaml` trước) | Giờ 4090 (ước) |
|---|---|---|---:|
| 1 | Chẩn đoán xe: F0 1.000 bước trên cảnh dài, có log T2 | `bash envs/vast.sh run omnire --scene kitti360_0003_long --split every8_stereo_long --set renderer=3dgeer --set fastgs=true --set train.drivestudio.num_iters=1000 --set train.drivestudio.eval_at=[]` | 0,1 |
| 2 | **c3** (cấu hình giống c1, c2: không T3, không T4, không bản sửa xe) | `bash envs/vast.sh run omnire --scene kitti360_0003_long --split every8_stereo_t464_c3 --set renderer=3dgeer --set fastgs=true` | ~1 |
| 2' | Chỉ khi K chọn (a) ở mục 1: chạy lại c1, c2 cùng cấu hình | như bước 2 với `every8_stereo_t320_c1`, `_c2` | ~1,8 |
| — | Trong lúc bước 2 chạy: đọc log bước 1, viết bản sửa xe (mục 4.1), test, commit, `bash envs/vast.sh setup` để rsync code (không cài lại nếu không cần), kiểm `COMMIT` | | |
| 3 | Kiểm bản sửa: lặp bước 1 với bản sửa + T4 | như bước 1 + cờ của bản sửa + `--set train.drivestudio.overrides.trainer.fastgs.prune_opacity_exclude=[RigidNodes]` | 0,1 |
| 4 | N0: NuRec `pa-front`, không refine | `bash envs/vast.sh run nurec --scene kitti360_0003_long --split every8_stereo_long --set model=pa-front --set refine_iters=0` | ~0,2 |
| 5 | N1: refine 30k | như bước 4, `--set refine_iters=30000` | ~0,3 |
| 6 | N2: refine 81k | như bước 4, `--set refine_iters=81000` | ~0,6 |
| 7 | **F1**: 81k bước, lịch dài, bản sửa xe | `omnire` như bước 2 trên `every8_stereo_long` + config T3 + bản sửa | 2,5–3,5 |
| 8 | Reality View + Fixer (mục 5) | | 1–2 |

Tổng khoảng 7–9 giờ máy (thêm ~2 giờ cài đặt). Sau 5.000 bước đầu của F1: đọc tốc độ và VRAM trong log; nếu ước lượng tổng vượt 5 giờ thì báo K trước khi chạy tiếp.

N0–N2 dùng `image_00` làm camera ngữ cảnh duy nhất; split `every8_stereo_long` có `image_01` là camera chỉ test, kiểm `prep.ncore` không đưa `image_01` vào clip (nếu có thì tạo split NuRec chỉ `image_00` và báo K: khi đó R2 của NuRec không đo).

Kéo về sau mỗi run: `bash envs/vast.sh pull <run_id>` (bản đủ, có checkpoint).

### 4.1 Bản sửa mất xe (viết sau bước 1)

Ở #11, `RigidNodes` mất 127.037/150.520 Gaussian ở lần cull đầu (bước 800), trước khi FastGS prune bật (bước 15.000). Đọc log T2 của bước 1 và sửa theo lý do chiếm phần lớn:
- **out-of-bound:** chỉ cull out-of-bound cho Gaussian đã được thấy ít nhất N lần (đếm từ `vis_counts`), hoặc kẹp vị trí vào box thay vì xoá. Không giảm lr vị trí khi chưa thử hai cách trên.
- **opacity:** ngưỡng `cull_alpha_thresh` riêng cho `RigidNodes`.
- **lý do khác:** dừng, báo K kèm số.

Bản sửa nằm sau cờ (ví dụ `model.RigidNodes.ctrl.cull_oob_min_vis`), mặc định tắt. Đạt khi bước 3 giữ phần lớn Gaussian xe sau bước 800 và còn > 0 ở bước 1.000.

## 5. Reality View + Fixer

Cho mọi model: rig `chase` mặc định và rig chưa thấy (lùi 12 m, cúi 24°, dời phải 1,5 m, như notebook 19), cùng độ phân giải, `fixer: true`, `fixer_mode: full`.

| Model | Đoạn khung | Cách |
|---|---|---|
| F1 | 0–463 và 0–863 | `d2s render novel <run_id> --preset chase --fixer ...` (kiểm tên cờ với `d2s render novel --help`) |
| C3 gộp | 0–463 | script T7 (cần checkpoint c1, c2: mục 1) |
| c3 riêng | 288–463 | `render novel`, nếu không có checkpoint c1, c2 |
| N0, N2 | 0–463 và 0–863 | `render.nurec_video` với `preset: chase` (T6) |
| F0 | 0–463 | để thấy khác biệt với F1 |

Sau đó chạy T8 trên mọi video (trước và sau Fixer) và dựng một video lưới 0–463: GT camera trước | F1 | C3 | N2, hàng trên trước Fixer, hàng dưới sau Fixer.

## 6. Kết thúc

1. Kéo đủ run và render về: `bash envs/vast.sh pull`.
2. Chạy T9 (camera gốc) và T8 (Reality View) ở máy mình; ghi kết quả vào `docs/experiments/long_drive_fullopt_results.md`: bảng camera gốc (F0, F1, C3, N0, N1, N2; cả cảnh, 0–319, 0–463; ba mức mask), bảng Reality View (hai rig, trước / sau Fixer), số Gaussian (cả xe), thời gian, chi phí thật, các lỗi đã gặp và cách sửa.
3. **Hỏi K rồi mới** `bash envs/week04_vast.sh destroy`.
4. Báo K: link file kết quả, video lưới, tổng tiền, việc chưa xong.

## 7. Ngoài phạm vi

C6 (chunk cả cảnh: c4–c6), F0' (F0 + bản sửa xe 30k bước), Fixer trong `train.nurec_refine`, NuRec `pa-multiview`, chạy lại #1, #10, #15 với bản sửa xe. Chỉ làm khi K yêu cầu.
