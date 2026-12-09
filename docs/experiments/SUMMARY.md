# Tổng hợp benchmark và thí nghiệm (đến 07/12/2026)

File duy nhất của `docs/experiments/`: kết quả mọi lượt run, quyết định rút ra, lỗi đã gặp và quy trình chạy trên máy thuê. Thay cho 13 file cũ (`run_plan`, `benchmark_week04*`, `benchmark_week05`, `long_drive_fullopt_*`, `overnight_rerun_*`, `remote_validation_runbook`, `local/*.md`); nội dung đầy đủ của chúng còn trong lịch sử git (commit trước commit gộp file này). Số liệu thô: `runs/<cảnh>/<approach>/<run_id>/d2s/stages/eval.*/summary.json`, định nghĩa benchmark ở `benchmarks/*.yaml` và kết quả `benchmarks/*.json`; số đo laptop ngày 30/11 ở `docs/experiments/local/*.json`.

## 1. Cách đọc

- Mỗi cấu hình chạy **một lần, một seed**, trừ các chỗ ghi rõ. Hai lần lặp seed trên Waymo 83 lệch ≤ 0,06 dB; ngưỡng hoà của `d2s benchmark` là 0,30 dB (sàn). Chênh dưới 0,3 dB chưa đủ để kết luận.
- PSNR/SSIM/LPIPS là của `eval.standard` (ảnh test, protocol 0.3). Số của NuRec là `eval.ncore` trên vùng hợp lệ nên không so thẳng với `eval.standard`.
- VRAM đỉnh đo bằng `max_memory_allocated` theo MiB (1024 MiB = 1 GiB); chỗ ghi "GB" là số lịch sử chưa quy đổi.
- GPU: Kaggle T4 16 GB cho mục 4–5; RTX 4090 thuê ở vast.ai cho mục 6–8, trừ khi ghi khác. Thời gian train chỉ so được giữa các run cùng GPU, cùng loại code và không chạy chung GPU với run khác.
- Run `2d33`, `8d9c`, `453a`, `f8a6`, `6b85`, `ca4b`, `ac56` chạy code trước commit `5bfcd3d` (gom Gaussian theo node chưa tối ưu, `docs/methods/omnire_node_gather.md`); số bước giống nhau, kết quả không đổi, chỉ chậm hơn.
- Viết tắt: FGS = FastGS, FrGS = Faster-GS. Ô benchmark: A-LB (có LiDAR, box), A-L (LiDAR), A-0 (không LiDAR), track B (SLAM không cần pose), track C (Instant NuRec).

## 2. Cảnh và split

| Cảnh | Nội dung | Split chính |
|---|---|---|
| nuScenes `scene-0061` | 191 khung (nội suy 10 Hz), 91 m, 6 pinhole 1600×900 | `front3` (3 camera trước, cứ 10 khung lấy 1 test: 516 train / 57 test) |
| KITTI-360 `0003` (200 khung, `kitti360_drive0003`) | 2 pinhole 1408×376 + 2 mắt cá 1400×1400, khung 0–199 | `every10_fisheye2` (362/38), `every10_mixed4` (724/76), `every8_stereo_fisheye2` |
| KITTI-360 `0003` dài (`kitti360_0003_long`) | 864 khung, 1289 m, 45 xe có box, 1 người (khung 629–662) | `every8_stereo_a3`, `every8_stereo_long` (107 khung test ×2 camera), `every8_stereo_t320`, `_t320_c1/_c2`, `every8_stereo_t464_c3`, `every8_pinhole2` |
| Waymo W1 = segment 83 (`…11839652018869852123_2565_000_2585_000`) | 198 khung, 575 m, 29,2 m/s, 5 pinhole, 13 xe, 0 người | `every8_5cams` |
| Waymo 10455 (W1 cũ) | khung 0–149, 5 pinhole | `every8_5cams`, chỉ để tham khảo |
| `waymo_017_campose` | 3 camera | `every4_3cams` (BezierGS) |

W1 chọn ngày 27/11/2026 trong 8 ứng viên "High-speed" của NOTR (`waymo-stats`): 83 dài nhất (575 m) và có xe chạy; 41 bị lóa nắng; 46 có nhiều vật chạy hơn (76) nhưng ngắn hơn 8 m và tối. Không ứng viên nào vừa dài vừa có người. Pinhole xếp hạng trên Waymo, không trên KITTI-360 (KITTI-360 chỉ train `image_00` nên không giống cách các method khác dùng camera); R2 (camera chỉ test) không áp dụng ở nhóm W1 vì camera Waymo chồng nhau rất ít.

## 3. Kết luận chính

1. **OmniRe + FastGS là cấu hình mạnh nhất ở ô A-LB**: Waymo W1 25,92 dB (PVG 24,01; DeformableGS 24,04). Hơn riêng vùng xe 8,7 dB (23,75 so với 15,01) vì chỉ OmniRe dựng từng xe. Hơn PVG 1,9 dB tổng.
2. **Renderer**: đến 21/11 3DGUT là mặc định; từ benchmark tuần 04 K chọn 3DGEER + FastGS cho ô A-LB (mục 6). Trên pinhole 3DGEER bằng hoặc hơn 3DGUT khi chỉ train `image_00` (+0,33 dB, LPIPS tốt hơn 0,03–0,04); trên nuScenes `scene-0061` 3DGEER kém 3DGS 3,2 dB và 3DGUT kém 1,0 dB (nghi nằm ở densify, chưa chứng minh). Trên mắt cá hai renderer ngang nhau (3DGEER kém `image_02` 1,78 dB ở A2).
3. **FastGS** giảm Gaussian còn ~34% (model nhỏ 2,8 lần), mất 0,15–0,2 dB; **MCMC** kém 1,6 dB so với densify gốc và đã gỡ khỏi OmniRe (19/11/2026); Faster-GS tăng tốc nhưng không đổi số Gaussian; **không port kernel Faster-GS sang 3DGUT** (rasterizer chỉ chiếm 14–24% mỗi bước).
4. **PSNR dừng quanh 25 dB trên nuScenes** không phải do thiếu bước hay overfit (test chỉ kém toàn ảnh ~1 dB, PSNR train đi ngang từ bước ~21k). Nghi ngờ lớn nhất: pose/calib camera sai vài pixel khi CamPose tắt; chưa kiểm.
5. **Chia chunk** hơn một khối: 25,74 so với 25,03 dB (320 khung); C3 (3 chunk) 25,16 so với F1 (một khối 81k bước) 22,39 trên 464 khung, và 26,07 so với 23,41 trên cùng ảnh test (`compare_long`). Cái giá: thời gian train gấp 1,7–1,8 lần, `.ply` gấp 2,7 lần. Chưa tách được tác động của số bước (mỗi chunk được nhiều bước hơn mỗi ảnh).
6. **Mất xe (`RigidNodes`) trên cảnh dài**: FastGS prune vì opacity khởi tạo (0,1) bằng ngưỡng `prune_min_opacity` (0,1). Bản sửa (`clamp_rigid_oob`, `prune_opacity_exclude=[RigidNodes]`) giữ 13.637 Gaussian xe ở F1 (F0: 0) và tăng PSNR +0,92 dB, nhưng F1 vẫn kém C3; chưa chứng minh cull là nguyên nhân (log không ghi lý do cull ở lần chạy đó).
7. **Instant NuRec**: `rectify_front` là cải tiến lớn nhất (+3,24 dB, lặp 4 và 2 lần, độ lệch giữa các lần ≤ 0,1 dB); 4M hay không giới hạn Gaussian không đáng; ghép trời giúp PLY chưa refine nhưng làm hại PLY đã refine. NuRec vẫn thua model train riêng cảnh ở camera gốc (≤ 21,6 so với 21,66–26,07).
8. **Reality View + Fixer**: Fixer làm mềm ảnh, dọn nhiễu; fine-tune bằng pseudo view qua Fixer giảm lỗ mặt đất 32% so với fine-tune thường mà không mất PSNR test (một seed, một cảnh).
9. **MCGS-SLAM** thất bại ở tốc độ cao: ATE 78,6 m (lần đầu) rồi 3,59 m (chạy lại), nhưng cả hai là **ATE sau căn Sim(3)**; sau căn SE(3) là 164,4 m và 140,8 m, tức mất thang đo mét. PSNR 13,23 → 19,72.
10. **Độ lệch giữa các lần chạy**: Waymo 83 hai seed OmniRe 25,92/25,87 và PVG 24,01/23,99; refine NuRec Waymo lệch 0,4 dB giữa hai lần chạy (chưa rõ nguyên nhân).

## 4. nuScenes `scene-0061`: renderer và densify (Kaggle T4, `front3`, 30.000 bước)

OmniRe trừ khi ghi khác; thời gian là giờ:phút.

| Run | Renderer | FGS | FrGS | Densify | PSNR | SSIM | LPIPS | Train | VRAM (GiB) | Gaussian |
|---|---|---|---|---|---:|---:|---:|---|---:|---:|
| `2d33` | 3DGS | | | gốc | 25,15 | 0,785 | 0,251 | 3:39 | 6,5 | 1,52 tr |
| `8d9c` | 3DGS | | ✓ | gốc | 25,20 | 0,785 | 0,251 | 3:18 | 6,8 | 1,52 tr |
| `453a` | 3DGS | ✓ | | gốc | 25,02 | 0,777 | 0,268 | 2:47 | 4,3 | 0,55 tr |
| `f8a6` | 3DGS | ✓ | ✓ | gốc | 25,01 | 0,778 | 0,269 | 2:29 | 4,6 | 0,55 tr |
| `60e5` | 3DGUT (`native`) | ✓ | ✓ | gốc | 23,99 | 0,750 | 0,333 | 2:26 | 3,5 | 0,33 tr |
| `28e5` | 3DGUT (+SMPL) | ✓ | ✓ | gốc | 24,62 | 0,765 | 0,295 | 2:30 | 3,4 | 0,41 tr |
| `a8a9` | 3DGEER (mỗi 50 bước) | ✓ | ✓ | gốc | 21,77 | 0,752 | 0,300 | 2:43 | 4,3 | 0,54 tr |
| `6b85` | 3DGEER (mỗi 300 bước) | ✓ | ✓ | gốc | 21,66 | 0,744 | 0,317 | 2:34 | 3,6 | 0,44 tr |
| `3c08` | 3DGEER (+SMPL) | ✓ | ✓ | gốc | 21,71 | 0,752 | 0,301 | 2:40 | 4,2 | 0,54 tr |
| `a022` | 3DGS | | ✓ | MCMC | 23,56 | 0,716 | 0,403 | 2:31 | 3,8 | 1,18 tr |
| `44d8` | 3DGUT | | ✓ | MCMC | 23,19 | 0,711 | 0,415 | 2:39 | 3,6 | 1,18 tr |
| `ccec` | Street GS 3DGS | ✓ | | gốc | 25,02 | 0,779 | 0,264 | 1:11 | 3,3 | 0,43 tr |
| `ecaa` | Street GS 3DGS | ✓ | ✓ | gốc | 24,96 | 0,779 | 0,264 | 1:03 | 3,6 | 0,43 tr |

Run ngắn (2.000–3.000 bước, chỉ để so densify): `ca4b` (3DGUT Bosch densify ít hơn 3DGS 60–380 lần), `b8a9` (3DGEER densify mỗi 100 bước thu hẹp khoảng cách PSNR train ở bước 3000 từ 0,76 còn 0,22 dB), `90dd` (3DGUT `ut_densify=screen`, 21,24 dB ở 2.000 bước). Chạy thử 14/11 (Street GS, T2000 4 GB, 3.000 bước): 27,3 dB. Chi tiết ngưỡng densify: `docs/methods/densify_3dgut.md`.

Lịch densify (từ `config.yaml` của stage train): bắt đầu bước 500, cắt mỗi 100 bước (3DGEER: 50 từ 16/11/2026), ngưỡng 0,0005 (3DGS, 3DGUT) hoặc 0,01 trên `geer_gradient` (3DGEER), ngừng nhân/tách ở 15.000 (nền) và 20.000 (xe, vật biến dạng), reset độ đục mỗi 3.000. SMPL không densify (124.020 Gaussian cố định).

Điểm cần nhớ:
- **Giữ lại sau bước 15k**: 3DGS gốc còn 49% Gaussian, FastGS 34%, MCMC 100% (trần 1M nền, 50k xe, 10k biến dạng).
- **Không có FastGS hoặc MCMC phải train đủ 30.000 bước** (tăng 2,2–2,7 dB sau bước 15k). Có FastGS, 3DGUT và 3DGEER gần đạt từ 15k (+0,1–0,3 dB); giả thuyết "15.000 bước đủ" **chưa kiểm** (cần run 15k thật so với `60e5`). Từ 21/11/2026 `train.py` đo test ngay tại nửa số bước (`eval_at`, `metrics_steps/test_<bước>.json`).
- **MCMC** tệ nhất ở xe (20,82 so với 25,04) và vùng động; trần số điểm không phải nguyên nhân (`f8a6` chỉ 0,39 tr nền mà đạt 25,01).
- **3DGEER kém 2,9 dB gần hết ở nền tĩnh** (vùng người/xe/động chỉ kém 0,25–0,4 dB); nghi densify nhánh `geer`, chưa kiểm và không làm tiếp (21/11).
- **Profile** 3DGUT (T4, bước 20.000): 181 ms/bước, rasterizer 14%, Adam 13%, 62–73% là phép PyTorch của model; giảm nửa backward chỉ nhanh khoảng 5%.
- Kết hợp mọi tổ hợp FastGS + MCMC bị tool cấm (cùng sửa quy tắc densify). Mốc 3DGUT/3DGEER densify gốc không FastGS **chưa chạy**.

## 5. KITTI-360: pinhole + mắt cá

### 5.1 Bốn run đầu (17/11/2026, T4, `kitti360_drive0003`, OmniRe + FGS + FrGS, 30.000 bước)

| Run | Renderer | Split | PSNR | SSIM | LPIPS | PSNR xe | Gaussian | Train | VRAM |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `e3e3` | 3DGEER | `every10_fisheye2` | 22,90 | 0,746 | 0,220 | 22,20 | 194k | 2:30 | 3,4 GiB |
| `146b` | 3DGUT | `every10_fisheye2` | 23,08 | 0,760 | 0,224 | 22,74 | 272k | 2:16 | 3,0 GiB |
| `0b27` | 3DGEER | `every10_mixed4` | 21,37 | 0,765 | 0,214 | 21,45 | 218k | 2:01 | 3,4 GiB |
| `e627` | 3DGUT | `every10_mixed4` | 23,72 | 0,769 | 0,234 | 21,14 | 208k | 1:37 | 3,0 GiB |

Theo camera (`mixed4`): pinhole `image_00/01` 3DGEER 20,15/19,95 so với 3DGUT 25,74/25,09; mắt cá `image_02/03` 3DGEER 23,89/21,48 so với 3DGUT 23,04/21,00. Toàn bộ chênh 2,35 dB nằm ở pinhole; gộp pinhole không làm hỏng mắt cá. Đợt pinhole-only (3DGUT, 3DGEER) **chưa chạy**. 3DGUT nhanh hơn và ít VRAM hơn. Cả hai renderer **không vẽ gì từ 90° lệch trục trở ra** (gsplat bỏ Gaussian có `z <= near_plane`), nên từ 20/11/2026 che từ 88° (`RENDERER_MAX_ANGLE`); run thử 1000 bước (`fe92` 3DGUT, `d9ee` 3DGEER) cho 3DGEER kém 0,5–0,7 dB, chỉ một lần chạy.

### 5.2 Vùng che 88° (run `82bc`, 21/11/2026, `kitti360_drive0003_v3`)

PSNR 22,84 (so với `146b` 23,08, nhưng tập pixel chấm khác), SSIM 0,763, LPIPS 0,223, 266k Gaussian, 1:59 giờ. Đo cùng dải góc trên 11 khung test có ảnh gốc mỗi camera (`scripts/fisheye_angle_bands.py`, số thô ở `local/fisheye_angle_bands_20261130.json`):

| Dải góc | `image_02` 83° | `image_02` 88° | `image_03` 83° | `image_03` 88° |
|---|---:|---:|---:|---:|
| 0–60° | 24,09 | 23,91 | 23,04 | 23,02 |
| 75–80° | 24,01 | 23,56 | 25,99 | 25,94 |
| 83–86° | 18,60 | 20,11 | 21,04 | 27,43 |
| 86–88° | 17,24 | 21,70 | 18,32 | 26,46 |
| 88–90° | 15,78 | 19,78 | 16,68 | 22,28 |
| 90–96° | 11,7–13,0 | 12,3–14,1 | 12,6–13,9 | 14,4–15,9 |

Phần giữa giảm ≤ 0,18 dB, vành 83–88° tốt hơn 1,5–8,1 dB. Đây là đối chiếu hai checkpoint, không phải thí nghiệm chỉ thay ngưỡng góc; dải > 88° chỉ để quan sát, không phải bằng chứng cho phép dùng tia > 90°.

## 6. Benchmark tuần 04 – 05 (RTX 4090, 30.000 bước, một run mỗi lúc)

Bảng cuối (`d2s benchmark benchmarks/week05.yaml`, `benchmarks/week05.json`). Phút = thời gian train, VRAM đỉnh MiB.

| Nhóm | Cảnh, split | Run | Method | PSNR | SSIM | LPIPS | Phút | VRAM |
|---|---|---|---|---:|---:|---:|---:|---:|
| A-LB | W1 `every8_5cams` | `182d` | OmniRe 3DGS + FGS | **25,92** | 0,799 | 0,381 | 18,7 | 2819 |
| A-L | W1 | `c88f` | PVG | 24,01 | 0,755 | 0,470 | 29,0 | 6074 |
| A-L | W1 | `95e6` | DeformableGS | 24,04 | 0,764 | 0,442 | 81,8 | 22129 |
| A-0 | W1 | `5267` | PVG không LiDAR | 25,02 | 0,767 | 0,402 | 27,0 | 5573 |
| A-LB | W1 cũ (10455) | `2e85` | OmniRe + SMPL + FGS | 33,37 | 0,951 | 0,056 | 88,8 | 4353 |
| A-L | W1 cũ | `c40a` / `8355` | PVG / DeformableGS | 29,79 / 26,94 | 0,911 / 0,916 | 0,126 / 0,119 | 138 / 95,8 | 4209 / 13068 |
| A-0 | W1 cũ | `76e9` | PVG không LiDAR | 29,02 | 0,909 | 0,131 | 19,5 | 2382 |
| A-LB | A2 `every8_stereo_fisheye2` | `f4be` | OmniRe 3DGUT + FGS | **23,17** | 0,792 | 0,191 | 30,8 | 3017 |
| A-LB | A2 | `7a64` | OmniRe 3DGEER + FGS | 22,61 | 0,793 | 0,165 | 27,3 | 3315 |
| A-L | A2 | `fa62` | PVG 3DGEER | 19,24 | 0,703 | 0,303 | 70,8 | 6912 |
| A-LB | A3 `every8_stereo_a3` | `67b7` | OmniRe 3DGEER + SMPL + FGS | 27,45 | 0,852 | 0,126 | 49,2 | 2523 |
| A-LB | `waymo_017_campose` | `283b` / `5f5d` | BezierGS (seed 1, 2) | 27,26 / 27,12 | 0,858 | 0,151 / 0,153 | 176,5 / 183,7 | 5539 / 5433 |
| B | W1 | `9b77` → `0ad6` | MCGS-SLAM (4090 → T4) | 13,23 → 19,72 | 0,648 → 0,711 | 0,771 → 0,550 | 6,8 → 19,4 | 402 / 405 |
| B | KITTI dài `every8_pinhole2` | `3902` | MCGS-SLAM | 10,25 | 0,388 | 0,638 | 25,6 | 176 |
| B | KITTI dài `every8_stereo_long` | `938c` (F0) | OmniRe, 864 khung một khối | 20,74 | 0,651 | 0,417 | 24,7 | 2714 |
| B | KITTI dài `every8_stereo_t320` | `85bd` | OmniRe, 320 khung một khối | 25,03 | 0,804 | 0,199 | 54,4 | 2597 |

Ghi chú:
- **Tiêu chí thắng** (R1–R8, ARCHITECTURE mục 2.17, CONTRACTS mục 6.5): PSNR/Avg, hoà trong 0,3 dB → R2 → R3 → thời gian train. R3 (`.ply` gap 2,6–11 dB) chưa dùng để phân xử; PVG, DeformableGS không xuất được `.ply` nền tĩnh (†).
- **A-0 cao hơn A-L 1,0 dB trên W1** (25,02 so với 24,01) nhưng ngược với W1 cũ (29,02 so với 29,79); AbsRel của A-0 là 18,1 so với 3,05 nên hình học sai nhiều. Một run mỗi cấu hình nên chưa kết luận LiDAR có hại.
- **A2 3DGEER hay 3DGUT**: `image_00` +0,33 dB cho 3DGEER (sau bản sửa điểm chính lệch tâm `6d217af`), nhưng mắt cá `image_02` −1,78 dB, nên tổng thấp hơn 0,56 dB; mặc định giữ `renderer=3dgeer fastgs=true` theo quyết định của K, chuỗi `--alb-winner` do K chốt.
- **PVG + 3DGEER (`fa62`) thấp bất thường** (19,24 dB, 2,73 triệu Gaussian, PSNR train 8–9 dB): coi là chưa dùng được, chưa điều tra.
- **MCGS-SLAM trên W1**: quỹ đạo ước lượng dài 17,8 m cho đoạn thật 575 m (thang đo trôi về 0, hướng đi đúng, quỹ đạo mượt). Giả thuyết chưa kiểm: (1) 29 m/s nên cặp stereo ít thị sai; (2) 57 keyframe thưa; (3) `calib.yml` sai đơn vị baseline. `0ad6` chạy lại trên Kaggle T4 (thời gian, VRAM không so được với `9b77`). Ba lỗi phải sửa để chạy hết `3902`: `--buffer` = số khung + 1 (`train.mcgs` 0.1.1), mốc thời gian camera `500*i` → `100000` (`install_mcgs.sh`), và bố cục 3 thư mục.
- **Số Gaussian xe (`RigidNodes`)** ở cảnh ngắn: 4,7k–18,4k (W1 18.397; A2 7.049; A3 12.079; `85bd` 8.500); cảnh 864 khung `938c`: **0**.
- **Chunk vs một khối** (320 khung, `85bd` so với hai chunk `2f64` 0–175 và `f7f0` 144–319):

| | Một khối | Hai chunk |
|---|---|---|
| PSNR / SSIM / LPIPS | 25,03 / 0,804 / 0,199 | **25,74 / 0,829 / 0,127** |
| R2 sau chỉnh màu | 23,97 | 24,77 |
| Train | **54,4 phút** | 99,5 phút |
| `.ply` | **54,5 MB** | 147,2 MB |

  Chunk 1 28,00 dB, chunk 2 23,73 dB (chất lượng phụ thuộc đoạn đường hơn việc chia). Quanh chỗ nối (khung 144–175) PSNR 25,98, kém trung vị 0,48 dB; hai chunk lệch nhau 1,3 dB trên khung chung. Quãng đường 431,75 m so với 431,56 m. VRAM không phân biệt (2,5–2,6 GB), nên lý do chia chunk không còn là bộ nhớ ở cỡ này.
- **BezierGS vs mã gốc** (run 29,91 dB so với 27,3 dB, khác 2,5 dB): các siêu tham số trùng; khác ở rasterizer (gsplat), điểm khởi tạo, `opacity_lr` (0,005 → 0,05), cull Gaussian lớn và prune mỗi 200 bước (số Gaussian cuối gấp đôi gốc), lịch độ phân giải, split và metric (chưa đo lại bản gốc bằng `eval.standard`). Chưa chạy thí nghiệm nào.

Tuần 05 thêm: study `kitti360-long-omnire-distance` (320 khung so cả cảnh), run MCGS chạy lại, bốn run W1 cũ; bỏ `omnire-393f` (thay bằng `7a64`), run `quick` và `failed`. Nguồn chung: `runs/`; ba cảnh vast từng giữ dựng lại trên máy local bằng `envs/fetch_week05_scenes.sh`. Một lỗi tìm thấy khi ingest lại W1: `ingest/validate.py` đòi LiDAR 4 float32 mỗi điểm, Waymo ghi 14; đã sửa số float theo dataset (Waymo 14, PandaSet 5, nuPlan 6, còn lại 4).

## 7. Cảnh dài KITTI-360 `kitti360_0003_long` (04/12/2026)

### 7.1 Camera gốc: model train riêng cảnh

| Run | Mô tả | PSNR | SSIM | LPIPS | Gaussian | Train |
|---|---|---:|---:|---:|---:|---:|
| `938c` F0 | 30k bước cả cảnh; `RigidNodes` về 0 | 20,74 | 0,651 | 0,417 | 87.433 | 24,7 phút |
| `aed6` F1 | 81k bước, `omnire_geer_fastgs_long`, `clamp_rigid_oob`, `prune_opacity_exclude=[RigidNodes]` | **21,66** | 0,689 | 0,372 | 121.382 (xe 13.637) | 89,8 phút |
| C3 gộp | c1 `3e21` (0–175) 28,26 + c2 `8229` (144–319) 23,65 + c3 `038c` (288–463) 23,14, 30k bước mỗi chunk | **25,16** | 0,820 | 0,141 | | 153,2 phút |

F1 theo bước: 18,37 (15k), 21,39 (40,5k), 21,66 (81k); Gaussian 880.178 (25k) → 121.382 sau khi FastGS cắt từ 40,5k. C3: 682 m, chỗ nối 1|2 kém trung vị −1,90 dB, 2|3 hơn +2,96 dB, không có đoạn xấu. PSNR trung bình hai camera theo khung (từ `frames.jsonl`; chỉ so trong cùng cột): 0–319 F0 22,35, F1 23,10; 0–463 F0 21,68, F1 22,39, C3 25,16; 0–863 F0 20,55, F1 21,38.

**Chấm chung trên cùng ảnh test** (đêm 06–07/12, `export_test_frames.py` + `compare_long.py`, 57 khung test hai camera):

| Model | Tập | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| F1 | 0–319 (39 ảnh) | 24,38 | 0,807 | 0,174 |
| C3 | 0–319 | 26,97 | 0,876 | 0,057 |
| F1 | 0–463 (57 ảnh) | 23,41 | 0,777 | 0,213 |
| C3 | 0–463 | 26,07 | 0,862 | 0,068 |

PSNR theo 100 m: F1 28,4 → 24,0 → 23,5 → 20,9 → 19,0; C3 31,6 → 26,3 → 26,2 → 23,0 → 22,4 → 24,2 → 24,5. Vùng xe (chỉ 7 khung có xe đủ lớn, mặt nạ động của cảnh): F1 19,00, C3 20,67 (+1,67 dB). Số Gaussian xe của F1 giảm 91% (150.520 → 13.637); chunk mất 72–82% trong 30k bước. Log không ghi lý do cull nên **chưa chứng minh cull là nguyên nhân F1 kém C3**.

### 7.2 Mất xe: chẩn đoán và sửa

- Lỗi 1 (`95ca`, bước 8400, `RuntimeError` ở `rigid.py:268`): FastGS prune gần hết `RigidNodes` (150.520 → 23.780 ở bước 850 → 1 ở bước 8400); với 1 điểm, `.squeeze()` làm mask thành vô hướng. Sửa: `.reshape(-1)` (9 chỗ).
- Lỗi 2 (`7ac1`, bước 9810, NaN ở `RigidNodes_sharp_shape_reg`): lớp rỗng; `compute_reg_loss` trả sớm khi `num_points == 0`.
- Lỗi 3 (`938c`, `export.preview`): `gaussians_from_state` dùng `reshape(len(means), -1)` trên lớp rỗng; sửa `flatten(start_dim=1)`, chạy lại stage bằng `d2s run resume`.
- Bản sửa sau chẩn đoán: log lý do cull theo lớp (`recon/utils/cull_report.py`), `trainer.fastgs.prune_opacity_exclude`, cờ `clamp_rigid_oob` (kẹp tâm Gaussian vào box thay vì cull; cull out-of-bound trước đó mất 127.037/150.520 Gaussian xe ở lần cull đầu, bước 800). Đo: 1000 bước, không sửa `RigidNodes` còn 85.692, có sửa 150.615 (PSNR như nhau, 18,76/18,75); 30k bước không sửa còn ~10k ở c1 và c3; F1 38.099 ở bước 25k và 13.637 ở 81k, `oob 0` (lần log cuối 500 Gaussian vượt box, tối đa 4,3 cm). Còn phải kiểm: F1 có xe đúng chỗ không; vì sao giảm từ 38k xuống 13,6k sau bước 25k.
- Số hai lần chạy chẩn đoán 1000 bước (`05d3`, `b2de`) lấy từ log máy thuê, không kiểm lại được (thư mục rỗng ở local).

### 7.3 Lịch F1 (81.000 bước, `omnire_geer_fastgs_long.yaml`)

Mọi mốc của lịch 30.000 bước nhân 2,7:

```yaml
trainer.optim.num_iters: 81000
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

### 7.4 Instant NuRec trên KITTI-360

Dùng calibration chính thức của KITTI-360 (`prep.ncore --infos`), vì dữ liệu Kaggle thiếu `ImageSets-rosa-6class`. PSNR toàn ảnh `eval.ncore`, hai camera, không ghép trời → ghép trời (cubemap + affine ISP, `A·(rgb + (1 − alpha)·sky) + b`):

| Run | Model | Gaussian cấu hình | Refine | PSNR không trời → có trời |
|---|---|---|---|---|
| `c86d` | pa-front | 500k | 0 | 10,74 → 14,41 |
| `1691` | pa-front | 2M | 0 | 10,92 → 14,51 |
| `10db` | pa-multiview (`every8_mixed3`) | 2M | 0 | 8,00 → 13,71 |
| `eeaf` N1 | pa-front | 500k | 30k | 18,82 → 17,63 |
| `fdcf` N2 | pa-front | 500k | 81k | 19,09 → 18,11 |
| `46a4` | pa-multiview | 2M | 30k | 19,18 → 18,24 |
| `cae4` | pa-front, `alldata_stereo_long` (1 khung test, 2 view) | 2M | 30k | 19,29 → 18,67 |
| `2650` | như `cae4` | không giới hạn (29,2M) | 30k | 18,81 (79 phút, 11 GB VRAM) |

**Rectify camera trước và 4M Gaussian** (05/12, `every8_stereo_long`, 107 khung test, `pa-front`, refine 30k):

| Run | Cấu hình | NuRec + refine | PSNR | SSIM | LPIPS |
|---|---|---|---:|---:|---:|
| `92e8` | 2M, không rectify | 20 s + 261 s | 18,34 | 0,612 | 0,463 |
| `43f4` | 4M, không rectify | 20 s + 484 s | 17,88 | 0,604 | 0,445 |
| `82db` | 2M + `rectify_front` | 38 s + 325 s (+2,5 phút rectify) | **21,64** | 0,701 | 0,370 |
| `ba5f` | 4M + `rectify_front` | 39 s + 568 s | 21,59 | 0,705 | 0,325 |

`rectify_front` (`train.nurec` 0.4.0, `tools/rectify_ncore_camera.py`): remap `image_00` (pinhole 1408×376, ~103°) về `camera_front_wide_120fov` (F-theta 1920×1080), inpaint Telea phần ngoài trường nhìn (55%), đánh dấu trong mask ego. Chỉ clip suy luận là bản rectify; refine và eval đọc clip gốc nên số so được. Vùng inpaint nhìn loang; chưa thử thu hẹp trường nhìn đích.

**Lặp lại đêm 06–07/12 trên clip mới (`prep.ncore` 0.3.1, `rig_frame: pose`)**:

| Tên | `rectify_front` | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| R0–R3 (4 run) | true | 21,611 / 21,633 / 21,596 / 21,644 (TB 21,621 ± 0,02) | 0,700 | 0,370 |
| B0, B1 (2 run) | false | 18,331 / 18,438 (TB 18,385) | 0,613–0,616 | 0,459–0,462 |

R − B = **+3,24 dB**; mỗi run 18–22 phút. R3 là run B0 chạy nhầm có rectify (mặc định `rectify_front=True` từ `train.nurec` 0.5.0).

Kết luận NuRec: ghép trời giúp PLY chưa refine (+3,6 đến +5,7 dB) và hại PLY đã refine (−0,6 đến −1,2 dB, refine đã nướng màu trời); 2M so với 500k chưa refine chỉ +0,1–0,2 dB (độ phủ 0,48 → 0,73); refine 30k → 81k +0,26 dB; pa-multiview chưa refine kém pa-front (chưa loại trừ lỗi calibration mắt cá). 29,2M Gaussian: PSNR/SSIM thấp hơn, LPIPS tốt hơn, nhưng chỉ có 2 view test và 30k bước chưa đủ tối ưu 29M Gaussian. Mọi NuRec dưới F1 (21,66) và C3 (25,16) ở camera gốc.

### 7.5 Instant NuRec trên Waymo 83

Chuyển bằng converter Waymo chính thức của NCore v18.7.0 (`envs/waymo_nurec/convert_waymo_ncore.sh`; venv riêng có TensorFlow). **Chưa nối vào `prep.ncore`**; các script ở `envs/waymo_nurec/` chạy tay trên máy thuê. Toàn ảnh, test = khung chia hết cho 8 (24 khung × 5 camera):

| Model (500k, không refine) | PSNR không trời | PSNR có trời | LPIPS (có trời) | Độ phủ α > 0,9 |
|---|---:|---:|---:|---:|
| pa-front | 14,58 | 18,43 | 0,663 | 0,74 |
| pa-front 2M | 14,61 | 17,87 | 0,666 | 0,87 |
| pa-multiview 3 camera | 14,02 | 19,29 | 0,675 | 0,45 |
| pa-multiview 5 camera | 12,94 | 19,01 | 0,679 | 0,28 |

Full data (test = khung cuối, 5 view, 2M, refine 30k): mv3 chưa refine 15,56 → refine 21,86 (chạy lại 22,24), mv5 21,84, pa-front 15,85 → 20,82. Chỉ 5 view test, nhiễu cao; refine lệch 0,4 dB giữa hai lần chạy (không rõ do seed). Quanh giây 10 (khung ~100, chỗ nối hai chunk) có vùng xám trống ở camera trái và trước.

### 7.6 Reality View + Fixer

Render chase 1024×576, FOV dọc 50°, 464 khung, `fixer_mode: full`. Hai rig: mặc định (`ChaseRig` 16,2 m, nâng 16,9°) và "chưa thấy" (lùi 12 m, nâng 24°, dời phải 1,5 m). Số đo `scripts/novel_metrics.py` (không cần ảnh thật):

| Model, rig | Lỗ mặt đất | Mặt đất mỏng | α < 0,9 | Độ sắc trước → sau Fixer | PSNR(render, Fixer) |
|---|---:|---:|---:|---|---:|
| F1, mặc định | 8,4% | 26,2% | 27,0% | 6,73 → 5,23 | 20,99 |
| C3, mặc định | 10,3% | 23,9% | 27,3% | 12,73 → 7,41 | 20,65 |
| NuRec N2, mặc định | 7,1% | 31,8% | 21,0% | 1,84 → 2,51 | 21,70 |
| F1, chưa thấy | 9,0% | 30,4% | 23,7% | 5,20 → 4,56 | 20,06 |
| C3, chưa thấy | 10,6% | 26,6% | 23,6% | 6,31 → 4,72 | 20,17 |
| NuRec N2, chưa thấy | 7,1% | 32,1% | 24,0% | 1,64 → 2,42 | 21,35 |

Lưu ý: F1 và C3 dùng mặt đất xấp xỉ bằng nửa dưới ảnh, NuRec dùng mặt nạ thật nên cột lỗ/mỏng không so thẳng; độ sắc cao cũng có thể là ảo giác (phải xem ảnh). Chỗ nối chunk của C3 không tệ hơn phần còn lại (96 khung quanh nối: lỗ 3,3% so với 12,1%). Xem mắt: F1 mềm, C3 sắc nhưng có hạt ở bìa cây, NuRec có vệt dọc; Fixer dọn hạt và làm mềm cây, thêm hoa văn dạng lưới ở NuRec.

**NuRec rectify (`82db`) Reality View chưa tốt**: vệt xanh lớn (Gaussian trời trôi nổi), lá nhoè. Nguyên nhân: clip `prep.ncore` 0.2.0 có rig theo camera `image_00` (chúc xuống ~5°) nên `+z` nghiêng, chase nghiêng 4–8°. Sửa ở `prep.ncore` 0.3.0 (`rig_frame: pose`) và 0.3.1 (xem 10).

**Reality View trên clip mới (R0)**: alpha < 0,9: 20,4% (mặc định) / 22,9% (chưa thấy); ground_hole 8,4% / 8,0%; ground_thin 31,9% / 31,5%; PSNR render so với đã vá 23,60 / 23,17; độ nét sau vá 3,74 / 3,60, trước vá 3,47 / 3,09 (Fixer làm nét hơn; đo độ nét, không đo độ đúng). Độ thẳng đứng của `+z` kiểm theo cách dựng, chưa đo bằng số.

**Fine-tune bằng ảnh Fixer trên Waymo 83** (từ checkpoint `07d4`, 4.000 bước, 432 pseudo view, ~4 phút mỗi biến thể):

| | PSNR test | SSIM | LPIPS | hole (odd / alt) | thin (odd / alt) | sharp (odd / alt) |
|---|---:|---:|---:|---|---|---|
| base | 25,867 | 0,795 | 0,388 | 4,8% / 4,0% | 25,3% / 27,4% | 0,0057 / 0,0045 |
| control | 26,204 | 0,796 | 0,383 | 3,9% / 3,2% | 20,9% / 22,5% | 0,0071 / 0,0056 |
| fixer | 26,153 | 0,800 | 0,374 | 2,6% / 1,8% | 17,6% / 18,1% | 0,0122 / 0,0096 |

Control tăng 0,34 dB test so với base nên phần tăng của fixer không riêng do pseudo view; fixer hơn control 32% lỗ, ×1,7 độ nét. Một seed, một cảnh.

## 8. Đợt chạy đêm 06–07/12/2026 (vast.ai, một RTX 4090, chi 4,87 USD)

Mục tiêu: lặp lại các số đã đưa lên slide và đo thêm. Số cũ so với mới:

| Mã | Số cũ | Số mới |
|---|---|---|
| E4, E1 NuRec rectify | 21,64 so với 18,34 (+3,3 dB) | **+3,24 dB** (4 run và 2 run, mục 7.4); dao động ≤ 0,1 dB |
| E6 seed Waymo 83 | OmniRe 25,92; PVG có LiDAR 24,01 | seed 1: OmniRe **25,867** (xe 23,675, AbsRel 0,0429, 198.909 Gaussian), PVG `a966` **23,989** (AbsRel 2,705); PVG không LiDAR **chưa chạy lại** (hết ngân sách) |
| E7 MCGS ATE | 3,59 m, tỉ lệ 5,4× | 3,59 m là sau **Sim(3)** (có tỉ lệ 5,37); SE(3): **140,8 m** (chạy lại), 164,4 m (lần đầu, Sim(3) 78,6 m) |
| E3 cảnh dài F1 so với C3 | | 23,41 so với 26,07 (mục 7.1) |
| E5 fine-tune Fixer | | mục 7.6 |

Không chạy hoặc khác kế hoạch: PVG không LiDAR (Q4), Q2 cho B0, NuRec Waymo rectify (Q6), Reality View F1 864 khung (Q7) — bỏ vì ngân sách; E2 dùng mặt nạ động thay cho box 3D chiếu (không có thời gian viết phép chiếu).

## 9. Kiểm trên laptop (30/11/2026, Quadro T2000 4 GB, không train lại)

- **Xuất PLY (OmniRe `f8a6`)**: 388.408 Gaussian nền xuất và đọc lại bằng layout INRIA; ngưỡng opacity 0,005 không loại thêm gì; ảnh PLY khớp phần `Background_rgb` của trainer (PSNR ảnh-ảnh ≥ 109,53 dB). PLY nền không có Sky, vật động, Affine từng ảnh, nên chênh với ảnh toàn mô hình không chứng minh file hỏng. Chưa tái hiện mức giảm ~4,2 dB R3 của KITTI-360 tuần 04 (cần đúng checkpoint, ảnh, mask).
- **Viewer (frame server)**: `make_viewer_render_fn` chặn Sky về 0–1 và chặn ảnh ghép trước Affine, khác trainer. Sửa: giữ màu chưa chặn khi ghép và chỉnh màu, chỉ chặn ảnh cuối. Trên chín ảnh thật: MSE lớn nhất 6,15583 → 0,00001667; PSNR ảnh-ảnh thấp nhất 40,24 → 95,91 dB. Gói Spark vẫn là bản xem trước, không đảm bảo khớp từng pixel.
- **Quỹ đạo trong viewer**: 191 pose, 10 FPS, 3 khung (0, 152, 190) trả HTTP 200; ma trận camera khớp file quỹ đạo, sai khác < 1,4e-15 (`local/viewer_trajectory_20261130.json`). Chưa so pixel với video, chưa đánh giá độ mượt hay quỹ đạo mắt cá.
- **Loại ảnh test khỏi context NuRec** (`train.nurec` 0.3.0): `context_frames.json` lưu timestamp giao giữa `split.train` và khung có trong clip; camera không còn ảnh train hợp lệ thì báo lỗi, không dùng ảnh test thay thế. Kiểm bằng CPU với hai sampler thật của revision `f2ecafc…`; chưa chạy suy luận NuRec đầy đủ, điểm NuRec cũ phải dựng lại.
- **Studio**: test hồi quy và browser smoke test (dữ liệu mẫu); lỗi 500 khi thiếu `cv2` đổi thành `422 env_missing`; test upload dùng dung lượng đĩa giả (không hạ mức dự phòng 5 GiB). Bộ test: 864 passed, 64 skipped (Python 3.12 và 3.9); 208 passed ở `tests/drive2sim/recon` + NuRec trong môi trường PyTorch.
- Số đo thô: `local/fisheye_angle_bands_20261130.json`, `local/laptop_completion_20261130.json`, `local/viewer_trajectory_20261130.json`.

## 10. Lỗi đã gặp và cách xử lý

| Lỗi | Nguyên nhân | Xử lý |
|---|---|---|
| #4 (PVG, `lidar=false`) SIGFPE ở bước train đầu | điểm ngẫu nhiên đều có thời gian 0 nên xa khung 0 không còn Gaussian (`marginal_t > 0.05`), gsplat chia cho 0 | `recon/trainers/single.py`: điểm ngẫu nhiên có thời gian đều trong [0, 1] khi không LiDAR |
| MCGS `index out of bounds` ở global BA | `demo.py --buffer` mặc định 200 < 757 keyframe | `train.mcgs` 0.1.1: `--buffer` = số khung + 1 (VRAM tracking ~9,4 GB) |
| MCGS `AssertionError` ở `process_global_track_data` | mốc `tstamp + 500*i` trùng giữa hai camera trên chuỗi 864 khung | `install_mcgs.sh` sửa `500` → `100000` |
| `RigidNodes` (cảnh dài) mất xe và ba lỗi chặn | xem 7.2 | `reshape(-1)`, `compute_reg_loss` trả sớm, `flatten(start_dim=1)` |
| 3DGEER điểm chính lệch tâm (dải đen ở pinhole) | | commit `6d217af`; đạt (tỉ lệ pixel đen 0,0) |
| `prep.ncore` thiếu `ImageSets-rosa-6class` | dữ liệu Kaggle thiếu | thêm đường calibration chính thức (`tools/official_infos.py`, `kitti360_to_ncore.py --infos`) |
| `--set train.drivestudio.overrides.<khoá>` không hỗ trợ | CLI | thêm tham số stage `clamp_rigid_oob`, `prune_opacity_exclude` |
| `T_world_base must be the same` khi NuRec ghép 7 đoạn | ma trận xoay rig lệch trực chuẩn 1e-6 (calibration 7 chữ số), NuRec nghịch đảo SE(3) bằng chuyển vị, `atol` 1e-3 | chiếu về SO(3) bằng SVD (`kitti360_rig.orthonormal`), `prep.ncore` 0.3.0 → 0.3.1; sau sửa 4e-16, ghép xong 7 đoạn. Kết luận từ đo và run thật, chưa thử đối chứng khác |
| `d2s export video` ghi đè `render.nurec_video`; export thừa hưởng rig của lần trước | mỗi lần xuất thay thư mục stage | sao lưu từng rig; đặt rõ `distance_m=null`, `elevation_deg=null`, `shift_right_m=0` |
| B0, B1 chạy nhầm có rectify | `rectify_front` mặc định `True` từ `train.nurec` 0.5.0 | thêm `--set rectify_front=false`, chạy lại |
| smoke Q3/Q5 không nạp checkpoint OmniRe | cache mask (key khác) và `prep.smpl` không có trên máy thuê | symlink mask `cb28d4be` sang `4821f608` (chưa so nội dung từng ảnh), đẩy `prep.smpl` 32 MB |
| micromamba của MCGS treo > 20 phút | mạng chậm; MCGS không cần | `SKIP_MCGS=1` cho `week04_remote.sh` extras |
| `ncore_eval_render.py --views-json` `KeyError` sau khi chấm xong | thiếu `protocol_version` trong file plan | thêm khoá trước khi chạy |
| `ncore_render_chase.py` kiểm `render_id` sau khi vẽ xong | định dạng đúng `YYYYMMDD-HHMMSS-<4 hex>` | dùng đúng id từ đầu |
| Hàng đợi coi stage `fail` là xong và dừng máy sớm; GPU nằm không 1,3 giờ vì lệnh khởi động thiếu quyền chạy | không kiểm trạng thái, không kiểm mã thoát | các script sau kiểm trạng thái (mất ~0,75 USD) |
| `envs/vast.sh setup` đồng bộ cả `.venv-waymo` (3,1 GB) | thiếu exclude | `--exclude '.venv*'`; docs, benchmarks cũng bị loại khi rsync code |
| Converter Waymo | clone HEAD không khớp wheel `nvidia-ncore` 18.7.0; `tools.debug` cần `debugpy`; protobuf mới từ chối `bytearray`; `--store-type` phải đặt sau `waymo-v4` | dùng tag v18.7.0, sửa `bytes`, đặt đúng thứ tự |
| `ingest/validate.py` đòi LiDAR 4 float32 | Waymo ghi 14 | số float theo dataset |
| `waymo-auth` (`ssh -t`) và `gcloud auth login` không chạy qua `!` | không có tty | chạy `gcloud auth login --no-launch-browser` nền trên máy thuê, đọc link bằng `tmux capture-pane`, gửi mã bằng `tmux send-keys` (hoặc FIFO); mã xác minh hiện ở trang web, không ở terminal |
| Chuỗi chạy nền chết khi SSH đóng | `nohup ... &` qua `ssh` | `vast.sh exec 'setsid nohup bash <script> > log 2>&1 < /dev/null &'` (gọi `bench_queue.sh` qua ssh thẳng thiếu conda env) |
| `d2s run list` còn `running` sau khi huỷ máy | tiến trình chết theo máy | `d2s run cancel <run_id>` |
| `autopull` kéo run lúc còn `failed` (`938c`) và không kéo lại | trạng thái đổi sau | kéo lại tay `D2S_PULL_LIGHT=1 bash envs/vast.sh pull <run_id>` (chưa sửa script) |
| `make check` hỏng ở thu thập test | `.venv` nhẹ thiếu omegaconf, numpy | `make test-gpu` (môi trường GPU); 14 test lỗi do môi trường có từ trước |

## 11. Chi phí và vận hành máy thuê

| Đợt | Máy | Giá thực | Chi | Ghi chú |
|---|---|---:|---:|---|
| Tuần 04 đợt 2 (27/11) | RTX 4090, California | 0,575 USD/giờ | ~4,1 USD | ~6,5 giờ; 3 run chẩn đoán và 2 lần chạy lại #8 làm vượt ước lượng 3–4 USD |
| Tuần 04 đợt 3 (27–28/11) | RTX 4090, California (`62862145`) | 0,628 USD/giờ | ~6,8 USD | tổng các run thành công ~8,1 GPU-giờ (plan ước 8,7) |
| Cảnh dài (04–05/12) | RTX 4090 (`63997665`) | 0,575 USD/giờ | ~7 USD (trần 12) | GPU nằm không 1,3 giờ (~0,75 USD) |
| Đêm 06–07/12 | RTX 4090, Việt Nam (`64416488`) | 0,463 USD/giờ + 0,053 USD/GB tải xuống | 4,87 USD | tải conda, pip, KITTI raw 8 GB, Waymo, checkpoint tốn ~1 USD |

Lưu ý:
- Máy dừng vẫn tính phí đĩa (~0,13–0,15 USD/giờ cho 200 GB) và có thể không khởi động lại được ("Required resources are currently unavailable"); huỷ máy khi xong và chỉ sau khi đã kéo hết dữ liệu.
- Dựng máy (wheel CUDA, extras) ~1 giờ 15 phút; `data-kitti` ~25 phút; `data-waymo` 8 segment ~45 phút.
- Đường truyền về máy local chỉ ~300 KB/s (một run 1,6 GB mất > 1,5 giờ); upload từ máy local ~40–60 KB/s (không đẩy được cảnh Waymo 2 GB). Dùng `D2S_PULL_LIGHT=1` (bỏ `*.pth`, `scene.ply`) và `envs/vast_autopull.sh`; kết quả cũng up lên Google Drive bằng `rclone` (scope `drive.file`, `d2s-bench-week04/runs/`).
- Một worker mỗi lúc thì thời gian train trong log là thời gian thật (R8); chia GPU thì không so được.
- Chọn GPU: RTX 4090 24 GB (torch 2.4.1+cu121 nên RTX 50xx Blackwell không chạy; 3090 chậm 1,5–2 lần; A100/H100 đắt 2–4 lần mà run chỉ dùng < 9 GB). DeformableGS dùng 22 GB, sát giới hạn.

## 12. Quy trình chạy trên vast.ai

Chạy trên máy local, ở gốc repo. Cần: `vastai` CLI có API key, khoá SSH đã thêm ở console.vast.ai, token Kaggle (đọc được notebook `kascnte/d2s-raw-kitti360-0003`), file `SMPL_NEUTRAL.pkl`, tài khoản Google đã nhận điều khoản Waymo. Dữ liệu KITTI-360, Waymo, SMPL có license riêng: chỉ để trên máy thuê chế độ riêng tư và huỷ máy khi xong. Không in hay commit token, khoá SSH, SMPL (`.vast.env` đã trong `.gitignore`).

### 12.1 Thuê và dựng máy (~2 giờ, phần lớn chạy nền)

```bash
vastai search offers 'gpu_name=RTX_4090 num_gpus=1 verified=true rentable=true reliability>0.98 cpu_ram>=64 cpu_cores_effective>=16 disk_space>=250 inet_down>=500 cuda_max_good>=12.1' -o dph_total
bash envs/week04_vast.sh rent <offer id>     # thuê, chờ SSH, ghi .vast.env; bỏ máy ở Trung Quốc
bash envs/week04_vast.sh bootstrap           # rsync, git, uv, Kaggle CLI, gcloud; kiểm GPU
bash envs/week04_vast.sh setup               # nền: env drive2sim (30–60 phút), rồi MCGS, NuRec, venv Waymo
SMPL_PKL=<file> bash envs/week04_vast.sh creds
bash envs/week04_vast.sh data-kitti          # nền: raw KITTI-360 (~8 GB), ingest A2 (200 khung) và cảnh dài
bash envs/week04_vast.sh waymo-auth          # tương tác: gcloud auth login
bash envs/week04_vast.sh data-waymo          # nền, sau SETUP_DONE (cần venv Waymo)
bash envs/week04_vast.sh status              # mốc SETUP_DONE, EXTRAS_DONE, KITTI_DONE, WAYMO_DONE
bash envs/week04_vast.sh finish              # split, lidar-check, in hàng đợi đợt 1
bash envs/week04_vast.sh smoke               # run --quick OmniRe trên W1 (~10 phút)
```

Cảnh KITTI-360 trên máy local là cảnh ingest trên Kaggle (ảnh, LiDAR ở output notebook), nên `data-kitti` tải raw rồi ingest lại bằng `d2s scene ingest` với cùng tham số và dừng nếu `frame_ids.txt` khác cảnh đã dùng. Máy đã có env dùng lại: `bash envs/vast.sh setup` (rsync code, ghi `COMMIT`, chạy lại `install_main.sh` với wheel cache). Cảnh dài có sẵn ở local: `bash envs/vast.sh push-scene kitti360_0003_long` (không cần tải raw). Cảnh Waymo ingest bằng venv riêng `.venv-waymo` (TensorFlow 2.11).

Chọn W1: `D2S_W1_INDEX=<chỉ số>`; `python -m drive2sim.scripts.setup_benchmark_week04 waymo-stats` in 8 ứng viên (mặc định 83).

Rủi ro đã biết: xung đột numpy/protobuf của venv Waymo (thử bỏ `-e .`, cài `--no-deps`); `kaggle kernels output` dừng giữa chừng (chạy lại `data-kitti`); `install_main.sh` lỗi build (đọc `setup.log`, kiểm `TORCH_CUDA_ARCH_LIST` có `8.9`); đĩa ≥ 150–250 GB.

### 12.2 Chạy hàng đợi

```bash
python -m drive2sim.scripts.setup_benchmark_week04 splits [--dry-run]     # tạo split còn thiếu
python -m drive2sim.scripts.setup_benchmark_week04 commands               # in lệnh d2s run start cho từng run
bash envs/vast.sh wave 1                       # đợt 1; --nurec, --p2 tuỳ chọn
bash envs/vast.sh wave-status 1                # QUEUE_DONE trong logs/wave1.out là xong
bash envs/vast.sh exec 'python -m drive2sim.scripts.setup_benchmark_week04 definition && d2s benchmark benchmarks/week04.yaml'
bash envs/vast.sh wave 2 --al-winner pvg       # hoặc deformablegs
bash envs/vast.sh wave 3 --alb-winner "omnire renderer=3dgs fastgs=true"
bash envs/vast.sh run <approach> --scene <cảnh> --split <split> --set <khoá>=<giá trị>   # một run lẻ
bash envs/vast.sh pull [<run_id>]              # kéo runs/, cache/ về
```

`bench_queue.sh` chạy `approach check` mọi dòng trước; run lỗi ghi vào `logs/queue-wave<N>/failed`, chạy lại bằng `bash envs/vast.sh exec 'nohup bash envs/bench_queue.sh logs/queue-wave<N>/failed > logs/retry.out 2>&1 &'`. `definition` xếp run `succeeded` (không `--quick`) vào nhóm theo cảnh, split, approach, lựa chọn, `seed` và `lidar`; nhiều run khớp một ô thì lấy mới nhất. Dùng **pull đủ** (không `D2S_PULL_LIGHT`) cho run cần `checkpoint_final.pth` để render Reality View sau. Ví dụ lệnh run: `run nurec --scene kitti360_0003_long --split every8_stereo_long --set model=pa-front --set n_gaussians=2000000 --set refine_iters=30000 --set rectify_front=true`; `run omnire --scene <waymo83> --split every8_5cams --set fastgs=true --set smpl=none --set train.drivestudio.seed=1`; PVG không LiDAR thêm `--set train.drivestudio.lidar=false`.

### 12.3 Kết thúc

1. `bash envs/vast.sh pull`; ở máy local chạy `definition` + `d2s benchmark ... --out benchmarks/<tên>.json`; kết quả phải khớp bảng trên máy thuê.
2. Kiểm mọi run `succeeded` có trong `runs/`; **hỏi trước khi** `bash envs/week04_vast.sh destroy`, rồi xác nhận `vastai show instances` rỗng.
3. Ghi run vào mục 6 của file này (run ID, cấu hình, PSNR/SSIM/LPIPS, thời gian, VRAM, GPU), chi phí thật và lỗi mới vào mục 10–11.
4. Không commit `runs/`, `cache/`, `data/`, `.vast.env`; hỏi trước khi push. Lỗi script thì sửa trong repo kèm test, không lách bằng lệnh tay.

Trần chi: đặt trước mỗi đợt (đợt cảnh dài 12 USD; đêm 06–07/12 5 USD); theo dõi bước nền cách nhau 10–20 phút, không poll liên tục; máy không nên nằm không quá 1 giờ.

### 12.4 Hàng đợi cảnh dài (04/12/2026, một GPU, tuần tự)

| Bước | Việc | Giờ 4090 |
|---|---|---:|
| 1 | Chẩn đoán xe: F0 1000 bước có log cull (`--set train.drivestudio.num_iters=1000`) | 0,1 |
| 2 | c3 (khung 288–463, `every8_stereo_t464_c3`), cấu hình giống c1, c2 (không bản sửa) | ~1 |
| 3 | Kiểm bản sửa (bước 1 + `clamp_rigid_oob` + `prune_opacity_exclude=[RigidNodes]`) | 0,1 |
| 4–6 | NuRec `pa-front`: N0 (không refine), N1 (30k), N2 (81k) | 0,2 / 0,3 / 0,6 |
| 7 | F1 (81k bước, mục 7.3 + bản sửa) | 2,5–3,5 |
| 8 | Reality View + Fixer (mục 7.6) | 1–2 |

Chạy lại c1, c2 cùng cấu hình khi cần checkpoint (bản kéo nhẹ không có). Tạo split `every8_stereo_t464_c3` và cấu hình chunked ở `drive2sim/scripts/setup_long_fullopt.py` / `benchmarks/long_fullopt.yaml`. Bản sửa mất xe nằm sau cờ, mặc định tắt (run cũ không đổi).

## 13. Runbook kiểm chứng trên máy thuê (06/12/2026)

Các việc cần checkpoint hoặc GPU thật, chưa làm được trên laptop. Trước khi chạy: `nvidia-smi`; mọi vòng chờ có timeout. Ghi manifest tái lập cho mọi run: `python -m drive2sim.scripts.repro_manifest <run_id>... --out manifests/<mục>.json` (ghi commit code, băm `manifest.yaml`, split, checkpoint và lệnh `d2s run start`). Chạy một lần cả đợt tuần 05 trên máy thuê:

```bash
bash envs/vast.sh exec 'nohup bash envs/week05_experiments.sh all > logs/week05.log 2>&1 &'
bash envs/vast.sh exec 'bash envs/week05_experiments.sh status'
bash envs/vast.sh pull
```

Mỗi bước bỏ qua phần đã xong; mỗi run có `d2s/repro.json`; danh sách run: `logs/week05_runs.txt`. Bước `full` (NuRec của NVIDIA) chạy trong Docker, nên cần **máy ảo** (vast.ai lọc `vms_enabled=true`, template VM Ubuntu có CUDA và Docker; GPU 48 GB: A6000, L40S, A100), không phải container.

- **A. Chỗ nối chunk trên model thật**: biết hai chunk kề nhau lệch do màu, pose/hình học hay chi tiết trước khi chọn cắt cứng hay trộn (trộn chỉ giúp khi lệch là màu). `python -m drive2sim.scripts.chunk_seam plan --chunk 0-175 --chunk 144-319 --chunk 288-463 --run <c1> --run <c2> --run <c3>`; chạy 4 lệnh `d2s render novel ... --frames ... --keep-frames` mà plan in ra; rồi `chunk_seam compare --a <c1 render> --b <c2 render> --out seams/c1_c2.json` (và c2/c3). Mang về `seams/*.json` (`verdict`, số từng khung), bốn thư mục render đoạn chồng, manifest.
- **B. Instant NuRec từ đầu đến cuối** (rectify, rig mới, ghép trời, chase): GPU ≥ 24 GB, `bash envs/install_nurec.sh`, weights `pa-multiview`, `pa-front`. `d2s run start nurec --scene kitti360_0003_long --split every8_stereo_long`; `python -m drive2sim.scripts.nurec_sky_eval runs/kitti360_0003_long/nurec/<run_id>`; `d2s export video <run_id> --set preset=chase --set sky=true --set keep_frames=true`, rig chưa thấy thêm `--set name=chase_unseen --set distance_m=12 --set elevation_deg=24 --set shift_right_m=1.5`. Kiểm: `train_stats.json` có `rectify_front: true`; `eval.ncore/sky/sky_comparison.json` có hai cột; `novel.json` có `params.sky: true`; xem video, trời không đen.
- **C. Reality View của DriveStudio trên cả đoạn**: `d2s render novel <F1 run> --preset chase --frames 0,463 --keep-frames --fixer`; `python -m drive2sim.scripts.novel_metrics <thư mục render>/fixer_frames --out novel_metrics.json`.
- **D. Cài môi trường từ đầu trên máy sạch**: máy chỉ có driver NVIDIA; làm theo README, mở `d2s studio`, trang Môi trường: "Quét lại", "Cài tất cả", quét lại; ghi trạng thái, thời gian cài, lỗi từng mục; chạy `--quick` để chắc "OK" nghĩa là dùng được.
- **E. Hybrid "Instant NuRec + NuRec" (`nurec_hybrid_full`)**: GPU > 24 GB (khuyến nghị 48 GB), driver R580+, và một trong hai: Docker 23.0.1+ có Buildx và NVIDIA Container Toolkit 1.13.5+ mà tài khoản dùng được, hoặc user namespace không đặc quyền để cài Apptainer không cần root (ARCHITECTURE mục 2.23; bộ cài tự chọn, cần ~40 GB trống); build lần đầu ~25 phút. `bash envs/install_nurec_full.sh`; `d2s run start nurec_hybrid_full --scene kitti360_0003_long --split every8_stereo_long --set export_lidar_firing_patterns=false`. Code viết theo tài liệu NVIDIA; đã chạy thật một lần bằng Apptainer (08/12, cuối mục). Phải kiểm: (1) clip NCore của `prep.ncore` có đúng định dạng NuRec cần không; (2) tên LiDAR `lidar_velodyne` và camera được nhận không; (3) preset `car2sim_6cam.yaml` dùng được với 2–4 camera KITTI-360 không; (4) `eval.nurec_full/nurec_metrics.json` có khoá nào (thiếu `test/ssim`, `test/lpips` thì không có `summary.json`); (5) `render.nurec_full_video` ghi video ở đâu; (6) holdout trong `nurec_run/config/parsed.yaml` (`camera_frame_sampler.name: holdout`, `exclude_*` khớp `train_stats.json`) và chỉ số khung NuRec trùng chỉ số khung clip; (7) mang về danh sách công cụ export và một `last.usdz`, `last.ckpt` để viết bộ đổi Gaussian ra PLY.

**Lượt hybrid 07/12 (`20261207-101847-nurec_hybrid_full-4237`)**: train xong 30.000 bước rồi lỗi `Could not serialize all required model-free lidar firing patterns`. Converter KITTI-360 chỉ ghi điểm có phản hồi và không khai mô hình LiDAR, nên NuRec từ chối dùng bản ghi đó làm mẫu phát tia đầy đủ. Run này **không có** checkpoint/USDZ cuối hay điểm đánh giá. Từ bản sửa 08/12 (`nurec_hybrid_full` 0.1.1), giữ `export_lidar_firing_patterns=true` (mặc định) chặn nguồn KITTI-360 trước aux-data và train; chỉ đặt `false` tường minh khi thử xuất camera (`d2s run start nurec_hybrid_full ... --set export_lidar_firing_patterns=false`, NuRec nhận `++checkpoint.artifact.firing_patterns.enabled=false`, artifact không render được LiDAR model-free). Không tự thêm tia khoảng cách 0 để vượt kiểm tra: hướng và thời gian tia phải có nguồn xác thực. Nguồn kiểm tra (commit NVIDIA `ffce3667841691c7fe2ca763c5c10e2949c8ca0e`): `nurec/utils/lidar_pattern_recovery.py`, `nurec/utils/io/firing_patterns.py`, `nurec/config/checkpoint.py`. Đã tái hiện lỗi bằng module recovery của NVIDIA trên fixture CPU returns-only và kiểm đường gọi stage bằng mock; chưa chạy Docker, GPU thuê hay export USDZ thật, nên cần kiểm lại `parsed.yaml`, USDZ, checkpoint, ảnh render, metrics sau lần chạy GPU mới.

**Lần chạy đầu trọn vẹn (08/12/2026, máy lab RTX 6000 Ada 48 GB, Apptainer, không có quyền Docker).** Run `20261208-044557-nurec_hybrid_full-3ed6`, KITTI-360 `2013_05_28_drive_0002_sync`, split `every8_mixed4` (4 camera, 584 khung, holdout bắt đầu khung 8, bước 8), 1 epoch: đi trọn `prep.ncore` → `train.nurec` → `train.nurec_full` → `eval.nurec_full` → `render.nurec_full_video` trong 41 phút (Instant NuRec 56 s; `ncore-aux-data` khoảng 6 phút; train và val phần còn lại). Điểm `nurec-val` trên khung test chưa thấy: PSNR 16,50 dB, SSIM 0,635, LPIPS 0,569. So tham khảo, khác giao thức nên không so thẳng: run `nurec_hybrid` `4baa` cùng cảnh, cùng split (Instant NuRec + tinh chỉnh của drive2sim, chấm bằng `eval.ncore`) 15,05 dB. Run này chạy với `train.nurec_full` 0.2.0, khi đó tự tắt mẫu tia; từ 0.2.1 phải đặt `export_lidar_firing_patterns=false` tường minh như trên. Trả lời các mục (1)–(7):

1. Clip của `prep.ncore` dùng được sau khi ghi pose float32 (`prep.ncore` 0.3.2); clip float64 làm train dừng ở "expected scalar type Float but found Double".
2. `lidar_velodyne` và tên camera được nhận.
3. `car2sim_6cam.yaml` không dùng được khi có LiDAR: clip không có thông số cấu tạo LiDAR. Dùng `car2sim_6cam_unstructured_lidar.yaml`, góc nhìn dọc −24,8°…+2,0°, tắt `firing_patterns` khi xuất USDZ.
4. Khoá thật: `aggregated_metrics/test/psnr/value` (và `ssim`, `lpips`, các biến thể `_max`, `_min`, `_std`, `_var`, `cpsnr/<lớp>`); `eval.nurec_full` 0.1.1 đọc được. Run `3ed6` chạy với 0.1.0 nên `summary.json` của nó được ghi sau bằng chính `read_metrics`/`make_summary` 0.1.1.
5. `render --export-video` ghi một video mỗi camera vào thư mục stage.
6. `parsed.yaml` có sampler `holdout` khớp `train_stats.json`; chưa đối chiếu mốc thời gian ảnh val với khung test.
7. Chưa làm.

Chưa chạy: nhánh Docker của bộ cài; bước cài Apptainer, tải deps và NVENC trên máy sạch (trên máy lab làm tay từng bước).

| Việc | Code | Test |
|---|---|---|
| Ghép trời vào chase NuRec | `render.nurec_video` (`sky`), `ncore_render_chase.py`, `ncore_sky_views.py` | `tests/drive2sim/stages/render/test_nurec_chase.py` |
| Đo chỗ nối chunk | `scripts/chunk_seam.py` | `tests/drive2sim/scripts/test_chunk_seam.py` |
| Manifest tái lập | `scripts/repro_manifest.py` | `tests/drive2sim/scripts/test_repro_manifest.py` |
| Hybrid Instant NuRec + NuRec | `external/nurec/full.py`, `envs/install_nurec_full.sh`, stage `train.nurec_full`, `eval.nurec_full`, `render.nurec_full_video`, `approaches/nurec_hybrid_full.yaml` | `tests/drive2sim/stages/test_nurec_full.py` |
| Đặt tham số khi xuất lại | `d2s export ... --set KHOÁ=GIÁ_TRỊ` | `tests/drive2sim/cli/test_export_sets.py` |

## 14. Chưa xong hoặc chưa kiểm

- Hybrid NuRec + NuRec (mục 13E: đã chạy một lần bằng Apptainer, chưa chạy nhánh Docker, chưa có bộ đổi USDZ ra PLY), chỗ nối chunk trên model thật (13A), Reality View có trời (13B, `sky: true` có code và test giả, chưa chạy thật).
- F1 có xe đúng chỗ không; nguyên nhân giảm `RigidNodes` từ 38k xuống 13,6k; lý do cull ở các lần chạy cũ.
- Run 15.000 bước thật để kiểm giả thuyết "15k đủ" cho 3DGUT/3DGEER; run 3DGUT/3DGEER densify gốc không FastGS; pinhole-only trên KITTI-360 (3DGUT, 3DGEER); bật `campose=true` để kiểm nghi ngờ pose nuScenes.
- PVG + 3DGEER (`fa62`) và MCGS-SLAM (ATE, thang đo trên Waymo nhanh và KITTI dài); R3 gap `.ply` của pinhole (7–8 dB) và gap ~5 dB trên W1; BezierGS so với bản gốc (đo lại bằng `eval.standard`).
- PVG không LiDAR lặp seed (E6); NuRec Waymo nối vào `prep.ncore` và `pa-front` full data lặp lại; chưa giải thích lệch 0,4 dB giữa hai lần refine NuRec; Reality View của F0 và F1 ở khung 0–863; Fixer trong `train.nurec_refine`; C6 (chunk cả cảnh c4–c6), SplatAD.
- Ngoài phạm vi các đợt trước (K quyết 27/11): R3, #9 Instant NuRec (đã có người test), #12, #13, #14.
