# Benchmark tuần 04: báo cáo tổng hợp (28/11/2026)

Kết quả benchmark dựng cảnh lái xe của tuần 04, gồm ba đợt chạy trên vast.ai RTX 4090 (26–28/11/2026). Mỗi run có một thư mục ở đây:
- `metrics_summary.json`: metric (PSNR, SSIM, LPIPS, theo camera, vùng người và xe, R2, R3, độ sâu, thời gian, VRAM, số Gaussian) và thứ hạng trong nhóm;
- `render/gt_render_error.jpg`: một khung test giữa chuỗi, ba hàng: ảnh thật (GT), render, bản đồ lỗi (sáng là lỗi lớn);
- `render/compare_gt_vs_render.mp4`: mọi khung test, GT ở trên, render ở dưới (2 khung/giây).

## 1. Kết luận chính

1. **OmniRe + FastGS thắng ô A-LB trên Waymo W1** với 25,92 dB. Nó hơn PVG 1,9 dB tổng và **8,7 dB ở vùng xe** (23,75 so với 15,01), vì chỉ OmniRe dựng riêng từng xe. Nó cũng nhanh nhất (18,7 phút) và nhẹ nhất (2,8 GB).
2. **PVG thắng ô A-L** nhưng chỉ vì nhanh hơn. PVG và DeformableGS ngang nhau (24,01 và 24,04 dB, trong ngưỡng hoà 0,3 dB), nhưng PVG train 29 phút, 6,1 GB, còn DeformableGS train 82 phút, 22,1 GB, sát giới hạn 24 GB.
3. **Renderer mắt cá: 3DGEER và 3DGUT ngang nhau** khi đi cùng OmniRe (A2: 22,61 và 23,17 dB, ngang theo Avg). 3DGEER tốt hơn trên camera pinhole, kém hơn trên mắt cá. PVG + 3DGEER kém bất thường (19,24 dB), chưa dùng được.
4. **Cảnh dài 1,29 km chạy một run được** (#11: VRAM chỉ 2,7 GB, 25 phút) nhưng chất lượng thấp (20,74 dB). Hai nguyên nhân: 30.000 bước chia cho 1728 ảnh là quá ít, và **FastGS xoá hết Gaussian của xe tĩnh** (`RigidNodes` về 0, xe đỗ biến mất trong ảnh render).
5. **Chia chunk tốt hơn một khối 0,7 dB trên đoạn 320 khung** (#16 25,74 so với #15 25,03 dB), LPIPS tốt hơn rõ (0,127 so với 0,199). Chỗ nối không làm rơi chất lượng (PSNR quanh nối không kém trung vị). Nhưng mỗi ảnh trong chunk được nhiều bước train hơn 1,8 lần, nên chưa tách được lợi ích của việc chia với lợi ích của số bước. Cái giá: thời gian train gấp 1,8 lần, `.ply` gấp 2,7 lần.
6. **MCGS-SLAM hỏng trên W1**: ATE 78,6 m, 13,23 dB. Quỹ đạo đúng hướng nhưng ngắn hơn thật 32 lần, tức mất thang đo mét trên đường cao tốc 29 m/s.
7. **Bỏ LiDAR (A-0) cao hơn có LiDAR (A-L) 1,0 dB với PVG trên W1** (25,02 so với 24,01), ngược với W1 cũ. Độ sâu thì sai hẳn (AbsRel 18,1 so với 3,05). Mỗi cấu hình mới chạy một lần, chưa kết luận được.
8. **Người đi bộ (W1 cũ, ~27 người ở ngã tư):** chỉ OmniRe + SMPL dựng được người đang đi. PVG cho bóng mờ, DeformableGS xoá hẳn người đang đi. Nhưng **PSNR vùng người không phản ánh điều này**: PVG có PSNR vùng người cao nhất (24,21 dB), hơn OmniRe (23,59 dB), vì PSNR thưởng ảnh mờ hơn ảnh sắc mà lệch vài pixel. Cần thêm LPIPS hoặc SSIM trên vùng người để xếp hạng người.

Mọi cấu hình chạy **một lần, một seed**: chênh dưới khoảng 0,3 dB không đủ để kết luận.

## 2. Thiết lập

| Cảnh | Nguồn | Khung | Quãng đường | Camera | Dùng cho |
|---|---|---|---|---|---|
| **W1** | Waymo segment 83 (`11839652018869852123_2565_000_2585_000`), nhóm High-speed của NOTR | 198 | ~575 m, 29 m/s, cao tốc | 5 pinhole | ô A-LB, A-L, A-0; MCGS-SLAM |
| **W1 cũ** | Waymo segment 23 (`10455472356147194054_1560_000_1580_000`), ngã tư đô thị | 150 | ngắn, xe đi chậm | 5 pinhole | xét người đi bộ (~27 người), đợt 1–2 |
| **A2** | KITTI-360 0003, khung gốc 1–220 | 200 | ~115 m | 2 pinhole + 2 mắt cá | renderer mắt cá |
| **A3** | KITTI-360 0003, khung gốc 560–779 | 220 | ~330 m | 2 pinhole | ô A-LB có người đi bộ |
| **B2** | KITTI-360 0003, khung gốc 167–1030 | 864 | ~1,29 km | 2 pinhole | cảnh dài (#11), thử chunk (#15, #16 trên khung 0–319) |

- Split `every_nth_frame:8`: cứ 8 khung lấy 1 khung làm test. Trên KITTI-360, `image_01` là camera chỉ test (đo R2: chất lượng ở camera chưa thấy, sau chỉnh màu).
- Mỗi run 30.000 bước train. GPU: vast.ai RTX 4090 24 GB, mỗi lúc một run (trừ đợt 1: hai run song song, thời gian train của #5 có thể lẫn thời gian bị dừng).
- Xếp hạng theo Avg của Mip-NeRF (gộp PSNR, SSIM, LPIPS). Run kém run tốt nhất dưới 0,3 dB là ngang, rồi phân xử bằng R2, R3 (PSNR của `.ply` nền tĩnh), thời gian train.
- Ô: **A-LB** có LiDAR và box vật thể, **A-L** chỉ LiDAR, **A-0** không cả hai; **B** là track quãng đường dài.

## 3. Bảng tổng hợp

| # | Ô | Cảnh | Method | PSNR | SSIM | LPIPS | Khác | Train | VRAM | Thư mục |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A-LB ★ | W1 | OmniRe 3DGS + FastGS | **25,92** | **0,799** | **0,381** | xe 23,75 dB; AbsRel 0,042 | 18,7 ph | 2,8 GB | `01_W1_A-LB_OmniRe-FastGS` |
| 2 | A-L ★ | W1 | PVG | 24,01 | 0,755 | 0,470 | xe 15,01 dB; AbsRel 3,05 | 29,0 ph | 6,1 GB | `02_W1_A-L_PVG` |
| 3 | A-L | W1 | DeformableGS | 24,04 | 0,764 | 0,442 | xe 14,97 dB; AbsRel 0,19 | 81,8 ph | 22,1 GB | `03_W1_A-L_DeformableGS` |
| 4 | A-0 ★ | W1 | PVG không LiDAR | 25,02 | 0,767 | 0,402 | xe 18,10 dB; AbsRel 18,1 | 27,0 ph | 5,6 GB | `04_W1_A-0_PVG-noLiDAR` |
| 5 | A-LB | A2 | OmniRe 3DGUT + FastGS | 23,17 | 0,792 | 0,191 | pinhole 25,04 / mắt cá 22,24; R2 cc 24,65 | 30,8 ph* | 3,0 GB | `05_A2_A-LB_OmniRe-3DGUT` |
| 6 | A-LB ★ | A2 | OmniRe 3DGEER + FastGS | 22,61 | 0,793 | 0,165 | pinhole 25,37 / mắt cá 21,23; R2 cc 24,59 | 27,3 ph | 3,3 GB | `06_A2_A-LB_OmniRe-3DGEER` |
| 7 | A-L ★ | A2 | PVG 3DGEER, không CamPose | 19,24 | 0,703 | 0,303 | pinhole 20,92 / mắt cá 18,39; bất thường | 70,8 ph | 6,9 GB | `07_A2_A-L_PVG-3DGEER` |
| 10 | A-LB ★ | A3 | OmniRe 3DGEER + FastGS | **27,45** | 0,852 | 0,126 | người 24,60 dB; R2 cc 25,70 | 49,2 ph | 2,5 GB | `10_A3_A-LB_OmniRe-3DGEER` |
| 8 | B | W1 | MCGS-SLAM, 3 camera trước | 13,23 | 0,648 | 0,771 | ATE 78,6 m; hỏng thang đo | 6,8 ph | 0,4 GB | `08_W1_B_MCGS-SLAM` |
| 11 | B | B2 864 khung | OmniRe 3DGEER + FastGS, một run | 20,74 | 0,651 | 0,417 | 1276 m; xe tĩnh = 0 Gaussian; 2 đoạn hỏng | 24,7 ph | 2,7 GB | `11_B2_OmniRe-long-864` |
| 15 | B thử | B2 khung 0–319 | như #11, một khối | 25,03 | 0,804 | 0,199 | R2 cc 23,97 | 54,4 ph | 2,6 GB | `15_trial_one-block-320` |
| 16 | B thử | B2 khung 0–319 | như #11, 2 chunk (gộp) | **25,74** | **0,829** | **0,127** | R2 cc 24,77; chunk 28,00 và 23,73 | 99,5 ph | 2,5 GB | `16_trial_two-chunks-320` |

★ thắng ô theo `d2s benchmark`. \* #5 chạy ở đợt 1, có thể lẫn thời gian bị dừng. Bốn run trên W1 cũ (có người) ở mục 5.

## 4. W1: ba ô trên Waymo cao tốc

![OmniRe + FastGS trên W1](01_W1_A-LB_OmniRe-FastGS/render/gt_render_error.jpg)

*#1 OmniRe + FastGS, một khung test. Hàng trên GT, giữa render, dưới bản đồ lỗi. Năm camera xếp theo thứ tự: trái, trước-trái, trước, trước-phải, phải.*

- **A-LB (#1)** dựng xe rõ, cả xe đang chạy. Lỗi tập trung ở mép xe và vạch kẻ đường. Hai camera bên mờ hơn ba camera trước (PSNR 24,2–25,6 so với 25,1–27,7 dB) do ít ảnh chồng nhau.
- **A-L (#2, #3)**: PVG và DeformableGS không tách xe, nên xe chạy bị nhoè (vùng xe khoảng 15 dB). DeformableGS có độ sâu tốt hơn hẳn PVG (AbsRel 0,19 so với 3,05) nhưng tốn VRAM gấp 3,6 lần.
- **A-0 (#4)**: PVG không LiDAR có PSNR cao hơn bản có LiDAR 1,0 dB, nhưng hình học sai (AbsRel 18,1). Trên W1 cũ thì ngược lại (29,02 so với 29,79 dB). Cần chạy lặp seed trước khi kết luận LiDAR có hại.
- R3 (PSNR của `.ply` nền tĩnh) của PVG và DeformableGS chưa phân xử được, vì `.ply` của hai method này chưa phải nền tĩnh. R3 tạm bỏ qua trong đợt này.

## 5. Người đi bộ: W1 cũ

W1 mới là đường cao tốc, không có người, nên người đi bộ được xét trên **W1 cũ**: Waymo segment 23 (`10455472356147194054_1560_000_1580_000`), khung 0–149, một ngã tư đô thị xe đi chậm. OmniRe dựng 186.030 Gaussian SMPL, đúng 27 × 6.890 đỉnh của mô hình SMPL, tức khoảng **27 người** (suy từ số Gaussian, chưa đếm trực tiếp). Cùng split `every8_5cams`, cùng bốn ô như W1 mới.

| # | Ô | Method | PSNR | SSIM | LPIPS | **PSNR người** | PSNR xe | PSNR vật động | AbsRel | Gaussian | Thư mục |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 cũ | A-LB | OmniRe 3DGS + FastGS + SMPL | **33,37** | **0,951** | **0,056** | 23,59 | **29,60** | **24,51** | **0,014** | 646k (người 186k, xe 29k) | `21_W1old_A-LB_OmniRe-SMPL` |
| 2 cũ | A-L | PVG | 29,79 | 0,911 | 0,126 | **24,21** | 24,01 | 23,86 | 0,071 | 1,54 triệu | `22_W1old_A-L_PVG` |
| 3 cũ | A-L | DeformableGS | 26,94 | 0,916 | 0,119 | 20,14 | 21,72 | 19,93 | 0,041 | 867k | `23_W1old_A-L_DeformableGS` |
| 4 cũ | A-0 | PVG không LiDAR | 29,02 | 0,909 | 0,131 | 23,20 | 23,74 | 22,96 | 1,14 | 832k | `24_W1old_A-0_PVG-noLiDAR` |

#1–#3 cũ chạy ở đợt 1 (hai run song song), nên thời gian train không so được; #4 cũ chạy ở đợt 2. Protocol `0.5`, cùng họ với `0.6` của đợt 3.

![OmniRe + SMPL trên W1 cũ](21_W1old_A-LB_OmniRe-SMPL/render/gt_render_error.jpg)

*#1 cũ, OmniRe + SMPL: người đang đi được dựng rõ cả dáng và màu áo; lỗi chỉ còn ở viền người.*

![PVG trên W1 cũ](22_W1old_A-L_PVG/render/gt_render_error.jpg)

*#2 cũ, PVG: người đang đi thành bóng mờ trong suốt; người đứng yên (trái ảnh thứ hai) vẫn rõ.*

![DeformableGS trên W1 cũ](23_W1old_A-L_DeformableGS/render/gt_render_error.jpg)

*#3 cũ, DeformableGS: người đang đi biến mất hẳn, chỉ còn nền; bản đồ lỗi sáng đúng chỗ có người.*

Đọc kết quả:
- **Nhìn ảnh, OmniRe + SMPL là method duy nhất dựng được người đang đi.** PVG (có hay không LiDAR) cho bóng mờ; DeformableGS xoá người đang đi. Người đứng yên thì cả bốn method đều dựng được.
- **Xếp theo PSNR vùng người thì ngược lại**: PVG 24,21 > OmniRe 23,59 > PVG không LiDAR 23,20 > DeformableGS 20,14. PSNR là trung bình bình phương lỗi, nên một vùng mờ màu trung bình bị phạt ít hơn một người sắc nét mà lệch vài pixel (tay chân, viền). Chênh 0,6 dB giữa PVG và OmniRe vượt ngưỡng hoà, nên nếu chỉ dùng PSNR người để chọn method cho người thì sẽ chọn sai.
- DeformableGS thấp nhất (20,14 dB) vì để trống hẳn chỗ người; chỉ khi người biến mất hoàn toàn thì PSNR mới phạt đúng.
- Cùng cảnh, OmniRe hơn PVG 5,6 dB ở vùng xe và 3,6 dB tổng: trên cảnh đô thị nhiều vật động, OmniRe hơn rõ hơn trên cao tốc (1,9 dB tổng ở W1 mới).
- Hai số đo người khác của đợt 3, cùng OmniRe: A3 (KITTI-360, có người đi bộ) 24,60 dB; #11 cả cảnh dài 23,28 dB.

**Đề xuất cho benchmark:**
- Thêm LPIPS (và SSIM) tính trên vùng người vào `eval.standard`, rồi xếp người theo LPIPS. Hiện `summary.json` chỉ có PSNR theo vùng.
- Giữ W1 cũ làm cảnh "có người" riêng trong benchmark, vì W1 mới không có người. Chạy lại bốn run này trên một GPU, mỗi lúc một run, để có thời gian train dùng được (khoảng 4 GPU-giờ).

## 6. A2: renderer cho camera mắt cá

![OmniRe 3DGEER trên A2](06_A2_A-LB_OmniRe-3DGEER/render/gt_render_error.jpg)

*#6 OmniRe 3DGEER. Hàng trên là hai camera pinhole, dưới là hai camera mắt cá; ba khối GT, render, lỗi.*

- OmniRe 3DGEER (#6) và 3DGUT (#5) ngang nhau theo Avg (0,0744 và 0,0748), R2 và R3 cũng ngang. #6 thắng vì train nhanh hơn, nhưng #5 chạy ở đợt 1 nên phép so thời gian này không chắc.
- Trên **pinhole**, 3DGEER hơn 0,33 dB và LPIPS tốt hơn 0,04. Trên **mắt cá**, 3DGEER kém 1,0 dB (21,23 so với 22,24). Nhóm chốt **3DGEER** cho các run sau, vì A3 và B2 chỉ có pinhole.
- PVG + 3DGEER (#7) kém OmniRe 3,4 dB, dùng 2,73 triệu Gaussian, PSNR lúc train chỉ 8–9 dB: có lỗi chưa tìm ra.

## 7. A3: đoạn có người đi bộ

![OmniRe trên A3](10_A3_A-LB_OmniRe-3DGEER/render/gt_render_error.jpg)

#10 đạt 27,45 dB, cao nhất của đợt, với vùng người 24,60 dB và R2 trên camera chưa thấy 25,70 dB sau chỉnh màu. OmniRe dựng người bằng SMPL.

## 8. Track B: quãng đường dài

### 8.1 #11: một run trên cả 864 khung

![#11 trên cảnh dài](11_B2_OmniRe-long-864/render/gt_render_error.jpg)

*#11, một khung test: xe đỗ bên trái (GT) không có trong render.*

- Chạy được trên 1,29 km với 2,7 GB VRAM và 25 phút train: bộ nhớ không phải giới hạn ở cỡ cảnh này.
- Chất lượng thấp, 20,74 dB (thấp hơn #15 cùng cấu hình trên 320 khung 4,3 dB). Hai nguyên nhân:
  - Số bước cố định 30.000, nên mỗi ảnh được ít bước tối ưu hơn #15 khoảng 2,7 lần. Ảnh render mờ ở cây và mặt đường.
  - **FastGS xoá hết Gaussian của xe tĩnh** (`RigidNodes`). Opacity khởi tạo của lớp này (0,1) bằng đúng ngưỡng xoá `prune_min_opacity` (0,1). Trên cảnh ngắn các run vẫn giữ 4,7k–18,4k Gaussian xe; trên 864 khung, mỗi điểm ít được nhìn thấy hơn nên bị xoá hết trước khi kịp tối ưu. Lỗi này làm hai lần chạy đầu hỏng giữa chừng; Claude Code đã sửa để run không crash khi lớp rỗng (`rigid.py`, `vanilla.py`, `export_ply.py`), nhưng chưa sửa gốc.

### 8.2 Chia chunk so với một khối (320 khung đầu, ~432 m)

| | #15 một khối | #16 hai chunk (gộp) |
|---|---|---|
| PSNR / SSIM / LPIPS | 25,03 / 0,804 / 0,199 | **25,74 / 0,829 / 0,127** |
| R2 sau chỉnh màu | 23,97 | **24,77** |
| Tổng thời gian train | **54,4 phút** | 99,5 phút |
| VRAM đỉnh | 2,6 GB | 2,5 GB |
| Tổng `.ply` | **54,5 MB** | 147,2 MB |

Quanh chỗ nối (khung 144–175, đoạn chồng 32 khung): #16 đạt 25,98 dB, không kém trung vị cả lần dựng (kém −0,48 dB); #15 ở cùng vùng đạt 25,01 dB. Trên 3 khung test chung, hai chunk lệch nhau 1,3 dB (27,36 và 28,67).

| Chunk 1 (khung 0–175, 28,00 dB) | Chunk 2 (khung 144–319, 23,73 dB) |
|---|---|
| ![](16_trial_two-chunks-320/render/chunk1_gt_render_error.jpg) | ![](16_trial_two-chunks-320/render/chunk2_gt_render_error.jpg) |

Đọc kết quả:
- Chunk cao hơn khối 0,71 dB, hơn ngưỡng hoà, và LPIPS tốt hơn rõ. Nhưng mỗi chunk train 30.000 bước trên 176 khung, tức mỗi ảnh được nhiều bước hơn khối khoảng 1,8 lần. Chưa tách được lợi ích của việc chia với lợi ích của số bước.
- Chunk 2 kém chunk 1 4,3 dB: chất lượng phụ thuộc đoạn đường nhiều hơn phụ thuộc việc chia.
- Chỗ nối không gây rơi chất lượng rõ.
- VRAM không khác nhau, nên lý do chia chunk ở cỡ cảnh này là chất lượng trên mỗi ảnh, không phải bộ nhớ.

### 8.3 #8: MCGS-SLAM trên W1

![MCGS-SLAM trên W1](08_W1_B_MCGS-SLAM/render/FRONT_1_gt_vs_render.jpg)

*Camera trước, một khung test: GT bên trái, render bên phải.*

Run chạy xong trong 6,8 phút, đúng bố cục camera, nhưng ATE 78,6 m và PSNR 13,23 dB. Quỹ đạo ước lượng đúng hướng, mượt, nhưng chỉ dài 17,8 m so với 575 m thật: SLAM mất thang đo mét, sai số tăng dần. Giả thuyết hàng đầu: xe chạy 29 m/s trên cao tốc trống nên cặp stereo ít thị sai. So sánh: trên mẫu Waymo 100613 (xe chậm), MCGS-SLAM đạt ATE 1,19 m, 26,81 dB (`../MCGS-SLAM/`).

## 9. Chi phí

| Đợt | Máy | Run | Chi phí |
|---|---|---|---|
| 1 (26/11) | 2× RTX 4090 | #1, #2, #3, #5, #6 (W1 cũ, A2) | chưa ghi lại |
| 2 (27/11) | 1× RTX 4090, ~6,5 giờ | #4, #6, #7, #8 (W1 cũ, A2, B2) | ~4,1 USD |
| 3 (27–28/11) | 1× RTX 4090 | #1–#4, #8 trên W1 mới; #10, #11, #15, #16 | ~6,8 USD (gồm dựng máy và 2 run hỏng) |

Đợt 3: khoảng 8,1 GPU-giờ cho các run thành công (plan ước tính 8,7). Máy đã huỷ ngày 28/11.

## 10. Việc cần quyết

1. **FastGS xoá `RigidNodes`**: hạ ngưỡng xoá theo opacity của lớp xe, hoặc bỏ xoá theo opacity cho lớp này, rồi chạy lại #11 và có thể cả các run A-LB (#1, #10, #15, #16). Khoảng 0,6 GPU-giờ cho riêng #11.
2. **#11 thiếu bước train:** tăng số bước cho cảnh dài, cùng với giãn lịch densify (đang dừng tách Gaussian ở bước 15.000), hoặc chấp nhận chia chunk.
3. **MCGS-SLAM**: thử lại trên cảnh Waymo chậm hơn (chỉ số 62 hoặc 2, 17–19 m/s) để biết lỗi do tốc độ hay do cấu hình, hoặc bỏ khỏi benchmark.
4. **Lặp seed** cho các so sánh sát ngưỡng: A-0 với A-L, chunk với khối, 3DGEER với 3DGUT.
5. **Đo người**: thêm LPIPS, SSIM theo vùng người; giữ W1 cũ làm cảnh có người (mục 5).
6. Ngoài phạm vi đợt này: R3, #9 NuRec, #12, #13 BezierGS, #14 SplatAD.

Run cũ không còn trong bảng xếp hạng chính (thay bằng run đợt 3): MCGS-SLAM trên cảnh dài `3902` (10,25 dB, ATE 21,1 m). Bốn run W1 cũ (`2e85`, `c40a`, `8355`, `76e9`) giữ ở mục 5 để xét người.
