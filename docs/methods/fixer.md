# Fixer trong drive2sim

Fixer (NVIDIA, [nv-tlabs/Fixer](https://github.com/nv-tlabs/Fixer), commit `b39dfca`) là mô hình
diffusion một bước trên Cosmos 0,6B, bản kế tiếp của Difix3D+ (CVPR 2025): nhận ảnh render của
cảnh 3D, trả ảnh đã bớt nhoè, vỡ, lỗ. drive2sim dùng nó ở bước tối ưu tiếp của Instant NuRec
(`train.nurec_refine`, tuỳ chọn `fixer`, mặc định tắt), theo cách "progressive 3D update" của
Difix3D+: render góc nhìn mới, vá bằng Fixer, rồi đưa ảnh vá vào tối ưu Gaussian.

## Cài

- `bash envs/install_fixer.sh`: mã nguồn đúng commit chốt, venv riêng Python 3.10 (torch 2.6
  cu126, cosmos-predict2 1.0.9), weights `nvidia/Fixer` (khoảng 5,5 GB). Nơi cài:
  `D2S_FIXER_HOME`, mặc định `~/.cache/drive2sim/fixer`.
- Không cần Docker. NVIDIA chạy Fixer trong container `cosmos-predict2-container:1.2`; drive2sim
  chạy trong venv và thay hai phần:
  - Transformer Engine (cần biên dịch CUDA) bằng `drive2sim/external/fixer/te_shim`: RMSNorm,
    attention bằng `scaled_dot_product_attention` của PyTorch, rotary theo nhánh không fused của
    TE. Kết quả có thể lệch nhỏ so với TE thật; chưa so với container.
  - Bộ Qwen mà cosmos-predict2 import nhưng Fixer không dùng (`use_text_encoder=False`) bằng stub
    trong `drive2sim/external/fixer/run_fixer.py`.

## Vòng Fixer trong `train.nurec_refine`

Khi `fixer: true`, sau lần tối ưu tiếp thường (`iters` bước):

1. `ncore_pseudo_views.py render`: lấy các khung train chia hết cho `fixer_every` (mặc định 25,
   tức 2,5 giây ở 10 Hz), dời mọi camera của khung sang ngang `fixer_shifts_m` mét (mặc định
   −1,5 và +1,5; trục ngang lấy theo camera pinhole đầu tiên của khung) rồi render PLY vừa tối ưu.
2. Fixer vá các ảnh đó (`fixer_views/render` → `fixer_views/fixed`, giữ lại để xem).
3. `ncore_refine.py --extra-views`: tối ưu thêm `fixer_iters` bước (mặc định 10.000) trên ảnh
   train thật cộng ảnh vá; lỗi của ảnh vá nhân `fixer_weight` (mặc định 0,5). Như ảnh thật, lỗi
   chỉ tính ở pixel Gaussian đã phủ (alpha > 0,5) và số Gaussian giữ nguyên, nên vòng này sửa chỗ
   nhoè, không thêm vật mới vào cảnh.

`refine.json` có thêm mục `fixer` (số ảnh, thời gian render, vá, tối ưu), `fixer.json` ghi riêng.
Chỉ chạy trên một GPU (`gpus` > 1 vẫn dùng cho lần tối ưu đầu).

Khi có vòng Fixer, `eval.ncore` chấm cả PLY trước và sau: ảnh, số đo trước nằm ở `before_fixer/`,
bảng so sánh ở `fixer_compare.json` (trang run của Studio hiện bảng này).

Approach `nurec` có lựa chọn **Fixer (thử nghiệm)** ở nhóm "Chi tiết" (`--set fixer=true`).

## Đo trên KITTI-360 drive_0006 (máy lab, 30/11/2026)

Run NuRec + tối ưu tiếp 30.000 bước (13,46 dB, 388 ảnh test, 4 camera). Ba cách dùng Fixer
**chỉ ở bước chấm** (không đổi Gaussian), chấm bằng `ncore_eval_render.py --renders-from`:

| Cách | PSNR | SSIM | LPIPS | PSNR ngoài trời | PSNR vật động | PSNR xe |
|---|---|---|---|---|---|---|
| Không Fixer | 13,46 | 0,502 | 0,694 | 13,79 | 15,02 | 15,06 |
| Fixer cả ảnh | 13,61 | 0,516 | 0,641 | 13,76 | 14,75 | 14,73 |
| Fixer chỉ chỗ alpha thấp | 13,53 | 0,506 | 0,692 | 13,85 | 15,04 | 15,08 |

- Fixer cả ảnh: LPIPS tốt hơn rõ, PSNR tăng dưới ngưỡng 0,3 dB, vùng xe giảm 0,33 dB vì Fixer vẽ
  lại nội dung (trong một ảnh mắt cá, xe đỗ bị xoá, thay bằng mặt đường và tường).
- Chỉ vá chỗ alpha thấp (`--fill-holes-only`) không làm hỏng vùng xe nhưng tăng rất ít, vì sau
  tối ưu tiếp cảnh đã phủ 90% pixel; phần xấu còn lại là chỗ nhoè có alpha cao.
- Fixer chạy khoảng 0,3 giây mỗi ảnh (1024×576, RTX 6000 Ada; VRAM chưa đo).

Vòng Fixer trong `train.nurec_refine` (run `20261130-043403-nurec-343a`, cùng cấu hình với run
gốc `8e5a`, `fixer=true`, mặc định: 29 khung, 232 ảnh vá, 10.000 bước thêm; vòng Fixer mất 5,4
phút, trong đó Fixer vá 99 giây). Lưu ý: run gốc chấm bằng giao thức 0.3, run mới bằng 0.6, và
`train.nurec` được train lại (cùng 3.749.424 Gaussian), nên chênh lệch nhỏ có thể một phần do
train lại:

| Run | PSNR | SSIM | LPIPS | PSNR ngoài trời | PSNR vật động | PSNR xe | PSNR người |
|---|---|---|---|---|---|---|---|
| `8e5a` (không Fixer) | 13,46 | 0,502 | 0,694 | 13,79 | 15,02 | 15,06 | 15,74 |
| `343a` (vòng Fixer) | 13,61 | 0,506 | 0,684 | 13,90 | 15,16 | 15,20 | 15,30 |

Khác Fixer cả ảnh lúc chấm, đưa ảnh vá vào tối ưu không làm hỏng vùng xe (+0,14 dB), vì lỗi chỉ
tính ở pixel đã phủ và ảnh thật vẫn chiếm phần lớn. Mức tăng chung (+0,15 dB) dưới ngưỡng 0,3 dB
nên chưa kết luận; vùng người giảm 0,43 dB (ít pixel người, dễ dao động). Cần chạy lại không
Fixer bằng cùng mã để tách phần do train lại.

## Fixer cho `render.novel` (02/12/2026)

`render.novel` có `fixer: true` (CLI `--fixer`, ô "Vá bằng Fixer" trên Studio): ghi ảnh render và
alpha từng khung ra `fixer_frames/`, Fixer vá ảnh, rồi `python -m drive2sim.sim.novel_fixer` trộn
và ghi `novel_fixer.mp4` cạnh `novel.mp4`, thêm mục `fixer` vào `novel.json`. `fixer_mode: holes`
trộn `alpha · render + (1 − alpha) · Fixer`: chỗ splat phủ kín giữ nguyên, nên vạch kẻ đường và xe
đã dựng không bị vẽ lại.

`fixer_dtype` (mặc định `auto`) chạy `run_fixer.py --dtype`: vòng lặp gọi
`load_and_compile_model(compile=False)` và `process_single_image` của script gốc, vì script gốc cố
định bf16 và `torch.compile`, không chạy được trên GPU không có bf16 (Kaggle T4, sm_75). `auto`
dùng bf16 nếu GPU hỗ trợ, không thì fp16 rồi fp32 khi ảnh ra phẳng; `fixer_run.json` ghi các lần
thử. Lệnh của `train.nurec_refine` không đổi (không truyền `--dtype`).

Đo trên Kaggle T4 (02/12/2026, ngoài repo, chase view 1024×576 của W1 `182d` và A3 `67b7`):
fp16 ra ảnh đen, fp32 chạy 1,5–1,6 s/ảnh, VRAM đỉnh 3,3 GB. |Δ| trung bình ở pixel trống/đã phủ:
0,082/0,028 (W1), 0,132/0,037 (A3). Fixer dọn nhoè rõ trên đường cao tốc nhưng vẽ lại vạch kẻ
đường, biến ruộng thành hoa văn ô lưới, xe thành khối trơn, và chỉ tô xám chỗ trống lớn. Cài trên
Kaggle cần hai chỗ khác `envs/install_fixer.sh`: `uv pip install --python <venv>` (chỉ đặt
`VIRTUAL_ENV` thì gói không vào venv), và cài `megatron-core==0.10.0` bằng pip của venv (uv bản
mới từ chối giải nén sdist vì trong tar có thư mục tên `pytorch:24.01`). Chưa chạy vòng Fixer của
`render.novel` trong repo trên GPU.

## Giới hạn

- Fixer có thể vẽ sai nội dung: điểm có Fixer phải ghi riêng, bảng xếp hạng benchmark dùng điểm
  không Fixer.
- Ảnh pinhole KITTI-360 (1408×376) bị kéo về 1024×576 rồi kéo lại khi vá: méo tỉ lệ, chưa thử
  thêm viền.
- Với approach train theo cảnh (OmniRe, PVG...), Fixer chỉ vá video `render.novel`, chưa đưa ảnh vá vào tối ưu như vòng của NuRec.
- Weights theo NVIDIA Open Model License; mã Fixer Apache-2.0.

`keep_frames` (CLI `--keep-frames`, 04/12/2026) giữ `fixer_frames/` sau vòng Fixer để `scripts/novel_metrics.py` đo; `chase_distance_m`, `chase_elevation_deg`, `chase_shift_right_m` (CLI `--chase-distance --chase-elevation --chase-shift-right`) đổi rig chase mặc định. Số đo trên F1, C3 và NuRec: `docs/experiments/long_drive_fullopt_results.md` mục 6. Fixer làm giảm độ sắc |Laplace| của F1 (6,73 → 5,23) và C3 (12,73 → 7,41) nhưng tăng ở NuRec N2 (1,84 → 2,51, ảnh chưa vá rất nhoè).

## Video đánh dấu chỗ thiếu trên mặt đường

`python -m drive2sim.sim.fixer_marks --dir <stage>/render.nurec_video/<name>` ghi
`novel_fixer_marks.mp4` từ `fixer_frames/` có sẵn (render chase với `fixer=true`,
`keep_frames=true`); không chạy lại Fixer, không cần GPU. Ô trái là ảnh trước Fixer, tô hồng chỗ mặt
đường trống (alpha < 0,5) và cam chỗ phủ mỏng (alpha < 0,9). Ô phải thay cả mặt đường bằng ảnh
Fixer, phần còn lại giữ ảnh render. "Mặt đường" là mặt phẳng đường trong 40 m, nên gồm cả vỉa hè, cỏ
và vật che phía trước; màu cho biết chỗ thiếu Gaussian, không phải từng pixel Fixer đã đổi.
