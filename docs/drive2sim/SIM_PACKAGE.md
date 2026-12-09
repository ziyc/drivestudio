# Gói cảnh mô phỏng: đưa mọi method vào CARLA bằng một định dạng chung (đề xuất)

Trạng thái (04/12/2026): **bước 1, 2a, 2b, 2c xong** (mục 6.1–6.4). `PackageScene` +
`sensorsim --package [--build-usdz]` đọc gói 0.2 và 0.3 và dựng `scene.usdz` từ chính gói; gói 0.3
có `timeline.json`, cách vẽ (`render_mode`/`near_plane`/`far_plane`), nền PVG (`temporal/`), trời
float (`sky_cube.npz`), ống kính trong `cameras.json` và `boxes.json`, đã vào `CONTRACTS.md` mục 7.
`bezier/`, `deform/` vẫn là bản nháp ở mục 4. Tài liệu này là bước 1 của việc "converter cho
các method để đưa vào CARLA": phân tích hiện trạng, chọn phương án, đặc tả định dạng và đánh giá
từng method. Khi implement, phần định dạng chuyển vào `CONTRACTS.md` mục 7 (kèm schema trong
`drive2sim/core/schema.py`) và quyết định thành `ARCHITECTURE.md` mục 2.21, trong cùng commit với
code (AGENTS.md mục 2).

## 1. Vấn đề

Server `SensorsimService` (`drive2sim/sim/server/sensorsim.py`, ARCHITECTURE mục 2.14) hiện có hai
nguồn ảnh, mỗi nguồn chỉ hợp với một nhóm method:

| Nguồn | Method dùng được | Cách render | Hạn chế |
|---|---|---|---|
| `--ply` (`Scene`) | Instant NuRec, hybrid | Một PLY tĩnh, gsplat | Không có vật động, không trời |
| `--run` (`RendererScene`, `sim/carla_drivestudio.py`) | Approach có `Renderer` L2: OmniRe, Street GS | Nạp cả run DriveStudio, gọi `Renderer.render` ở mốc thời gian của yêu cầu | Cần môi trường DriveStudio đầy đủ trong venv CARLA; approach L1 bị chặn (`RendererUnavailableError`) |

Mức năng lực trong `drive2sim/approaches/*.yaml`: L2 chỉ có `omnire`, `streetgs`; còn lại L1
(`pvg`, `deformablegs`, `beziergs`, `nurec`, `mcgs`, `xsim`). Kết quả: PVG, DeformableGS,
BezierGS, 3DGS và MCGS-SLAM chưa vào được CARLA, và mỗi method mới phải thêm đường riêng vào server.

## 2. Hiện trạng đã có để dùng lại

- **Gói xem trước** (`export.preview`, `d2s-preview/0.2`, CONTRACTS mục 7,
  `drive2sim/recon/tools/export_preview.py`) đã tách cảnh dòng DriveStudio thành phần độc lập với
  model: `background.spz`, `actors/<track_id>.spz` + `actor_poses.json` (pose 4x4 từng khung),
  `humans/<track_id>.spz` + `.skin` + `human_bones.bin` + `human_poses.json` (người SMPL uốn bằng
  4 xương mỗi Gaussian, không cần file SMPL), `sky_cube.jpg`, `color_affine.bin`, `cameras.json`.
  Đã đo trên run `f8a6`: nền 388.408 Gaussian, SPZ 8,7 MB (PLY 96,3 MB); skinning dual quaternion
  lệch trung bình 4 mm so với OmniRe; ảnh trang Xem 3D vẽ từ gói bằng Spark so với ảnh renderer
  gốc chỉ đạt 28,61 dB, 28,83 dB khi áp chỉnh màu. Khoảng lệch này đến từ cách vẽ của Spark, nên
  server CARLA phải vẽ gói bằng gsplat như renderer gốc, và phải đo lại độ khớp (mục 6).
- **Dựng file cảnh cho CARLA** (`sim/carla_scene.py`): `scene.usdz` gồm `drive2sim_cameras.json`,
  `rig_trajectories.json`, `map.xodr` (đường bám quỹ đạo, làn 3,5 m; cảnh có HD map thì là mạng
  làn của bản đồ, mục 6.5), độ cao rig đo từ Gaussian
  nền (`estimate_rig_height` trong `carla_drivestudio.py`).
- **Server** đã tách giao diện cảnh: `Scene.render(world_from_camera, k, radial, model, width,
  height, timestamp_us, camera_id)` và `RendererScene` cùng chữ ký; thêm một loại cảnh mới không phải
  sửa phần gRPC.

Hạn chế của gói xem trước nếu dùng thẳng cho CARLA:

1. Không có thời gian thật: khung chỉ là chỉ số (`actor_poses.json`), không có `timestamp_us`.
2. `cameras.json` chỉ có `K` và `c2w`, thiếu mô hình ống kính và hệ số méo (fisheye, F-theta).
3. PVG, DeformableGS: `export_preview.py` ghi node `Background` ở **vị trí gốc**, không áp thời
   gian, nên mọi Gaussian động chồng lên nhau trong `background.spz`; `omitted` không ghi điều này
   (lỗi có từ trước). Từ gói 0.3: PVG có `temporal/background.npz` để server tính lại; DeformableGS
   ghi `background_deformation` trong `omitted` (vẫn chưa xuất được mạng biến dạng).
4. BezierGS: vật động bị xấp xỉ thành xe cứng (Kabsch), mất chuyển động không cứng
   (`bezier_nonrigid_motion`).
5. `DeformableNodes` (vật biến dạng của OmniRe) chỉ có hộp (`box_only_actors`).

## 3. Phương án

| Phương án | Cách làm | Ưu điểm | Nhược điểm |
|---|---|---|---|
| A. Không đổi | Giữ `--ply` và `--run` | Không tốn công | 5 method không vào CARLA; mỗi method mới sửa server |
| B. Thêm `Renderer` L2 cho từng approach L1 | Viết renderer bọc trainer cho PVG, DeformableGS, BezierGS | Ảnh đúng như model; dùng lại `--run` | Server vẫn kéo cả DriveStudio; không giúp method ngoài dòng DriveStudio (MCGS, 3DGS ngoài); mỗi method một renderer |
| **C. Gói cảnh chung (đề xuất)** | Mở rộng gói xem trước thành định dạng mô phỏng; mỗi method một exporter; server có loại cảnh `--package` | Một server cho mọi method; server chỉ cần torch + gsplat; trang Xem 3D và CARLA dùng chung gói; gói mang đi được (máy khác, AlpaSim) | Phần động của DeformableGS cần chạy MLP trên server; phải kiểm chứng ảnh từ gói khớp ảnh từ model |
| D. Nhập vào Unreal | Plugin vẽ Gaussian trong UE5 của CARLA 1.0, mesh va chạm từ Gaussian | Cảnh nằm trong engine: cảm biến, va chạm của CARLA dùng được | Khó nhất; plugin và cách dựng mesh chưa kiểm tra; vật động vẫn cần cơ chế riêng |

Kết luận theo AGENTS.md mục 2.1: **C là cải tiến** (một đường thay hai, mở thêm 5 method, server
nhẹ hơn), cái giá là công viết exporter và bước kiểm chứng ở mục 6. C không loại trừ D: gói cảnh
là đầu vào tự nhiên cho D sau này. B không cần nữa khi có C; `--run` giữ lại làm chuẩn để so ảnh.

## 4. Định dạng: gói xem trước 0.3 (bản nháp)

Gói vẫn do `export.preview` ghi, cùng thư mục, thêm trường và file; gói 0.2 vẫn đọc được (thiếu
phần mới thì server coi như cảnh không có thời gian thật). Phần thêm so với 0.2:

```
export.preview/
├── ... (như 0.2)
├── timeline.json                # mốc thời gian của từng khung
├── cameras.json                 # thêm mô hình ống kính và hệ số méo
├── ground.json                  # độ cao mặt đường dọc quỹ đạo (cho rig CARLA và map.xodr)
├── temporal/background.npz      # tham số thời gian của Gaussian nền (PVG), nếu có
├── bezier/<track_id>.npz        # control point Bézier của vật động (BezierGS), nếu có
└── deform/background.pt         # trọng số MLP biến dạng + bbox (DeformableGS), nếu có
```

`preview.json` thêm:

```json
{
  "schema_version": "d2s-preview/0.3",
  "frame": "drivestudio_world",
  "timeline": "timeline.json",
  "ground": "ground.json",
  "background_motion": "pvg",
  "temporal": {"background": "temporal/background.npz"},
  "bezier_actors": ["bezier_0000"],
  "deform": null,
  "source_approach": "pvg",
  "render_mode": "ut",
  "near_plane": 0.1,
  "far_plane": 10000000000.0,
  "omitted": ["fisheye"]
}
```

- `render_mode` (`default` | `ut` | `geer`), `near_plane`, `far_plane`: lấy từ `trainer.render` trong
  `config.yaml` của stage train. Server vẽ bằng đúng các giá trị này; thiếu thì `default`, 0,1 m,
  1e10 (mặt cắt gần sai làm lệch ảnh mắt cá khoảng 5 dB, mục 6.1).
- `background_motion`: `static` | `pvg` | `deform`. Server và trang Xem 3D dựa vào trường này để
  biết nền có đổi theo thời gian không.
- `timeline.json`: `{"timestamps_us": [F số]}` lấy từ `timeline_us` của renderer (CONTRACTS
  mục 8); cảnh dùng mốc giả 10 Hz thì ghi `"synthetic": true` và không ghi mốc giả ra file (như
  mục 8.1), server tự dùng `khung × 100000`.
- `cameras.json`: mỗi camera thêm `model` (`opencv_pinhole` | `opencv_fisheye` | `ftheta`) và
  `distortion` theo đúng `intrinsics` của manifest (CONTRACTS mục 2.2).
- `ground.json`: **bỏ** (quyết định 04/12/2026 khi làm bước 2b). Độ cao rig đo lúc dựng
  `scene.usdz` từ tâm Gaussian trong `background.spz` bằng đúng hàm của đường `--run`
  (`rig_height_from_points`), nên file thêm chỉ lặp lại một số đã tính được từ gói. Ưu: không
  thêm file, không thể lệch với nền. Nhược: dựng usdz phải đọc `background.spz` (dưới 1 s ở run
  `d8df`). Cần độ cao theo từng đoạn đường (bản đồ dốc) thì tính cũng từ nền như vậy.
- `boxes.json` (thêm khi làm bước 2b): `{"boxes": [{"track_id", "node", "size": [dài, rộng, cao],
  "T_object_world": [F khung] 16 số | null}]}` của mọi node có `instances_*` (`RigidNodes`,
  `SMPLNodes`, `DeformableNodes`), đúng tensor mà `run_tracks` đọc, để usdz dựng từ gói có cùng xe,
  người với usdz dựng từ run.
- `temporal/background.npz` (PVG): mảng theo đúng thứ tự Gaussian trong `background.spz`:
  `taus [N]`, `betas [N]` (đã `exp`), `velocity [N,3]`, và vô hướng `cycle_length`,
  `time_scale`, cùng bảng `normalized_timestamps [F]` của model. Server tính lại như
  `PeriodicVibrationGaussians.temporal_means` và `temporal_opacities`
  (`drive2sim/recon/models/gaussians/pvg.py`): vị trí `μ + v·sin(2π(t−τ)/T)/(2π/T)`, độ mờ
  `o·exp(−(t−τ)²/(2β²))`, bỏ Gaussian có `exp(−(t−τ)²/(2β²)) ≤ 0,05` như `filter_mask`. Không cần
  mạng nơ-ron; thêm 20 byte mỗi Gaussian ở float32 (ước tính, chưa đo).
- `bezier/<track_id>.npz` (BezierGS): `control_points [N,K,3]`, `traj_control_points [K,3]`,
  `time_control_points [K,1]`, khoảng khung xuất hiện. Server tính đúng như `BezierNodes`, thay cho
  xấp xỉ xe cứng của 0.2 (vẫn ghi `actors/` + `actor_poses.json` cho trang Xem 3D).
- `deform/background.pt` (DeformableGS): `state_dict` của `DeformNetwork` (D=8, W=256: khoảng 0,5
  triệu tham số, 2 MB), `bbox`, `scene_scale`, `normalized_timestamps`. Server chạy MLP trên mọi
  Gaussian nền mỗi khung, như `DeformableGaussians.get_deformation`.

## 5. Đánh giá từng method

| Method | Exporter | Phần bị mất | Server phải làm | Độ khó |
|---|---|---|---|---|
| Instant NuRec, hybrid | Chép PLY sau `export.nurec_ply` vào `background`, thêm `timeline`, `cameras`, `ground` từ clip NCore | Trời (`*.sky.npz` chưa dùng) | Như `--ply` | Dễ |
| 3DGS (`vanilla`) | `export.preview` như hiện tại | Không | Cảnh tĩnh | Dễ |
| Street GS | `export.preview` hiện tại + phần 0.3 | Không | Ghép nền + xe theo pose | Vừa |
| OmniRe | Như Street GS, cộng người SMPL | `DeformableNodes` (chỉ có hộp) | Thêm skinning 4 xương cho người | Vừa |
| PVG | Sửa `export_preview.py`: ghi `temporal/background.npz`, `background_motion: pvg` | Không (công thức tường minh) | Tính vị trí, độ mờ theo `t` mỗi yêu cầu | Vừa |
| BezierGS | Thêm `bezier/*.npz` | Không | Tính Bézier mỗi yêu cầu | Vừa |
| DeformableGS | Ghi `deform/background.pt` | Không | Chạy MLP 8×256 trên mọi Gaussian nền mỗi khung | Khó (tốc độ) |
| MCGS-SLAM | Đổi `3dgs_final.ply` sang hệ cảnh bằng phép căn của `eval.mcgs`, rồi như NuRec | Không | Cảnh tĩnh | Dễ, nhưng bản đồ vẫn sai tỷ lệ (ATE 78,6 m ở Waymo cao tốc) |

Ước tính chi phí của DeformableGS (chưa đo): khoảng 1 triệu FLOP mỗi Gaussian mỗi khung (8 lớp
256×256), nên 1 triệu Gaussian là khoảng 1 TFLOP mỗi khung, vài chục ms trên RTX 6000 Ada. Phương
án khác là nướng sẵn vị trí từng khung chỉ cho Gaussian có biến dạng lớn; cần đo phân bố biến dạng
trước khi chọn.

## 6. Server và kiểm chứng

- Loại cảnh mới `PackageScene` trong `drive2sim/sim/` (một file), cùng chữ ký `render` với `Scene`;
  cờ `sensorsim --package <thư mục export.preview>`. Mỗi yêu cầu: đổi `frame_start_us` sang khung gần
  nhất (như `Renderer`, CONTRACTS mục 8), dựng tập Gaussian ở thời điểm đó (nền tĩnh hoặc theo
  `background_motion`, xe nhân pose, người uốn xương, vật Bézier), một lần `gsplat.rasterization`,
  ghép trời từ `sky_cube.jpg` theo `rgb + sky × (1 − alpha)`, áp `color_affine` nếu có.
- `scene.usdz` dựng từ gói (`cameras.json`, `timeline.json`, `background.spz`, `boxes.json`;
  `sim/carla_package.py`), dùng lại `carla_scene.py` và phần chung với đường `--run`
  (`camera_entries`, `rig_height_from_points`, `track_label`); không cần nạp dataset.
- Đồng bộ vật thể giữa ảnh và vật lý CARLA (slide 33, đề xuất 03), làm 04/12/2026:
  - `scene.usdz` dựng từ gói ghi xe có Gaussian riêng (`rigid_actors`) thành track có cờ
    `CONTROLLABLE` (`carla_scene.tracks_json`). Ví dụ NuRec của CARLA chỉ gửi pose actor của các
    track này trong `dynamic_objects` mỗi yêu cầu ảnh (`scenario.py`, `collect_dynamic_objects`).
  - `PackageScene` đặt xe ở pose CARLA gửi (tâm box, hệ world của cảnh); xe không được gửi thì
    theo `actor_poses.json`. Nên xe giao cho Traffic Manager, va chạm hay kịch bản sửa tay hiện
    đúng chỗ trong ảnh. Người: CARLA luôn phát lại theo bản ghi, server cũng vậy.
  - Server log độ lệch giữa pose CARLA gửi và bản ghi (nội suy theo thời gian) mỗi 100 lần, kèm
    hướng lệch trong hệ xe.
  - Đo (04/12/2026, OmniRe `edea`, KITTI-360 0002, cả quỹ đạo, phát lại theo bản ghi, 2 xe chạy
    12–14 m/s): so với khung gần nhất của bản ghi lệch trung bình 1,5–1,7 m, lớn nhất 3,7 m, vì
    mốc của cảnh cách nhau 0,5 s còn CARLA nội suy track theo thời gian mô phỏng (xe đi 6–7 m
    mỗi khung). So với bản ghi đã nội suy: 0,21 m trung bình, 0,233 m lớn nhất, **chỉ theo trục
    x của xe** (xe CARLA chậm hơn bản ghi; y, z bằng 0). Khả dĩ nhất là lệch một tick: callback
    `render` của ví dụ NuRec xin ảnh ở `tracks.current_time` trước khi `update` dời actor tới
    thời điểm đó (13 m/s × 1/60 s ≈ 0,21 m, xe nhanh hơn lệch nhiều hơn); offset trục sau của
    blueprint (cỡ 1,3–1,5 m) thì đã được bù ngược và không phụ thuộc tốc độ. Chưa tách riêng
    được hai khả năng này.
  - Quyết định: không bù. Pose trong snapshot là chỗ vật lý CARLA đang đặt xe (va chạm, cảm biến
    khác dùng cùng pose), nên vẽ đúng pose đó là đồng bộ đúng; bù về bản ghi sẽ lệch với vật lý.
    Khi phát lại, xe trong ảnh vì vậy chậm hơn ảnh của model khoảng 0,2 m ở 13 m/s.
  - `get_dynamic_objects` trả mọi track trong `sequence_tracks.json` của `scene.usdz` (id, nhãn,
    quỹ đạo, kích thước), như NRE; dùng cho mọi đường (`--ply`, `--run`, `--package`).

Kiểm chứng bắt buộc trước khi coi một exporter là xong:

1. **Khớp ảnh:** cùng camera, cùng khung test, ảnh từ gói so với ảnh `Renderer` L2 (OmniRe,
   Street GS) hoặc ảnh `eval` của run (approach L1): PSNR giữa hai ảnh ≥ 37 dB ở mọi camera (chốt
   03/12/2026 sau lần đo ở mục 6.1, giữ SPZ), và PSNR so với ảnh thật chênh ≤ 0,1 dB.
   Đo lại vế đầu cho run có `Renderer` L2: `python -m drive2sim.sim.package_check --run RUN_DIR
   --workdir WORKDIR [--frames 3] [--out report.json]` (cần GPU; mã thoát 1 khi có camera dưới
   ngưỡng). Lệnh vẽ cùng pose `scene.usdz` bằng `RendererScene` và `PackageScene`, in PSNR thấp
   nhất, trung bình và ms mỗi ảnh theo camera. Chưa đo được: approach L1 (so với ảnh `eval`) và
   vế so với ảnh thật. Lệnh chưa chạy trên run thật (04/12/2026).
2. **Tốc độ:** ms mỗi ảnh ở độ phân giải camera trước, so với `--run` (Street GS khoảng 0,4 s mỗi
   ảnh, slide 30) và `--ply`.
3. **Dung lượng gói** và VRAM của server.
4. **Lái thử** trên trang Lái thử của Studio, hết quỹ đạo.

### 6.1 Kết quả bước 2a (03/12/2026)

`drive2sim/sim/package_scene.py`, `sensorsim --package`; test CPU
`tests/drive2sim/sim/test_package_scene.py`. Run Street GS `d8df` (KITTI-360 0002, 120 khung,
3DGUT, 2 pinhole 704×188 + 2 mắt cá 700×700, 1.053.279 Gaussian, 2 xe), 8 khung × 4 camera, ảnh
`--package` so với ảnh `--run` ở cùng pose, RTX 6000 Ada:

| | Pinhole | Mắt cá |
|---|---|---|
| PSNR gói so với `--run` (SPZ) | 37,3 dB (thấp nhất 32,8) | 38,8–39,3 dB (thấp nhất 37,0) |
| PSNR khi thay SPZ và JPEG trời bằng giá trị gốc của checkpoint | 39,9 dB | 42,7–43,4 dB |
| Mỗi ảnh, `--run` → `--package` | 16 ms → 3,8 ms | 32 ms → 5,8 ms |
| Nạp cảnh | 3,4 s → 0,7 s | |

- Lần đo đầu mắt cá chỉ 10 dB: gói vẽ cả ngoài vùng hợp lệ của ống kính. Sửa bằng
  `camera_model_rays` của repo (mask dưới 90°, như camera ảo của renderer gốc), lên 35,7 dB; khớp
  `near_plane` 0,1 m của config (gsplat mặc định 0,01 m) lên 38,8–39,3 dB.
- Phần lệch còn lại của pinhole tập trung ở vùng xa giữa ảnh (quanh điểm tụ của đường), chưa rõ
  nguyên nhân; nghi chỗ đặt xe ở xa, cần đo riêng phần xe.
- Lượng tử hoá của SPZ (log scale bước 1/16, SH 4–5 bit) và JPEG trời làm mất 2,6 dB (pinhole) đến
  4 dB (mắt cá). Quyết định (03/12/2026): giữ SPZ, chốt ngưỡng khớp ảnh 37 dB thay vì thêm file
  không lượng tử (khoảng 10 lần dung lượng); ảnh không phân biệt được bằng mắt. Gói so với ảnh
  thật chưa đo.
- Đường gRPC: server nạp gói trong 1 s, trả ảnh PNG đúng cảnh cho `render_rgb` (lần đầu 664 ms vì
  khởi động CUDA). Chưa nối vào stage `render.carla` và trang Lái thử (bước 4).

### 6.2 Kết quả bước 2b (một phần) và 2c (03/12/2026)

- Xuất lại run `d8df` bằng exporter 0.3: `preview.json` tự ghi `render_mode: ut`, `near_plane`
  0,1 (trước phải sửa tay gói để đo ở mục 6.1), `timeline.json` 120 mốc từ `timestamps.txt` của
  cảnh; `PackageScene` kiểm số mốc khớp quỹ đạo trong `scene.usdz`. Đo lại như mục 6.1, không sửa
  tay: pinhole 37,25 và 37,29 dB, mắt cá 38,82 và 39,29 dB, giống bước 2a.
- Lúc làm phát hiện thêm: exporter đọc `render.antialiased` ở gốc `config.yaml` (cấu hình quay
  video) thay cho `trainer.render.antialiased` nên `antialiased` luôn `false`. Mọi config hiện có
  đều `false` nên chưa sai ảnh; đã sửa cùng lúc.
- PVG: test CPU cho exporter (tham số thời gian đúng thứ tự Gaussian sau khi lọc độ mờ) và cho
  `pvg_background` (vị trí, độ mờ, ngưỡng 0,05 so với công thức của `pvg.py`).

### 6.3 Đo PVG trên run thật (04/12/2026)

Run PVG `f348` (KITTI-360 0002, chạy nhanh 3000 bước, 3DGUT, không CamPose, 1.838.031 Gaussian
nền), đo như mục 6.1 (8 khung × 4 camera, server chạy với bản sao bỏ kiểm tra mức L2 vì PVG đang
là L1; code không đổi):

| | Pinhole | Mắt cá |
|---|---|---|
| Nền ở vị trí gốc (lỗi cũ, bỏ `temporal/`) | 20,0 dB | 19,6–19,7 dB |
| Gói 0.3 | 31,8 dB | 29,7–30,6 dB |
| Gói 0.3, chỉ pixel Gaussian đục (alpha ≥ 0,9) | 46,8–47,0 dB | 46,2–46,6 dB |
| Gói 0.3, thay `sky_cube.jpg` bằng trời float gốc | 48,7–48,8 dB | 49,4–50,0 dB |
| Run Street GS `d8df`, thay trời như trên (đối chứng) | 42,3–42,4 dB | 42,8–43,6 dB |

- Công thức thời gian đúng: so với `PeriodicVibrationGaussians` của run ở khung 0, 17, 51, 119,
  cùng tập Gaussian được giữ, vị trí lệch tối đa 0,12 mm (làm tròn float32), độ mờ lệch 1e-7.
  Phần Gaussian của ảnh (màu, alpha trước khi ghép trời) khớp run 51,8 dB (pinhole), 44,8 dB (mắt
  cá).
- Toàn bộ phần lệch nằm ở **trời**: `EnvLight` trả giá trị không kẹp (`base` của run này từ −3,5
  đến 4,2, run `d8df` từ −6,0 đến 6,2), và run ngắn để trời gần như nhiễu từng pixel (độ lệch
  chuẩn trong vùng trời 0,3–0,5). Gói lưu trời đã kẹp `[0, 1]` trong JPEG 8 bit: so riêng phần trời
  với run chỉ 10,8 dB; trời float gốc 45,7 dB. Đây cũng là phần lệch "quanh điểm tụ" của pinhole
  ở mục 6.1. Tia camera đúng quy ước (lệch tâm ±0,5 pixel cho kết quả kém hơn).
- Bậc SH: node vẽ bậc `min(step // sh_degree_interval, sh_degree)` (`get_gaussians` của mọi
  node); PVG có `sh_degree_interval` 2000 nên run 3000 bước vẽ bậc 1. Exporter nay cắt SH về đúng
  bậc đó (`_limit_sh_to_active_degree`, khoảng lấy như `update_gaussian_cfg`: `ctrl` của node đè
  `trainer.gaussian_ctrl_general_cfg`). Ở run này PSNR không đổi (hệ số bậc cao chưa từng được học
  nên bằng 0), nhưng tránh lệch màu cho run dừng giữa chừng có hệ số khác 0. `PackageScene` thêm
  hệ số 0 cho phần có bậc thấp hơn (người SMPL bậc 1 cạnh nền bậc 3: trước đây `torch.cat` lỗi).
  `export_ply` cũng ghi đủ bậc của tensor, chưa sửa.
- Quyết định (04/12/2026, người dùng đồng ý): gói ghi thêm `sky_cube.npz` (float16 không kẹp,
  sai số 0,002, trường `sky_raw`), server dùng file này; trang Xem 3D vẫn dùng JPEG. Đo lại bằng
  `PackageScene` không sửa gì, gói xuất mới: PVG `f348` 48,7–50,0 dB (gói 83 MB, trước 70 MB),
  Street GS `d8df` 42,3–43,6 dB (gói 54 MB, trước 23 MB); thời gian mỗi ảnh không đổi
  (3,8–7,3 ms). Cả hai vượt ngưỡng 37 dB.

### 6.4 Kết quả bước 2b (04/12/2026)

- Stage `export.preview` (0.3.1) ghi `model` và `distortion` (k1..k4 mắt cá, từ
  `intrinsics/<chỉ số>.txt` của cảnh) vào `cameras.json` của gói; exporter ghi `boxes.json`.
  `sensorsim --package <gói> --build-usdz` dựng `scene.usdz` từ gói (`sim/carla_package.py`).
- So usdz dựng từ gói với usdz dựng từ run (`--run --build-usdz`), cùng code, run `d8df` và PVG
  `f348`: cùng 4 camera, 120 mốc (trùng hoàn toàn), cùng độ cao rig (1,0 m và 0,95 m, đo từ
  Gaussian nền), cùng 2 xe (`d8df`) và 0 vật (PVG); `K` lệch tối đa 3·10⁻⁵ px (`cameras.json` làm
  tròn 4 chữ số), hệ số méo 10⁻⁹, vị trí camera trên rig và quỹ đạo rig 10⁻⁶ m, `map.xodr`
  0,1 mm, track 10⁻⁸.
- Chạy thật qua gRPC: server dựng usdz từ gói `d8df` lúc khởi động rồi trả ảnh PNG 704×188 cho
  `render_rgb` (lần đầu 722 ms, khởi động CUDA).
- Gói xuất trước bước này (thiếu `model` trong `cameras.json`) báo lỗi "xuất lại gói" khi
  `--build-usdz`; vẫn phục vụ được với `--usdz` dựng sẵn.

### 6.5 Mạng làn từ HD map (04/12/2026)

Trước đây `map.xodr` là một con đường hai làn bám quỹ đạo, nên CARLA chỉ có mặt đường ở chỗ xe
gốc đi qua. Cảnh nuPlan có HD map (làn, nhóm làn, đoạn nối qua ngã tư), nên ingest ghi
`map/lanes.json` (CONTRACTS mục 2.3), `export.preview` đổi sang hệ world của run và cắt 50 m quanh
quỹ đạo (`map_lanes.json`), `sim/opendrive_lanes.py` dựng `map.xodr` từ đó.

- **CARLA 1.0 treo khi làn giữa (`lane id="0"`) không có `roadMark`**: `generate_opendrive_world`
  không trả về (đã chờ 15 phút), trong khi `carla.Map` phía client đọc cùng file trong 0,01 s.
  Tìm bằng cách chia nhỏ: một road dựng bằng `carla_scene.opendrive` chạy được, cùng road đó viết
  lại không có `roadMark` ở làn giữa thì treo, thêm lại thì chạy. Code luôn ghi `roadMark` cho làn
  giữa; test kiểm.
- Đo trên dữ liệu thật: 20 s đầu của log `2021.06.14.18.33.41_veh-35` (Las Vegas) và
  `2021.10.05.07.10.04_veh-52` (Singapore), chạy `nuplan.read_lanes` → `road_map.to_run_world`,
  `crop_near` → `road_map_opendrive` rồi mở trong CARLA, 20 xe Traffic Manager chạy 20 s với 30%
  đổi làn ngẫu nhiên. Đọc bản đồ 0,7–1,7 s; CARLA dựng mesh 2,1 s (bằng con đường bám quỹ đạo).

  | | Mỗi làn một road (nguyên mẫu) | Las Vegas | Singapore |
  |---|---|---|---|
  | Road / road nhiều làn / junction | 106 / 0 / 7 | 74 / 6 / 8 | 33 / 7 / 6 |
  | Waypoint 2 m có làn lái bên cạnh | 0 | 454 | 315 |
  | Lần đổi làn của Traffic Manager | 0 | 17 | 17 |
  | Điểm quỹ đạo ego nằm trên làn lái, đúng hướng | 100/100 | 10/10 | 11/11 |

  Gộp làn cùng nhóm thành một road nhiều làn là điều kiện để Traffic Manager đổi làn (CARLA chỉ
  đổi làn trong một road).
- Phần lớn xe Traffic Manager bị huỷ trong 20–30 s (12–17 trên 20 xe; con đường bám quỹ đạo 5 trên
  20). Đo lại 05/12/2026, ghi vị trí từng xe mỗi nhịp: xe **không rơi khỏi mesh** (lúc bị huỷ vẫn
  trên làn, độ cao bằng mặt đường) mà bị huỷ cách điểm cụt của làn 20–25 m (bản đồ nuPlan: điểm cụt
  ở mép vùng cắt x ≈ −50 và 170, xe mất ở x ≈ −26 và 152; đường bám quỹ đạo: cuối đường x = 350,
  xe mất ở x ≈ 327). Đây là cách Traffic Manager xử lý đường cụt; bản đồ cắt quanh quỹ đạo luôn có
  điểm cụt ở mép (27 điểm cụt so với 3 của đường bám quỹ đạo). Không sửa bản đồ: kịch bản cần giữ
  số xe thì sinh lại xe ở đầu làn. Xe ego đi theo quỹ đạo ghi nên không bị.
- Độ cao làn ở xa quỹ đạo (lấy theo điểm gần nhất trên quỹ đạo): đo trên 64 log nuPlan mini, lấy
  độ cao xe ego khi về sau đi qua chỗ đó làm chuẩn, sai trung vị 0,03 / 0,14 / 0,36 m và p90
  0,14 / 0,71 / 1,36 m ở 0–10 / 10–25 / 25–50 m cách quỹ đạo (Singapore 25–50 m: trung vị 1,21 m).
  Khớp mặt phẳng qua quỹ đạo tệ hơn (p90 4,9–6,8 m ở 25–50 m: quỹ đạo gần thẳng nên độ dốc ngang
  không xác định). Thử lấy độ cao từ Gaussian nền (ô 1 m, phân vị 10, trừ độ lệch −0,40 m đo sát
  quỹ đạo) so với mặt đất LiDAR trên KITTI-360 0002 (run thử nhanh `edea`, `d8df`): 10–25 m trung
  vị 0,60 → 0,29 m; 25–50 m 1,6–1,9 → 0,5 m nhưng chỉ 37–45 ô. Đo lại trên run đủ 30.000 iteration
  (OmniRe `0e10`, Street GS `d113`): run đủ iteration còn ít Gaussian đục hơn (74–76 nghìn so với
  210 nghìn) nên ít ô có số liệu, và cách Gaussian không còn hơn (10–25 m: 0,53–0,54 so với
  0,55–0,58 m; 0–10 m: 0,20–0,21 so với 0,18–0,19 m); PVG không dùng được (độ đục nền đổi theo thời
  gian, chỉ 21 Gaussian đục). **Quyết định: giữ cách lấy điểm gần nhất**, không đưa Gaussian vào.
- Chưa chạy trên cảnh nuPlan đã train (cần ảnh, LiDAR của cảnh); độ cao làn lấy theo mặt đường
  gần nhất dọc quỹ đạo, chưa so với Gaussian ở xa quỹ đạo.

## 7. Kế hoạch

| Bước | Nội dung | Ước tính |
|---|---|---|
| 1 | Tài liệu này | Xong |
| 2a | `PackageScene` + `--package` cho nền tĩnh, xe, người (gói 0.2 sẵn có của OmniRe, Street GS); đo khớp ảnh với `--run` | Xong (mục 6.1); người SMPL mới test CPU, chưa đo trên run OmniRe |
| 2b | Gói 0.3: `timeline`, `cameras`, `ground`; dựng `scene.usdz` từ gói | Xong (mục 6.2, 6.4); `ground.json` bỏ, độ cao rig đo từ `background.spz`; thêm `boxes.json` |
| 2c | PVG (`temporal/`) và sửa lỗi ghi nền ở vị trí gốc (mục 2, hạn chế 3) | Xong (mục 6.3): run PVG thật khớp `--run` 48,7–50,0 dB với trời float `sky_cube.npz` |
| 3 | NuRec, MCGS vào gói; BezierGS chính xác; DeformableGS (đo tốc độ trước) | 3–5 ngày |
| 4 | Studio: trang Lái thử nhận run có gói của mọi approach; `get_dynamic_objects` | Stage `render.carla` và trang Lái thử dùng gói 0.3 có ống kính khi run có (`carla_package`, `server_source` trong `stages/render/carla.py`), không thì `--run`; run L1 có gói (PVG) lái thử được (`drivable`). Xe theo pose CARLA gửi (`dynamic_objects`, track `CONTROLLABLE`) và `get_dynamic_objects`: xong (mục 6) |

## 8. Câu hỏi mở

1. `scene.usdz` của NuRec có chỗ cho vật động không, để CARLA tự hiện hộp của xe trong gói (chưa
   kiểm tra).
2. Có plugin vẽ Gaussian trong UE5 nào chạy được với CARLA 1.0 (phương án D; chưa kiểm tra).
3. Gói có nên mang LiDAR mô phỏng sau này không (hiện server trả `UNIMPLEMENTED`).


### Chỉnh actor trên gói và video có phiên bản (L3 MVP, 05/12/2026)

`PackageScene(..., edit=ActorEdit)` áp delta world lên xe và người sau uốn SMPL; bỏ actor
`hidden`/`deleted`. Viewer Spark dùng cùng phép nội suy với fixtures Python/TS. API và kho phiên
bản theo CONTRACTS mục 7.2, 11.3. Gói 0.2 chưa có `boxes.json` vẫn chỉnh Gaussian actor được;
hộp chọn được suy từ Gaussian, nhãn và khoảng xuất hiện cho actor chỉ hộp có thể thiếu.

`d2s edit render RUN EDIT --out THU_MUC_MOI --start 0 --stop 3` render camera ghi sẵn qua
`PackageScene`, không nạp checkpoint, ghi MP4 và nguồn phiên bản. Cần môi trường GPU có torch,
gsplat, imageio/ffmpeg. Đây là đường riêng với video canvas realtime và `render.novel`; chưa
nhận quỹ đạo camera tuỳ ý từ viewer. Kiểm tự động dùng cảnh/encoder giả chỉ xác nhận luồng,
provenance và dọn khi lỗi; không chứng nhận chất lượng ảnh hoặc tốc độ GPU.

Chưa làm: thêm/nhân bản actor, lấp mặt chưa thấy, sửa dáng SMPL, nền/bóng theo actor, áp edit vào
USDZ cho CARLA hoặc renderer checkpoint. Không nâng mức approach lên L3 chỉ vì gói có edit.

Video L3 từ package cũ (05/12/2026): `d2s edit render` dùng metadata camera riêng, không yêu cầu
package đủ cho CARLA. Thông số render thiếu được đọc từ config/run.json gốc, camera thiếu model
hoặc hệ số méo được tra từ manifest/calibration. Video ghi `omitted`, `box_only_actors` và nguồn
khôi phục; không được coi là chứng nhận mô phỏng. Không tìm được nguồn gốc thì yêu cầu xuất lại.
