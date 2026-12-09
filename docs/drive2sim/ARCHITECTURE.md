# drive2sim: kiến trúc

Tài liệu này mô tả cách xây tool theo `SPEC.md`, ngay trên repo này. Định dạng dữ liệu và interface nằm trong `CONTRACTS.md`.

Đây là **thiết kế đích**. Mục 7 so sánh với hiện trạng của repo và đưa ra lộ trình refactor. Những gì đã kiểm tra trong mã nguồn hoặc tài liệu gốc thì ghi rõ nguồn; những gì chưa kiểm tra thì ghi là chưa kiểm tra.

Trạng thái: bản nháp, ngày 12/11/2026.

**Đọc theo thứ tự nào.** Người mới đọc mục 1 (tổng quan), rồi mục 7 (đã làm gì, còn gì, làm theo thứ tự nào), rồi mục 3.1 (code mới đặt ở đâu). Mười lăm quyết định ở mục 2 đọc khi cần biết lý do của một lựa chọn cụ thể. Mục 4–6 là chi tiết từng khối, luồng dữ liệu và interface theo mức năng lực.

## 1. Tổng quan

Repo gồm bốn tầng:

```
┌─ 1. DỮ LIỆU ──────────────────────────────────────────────────────────────────────────┐
│ ingest/<nguồn> ──► data/<scene>/ : thư mục DriveStudio + manifest.yaml + validation.json │
│ (7 dataset, CARLA, mentor, COLMAP; mỗi cảnh chạy một lần, không phụ thuộc approach)   │
└───────────────────────────────────────┬───────────────────────────────────────────────┘
┌─ 2. PIPELINE (approach = danh sách stage, có mục cấu hình và preset) ───────────────────────┐
│  prep.*  ──►  init.*  ──►  train.*  ──►  eval.standard  ──►  render.*  ──►  export.*  │
│  select       lidar        drivestudio   (một protocol      videos        ply_world   │
│  undistort    depth        external:X    cho mọi approach)                preview     │
│  masks        slam                                                                    │
│  smpl                                                                                 │
│  ── cache dùng chung giữa các approach ──┤── trong thư mục run, đánh dấu done ────────│
└───────────────────────────────────────┬───────────────────────────────────────────────┘
┌─ 3. TÁI DỰNG (DriveStudio, sau refactor) ─────────────────────────────────────────────┐
│ drive2sim/recon/: data/loaders (một loader mỗi dataset) · models/nodes · trainers · renderer 3DGS/3DGUT/3DGEER │
│ train.drivestudio nhận points_init từ ngoài; không tự khởi tạo, không tự đánh giá     │
└───────────────────────────────────────┬───────────────────────────────────────────────┘
┌─ 4. DÙNG KẾT QUẢ ─────────────────────────────────────────────────────────────────────┐
│ engine + cli (d2s) · kaggle · studio (api, frontend, viewer)                           │
│ sim: Renderer (L2) · ActorEditor (L3) · server gRPC (L4)                               │
└───────────────────────────────────────────────────────────────────────────────────────┘
   thư mục làm việc: data/ (dữ liệu chuẩn) · cache/ (kết quả stage dùng chung) · runs/ (kết quả run)
```

Nguyên tắc chung:
1. **Một dữ liệu chuẩn duy nhất.** Không approach nào đọc dữ liệu gốc.
2. **Approach là một tổ hợp stage.** Mỗi stage làm một việc, đầu vào và đầu ra có kiểu rõ ràng.
3. **Tách đúng những khâu mà các approach khác nhau:** khởi tạo, train, renderer, đánh giá, export.
4. **Chỉ thêm độ phức tạp khi có lý do:** thứ tự chạy tuyến tính, cache chỉ cho thứ dùng chung, không cơ sở dữ liệu.
5. **Các thành phần dùng kết quả** (Studio, Kaggle, server) chỉ đọc qua `run.json`, `Renderer`, `ActorEditor`; không biết bên trong approach.

Toàn bộ mã nằm trong một package `drive2sim/`. Tầng 3 là mã DriveStudio có sẵn, đã chuyển vào `drive2sim/recon/` (mục 3), và được refactor tiếp ở những chỗ ghi trong mục 7.

## 2. Quyết định thiết kế

Mỗi quyết định gồm: giải thích công cụ hoặc khái niệm, lý do, ưu điểm, nhược điểm.

| # | Quyết định |
|---|---|
| 2.1 | Xây tool ngay trong repo `drivestudio_plus`, trên branch `drive2sim`, tái cấu trúc toàn bộ thành một package |
| 2.2 | Dùng thư mục cảnh của DriveStudio (như script có sẵn ghi ra) cộng manifest làm định dạng dữ liệu chuẩn; NCore là nguồn vào và định dạng xuất |
| 2.3 | Tách ingest (chung cho mọi approach) khỏi các stage chuẩn bị riêng cho approach |
| 2.4 | Giữ loader riêng của từng dataset; gộp khi có điều kiện |
| 2.5 | Approach là danh sách stage chạy tuyến tính, có mục cấu hình, ràng buộc và preset |
| 2.6 | Lưu trạng thái bằng thư mục, không dùng cơ sở dữ liệu |
| 2.7 | Cache chỉ cho stage dùng chung (`prep.*`, `init.*`), khoá đọc được |
| 2.8 | Train trên Kaggle qua một executor riêng |
| 2.9 | Môi trường: một môi trường cho repo, môi trường riêng cho codebase ngoài |
| 2.10 | API của Studio: FastAPI và Server-Sent Events, chỉ nghe trên `127.0.0.1` |
| 2.11 | Giao diện Studio: Vite + React |
| 2.12 | Viewer 3D chính: viser + nerfview, render ở server |
| 2.13 | Chế độ xem trước không cần GPU CUDA: Spark trong trình duyệt, file PLY |
| 2.14 | Server mô phỏng theo proto `SensorsimService` của NuRec |
| 2.15 | Ba mô hình camera chuẩn: `opencv_pinhole`, `opencv_fisheye`, `ftheta`; track của approach, preset suy ra từ renderer |
| 2.16 | Chạy trên VM Google Colab qua executor thứ ba, dùng chung gói job và lệnh chạy với Kaggle |
| 2.20 | Renderer L2 của dòng DriveStudio bọc `trainer.forward(novel_view=True)`; video quỹ đạo mới là stage `render.novel`, mỗi lần render giữ trong thư mục riêng |
| 2.23 | NuRec đầy đủ chạy bằng Docker như tài liệu NVIDIA, hoặc Apptainer không cần root khi tài khoản không dùng được Docker |

### 2.1 Xây tool trong repo `drivestudio_plus`, tái cấu trúc toàn bộ thành một package

**Khái niệm.** `drivestudio_plus` ([Octoopass/drivestudio_plus](https://github.com/Octoopass/drivestudio_plus)) là fork DriveStudio của một thành viên trong nhóm. Repo gồm:
- DriveStudio ở commit `e59bda4` (MIT): OmniRe, Street Gaussians, PVG, Deformable-GS, loader của 6 dataset, script tiền xử lý, `tools/eval.py`.
- Patch 3DGEER/3DGUT của Bosch (AGPL-3.0), áp nguyên vẹn từ nhánh `gsplat-geer`, commit `f15cee2`. Patch này thêm: renderer chọn bằng `trainer.render.render_mode: default | ut | geer`, camera fisheye/F-theta gốc, rolling shutter, loader PhysicalAI (đọc NCore V4) và `tools/viewer.py` (viser 1.0.30 + nerfview 0.1.2).
- Sửa lúc chạy cho 3DGEER (`recon/utils/geer_fov.py`, `trainers/base.py` gọi trong `_init_renderer`): `get_camera_tanfov` của gsplat-geer trả cận đối xứng `W/(2fx), H/(2fy)` cho pinhole không méo, nên `computePBF` bỏ phía xa điểm chính khi điểm chính lệch tâm (KITTI-360 mất ~50 hàng trên, ~40 cột phải ở độ phân giải gốc; run #6 tuần 04). drive2sim thay hàm mà `gsplat.geer._preprocess` gọi bằng cận tới mép xa nhất `max(cx, W−cx)/fx`, `max(cy, H−cy)/fy`; không sửa submodule (repo fork không ghi được), không phải build lại.
- Phần teammate thêm: densify và prune kiểu FastGS (`docs/methods/fastgs.md`), `tools/export_ply.py`, `datasets/tools/extract_masks_hf.py`, các config `*_nocampose`.

Tool được làm trên branch `drive2sim`. Trên branch này, mã DriveStudio được **chuyển hẳn vào package `drive2sim/recon/`** (mục 3), cùng một `pyproject.toml`, thay vì để các thư mục `datasets/`, `models/`, `utils/`, `tools/` ở gốc repo. Branch `drive2sim` được dùng làm dòng chính của nhóm từ đây.

**Lý do.**
- Repo đã làm được phần lớn mức L1–L2. Làm một repo riêng bọc bên ngoài thì phải viết lại lớp dữ liệu và lớp điều phối mà DriveStudio đã có.
- L3 (chỉnh actor) và L4 (gRPC) phải chạm vào bên trong trainer và node; làm trong cùng package thì gọi trực tiếp được.
- Một package, một quy tắc đặt tên (CONTRACTS mục 10) cho toàn bộ mã thì dễ bảo trì nhất.
- Thư mục gốc tên `datasets/` trùng tên với thư viện `datasets` của Hugging Face; chuyển vào `drive2sim.recon.data` thì hết trùng.

**Ưu điểm.**
- Cài bằng `pip install -e .`; import theo đường dẫn đầy đủ `drive2sim.recon...`, không cần đặt `PYTHONPATH` khi đã cài.
- Mã mới và mã DriveStudio cùng một cấu trúc.

**Nhược điểm.**
- Không merge trực tiếp được với `main` cũ: mọi file đã đổi chỗ. Thay đổi teammate làm trên `main` sau thời điểm tách phải chuyển tay sang branch `drive2sim`.
- Các run cũ lưu `config.yaml` với chuỗi import cũ (`models.nodes.RigidNodes`, `datasets.<dataset>...`) không nạp lại được bằng mã mới nếu không đổi chuỗi.
- Phải chứng minh hành vi không đổi sau khi di chuyển: train lại cùng cảnh trên Kaggle và so PSNR (mục 10).
- Nhánh `main` có code AGPL-3.0, nên toàn bộ package cũng phân phối theo AGPL.

### 2.2 Thư mục cảnh của DriveStudio làm định dạng dữ liệu chuẩn

**Khái niệm.** Script tiền xử lý của DriveStudio (`drive2sim/recon/preprocess/<dataset>/`) chuyển dữ liệu gốc của một dataset thành một thư mục cảnh: ảnh theo khung và camera, intrinsics, pose, LiDAR, box (`instances/`). Loader của dataset đó (`drive2sim/recon/data/loaders/<dataset>.py`) đọc thư mục này khi train. *Định dạng chuẩn* của tool là đúng thư mục đó, **giữ nguyên như script ghi ra**, cộng `manifest.yaml`, split và báo cáo kiểm tra (CONTRACTS mục 2.1).

Cách lưu pose khác nhau giữa các dataset (đã kiểm trong các loader) và được giữ nguyên, vì mỗi dataset đọc bằng loader riêng:

| Dataset | Pose |
|---|---|
| Waymo, Argoverse, KITTI, nuPlan, KITTI-360 | `ego_pose/<khung>.txt` cùng extrinsics cố định `extrinsics/<camera>.txt` (KITTI, KITTI-360: ego trùng hệ LiDAR Velodyne) |
| PandaSet | `ego_pose/` cùng extrinsics theo từng khung `extrinsics/<khung>_<camera>.txt` |
| nuScenes | không có `ego_pose/`; extrinsics theo từng khung và `lidar_pose/` |

Các khác biệt khác: gốc toạ độ (nuScenes lấy camera trước ở khung đầu, các dataset khác lấy xe ở khung đầu), trục camera (Waymo lưu theo trục riêng). Loader của từng dataset đã xử lý các khác biệt này.

**Lý do.**
- Script và loader cho 7 dataset đã có và đang được teammate dùng để train; tool chỉ thêm `manifest.yaml` là dùng được, không sửa mã tái dựng.
- Dữ liệu chỉ chuyển một lần, chạy bằng Python thường; không cần Bazel, token GitHub hay GPU để chuyển dữ liệu (xem phương án NCore bên dưới).
- Không đổi hành vi đọc dữ liệu nên không phải kiểm tra hồi quy cho tầng dữ liệu.

**Ưu điểm.**
- Ít việc và ít rủi ro nhất để tool chạy trọn đường.
- Dễ xem bằng mắt: ảnh, file `.txt`, `.json`.
- Không lưu hai bản dữ liệu.

**Nhược điểm.**
- Không có một quy ước duy nhất trong dữ liệu chuẩn; muốn biết pose lưu thế nào phải xem dataset gốc (bảng trên).
- Định dạng do DriveStudio quyết định, không phải chuẩn bên ngoài; muốn so với NuRec phải thêm bước xuất sang NCore.
- Track fisheye cần F-theta và rolling shutter: chỉ đường PhysicalAI có sẵn, phải mở rộng khi làm CARLA.

**Phương án đã cân nhắc: NCore V4 làm định dạng chuẩn** (thiết kế trước ngày 12/11/2026). NCore là định dạng dữ liệu cảm biến của NVIDIA (Apache-2.0); NuRec đọc thẳng nó; có đủ ba mô hình camera và rolling shutter. Không chọn vì, theo tài liệu chính thức trong repo NCore (`skills/ncore-data-conversion/SKILL.md`, tag `v19.9.0`):
- Converter và công cụ kiểm tra là Bazel target, *"Bazel... Not optional"*; gói `nvidia-ncore` trên PyPI chỉ có thư viện. Lần build đầu cần GitHub token quyền `read:packages`. Converter PAI cần GPU NVIDIA để khởi động.
- 6 converter có sẵn dài 600–1100 dòng mỗi cái; dataset khác phải chép converter gần nhất rồi sửa (*"There is no scaffold or template"*).
- Trainer DriveStudio không đọc NCore, nên vẫn phải chuyển tiếp NCore sang thư mục DriveStudio: chuyển hai lần, tốn ổ đĩa gấp đôi.

NCore vẫn dùng ở hai chỗ: là **một nguồn vào** (PhysicalAI, CARLA ghi NCore), đi qua đường PhysicalAI có sẵn (`drive2sim/recon/preprocess/physicalai/process.py`); và là **định dạng xuất** khi làm approach NuRec hoặc mức L4 (`export.ncore`, làm khi cần). Submodule `third_party/ncore` giữ ở tag `v19.9.0` cho hai việc này.

### 2.3 Tách ingest khỏi các stage chuẩn bị riêng

**Khái niệm.**
- *Ingest*: chuyển nguồn sang dữ liệu chuẩn, giữ mọi camera, LiDAR, box và pose mà script tiền xử lý của dataset giữ lại (không lọc theo approach); ghi manifest và báo cáo kiểm tra. Không phụ thuộc approach; mỗi cảnh chạy một lần.
- *Stage chuẩn bị* (`prep.*`, `init.*`): chạy trong pipeline của approach; lấy bớt (camera, đoạn khung, độ phân giải, khử méo), sinh thêm (mask, SMPL, depth prior, điểm khởi tạo) và đổi dạng sang thứ codebase đọc được.

**Lý do.**
- Mọi approach bắt đầu từ cùng một dữ liệu, nên so sánh công bằng.
- Thử approach thứ hai trên cùng cảnh không phải ingest lại.
- Có manifest sau ingest thì mới khoá đúng approach, mục cấu hình không chạy được.

**Ưu điểm.** Kết quả của stage chuẩn bị được cache và dùng chung (mục 2.7).

**Nhược điểm.** Dữ liệu chuẩn giữ đủ mọi thứ nên tốn ổ đĩa hơn bản đã lọc cho một approach.

**Bổ sung luồng nhập nguồn (27/11/2026).** CLI và Studio dùng chung `converter_options`
trong `ingest/dispatch.py` để truyền calib, camera và khoảng khung cho converter hiện có.
`ingest/detect.py` đọc độ phủ ảnh PHENIKAA từ đĩa; `ingest/validate.py` đưa lý do bỏ camera
vào báo cáo kiểm tra. Bản cài Studio có extra `ingest` để nhập PHENIKAA không cần PyTorch.
Ưu điểm: hai giao diện dùng cùng cách dựng tuỳ chọn và người dùng biết camera nào bị bỏ.
Nhược điểm: cài thêm NumPy, OpenCV headless, SciPy và laspy; xem nguồn phải kiểm tra file ảnh
theo từng mốc. Không thay loader, định dạng cảnh hay cách chọn camera mặc định của converter.

### 2.4 Giữ loader riêng của từng dataset; gộp khi có điều kiện

**Khái niệm.** DriveStudio có 7 loader (`drive2sim/recon/data/loaders/<dataset>.py`, 460–720 dòng mỗi file, tổng 3678 dòng) với cùng bộ hàm (`load_calibrations`, `load_cameras`, `load_objects`, `load_lidar`). Đo bằng `diff` so với loader Argoverse: nuPlan khác 92 dòng, KITTI 119, PandaSet 168, nuScenes 248, Waymo 379 (có thêm rolling shutter của patch Bosch), PhysicalAI 671; hàm `load_objects` của 5 trên 6 loader chỉ khác 4 dòng. Phần lớn là mã chép lại.

**Quyết định.** Giữ loader riêng cho bảy dataset DriveStudio; KITTI-360 và PHENIKAA dùng chung loader theo phần bên dưới. Nguồn mới ưu tiên dùng loader hiện có: converter của nguồn đó ghi theo đúng khung thư mục của một dataset có sẵn (ví dụ khung Argoverse: `ego_pose/` theo khung, extrinsics cố định, trục OpenCV) rồi dùng loader của dataset đó.

**Lý do.**
- Tool chạy trọn đường với loader có sẵn; gộp không thêm tính năng nào bây giờ.
- Teammate vẫn sửa loader trên `main`, và thay đổi đó được chuyển tay sang `drive2sim` (mục 7.3). Chuyển một sửa đổi vào file cùng tên dễ hơn nhiều so với vào một loader đã gộp.
- Mask và SMPL do stage `prep.*` sinh ra trong `cache/` không buộc phải sửa loader: stage dựng một thư mục cảnh ảo bằng symlink, gồm thư mục cảnh và mask, SMPL từ cache, rồi DriveStudio đọc như một thư mục cảnh bình thường (mục 4.3).

**Gộp KITTI-360 và PHENIKAA (26/11/2026).** Hai converter ghi cùng khung KITTI, khác tên camera, độ phân giải, mô hình ống kính và đuôi ảnh. Cả hai dùng `standard.py` với `StandardPixelSource`, `StandardCameraData`, kế thừa loader KITTI. Thông số camera lấy từ manifest; đuôi `.jpg`, `.png`, `.jpeg` dò ở khung đầu mỗi camera và dùng cho toàn bộ camera đó. Mask thân xe lấy theo tên camera trong manifest, ưu tiên mask của cảnh. Danh sách camera dùng cho SMPL lấy từ manifest. LiDAR và box dùng lại loader KITTI. Converter của hai dataset vẫn đọc nguồn riêng.

- Lý do: hai nguồn đã cùng quy ước pose và LiDAR, nên dùng chung giúp tránh sửa lặp khi thêm camera hoặc mask.
- Ưu điểm: giảm một loader, giữ luồng đọc pinhole và fisheye hiện có; config run cũ được `recon/utils/misc.py: import_str` đổi từ hai tên `KITTI360PixelSource`, `PhenikaaPixelSource` sang lớp chung.
- Nhược điểm: loader phụ thuộc manifest và khung KITTI; một camera phải dùng cùng đuôi ảnh trong đoạn được nạp. NuScenes và các dataset DriveStudio khác vẫn dùng loader riêng. Chuẩn hoá pose theo từng ảnh, rolling shutter và các dạng LiDAR khác nằm ngoài đợt gộp này.
- Kiểm chứng: test hồi quy dựng nguồn ảnh qua `DrivingDataset.build_data_source` bằng cả tên lớp hiện tại và tên cũ. Kiểm tra local: 29 test loader trên CPU trong môi trường `drive2sim`, 38 test contracts và stage train đạt; chưa chạy train GPU cho đợt gộp này.

**Mở rộng Unified Data Layer cho cảnh chuẩn (`custom`, số camera bất kỳ, đủ 3 mô hình ống kính — 01/12/2026).**
- Thêm `drive2sim/configs/datasets/standard.yaml` (`StandardPixelSource` + `KITTILiDARSource`) và mở `dataset: custom` cho `train.drivestudio`, `prep.observations`, `prep.smpl` (`smpl/run.py --dataset standard --cameras ...`), `lidar_overlay` và `scene_rig`.
- `dataset_config_for()` vẫn ưu tiên giữ nguyên `<thư mục>/<k>cams.yaml` đã có (tương thích ngược 100% với run và cache key cũ), nhưng không còn báo lỗi khi chọn số camera lẻ: cảnh chuẩn fallback sang `standard.yaml`, dataset DriveStudio cũ fallback sang config lớn nhất cùng thư mục để giữ đúng loader riêng; `build_command()` tự đồng bộ `downscale_when_loading` khi số camera khác độ dài config nền.
- `StandardPixelSource` (`standard.py`) hỗ trợ đủ `opencv_pinhole`, `ideal_pinhole` (4 hoặc 9 số), `opencv_fisheye` (8 số) và `ftheta` (`intrinsics/<idx>.json`, global shutter); `ingest/validate.py` kiểm tra file JSON F-theta; ngăn kéo nạp cảnh của Studio có ghi chú hướng dẫn nạp cảnh `custom`.
- Chủ động hoãn theo KISS: (1) rolling shutter trên `StandardPixelSource` (chưa có dataset chuẩn cần ngoài PhysicalAI đã có loader riêng); (2) chuyển `prep.ncore` + nhánh Instant NuRec sang `canonical_to_ncore` (cần mở rộng vai trò ngữ nghĩa camera và kiểm chứng thật trên môi trường `nvidia-ncore` có GPU).
- Chưa chạy train GPU thật cho nhánh `ftheta` của `StandardPixelSource`; đã kiểm bằng unit test CPU/GPU và kiểm tra hồi quy.

**Khi nào gộp.** Khi có một trong các điều kiện: thêm một nguồn không ghi được theo khung của dataset nào có sẵn; một sửa đổi phải lặp lại ở từ ba loader trở lên; teammate không còn sửa loader trên `main`.

**Cách gộp khi tới lúc.** Một loader chung từ mã có sẵn, cộng một bảng quy ước nhỏ cho từng dataset (cách lưu pose, gốc toạ độ, trục camera, hệ số méo, danh sách camera); dữ liệu trên đĩa và script tiền xử lý giữ nguyên; PhysicalAI giữ loader riêng vì khác quá nhiều. Kiểm tra bằng cách cho loader cũ và loader chung đọc cùng một cảnh giả theo khung của từng dataset rồi so từng giá trị (pose, intrinsics, đường dẫn ảnh, box); cần môi trường test có PyTorch bản CPU. Loader cũ chỉ xoá khi phép so khớp hoàn toàn.

### 2.5 Approach là danh sách stage, có mục cấu hình, ràng buộc và preset

**Thuật ngữ (28/11/2026).** Với người dùng, *hướng tiếp cận* là `kind` (`per_scene`, `feed_forward`, `hybrid`, `slam`) và *phương pháp* là một thuật toán cụ thể (OmniRe, PVG, Instant NuRec...). File và định danh trong code giữ tên `approach` (một file approach là một **phương pháp**), vì đổi tên sẽ phá `run.json` cũ, API, gói job Kaggle, Colab và test mà không thêm gì cho người dùng; Studio và phần chữ của CLI hiển thị "phương pháp" và "hướng tiếp cận" (SPEC mục 3).

**Khái niệm.**
- *Stage* là một lớp Python đăng ký theo tên (ví dụ `init.depth`), khai báo phiên bản, tham số, kiểu artifact vào và ra, có dùng LiDAR không, có được cache không (CONTRACTS mục 5.1).
- *Approach* là file `drive2sim/approaches/<id>.yaml` gồm: danh sách stage chạy lần lượt; *mục cấu hình* (`options`) cho những khâu thay thế được cho nhau; *ràng buộc* (`constraints`) giữa các mục cấu hình; *preset* là tổ hợp cấu hình đặt sẵn; cùng track, mức năng lực, điều kiện dữ liệu (CONTRACTS mục 4) và loại phương pháp `kind` (`per_scene`, `feed_forward`, `hybrid`, `slam`; chỉ để trang Chạy mới chia nhóm approach, engine không đọc).
- *Tuyến tính*: các stage chạy đúng thứ tự trong file, mỗi lần một stage. Một stage dùng được kết quả của bất kỳ stage nào đứng trước. Không có điều kiện, nhánh song song hay vòng lặp lúc đang chạy.
- *Mục cấu hình* được quyết định **trước khi chạy** (người dùng chọn trên Studio hoặc CLI, hoặc engine tự chọn theo manifest với giá trị `auto`). Sau khi thay mục cấu hình bằng lựa chọn cụ thể, danh sách stage là cố định.

**Lý do.**
- Các approach của dự án khác nhau đúng ở từng khâu: khởi tạo (LiDAR, depth, SLAM), renderer (3DGS, 3DGUT, 3DGEER), luật densify (mặc định, FastGS), CamPose, có bước feed-forward hay không. Stage biến mỗi khâu thành một mảnh thay được.
- Mục cấu hình tránh nhân file: 2 cách khởi tạo × 3 renderer × FastGS bật/tắt là 12 tổ hợp nhưng vẫn là một approach. Thí nghiệm "chỉ đổi một khâu rồi so" là đổi một mục cấu hình.
- Mọi nhu cầu hiện có đều làm được mà không cần rẽ nhánh: điều kiện chuyển thành mục cấu hình `auto` hoặc khoá theo manifest; so sánh song song chuyển thành nhiều run dùng chung cache; vòng lặp đặt trong một stage.

**Quy tắc dùng mục cấu hình.**
1. Mục cấu hình chỉ dành cho khâu thay thế được cho nhau: khởi tạo, renderer, luật densify, CamPose, độ phân giải. Method khác nhau (OmniRe so với Street GS) hoặc codebase khác nhau là approach riêng.
2. Tổ hợp không hợp lệ phải khai báo trong `constraints`, kèm lý do; Studio và CLI khoá tổ hợp đó.

**Ưu điểm.**
- Thay một khâu không đụng khâu khác; mỗi stage test riêng được.
- Thêm approach mới chủ yếu là ghép stage có sẵn; thêm một lựa chọn mới (ví dụ `init.slam`) là thêm một giá trị vào mục cấu hình.
- Studio so sánh được theo từng mục cấu hình, vì `run.json` ghi lại lựa chọn.

**Nhược điểm.**
- Phải viết engine nhỏ (registry, thay mục cấu hình, kiểm tra ràng buộc, chạy tuần tự, đánh dấu done).
- Phải tách khởi tạo và đánh giá ra khỏi `drive2sim/recon/tools/train.py` và trainer của DriveStudio (mục 7.2).
- File approach có mục cấu hình khó đọc hơn một file cố định: phải nhìn cả mục cấu hình, giá trị mặc định và preset.
- Nếu sau này cần rẽ nhánh lúc đang chạy thì phải nâng engine lên kiểu đồ thị; các stage đã viết vẫn dùng lại được vì chỉ khai báo đầu vào và đầu ra.

### 2.6 Lưu trạng thái bằng thư mục, không dùng cơ sở dữ liệu

**Khái niệm.** Mọi thứ tool cần nhớ là file trong `data/`, `cache/`, `runs/`. Không có SQLite, PostgreSQL hay dịch vụ chạy nền.

**Lý do.** Tool chạy cho một người trên một máy (SPEC mục 2). Kết quả từ Kaggle về dạng file, ghép thẳng vào thư mục là xong.

**Ưu điểm.** Mang cả thư mục sang máy khác là dùng được; dễ gỡ lỗi; không có dịch vụ phải giữ cho chạy.

**Nhược điểm.**
- Không có khoá ghi giữa nhiều tiến trình; tool phải tự tránh bằng file khoá và thư mục `.partial`.
- Liệt kê hàng nghìn run phải quét thư mục.

**Lỗi SMPL trong viewer (17/11/2026).** Camera trùng điểm tạm tại gốc của người vắng mặt làm hướng nhìn bằng 0. Chuẩn hoá rồi tính SH tạo NaN, dù opacity của người đó là 0; lỗi đã tái hiện trên cả run gốc và gói bàn giao. `SMPLNodes.get_gaussians` dùng hướng đơn vị dự phòng khi norm ≤ 1e-8; các hướng còn lại giữ nguyên. Chỉ chặn mẫu số không đủ vì kernel SH CUDA tự chuẩn hoá lại. Không bỏ Gaussian hay sửa checkpoint. Thêm một phép chọn trên tensor SMPL; frame bình thường so trước/sau có max pixel delta 0. Chưa đo lại thời gian train đầy đủ.

### 2.7 Cache chỉ cho stage dùng chung, khoá đọc được

**Bàn giao workdir (17/11/2026).** `engine/pack.py` kiểm kê run, scene và cache theo `RunRecord`; `cli/pack.py` cung cấp `d2s pack`. Tar không nén giữ đủ checkpoint và các đường dẫn workdir, kèm README và kiểm kê SHA-256. Loại các view bằng symlink mà train/viewer tự dựng lại, chuyển symlink còn lại thành tương đối và từ chối đích ngoài tập đã chọn. Cách này giữ khả năng mở lại trên máy khác, tránh nhân bản dữ liệu qua view. Đổi lại tar lớn hơn gói chỉ xem; `--dry-run` báo dung lượng và kiểm tra chỗ trống trước khi ghi. Không sửa dữ liệu nguồn, không tự dọn đĩa.

**SMPL theo split.** `core/instances.py` đọc lớp box người và các đoạn frame vào manifest `1.2`; scene cũ được bổ sung trong bộ nhớ nếu có `instances/` local. `unavailable_reason` nhận split, `resolve` cho phép lựa chọn `none`, train không nhận SMPL thì tắt loader tương ứng. Ưu điểm là bỏ bước dựng người tốn GPU khi không cần; nhược điểm là phụ thuộc nhãn box. Nhãn thiếu/hỏng giữ trạng thái chưa biết, nên không tự bỏ SMPL. Test phải kiểm cả nhánh không biết và ranh giới frame.

**Khái niệm.**
- Stage được đánh dấu `cacheable` (các stage `prep.*` và `init.*`) ghi kết quả vào `cache/<scene_id>/<stage_id>@<version>-<hash8>/` (CONTRACTS mục 5.2). Phần băm là 8 ký tự đầu của sha256 trên tham số đã chuẩn hoá cùng khoá của các artifact đầu vào; không băm nội dung dữ liệu.
- Các stage còn lại (`train.*`, `eval.*`, `render.*`, `export.*`) ghi vào `d2s/stages/<stage_id>/` trong thư mục run, có file `done` khi xong. Train chạy tiếp bằng checkpoint đầy đủ (model và trạng thái optimizer).

**Lý do.**
- Mask, SMPL, depth, điểm khởi tạo của một cảnh dùng chung được giữa mọi approach, và thường tốn thời gian sinh.
- Kết quả train không bao giờ dùng chung giữa các approach, nên cache cho train là thừa.
- Dữ liệu chuẩn sau ingest không đổi nữa; `scene_id` cùng phiên bản converter trong manifest là đủ để nhận diện cảnh. Băm vài GB dữ liệu mỗi lần chạy là tốn mà không thêm an toàn.

**Ưu điểm.**
- Dùng chung giữa các approach; chạy tiếp được khi phiên Kaggle bị ngắt.
- Tên thư mục đọc được, dễ gỡ lỗi và dễ xoá tay.

**Nhược điểm.**
- Sửa code của một stage cacheable mà quên tăng `version` thì cache cũ vẫn được dùng. Số stage phải để ý ít (khoảng 5–6), nhưng vẫn cần kỷ luật.
- Nếu dữ liệu chuẩn của một cảnh bị ingest lại với cùng `scene_id` và cùng phiên bản converter, cache cũ không tự mất hiệu lực; khi ingest lại phải đổi `scene_id` hoặc dọn cache của cảnh đó.
- `cache/` lớn dần; dùng `d2s cache gc`.

**Cache depth theo split (05/12/2026).** `init.depth` chỉ dựng điểm từ `split.train`, nên bật
`split_content_key` để dùng cơ chế băm nội dung split sẵn có của engine. Xoá run rồi xoá và
tạo lại split cùng tên không xoá cache; chỉ dùng tên sẽ lấy nhầm hình học cũ. Cách này tránh
rò rỉ ảnh test và không cần băm RGB. Đổi lại run mới phải tính lại depth một lần thay vì dùng
cache theo tên trước đây; cache cũ và kết quả run đã hoàn thành vẫn được giữ nguyên.

**Worker depth trên cloud (05/12/2026).** Notebook Kaggle và script job Colab đọc stage trong
gói job, chỉ chạy `envs/install_depth.sh` khi có `init.depth`. Môi trường chính không đổi
phiên bản transformers; Colab giữ venv depth trong phiên và cài lại khi script đổi hoặc venv
thiếu. Ưu điểm là máy sạch có worker đúng thiết kế; nhược điểm là lần đầu tốn thêm mạng,
dung lượng và thời gian cài. Đã kiểm nhánh điều kiện bằng installer giả; chưa nghiệm thu cài
và suy model trên VM cloud sạch.

### 2.8 Train trên Kaggle qua một executor riêng

**Khái niệm.** Kaggle cho chạy notebook trên GPU miễn phí, giới hạn thời gian mỗi phiên và quota theo tuần. Kaggle API cho phép upload dữ liệu, đẩy notebook, hỏi trạng thái và tải kết quả.

**Lý do.** Máy phát triển thường không có GPU đủ VRAM để train (các run trong `docs/drivestudio.md` mục "Results so far" dùng 7–15 GB VRAM). Kaggle T4 16 GB miễn phí là nơi các run hiện có đã chạy.

**Ưu điểm.** Không tốn tiền GPU; cùng lệnh `d2s run start`, chỉ đổi `--executor`.

**Nhược điểm.**
- Phiên bị ngắt sau một thời gian, nên phải lưu checkpoint đầy đủ và chạy tiếp được. Chạy tiếp đã sửa trong code, chưa chạy thử (mục 7.2).
- Upload cảnh lớn lâu. Với dữ liệu gốc lớn, `d2s kaggle ingest` ingest ngay trên Kaggle từ dataset hoặc output notebook chứa dữ liệu gốc, máy chỉ giữ file nhỏ: `manifest.yaml`, báo cáo, pose, calib (CONTRACTS mục 9.4); đổi lại, cảnh đó chỉ train được trên Kaggle, nhưng xem model trên máy được.
- Không xem viewer được trong lúc train.

**Mask thân xe KITTI-360 (17/11/2026).** Dùng hai PNG nhị phân cố định `assets/ego_masks/kitti360/image_02.png`, `image_03.png`, đọc qua `paths.EGO_MASKS_DIR` trong loader KITTI-360. Chọn theo `manifest.cameras[].camera_id`, vì ingest một phần camera đánh lại chỉ số. Nội suy nearest, rồi ghép với mask tia ngoài 1,45 rad. Loss ảnh/depth, FastGS và đánh giá dùng vùng này; chiếu LiDAR cũng bỏ vùng thân xe trước khi lấy màu khởi tạo.

**Lý do và đánh đổi.** Phần cứng gắn trên xe cố định trong ảnh, còn mặt đường, bóng xe và vệt sáng thay đổi theo cảnh. Asset được vẽ theo biên phần cứng và kiểm trên nhiều khung thật, tránh nhận nhầm vệt sáng như cách tìm cạnh đứng yên. Chi phí là hai ảnh mask nhỏ và một phép ghép mask; biên chỉ gần đúng và cần kiểm lại nếu ảnh bị crop, xoay hay rig thay đổi. Chưa xác nhận trên các chuỗi KITTI-360 khác. Không thêm stage hay option; hành vi dataset được dùng chung bởi OmniRe và Street GS. Không thay protocol SSIM/LPIPS: chúng vẫn dùng ảnh tô đen vùng bỏ qua (`docs/datasets/kitti360.md`).

Approach trainer tĩnh riêng đã được gỡ. Run cũ và metric của nó vẫn giữ trên đĩa; code đọc kết quả theo định dạng chung vẫn được giữ, nhưng stage đã gỡ không thể chạy tiếp. Renderer 3DGUT và thư viện gsplat-geer vẫn là thành phần của trainer chung. Hồi quy train KITTI-360 chờ người dùng review code trước.

**Gói output Kaggle (21/11/2026).** Ô cuối notebook gọi `kaggle/packing.py`: gói
`runs/` thành `d2s-pack/runs.tar`, mỗi mục cache thành một tar riêng, bỏ cache `.partial`.
`pull_run` tải gói trước, bỏ gói cache đã có trên máy, bung rồi dùng `remote.merge_output`
như cũ. Khi gói lỗi, xoá toàn bộ gói đã tạo; không có gói thì tải file rời để tương thích
notebook cũ. Không thêm lệnh CLI công khai hay đổi định dạng run, cache.

**Lý do và ưu điểm.** Log tải run `82bc` ghi nhận 11.570 file mask (51 MB) mất 2 giờ 15 phút
vì Kaggle CLI tải từng file. Gói tar giảm số lượt tải xuống còn vài file. Giữ file rời để
notebook sau vẫn đọc trực tiếp output làm input; tách tar theo mục cache để bỏ qua cache đã có.

**Nhược điểm và phương án khác.** Giữ cả tar và file rời làm output chiếm thêm dung lượng gần
bằng tổng run và cache, đồng thời cần chỗ cho tar và dữ liệu đã bung trên máy. Đây là chi phí
của cách gói đã được người dùng cho phép trong phiên Claude; không đổi gì thì tiếp tục tải
hàng nghìn file nhỏ. Tar không nén tránh thêm thời gian nén checkpoint và ảnh. Chưa chạy bước
gói trên notebook Kaggle thật; test local kiểm đường tải gói, tải file rời và dọn gói khi lỗi.

**Log notebook (01/12/2026).** Các ô Bash của notebook train gọi hàm Python dùng
`Popen`, đọc và in từng dòng stdout/stderr ngay khi có. Image Kaggle đã kiểm trên CPU
dùng IPython 7.34.0: `%%bash` gọi `communicate()` rồi mới in toàn bộ đầu ra; phép thử
hai dòng cách nhau 6 giây xác nhận cả hai chỉ xuất hiện ở cuối ô. Cách mới cho phép xem
tiến độ mà không giữ toàn bộ log của một lần train trong RAM của Jupyter. Lệnh Bash,
mã thoát, gói job và quy tắc giữ output khi run lỗi vẫn như cũ; stdout/stderr của Bash
được ghép thành một luồng theo thứ tự nhận. Không nâng IPython của image để tránh đổi
môi trường Jupyter do Kaggle quản lý. Phép thử lại trên Kaggle CPU với hàm mới nhận hai dòng
log cách nhau đúng 6 giây. Chưa xác nhận hồi quy train GPU với cách ghi log mới.

### 2.9 Môi trường

**Kiểm chứng khi bàn giao (06/12/2026).** Danh mục `engine/libraries.py` dùng import thực trong
worker Python có timeout, cache 120 giây; refresh chủ động và sau cài xoá cache. Bộ cài xác nhận
lại mục đã cài trước khi báo thành công. Giữ `ok/partial/missing` và không thêm engine cài mới.
Lý do: tìm thấy module hoặc exit code 0 chưa bảo đảm sử dụng được. Ưu điểm: tránh báo sẵn sàng
sai; chi phí: lần quét mới chậm hơn do import, không nạp model vào tiến trình Studio.
Mục có bộ cài sẵn (MCGS, SAM2) dùng lại script; SLAM/autolabel/SMPL nêu rõ phần cài tay.
Chưa nghiệm thu cài toàn bộ trên máy GPU sạch; test giả lập không thay cho nghiệm thu này.


**Bộ nhớ mask trong loader (01/12/2026).** `CameraData` giữ mask bầu trời, vật động,
người và xe bằng boolean; `get_image` đổi từng khung về float32 trước khi nội suy và
trả cho trainer. Không đổi PNG, phép lấy vùng dương, resize, calib hay loss. Với PHENIKAA
COMPLEX URBAN, 6 camera × 200 khung × 960×768 pixel, bốn tensor float32 chiếm 13,18 GiB;
boolean dùng 3,30 GiB, giảm 9,89 GiB theo kích thước tensor. Log Kaggle run `1f43` ghi
49.360.636 tia LiDAR và tiến trình bị tín hiệu 9 lúc chiếu LiDAR sang camera thứ năm;
chưa có số đo OOM của lần đó nên chưa khẳng định nguyên nhân chỉ từ mã thoát.

**Lý do, ưu và nhược điểm.** Mask nhị phân chỉ chứa 0/1, nên boolean giữ đúng giá trị
và giảm 75% bộ nhớ của mask. Đổi kiểu riêng từng khung thêm một phép sao chép nhỏ;
chưa đo ảnh hưởng tới thời gian train. Giữ float32 cho toàn cảnh tốn thêm gần 10 GiB
ở cấu hình này; giảm camera hoặc độ phân giải làm đổi thí nghiệm nên không chọn.
Test CPU/CUDA so sánh từng mask trả ra với bản lưu float32 ở nhiều hệ số resize;
hồi quy train đầy đủ trên Kaggle còn chờ chạy lại.

**Gom màu LiDAR khi khởi tạo vật (01/12/2026).** `get_init_objects` lọc bảng màu
toàn cảnh theo khung một lần khi gặp vật đầu tiên, rồi lấy màu theo box của từng vật.
Trước đó phép lọc cùng một khung được lặp cho mọi vật. Không đổi điểm, màu, thứ tự hay
phép lấy mẫu ngẫu nhiên; khung không có vật phù hợp vẫn không đọc màu. Thêm một tensor
màu của khung hiện tại, được giải phóng khi sang khung kế tiếp. Phép đo CPU 2 luồng,
2 triệu điểm và 32 vật, trung vị 5 lần: riêng phép lấy màu giảm từ 61,3 ms còn 3,34 ms;
đây không phải số đo tăng tốc toàn bộ khởi tạo hoặc train. Test kiểm cả trường hợp lấy
mẫu giới hạn số điểm và khung không có vật; hồi quy GPU toàn cảnh còn chờ lượt mới.

**Bổ sung kiểm tra local 30/11/2026 — context NuRec.** `train.nurec` 0.3.0 ghi whitelist
timestamp theo `split.train` vào `context_frames.json`. Wrapper `external/nurec/tools/nurec_predict.py`
lọc tập timestamp đầu vào của hai sampler trong revision đã chốt, rồi ánh xạ chỉ số được chọn
về clip gốc. Clip NCore đầy đủ vẫn dùng cho đánh giá; không sao chép ảnh hoặc đổi pose, thời gian.
Lý do: chỉ bỏ camera dành riêng cho test chưa ngăn ảnh test theo thời gian lọt vào context.
Ưu điểm là loại rò rỉ mà không nhân đôi dữ liệu; nhược điểm là wrapper phụ thuộc interface
sampler của revision đã chốt, nên cần kiểm lại khi nâng NuRec. Đã kiểm hai sampler bằng CPU
và test hồi quy; chưa chạy suy luận NuRec đầy đủ vì laptop không có môi trường, trọng số và
VRAM phù hợp. Các số cũ vẫn mang giới hạn đầu vào cũ.

**Khái niệm.** Một conda env hoặc venv chứa đúng phiên bản Python, PyTorch, CUDA và thư viện.

**Quyết định.**
- Mọi approach dòng DriveStudio dùng chung một môi trường của repo, với gsplat-geer. gsplat-geer có đủ ba renderer.
- Codebase ngoài (NuRec, feed-forward...) chạy trong môi trường riêng, gọi qua tiến trình con: tool chạy `d2s-worker` trong môi trường đó, đưa vào file job JSON, đọc lại file kết quả JSON, nhận tiến độ qua stdout (CONTRACTS mục 9).
- Tiến trình Studio không nạp model. Render cho viewer và server chạy trong một tiến trình worker riêng, giữ sống suốt phiên.
- Mỗi môi trường mô tả bằng một file trong `envs/`: `main.yml` cho môi trường chính, `<codebase>.yml` cho codebase ngoài. Môi trường chính đã có: `envs/main.yml` chỉ dựng Python 3.10 bằng conda, còn mọi gói Python cài bằng `envs/install_main.sh` (PyTorch 2.4.1 + CUDA 12.1, `requirements.txt`, gsplat-geer (bản fork, submodule), nvdiffrast, fused-ssim, pytorch3d, smplx, tool; bước 8: 4D-Humans `hmr2`, PHALP, detectron2, neural_renderer cho `prep.smpl`, chốt commit). Python chưa có pip (venv tạo bằng `uv venv`) thì script dựng pip bằng `ensurepip` trước. Gói build từ mã nguồn ghi log đủ ra file và in phần cuối khi lỗi. Có `D2S_WHEEL_SOURCES` thì gói build từ mã nguồn tìm wheel đã build cùng khoá (gói, PyTorch, kiến trúc GPU, Python) để cài thẳng, có `D2S_WHEEL_CACHE` thì lưu wheel lại; notebook Kaggle lấy wheel từ output notebook trước của cùng tài khoản (CONTRACTS mục 9.2). Notebook Kaggle và Colab chạy đúng script đó trong một venv Python 3.10 tạo bằng `uv` (Python của Kaggle là 3.13 từ 11/2026, không có torch 2.4.1), nên máy cá nhân, Kaggle và Colab cùng phiên bản. Build CUDA cần `nvcc` cùng major với torch (12.x); image Kaggle chỉ có 13.0, nên khi khác major script cài CUDA 12.8 riêng bằng `envs/install_cuda.sh` (conda có sẵn, không có thì micromamba). Phiên bản chốt trong script khớp `EXPECTED` của `drive2sim/engine/environment.py` (có test kiểm); Studio và `d2s approach check` dùng nó để báo môi trường máy này đúng, khác phiên bản (vẫn chạy, kết quả có thể lệch) hay thiếu. Khi thiếu, Studio có nút cài trên máy này (`drive2sim/engine/env_install.py`, route `/api/environment/install`): chạy đúng script đó bằng Python đang chạy Studio, hiện bước đang chạy, log, cho dừng và cài tiếp từ bước lỗi; từ chối khi không có GPU NVIDIA hoặc Python khác 3.10 (tạo conda env bằng `envs/main.yml` vẫn là việc của người dùng).


**Lý do.** Các codebase thường không cài chung được. Ví dụ đã kiểm: DriveStudio gốc cài `gsplat` 1.3.0 với `torch==2.0.0+cu117`; gsplat-geer cũng tên `gsplat` nhưng bản 1.5.3, và README của nó (`app/README.md`) ghi đã chạy với CUDA 12.1 và PyTorch 2.4.1. Hai bản cùng tên không nằm chung một môi trường được.

**Ưu điểm.** Codebase ngoài không làm hỏng môi trường chính; worker lỗi thì Studio vẫn chạy.

**Nhược điểm.**
- Mỗi môi trường tốn vài GB ổ đĩa.
- Đã chọn PyTorch 2.4.1 + CUDA 12.1 theo gsplat-geer; chưa xác nhận bằng một run thật trên Kaggle (mục 8 câu 1). Notebook Kaggle build gsplat-geer, nvdiffrast, pytorch3d mỗi phiên, tốn vài chục phút GPU; lưu sẵn bản đã build là việc sau.

### 2.10 API của Studio: FastAPI và Server-Sent Events, chỉ nghe trên `127.0.0.1`

**Khái niệm.** FastAPI là framework Python để viết HTTP API. Server-Sent Events (SSE) là cách server đẩy liên tục dữ liệu xuống trình duyệt qua một kết nối HTTP, một chiều; dùng cho tiến độ và log. `127.0.0.1` là địa chỉ chỉ máy đang chạy truy cập được.

**Lý do.** Một người dùng, một máy; không cần tài khoản. Trên máy GPU thuê, mở qua port forward của SSH.

**Ưu điểm.** SSE đơn giản hơn WebSocket cho việc đẩy tiến độ; không mở cổng ra ngoài nên không cần xác thực.

**Nhược điểm.** Lệnh từ người dùng phải đi qua REST; muốn chia sẻ từ xa phải tự port forward.

Route, thân, lỗi và sự kiện SSE quy định ở CONTRACTS mục 11; API chỉ là lớp mỏng trên engine, mỗi lệnh CLI có một route tương ứng.

### 2.11 Giao diện Studio: Vite + React

**Khái niệm.** React dựng giao diện web từ các thành phần; Vite build mã React thành file HTML, JS, CSS tĩnh.

**Lý do.** Build sẵn thành file tĩnh và phục vụ bằng FastAPI, nên người dùng không cần Node.js. Client của viser cũng viết bằng React + Vite (mã nguồn trong wheel viser, thư mục `viser/client/`).

**Ưu điểm.** Có sẵn thư viện biểu đồ, bảng, trình phát video.

**Nhược điểm.** Phát triển cần Node.js; hai ngôn ngữ nên kiểu dữ liệu phải giữ khớp, ví dụ sinh kiểu TypeScript từ JSON Schema.

**Cách làm đã chọn.** Bản build (`drive2sim/studio/frontend/dist/`, có font IBM Plex Mono kèm bộ chữ tiếng Việt, giấy phép SIL OFL 1.1) được commit và đóng gói theo package, nên người dùng không cần Node.js. Kiểu TypeScript của các file trong CONTRACTS sinh tự động bằng `npm run types` (gọi `d2s schema export`) vào `src/api/generated/`. Không dùng thư viện router hay biểu đồ: điều hướng bằng hash URL, biểu đồ vẽ bằng SVG. Phụ thuộc: `react`, `react-dom`, font, `lucide-react` (icon), và cho trang xem 3D `three` cùng `@sparkjsdev/spark` (mục 2.13). Trang xem 3D nạp lười: gói của nó khoảng 3,3 MB (Spark kèm WASM) chỉ tải khi mở trang đó, JS chính khoảng 753 KB (gzip 216 KB ở bản build 01/12/2026). Server trả `Cache-Control: no-cache` cho `index.html`, nên bản build mới có hiệu lực ngay; file trong `assets/` mang hash nên vẫn được cache. Giao diện workspace dùng font hệ thống cho nội dung và IBM Plex Mono đóng gói cho mã/log; màu indigo, nền xám lạnh, đường phân cách mảnh. `styles.css` giữ widget camera, video, biểu đồ; `workspace.css` đặt token sáng/tối và bố cục chung theo gallery v2.

**Bộ giao diện và chế độ màu (02/12/2026).** Nút Giao diện trên toolbar mở hai lựa chọn độc
lập: bộ Classic (xanh ngọc/vàng, mặc định) hoặc Workspace (CSS indigo từ snapshot `b4d86da`),
và chế độ sáng/tối/theo hệ thống. `components/AppearanceMenu.tsx` quản lý lựa chọn;
`workspace-theme.css` giới hạn toàn bộ CSS snapshot dưới `data-appearance="workspace"` để
Classic giữ nguyên. `appearance.css` dùng chung cho popup và logo; không nhập logo của
snapshot. Lựa chọn cũ `d2s.theme` được giữ, bộ mới lưu ở `d2s.appearance`; áp dụng trước khi
React mount để tránh nháy bộ mặc định. Đổi bộ chỉ thay giao diện, không remount trang hoặc
đổi cấu hình run. Ưu điểm là giữ được cả hai cách trình bày; đổi lại phải đóng gói thêm CSS
và kiểm tra hai bộ với từng chế độ màu. Không thêm thư viện UI hoặc API.

**Bố cục (01/12/2026).** Sidebar 216 px chia dữ liệu/thí nghiệm, phân tích, không gian 3D và tiện ích hệ thống. Có thể thu gọn; trên màn hẹp giữ icon với tên truy cập. Tổng quan, danh sách run, cảnh và run chi tiết có inspector theo ngữ cảnh; inspector chuyển xuống dưới trên màn hẹp. Toolbar có breadcrumb, tìm nhanh, hoạt động, trợ lý, theme và ngôn ngữ. Tab chi tiết lưu trong query `tab` của hash URL. Nạp dữ liệu phân nguồn server/upload/Drive; giữ báo cáo probe và xác nhận quy ước. `ReadinessList.tsx` hiển thị đánh giá theo cảnh, không thay thế `/check` theo split. `ChunkedResults.tsx` hiển thị kết quả chunked của engine, không tính lại hoặc xếp hạng metric.

**Lý do và đánh đổi.** Dùng lại component, router hash và API hiện có để thay bố cục theo đối tượng mà không thay pipeline, schema hoặc thêm thư viện UI. Inspector giảm diện tích bảng trên desktop; đổi lại xem được ngữ cảnh mà không rời trang và có nút đóng ở danh sách run. Form dài vẫn là một trang để sửa nhanh, với bản tóm tắt bên phải; màn hẹp xếp một cột. Không lấy số liệu, giới hạn phần cứng hay thuật toán từ ảnh mockup.

**Trạng thái và tương tác.** SSE chung báo đang nối/đã nối/đang nối lại; lỗi hỏi jobs hiện riêng. Khi tick SSE đổi, `useApi` giữ dữ liệu của cùng tài nguyên thay vì xoá bảng trong lúc tải lại. Nút tạo run chỉ dùng `/check` khớp chính xác cấu hình và chờ kiểm tra xong. Dialog giữ/trả focus, tab hỗ trợ mũi tên/Home/End, thao tác xoá tập trung mặc định vào nút huỷ. Viewer giữ cơ chế render hiện tại và báo rõ khi chỉ còn preview gần đúng.


### 2.12 Viewer 3D chính: viser + nerfview, render ở server

**Khái niệm.**
- *viser* (MIT; paper arXiv 2507.22885) là thư viện Python dựng cảnh 3D xem trên trình duyệt. Mỗi lệnh như `scene.add_box()` hiện ngay; thao tác của người dùng gửi ngược về Python qua WebSocket.
- *nerfview* (MIT, bản 0.1.2) gọi hàm `render_fn(camera, kích thước)` mỗi khi camera đổi, rồi đưa ảnh (kèm depth nếu có) lên làm nền bằng `set_background_image`. Khi đang xoay, render độ phân giải thấp, JPEG chất lượng 40; khi dừng, render đầy đủ, chất lượng 70 (`_renderer.py`).
- `drive2sim/recon/tools/viewer.py` của repo đã dùng viser + nerfview: có thanh thời gian, phát lại, bật tắt từng loại Gaussian, đổi mô hình camera.

**Lý do.**
- Chỉ renderer của codebase mới vẽ đúng mọi thứ trong model: fisheye, GEER, spherical harmonics, bầu trời và chỉnh màu theo camera của OmniRe (`SkyModel`, `AffineTransform`), người SMPL, vật biến dạng.
- Không dùng `add_gaussian_splats` của viser: trong viser 1.0.30, hàm này còn ghi "Experimental", chỉ nhận màu RGB, 32 byte mỗi Gaussian, vẽ theo camera pinhole.
- Phụ thuộc bắt buộc của viser 1.0.30 không có thư viện GPL; `plyfile` chỉ nằm trong nhóm `dev`.

**Ưu điểm.**
- Ảnh hiện đúng như kết quả đánh giá.
- Trình duyệt chỉ nhận JPEG nên máy xem nhẹ.
- Có sẵn gizmo (`add_transform_controls`), sự kiện click; depth gửi kèm giúp overlay bị che khuất đúng chỗ.

**Nhược điểm.**
- Cần GPU CUDA và worker chạy suốt phiên xem.
- Có độ trễ mỗi lần xoay; lúc xoay ảnh mờ hơn.
- viser không có khái niệm thời gian (paper viser, mục 5); thanh thời gian phải tự làm hoặc lấy từ `drive2sim/recon/tools/viewer.py`.
- nerfview gọi `os._exit(1)` khi `render_fn` ném lỗi (`_renderer.py`), tắt cả tiến trình. `render_fn` của tool phải tự bắt mọi lỗi và trả về ảnh báo lỗi.
- Không dùng Rerun (đã thử, chạy lag với cảnh lớn), SuperSplat, PlayCanvas (vẽ splat trong trình duyệt, cùng giới hạn với chế độ xem trước).

### 2.13 Chế độ xem trước không cần GPU CUDA: Spark trong trình duyệt, file PLY

**Bố cục và ảnh GPU khi chỉnh actor (06/12/2026).** Bảng nổi kiểu kính trong mờ (blur và
saturate cảnh phía sau, chữ có bóng; `prefers-reduced-transparency` thì nền đục), tab có nhãn,
nhóm camera và hiển thị nâng cao. Danh sách actor nằm trên phần phiên bản, có tìm kiếm; chọn
một actor trong danh sách thì hiện hộp viền và bay camera tới (`actorCenter`, `flyTo`), actor
vắng ở khung đang xem thì nhảy tới khung đầu nó có mặt trước. Hộp viền tính từ phân vị 1–99%
tâm Gaussian của actor, không phải box của dataset (`boxes.json` chỉ dùng cho CARLA). Lỗi vẽ
một khung ảnh chính xác chỉ báo tạm thời; lần camera dừng sau thử lại.
Timeline dùng cả camera khi gói không có actor. `hasActorChanges` nhận ra phiên bản đã đổi
trạng thái hoặc pose; ảnh checkpoint bị tắt khi mở tab Actor hoặc có thay đổi, để không che
kết quả và gizmo. Người dùng có thể tắt ảnh GPU để giải phóng worker. Đây là sửa sai nguồn
ảnh, không đưa edit vào checkpoint; chi phí là khi chỉnh chỉ còn chất lượng gói trình duyệt.
Giữ nguyên định dạng gói/API và mọi phiên bản đã lưu.

**Khái niệm.**
- *Spark* (MIT, World Labs) là thư viện JavaScript vẽ Gaussian splat trong trình duyệt, chạy trên three.js, dùng card đồ hoạ của máy xem qua WebGL2; card tích hợp thường cũng đủ. Theo README và mã nguồn (bản ngày 19/10/2026): spherical harmonics tới bậc 3 (`maxSh = 3`, `src/ExtSplats.ts`); đọc PLY, SPZ, SPLAT, KSPLAT, SOG; có level-of-detail; nhiều đối tượng splat di chuyển riêng được; không có fisheye.
- *PLY* là định dạng file của 3DGS gốc: 59–62 số thực 32 bit mỗi Gaussian, khoảng 240 byte, nên 3 triệu Gaussian là khoảng 720 MB. `drive2sim/recon/tools/export_ply.py` của repo xuất đúng định dạng này trong hệ world; export gốc của DriveStudio (`drive2sim/recon/utils/misc.py:50`) co toạ độ vào hộp đơn vị.
- *SPZ* (Niantic) lưu cùng thông tin nhưng làm tròn rồi nén gzip; gói xem trước dùng SPZ từ bản 0.2 (CONTRACTS mục 7); README của SPZ ghi file thường nhỏ hơn PLY khoảng 10 lần. Vị trí là số nguyên 24 bit, mặc định 12 bit phần lẻ (`load-spz.cc`): độ phân giải khoảng 0,24 mm, phạm vi ±2048 m. SH bậc 1 còn 5 bit, bậc cao hơn còn 4 bit.

**Hệ toạ độ và góc nhìn ban đầu.**
- Hệ world của DriveStudio lấy theo camera trước ở khung đầu của cảnh, đơn vị mét, nên trục lên tuỳ dataset: loader nuScenes, KITTI, PandaSet, nuPlan, Argoverse đọc extrinsic kiểu OpenCV (`OPENCV2DATASET` là ma trận đơn vị) nên trục lên là `-y`; Waymo đổi trục nên là `+z`. three.js lấy Y lên; trang Xem 3D xoay cả cảnh để trục lên trùng Y. Trục lên lấy theo thứ tự: run của tool suy từ pose camera trong `cameras.json` (cộng hướng lên của mọi camera, lấy trục gần nhất; `upAxisFromCameras`), file kéo thả đọc dòng `comment drive2sim up=...` trong header PLY (CONTRACTS mục 7); file khác thì đoán: lấy 90% điểm gần trung vị nhất, tìm trục ít trải nhất (PCA, là pháp tuyến mặt đường), làm tròn về trục gần nhất, chiều lên là chiều từ đỉnh mật độ (mặt đường) về phía đuôi dài hơn (cây, nhà). Người xem đổi được trong ô "Trục lên".
- Khung nhìn bao lấy phần lõi cảnh: hộp từ phân vị 2% tới 98% của tâm splat, nên vài Gaussian bay xa (nền trời, nhiễu) không làm camera lùi ra xa hàng trăm mét.
- Run có `cameras.json` thì trang mở ở đúng pose camera gốc (ưu tiên camera trước), khung 0, cùng góc nhìn với video; phép chiếu theo đủ K của camera gốc (fx, fy và tâm ảnh cx, cy; ảnh co theo chiều cao canvas), và giữ độ nghiêng của camera quanh trục nhìn (OrbitControls luôn dựng camera thẳng đứng, nên engine áp lại phần nghiêng sau mỗi lần cập nhật). Trước khi sửa (16/11/2026), ảnh lệch 13–15 điểm ảnh do bỏ qua tâm ảnh và tới khoảng 2° do mất độ nghiêng; ở khung 90 camera CAM_FRONT_LEFT run `f8a6`, ảnh Gói xem trước so với ảnh renderer gốc tăng từ 17,4 dB lên 28,6 dB PSNR; có nút về góc camera và lựa chọn "Camera khi phát" (mặc định camera gốc; ở "tự do" camera đứng yên ở khung 0 trong khi xe ghi hình đi vài trăm mét, xe và người ra khỏi tầm nhìn, nên bấm phát trông như cảnh đứng yên): tự do, camera gốc (đi đúng quỹ đạo camera thật đang chọn, như video `full_set`), hoặc đường novel (như video `novel/front_center_interp`: pose camera đầu tiên ở các khung `[::F // 4]`, nội suy vị trí theo đường thẳng và hướng bằng slerp ra F khung, khung `i` ứng với thời điểm `i` của cảnh; `novelTrajectory` trong `viewer/engine.ts`, khớp `front_center_interp` của DriveStudio tới 4 µm trên run `f8a6`). Nút "Căn lại" về đúng góc lúc mới mở (camera mặc định, ở khung đang xem); file kéo thả không có camera gốc thì nút này đưa camera ra nhìn bao quát phần lõi cảnh.
- **Vấn đề chưa sửa: camera gốc là fisheye** (KITTI-360 `image_02`, `image_03`). Spark chỉ vẽ phép chiếu pinhole: nó chiếu mỗi Gaussian thành một elip 2D bằng ma trận chiếu 4×4 của GPU, cách này chỉ đúng với phép chiếu tuyến tính, nên không có chế độ fisheye (thư viện chỉ có `renderCubeMap` để tạo ảnh môi trường). Khi nhảy tới camera fisheye, `setCameraPose` vẫn đưa K của camera đó vào phép chiếu pinhole: fy khoảng 208 điểm ảnh trên ảnh cao 700 cho góc nhìn dọc 2·atan(350/208) ≈ 119°, ngang tới khoảng 143° trên canvas 16:9, trong khi khung nhìn bao quát dùng 60°. Tiêu cự của mô hình fisheye (r ≈ f·θ cộng hệ số méo) không mang cùng nghĩa trong công thức pinhole (r = f·tan θ): một điểm lệch trục 60° rơi cách tâm khoảng 218 điểm ảnh qua ống kính thật nhưng 360 điểm ảnh (mép ảnh) qua pinhole với cùng f. Ảnh trên trang vì vậy không giống ảnh fisheye gốc mà cũng không phải một camera thường: mép bị kéo giãn theo 1/cos²(nửa góc nhìn), khoảng ×3,9 theo chiều dọc và ×10 theo chiều ngang. Góc nhìn rộng này giữ nguyên khi kéo chuột xoay, tới khi về khung nhìn bao quát. Ảnh chính xác đè lên (frame server) cũng vẽ pinhole với cùng K. Chỉ video của stage train và viewer GPU (chọn `camera_model` fisheye bằng tay, tự nhập hệ số méo) vẽ đúng ống kính fisheye. Nguồn gốc: phép chiếu theo đủ K được viết ngày 16/11/2026 (commit `278e98d`) khi Studio chỉ có camera pinhole của nuScenes; camera fisheye KITTI-360 có từ 17/11/2026 và đoạn này không được cập nhật. Thanh trượt "Tiêu cự" (thử nghiệm, 19/11/2026; hiện tiêu cự bằng pixel kèm góc nhìn dọc tương ứng) cho người xem đổi sang pinhole với tiêu cự tự chọn; nó chỉ đổi cách người xem nhìn, không làm ảnh giống camera mắt cá hơn. Thanh trượt luôn điều khiển một camera pinhole ảo nên có cùng khoảng cho mọi camera (góc nhìn dọc 10° tới 170°); ô "Dùng tiêu cự của camera gốc" trở về K của camera gốc.
- Khi phát (10 khung mỗi giây), xe và camera (lúc bám camera) đặt ở pose nội suy giữa hai khung liền nhau ở mỗi khung hình của trình duyệt: vị trí nội suy tuyến tính, hướng nội suy cầu. Xe chỉ có mặt ở một trong hai khung thì không nội suy. Ảnh giữa hai khung là ảnh nội suy, không phải ảnh camera thật; dừng ở một khung mới so được với ảnh gốc. Thời gian phát không lùi: mốc giờ khung hình đầu của `requestAnimationFrame` có thể sớm hơn `performance.now()` lấy lúc bấm phát, trước đây làm khung đầu thành −1 và với "camera gốc" vòng phát dừng ngay (sửa 16/11/2026).
- Gói xem trước có `schema_version` khác bản code đang xuất (run đẩy lên Kaggle bằng code cũ: gói 0.1 không có trời, người, chỉnh màu) thì trang hiện nút "Gói bản cũ: xuất lại": gọi `POST /api/runs/{run_id}/export` (`kind: preview`) rồi hỏi lại gói 3 giây một lần tới khi đúng phiên bản (tối đa 10 phút), cảnh tự nạp lại. Cần checkpoint của run trên máy.
- Tốc độ vẽ phụ thuộc GPU mà trình duyệt dùng: laptop hai GPU chạy Linux, Chrome mặc định vẽ bằng GPU tích hợp; đo 16/11/2026 trên Intel UHD 630 chỉ 1,3 hình mỗi giây với run `a8a9` (0,53 triệu splat), nên cảnh khi phát trông như đứng yên. Xem `chrome://gpu` (dòng `GL_RENDERER`).
- Vẽ theo nhu cầu: chỉ vẽ trong 0,8 giây sau mỗi thay đổi (camera, pose xe, nạp file, đổi bậc màu; 3 giây sau khi nạp để Spark giải mã và sắp xếp xong), đứng yên thì không vẽ nên không tốn GPU và các trang khác của Studio không bị giật. Luôn vẽ đủ độ phân giải màn hình, không hạ độ phân giải lúc chuyển động.
- Nhấp đúp vào cảnh: tìm splat trúng tia từ chuột (raycast của Spark, bỏ splat có độ đục dưới 0,2) rồi bay camera tới gần điểm đó trong 0,7 giây, giữ hướng nhìn; tắt bám camera. Kéo chuột giữa lúc bay thì dừng bay.

**Vì sao không đổi sang PlayCanvas (supersplat-viewer, như dự án P-087).** supersplat-viewer là viewer trọn gói cho một cảnh tĩnh kèm quỹ đạo camera; gói xem trước cần nhiều đối tượng splat đổi pose theo khung, Spark làm được sẵn. Bay tới điểm và phát camera mượt làm được trên Spark với vài chục dòng, nên đổi thư viện chỉ tốn công viết lại trang.

**Ảnh chính xác trong mode Gói xem trước** (trước đây là mode Kết hợp riêng; gộp vào Gói xem trước ngày 16/11/2026, luôn bật). Kéo, xoay thì trình duyệt vẽ gói; camera hay khung đứng yên 0,3 giây thì, nếu máy vẽ được (`GET /api/runs/{id}/render-check`: GPU NVIDIA, PyTorch, checkpoint), trang gửi pose camera (hệ dữ liệu, OpenCV) và K của đúng khung nhìn đang thấy (`renderRequest` trong `viewer/engine.ts`) tới `POST /api/runs/{id}/render-frame`; frame server vẽ bằng đúng hàm của viewer GPU (mọi node, trời, chỉnh màu Affine) rồi trang đè ảnh lên canvas, đổi camera thì ảnh ẩn ngay (`viewer/useExactFrame.ts`). Viewer GPU (viser + nerfview) đòi 30 ảnh/giây và tự hạ độ phân giải khi kéo, nên trên GPU yếu ảnh mờ khi di chuyển; frame server chỉ vẽ một ảnh mỗi lần dừng. Đo trên Quadro T2000 4 GB, run `f8a6`: nạp model khoảng 12 giây; một ảnh 800×450 khoảng 66 ms, một ảnh khoảng 1900×900 khoảng 150 ms (lần đầu khoảng 0,9 giây); ảnh frame server so với khung video `full_set` cùng camera 34,1 dB (phần chênh là do nén MP4). Tiến trình GPU tự tắt khi rời mode, rời trang hay đóng tab. Máy không vẽ được thì chỉ còn bản trình duyệt, lời giải thích nằm trong icon info của chọn mode. Phần chênh còn lại giữa bản trình duyệt và ảnh gốc (khoảng 28,8 dB ở khung đã đo) nằm ở chính cách vẽ của Spark so với gsplat: chỉnh bán kính cắt (3σ), ngưỡng độ đục (1/255) hay cách làm mờ của Spark không tăng PSNR.

**Kiểm tra màu 30/11/2026.** Viewer từng chặn Sky và màu ghép về 0–1 trước Affine,
khác `trainer.forward`; Sky dạng EnvLight có thể vượt miền này. Đã bỏ các bước chặn sớm,
chỉ chặn ảnh cuối trước hiển thị. Trên run thật `f8a6`, 3 khung × 3 camera 800×450,
PSNR frame server so với trainer trước nén JPEG tăng từ mức thấp nhất 40,24 lên 95,91 dB.
Test CPU kiểm cả trường hợp chỉ có trời và trời ghép Gaussian; không đổi checkpoint,
định dạng file hoặc phép train. Gói Spark vẫn là bản xem trước, chưa có bảo đảm khớp pixel.

**Train trên máy và tiến trình GPU của trang Xem 3D** (từ 16/11/2026). Viewer GPU và frame server giữ model trong VRAM (khoảng 1 GB). Studio ghi tiến trình đang bật (pid, module, run) vào `<thư mục làm việc>/.d2s/gpu_process.json` (`engine/gpu_process.py`); khi chạy một run còn stage chưa xong, engine (hàng đợi của Studio hay lệnh `d2s run start` ở tiến trình khác) tắt tiến trình đó trước và phát sự kiện log "đã tắt ... để giải phóng VRAM". Chỉ tắt khi dòng lệnh của pid đúng module đã ghi (pid có thể đã cấp cho tiến trình khác), chỉ trên Linux (`/proc`). Lý do: run OmniRe 500 bước trên Quadro T2000 hết VRAM vì frame server còn giữ 984 MB; chạy lại khi GPU trống thì xong (đỉnh 2,9 GB). Trang Xem 3D vẫn bật lại được tiến trình trong lúc train; khi đó hai bên lại dùng chung GPU.

**Vì sao gói xem trước vẽ khác Render GPU dù cùng checkpoint.** Checkpoint chỉ là dữ liệu: danh sách Gaussian, mỗi Gaussian có vị trí, kích thước, hướng xoay, độ đục và hệ số màu (spherical harmonics), không chứa ảnh nào. Renderer là thuật toán biến danh sách đó thành điểm ảnh, và tự quyết nhiều chi tiết: chiếu Gaussian 3D thành elip ra sao (với fisheye, 3DGUT và 3DGEER mỗi cái một kiểu), cắt elip ở bán kính nào, bỏ Gaussian nào vì quá mờ, sắp xếp và trộn độ đục theo thứ tự nào, làm mượt răng cưa ra sao. gsplat và Spark làm các bước này khác nhau một chút, nên cùng dữ liệu cho ảnh khác. Lúc train, Gaussian được tối ưu để ảnh *của gsplat* giống ảnh thật, tức model đã khớp theo đúng những đặc điểm của gsplat; renderer khác không có các đặc điểm đó nên ảnh lệch. Ngoài cách vẽ, nội dung cũng khác:

| | Render GPU (viewer GPU, frame server) | Gói xem trước (Spark) |
|---|---|---|
| Chương trình vẽ | Renderer của approach (gsplat 3DGS, 3DGUT, 3DGEER), giống lúc train và lúc đo PSNR | Spark trên WebGL2 của trình duyệt |
| Nội dung | Mọi node: nền, xe, người SMPL, vật biến dạng, trời | Nền, xe, người SMPL, trời (gói 0.2 trở lên); chưa có vật biến dạng; bỏ Gaussian gần như trong suốt; SPZ làm tròn vị trí và màu |
| Chuyển động | Đúng như model: mọi node theo khung | Xe dịch, xoay như vật cứng; người uốn theo 24 xương SMPL (`SplatSkinning`) |
| Camera | Renderer vẽ được pinhole và fisheye; frame server luôn vẽ pinhole (`camera_model` mặc định của viewer), viewer GPU vẽ fisheye khi chọn `camera_model` bằng tay | Chỉ pinhole; camera fisheye của KITTI-360 bị chiếu sai (xem vấn đề chưa sửa ở trên) |
| Chỉnh màu | Ma trận Affine từng ảnh, trong renderer | Ma trận Affine áp bằng shader lên ảnh đã ghép |

Đo ở run `f8a6`: gói xem trước so với ảnh renderer gốc khoảng 28,8 dB; ảnh frame server so với khung video cùng camera 34,1 dB (phần chênh do nén MP4). Chỉnh bán kính cắt, ngưỡng độ đục hay cách làm mờ của Spark không tăng con số 28,8 dB.

**Spark đọc gì.** Stage `export.preview` đọc checkpoint, lấy tensor Gaussian của từng node rồi ghi thành file splat theo định dạng 3DGS (nền, mỗi xe một file, người), cùng pose xe từng khung, xương SMPL và cubemap trời (CONTRACTS mục 7). Trình duyệt tải các file này về và Spark vẽ trên card đồ hoạ của máy đang mở trang.

**Vì sao không vẽ thẳng bằng renderer của approach trong trình duyệt.** Renderer của approach là code CUDA chạy trong tiến trình Python trên GPU NVIDIA; trình duyệt không chạy được CUDA. Vì vậy chỉ có hai đường: vẽ ở máy chủ rồi gửi ảnh (mode Render GPU, ảnh chính xác khi dừng camera; đúng hoàn toàn nhưng máy chạy Studio cần GPU NVIDIA, giữ model khoảng 1 GB VRAM, mỗi ảnh 66–150 ms trên Quadro T2000 nên kéo không mượt), hoặc vẽ trong trình duyệt bằng WebGL (gói xem trước; gần đúng nhưng mượt, không cần GPU CUDA, mở được trên máy bất kỳ). Tool dùng cả hai: kéo xoay thì Spark vẽ, dừng 0,3 giây thì đè ảnh frame server lên. Viết lại gsplat bằng WebGL hay WebGPU cho giống hệt thì tốn nhiều công, nhất là phép chiếu fisheye của 3DGUT và 3DGEER.

**Lý do.** Mở được kết quả trên máy không có GPU CUDA, ví dụ laptop khi bàn giao.

**Ưu điểm.** Không cần worker; xoay mượt; giữ màu theo góc nhìn; xe đổi pose và người đổi dáng theo khung (người uốn theo 24 xương SMPL bằng `SplatSkinning` của Spark) nên phát lại được quỹ đạo; có trời (cubemap của model). Vật biến dạng chưa có.

**Nhược điểm.**
- Chỉ gần đúng: chỉ pinhole; không có bầu trời và chỉnh màu theo camera; người và vật biến dạng chỉ hiện bằng box.
- PLY lớn. SPZ là bước tuỳ chọn, chưa bật; còn phải đo ảnh hưởng của việc làm tròn SH và tỉ lệ nén thật trên checkpoint DriveStudio.
- Cần một bước xuất gói xem trước (CONTRACTS mục 7).

### 2.14 Server mô phỏng theo proto `SensorsimService` của NuRec

**Khái niệm.** gRPC là cách hai chương trình gọi hàm của nhau qua mạng; proto (Protocol Buffers) mô tả hàm và kiểu dữ liệu. NuRec định nghĩa dịch vụ `SensorsimService` (Apache-2.0) với `render_camera`, `batch_render_camera`, `get_dynamic_objects`...

**Lý do.** CARLA và AlpaSim đã có client cho proto này; chỉ cần làm phía server. Proto có sẵn ba mô hình camera và pose đầu, cuối khung cho rolling shutter.

**Ưu điểm.** Dùng lại client có sẵn; cùng license Apache-2.0.

**Nhược điểm.** Giao thức do NVIDIA quyết định; hàm nào approach chưa làm được thì trả `UNIMPLEMENTED`.

**Hai nguồn ảnh của server (`sim/server/sensorsim.py`).** `--ply`: PLY Instant NuRec, render thẳng bằng gsplat; file cảnh `scene.usdz` dựng từ clip NCore (`ncore_carla_scene.py`). `--run`: run có `Renderer` L2 (mục 2.20). Server nạp run một lần, `--build-usdz` dựng `scene.usdz` từ chính run (`sim/carla_drivestudio.py`, phần chung với đường NuRec ở `sim/carla_scene.py`): quỹ đạo và camera lấy từ dataset đã nạp, rig FLU gắn ở camera pinhole đầu tiên, độ cao rig so với mặt đường đo bằng lớp Gaussian nền dày nhất trước xe (renderer nạp dataset ở chế độ viewer, không có LiDAR), xe và người lấy từ pose từng khung của `RigidNodes`, `SMPLNodes`, `DeformableNodes` (pose đã tối ưu khi train, cùng hệ world với ảnh). Mỗi yêu cầu render gọi `Renderer.render` ở mốc `frame_start_us` (khung gần nhất của run) với camera nguồn là `logical_id`. Run 3DGS chỉ đưa được camera pinhole vào CARLA. Server chạy bằng Python của CARLA (protobuf 5); `render.carla.carla_env` thêm `third_party/smplx` vào `PYTHONPATH` vì gói smplx cài editable ở môi trường chính không đi theo file `.pth`. Stage `render.carla` khai `clip` là đầu vào tuỳ chọn: có clip thì đi đường NuRec; không thì dùng gói xem trước nếu run có gói 0.3 có ống kính (`--package --build-usdz`, nhanh hơn và mở cho approach L1 như PVG), không có gói thì đường `--run` (approach L1 không có gói báo lỗi, kèm lệnh xuất gói); trang Lái thử chọn nguồn theo cùng hàm `server_source` (04/12/2026). Đường gói còn đồng bộ xe với vật lý CARLA: xe có Gaussian riêng là track `CONTROLLABLE` trong `scene.usdz`, server vẽ xe ở pose actor CARLA gửi trong `dynamic_objects`; `get_dynamic_objects` trả các track của `scene.usdz` cho mọi đường (`docs/drive2sim/SIM_PACKAGE.md` mục 6). Đo trên Street GS KITTI-360 0003 (3DGUT, 4 camera gồm 2 mắt cá, máy lab 30/11/2026): nạp run khoảng 4 giây, dựng usdz dưới 1 giây, 35 track xe, mỗi ảnh khoảng 0,4 giây, 15 giây mô phỏng ở 10 Hz mất khoảng 4 phút. `--package` (từ 03/12/2026, bước 2a của `docs/drive2sim/SIM_PACKAGE.md`): đọc gói xem trước `export.preview` thay cho run (`sim/package_scene.py`), vẽ nền, xe, người SMPL, trời, chỉnh màu bằng gsplat mà không nạp DriveStudio; `--usdz` dựng sẵn từ cùng run, hoặc từ chính gói bằng `--build-usdz` (`sim/carla_package.py`, từ 04/12/2026, bước 2b: quỹ đạo và ống kính từ `cameras.json`, độ cao rig từ `background.spz`, vật từ `boxes.json`). Đo trên run Street GS `d8df` (KITTI-360 0002, 3DGUT, 8 khung × 4 camera, RTX 6000 Ada): nạp 0,7 s so với 3,4 s, mỗi ảnh 3,8 ms (pinhole) và 5,8 ms (mắt cá) so với 16 ms và 32 ms của `--run`; ảnh khớp ảnh của `--run` 37,3 dB (pinhole) và 38,8–39,3 dB (mắt cá), 39,9 dB và 42,7–43,4 dB khi thay SPZ bằng giá trị gốc của checkpoint. Gói 0.3 (cùng ngày) mang
theo cách vẽ của model (`render_mode`, mặt cắt), `timeline.json` và nền PVG theo thời gian
(`temporal/background.npz`, server tính lại bằng công thức của PVG); đo lại `d8df` từ gói 0.3 cho
cùng kết quả mà không phải sửa tay gói; PVG chưa chạy trên run thật.

### 2.15 Ba mô hình camera chuẩn

**Khái niệm.** `opencv_pinhole` (camera thường, méo OpenCV), `opencv_fisheye` (mô hình fisheye OpenCV, 4 hệ số k1–k4), `ftheta` (mô hình của NVIDIA, đa thức biến góc tia thành bán kính trên ảnh).

**Lý do.** Trùng với `CameraSpec` của proto và với ba mô hình tương ứng của NCore. Hàm chiếu của DriveStudio (`drive2sim/recon/utils/geometry.py`, `project_camera_model`) đã hỗ trợ `pinhole`, `fisheye`, `ftheta`.

**Ưu điểm.** Bao phủ cả hai track; dữ liệu chuẩn, renderer và server dùng cùng một bộ tham số.

**Nhược điểm.**
- Mô hình khác (omnidirectional, double sphere) phải chuyển gần đúng; kiểm tra khi biết dữ liệu của mentor.
- NCore còn có pinhole lý tưởng và mô hình méo kính chắn gió; đường PhysicalAI hiện từ chối mô hình kính chắn gió.

**Phân loại camera theo approach và preset.** Track (pinhole, fisheye) của cảnh suy ra từ mô hình camera trong manifest; track của approach và của từng preset suy ra từ mô hình camera mà lựa chọn của nó nhận (CONTRACTS mục 4.1, 4.2). Không ghi track riêng cho approach, vì cùng một approach dùng được cho cả hai track tuỳ renderer:

| Renderer (OmniRe, Street GS) | Mô hình camera nhận | Track |
|---|---|---|
| `3dgs` | `opencv_pinhole` | pinhole |
| `3dgut`, `3dgeer` | `opencv_pinhole`, `opencv_fisheye`, `ftheta` | pinhole, fisheye |

Nguồn: `drive2sim/recon/trainers/base.py`, `camera_rasterization_kwargs` (3DGS gốc báo lỗi "Native fisheye/FTheta cameras require UT or GEER"). F-theta với 3DGEER còn cần bản gsplat có `ftheta_coeffs` (`docs/methods/3dgeer.md`).


**Mô hình ngoài ba loại chuẩn: Mei (KITTI-360).** Camera mắt cá KITTI-360 hiệu chỉnh bằng mô hình Mei (gương cầu `xi`, méo xuyên tâm và tiếp tuyến). Converter khớp đa thức OpenCV fisheye `k1..k4` với Mei (`drive2sim/core/camera.py`, khớp bình phương tối thiểu theo mô hình Mei và OpenCV fisheye) và ghi `opencv_fisheye`. Đã đo trên calib thật: sai số của phép khớp xuyên tâm 0,004 px (`image_02`), 0,011 px (`image_03`) tới tia lệch trục 1,45 rad trên ảnh 1400 px; bỏ méo tiếp tuyến làm lệch thêm, so với Mei chính xác trên điểm LiDAR thật: trung vị 0,10 / 0,17 px, lớn nhất 0,42 / 0,78 px. Camera nhìn khoảng 191 độ theo chiều ngang. Phép chuyển giữ nguyên góc nhìn: ngoài miền khớp, đa thức vẫn lệch Mei dưới 0,5 px tới mép trái, phải của ảnh (khoảng 96 độ lệch trục). Khi train và đánh giá, loader che vùng ảnh ngoài góc nhỏ nhất giữa: góc mô hình ống kính còn lệch Mei dưới 0,5 px (converter tính từ calib của từng camera, ghi `cameras[].max_angle`: `image_02` 96,1 độ, `image_03` 92,5 độ), góc bắt đầu vùng đen (loader dò từ ảnh, `dark_border_angle`) và giới hạn của renderer (3DGUT, 3DGEER: 88 độ, vì gsplat bỏ Gaussian có tâm sau mặt phẳng camera nên không vẽ gì từ pi/2 trở ra), cùng mặt nạ thân xe (`docs/datasets/kitti360.md` mục 5.1, `docs/datasets/kitti360_fisheye_workflow.md`).

- Ingest ghi mô hình thật: các dataset pinhole là `opencv_pinhole`; PhysicalAI giữ ảnh F-theta gốc (`docs/datasets/physicalai.md`) nên camera là `ftheta`, cảnh là track fisheye. Cảnh PhysicalAI đã ingest trước thay đổi này ghi nhầm `opencv_pinhole`; ingest lại để sửa.
- OmniRe, Street GS trên KITTI-360: loader `standard.py` vẽ `image_02`, `image_03` theo đúng mô hình OpenCV fisheye (tia từng pixel bằng `camera_model_rays`, `cam_infos` mang `camera_model: fisheye` và `radial_coeffs`), pixel có tia lệch trục quá góc dùng được của camera (3DGEER: góc mô hình ống kính hoặc vùng đen; 3DGUT: thêm 88 độ) bị loại khỏi loss; config `kitti360/4cams` (bốn camera) và `kitti360/2cams` (hai camera, ví dụ cặp pinhole). Camera mắt cá train được với renderer `3dgut` hoặc `3dgeer` của cả OmniRe và Street GS; cặp pinhole train được với `3dgs`. Mới kiểm bằng cảnh giả trên CPU, **chưa chạy thật** (cần GPU).
- `train.drivestudio` train cảnh fisheye trên ảnh gốc (`data.pixel_source.undistort=false`, đè giá trị `True` của `physicalai/7cams.yaml`). Khử méo về pinhole để dùng 3DGS là việc của stage `prep.undistort`, chưa làm; tới lúc đó 3DGS bị khoá trên cảnh fisheye.
- Trang Chạy mới hiện track của cảnh, track của từng approach, làm mờ preset và lựa chọn không vẽ được camera của cảnh (kèm lý do), trước cả khi engine trả lời. Cấu hình mặc định không vẽ được camera của cảnh thì trang chọn sẵn preset đầu tiên vẽ được (OmniRe: `geer`; Street GS: `ut`).
- Chưa làm: shutter của camera PhysicalAI vẫn ghi `GLOBAL` trong manifest (thông số thật nằm trong calibration của cảnh, loader đọc trực tiếp).

### 2.16 Chạy trên VM Google Colab qua executor thứ ba, dùng chung gói job với Kaggle

**Khái niệm.** Colab cho thuê VM có GPU (`colab new --gpu` nhận T4, L4, G4, A100, H100; được cấp loại nào tuỳ gói đăng ký của tài khoản, tính theo compute unit). Lệnh `colab` (gói `google-colab-cli` của Google) tạo phiên, chạy mã Python trong kernel của VM (`colab exec`), upload, download từng file và tắt phiên. Phiên là một VM; tắt hay bị thu hồi thì mọi file trên đó mất.

**Lý do.** Kaggle giới hạn giờ GPU mỗi tuần và chỉ có T4, P100; Colab cho thêm GPU khi hết giờ Kaggle, và GPU mạnh hơn (L4, A100) khi cần. Teammate đã chạy train 3DGUT trên Colab T4 bằng `colab` CLI (`fflab`) và ghi lại các lỗi gặp phải; executor này theo đúng cách đó.

**Cách làm.** Executor `colab` (`drive2sim/colab/`) dùng lại gần hết đường của Kaggle để cùng một run cho ra cùng kết quả: cùng gói job (`kaggle/bundle.py`), cùng lệnh `d2s kaggle run` trên máy chạy, cùng `envs/install_main.sh`, cùng cách ghép output tải về (`engine/remote.py`). Phần riêng:
- Cảnh, file SMPL và (khi chạy tiếp trên VM mới) bản run trên máy được upload thẳng lên VM, cắt thành phần 32 MiB, kiểm tra sha256. Không dùng Google Drive vì `colab drivemount` cần người bấm đồng ý; không dùng Hugging Face hay dataset ngoài vì dữ liệu lái xe có license riêng, không đưa lên chỗ công khai.
- Job chạy tách khỏi kết nối trên VM (log ra file, mã thoát ra file), máy chỉ hỏi bằng các lệnh `colab exec` ngắn: `colab exec` giữ kết nối vài phút hay bị rớt (kinh nghiệm của teammate).
- Môi trường cài vào venv Python 3.10 trên VM, vì Python của Colab mới hơn bản `requirements.txt` hỗ trợ.

**Ưu điểm.** Thêm nơi có GPU mà không đổi engine, stage hay định dạng gói job; cùng lệnh `d2s run start`, chỉ đổi `--executor colab`. Phiên dùng lại được giữa các run, nên môi trường chỉ cài một lần mỗi phiên.

**Nhược điểm.**
- Mất phiên là mất mọi thứ chưa tải về, kể cả checkpoint giữa chừng; chạy tiếp chỉ từ bản đã tải về gần nhất.
- Mỗi phiên mới phải upload lại cảnh và cài lại môi trường (build gsplat-geer, nvdiffrast, pytorch3d: hàng chục phút).
- Upload, download qua API nội dung của Jupyter, chậm với cảnh lớn; giới hạn kích thước request chưa kiểm tra. Có phiên mà API này trả 500 cho mọi file; download khi đó chuyển sang đọc qua `colab exec` (base64, kiểm MD5), đo khoảng 2,4 MB/s với phần 32 MiB (13,5 s); upload chưa có đường dự phòng.
- Đăng nhập cần người (trang đăng nhập Google); Studio mở trang đó và nhận mã xác thực dán vào, nhưng phải gọi hàm nội bộ của google-colab-cli 0.8.0 (`colab/account_helper.py`), bản khác có thể đổi. Không có API để biết trước còn GPU hay không.
- Chưa chạy thật trên Colab (mục 7.1).

### 2.17 Benchmark: một bộ đo trong vòng render, gom bảng bằng Python thuần

**Bộ nhớ ảnh và đánh giá.** Ba chỗ giảm đỉnh CPU RAM (không đổi ảnh, metric hay kết quả train): (1) `CameraData.load_images` lưu ảnh RGB dạng `uint8` (1 byte/kênh thay vì `float32`, tiết kiệm ~7,42 GiB cho 6 camera × 200 khung 960×768) và đổi sang `float32 / 255.0` theo từng khung ở `image_float()`; (2) `evaluate_at_step` gọi `render_images(retain_images=False)` để giải phóng buffer ảnh từng frame thay vì giữ cả clip (hai lượt PHENIKAA pinhole 114 ảnh test bị SIGKILL ở bước 15.000 gần ảnh 70 khi RAM ở mức ~27,5/30 GiB); (3) `save_videos` ở chế độ ghi nhiều video song song (`save_seperate_video=True`) giới hạn `-threads 1` và `rc-lookahead=1:ref=1:bframes=0` cho `ffmpeg` (đo thực tế trên 9 luồng 2880×1536 giảm từ 3,20 GiB xuống 2,22 GiB RSS). Kiểm tra hồi quy so khớp từng bit trên CPU/CUDA và đo số mảng còn sống; xác nhận trên cảnh thật bằng cách chạy tiếp Kaggle từ checkpoint 15.000.

**Khái niệm.** Benchmark xếp hạng các run đã có kết quả theo mức phù hợp với closed-loop và chi phí, không chỉ PSNR trên ảnh nội suy. Bộ yêu cầu hiện hành là bản sửa ngày 25/11/2026 (`docs/superpowers/specs/2026-11-25-benchmark-requirements.md`) của R1–R8 ở báo cáo tuần 03 mục 4.2; số hiệu R giữ nguyên để khớp code và CONTRACTS mục 6.5. Mỗi nhóm run (track A, B, C, ô A-LB, A-L, A-0, cùng cảnh và split) được xếp theo Avg của Mip-NeRF; các track không so chéo với nhau.

| # | Đo gì | Vai trò trong xếp hạng | Nơi tính | Trạng thái |
|---|---|---|---|---|
| R1 | PSNR, SSIM, LPIPS, Avg; PSNR vùng người, xe, vật động; theo camera | xếp hạng chính; chỉ trên ảnh test của camera **đã train** | `eval.standard` (`overall`) | đã đo (protocol 0.4; cách đo không đổi ở 0.5) |
| R2 | PSNR, LPIPS trên camera chỉ test (`image_01` của KITTI-360, lệch 0,59 m), bản thô và bản sau chỉnh màu | phân xử hoà thứ nhất (bản sau chỉnh màu) | `eval.standard` (`shifted`) | xong trong code, chưa chạy thật; KID để sau |
| R3 | PSNR của `.ply` nền tĩnh trên vùng nền tĩnh (`ply_psnr`); export gap báo kèm | phân xử hoà thứ hai | `eval.ply` → `ply_gap.json` | xong trong code, chưa chạy thật; không áp dụng cho method không xuất `.ply`; không phân xử với PVG, DeformableGS (`.ply` chưa phải nền tĩnh, `export_static: false`) |
| R4 | AbsRel, RMSE, `delta < 1,25` của độ sâu so với LiDAR | báo kèm | `eval.standard` (`depth`) | đã đo |
| R5 | pinhole và fisheye; ô A-LB, A-L, A-0 | **không còn là yêu cầu**, là chiều báo cáo: R1, R2, R3, R7 báo riêng từng loại camera | `d2s benchmark` | R1 và R7 đã có; R2, R3 theo nhóm khi có số |
| R6 | thời gian train, dung lượng `.ply` mỗi 100 m (track B); ATE method tự báo | báo kèm | `d2s benchmark` | xong trong code; chưa có run track B; PSNR quanh chỗ nối chunk có từ 27/11/2026 (`engine/chunked.py`), chưa chạy trên run thật |
| R7 | đoạn hỏng (từ 5 khung liền nhau, mỗi khung thấp hơn trung vị quá 2 dB), riêng từng nhóm camera | chẩn đoán, không xếp hạng | `d2s benchmark` | đã đo |
| R8 | thời gian train thực, tổng thời gian dựng cảnh, VRAM, FPS, GPU; ngưỡng hoà hiệu chỉnh theo seed | bước phân xử cuối (chỉ cùng GPU) | `d2s benchmark` | đã đo; hiệu chỉnh seed chưa chạy |

**Chuỗi phân xử trong một nhóm.** (1) Xếp theo Avg. (2) Run kém run Avg tốt nhất dưới ngưỡng hoà (PSNR R1; mặc định 0,3 dB, hoặc `max(0,3 dB, 2σ)` nếu có khối `calibration`) là **ngang**; tập này tính một lần. (3) Trong tập ngang: R2 (PSNR sau chỉnh màu cao hơn; chênh dưới ngưỡng hoà coi như bằng) → R3 (PSNR của `.ply` nền tĩnh cao hơn; chênh dưới 0,3 dB coi như bằng; bỏ qua khi `.ply` của một run chưa phải nền tĩnh) → thời gian train ngắn hơn, **chỉ khi cùng GPU**; khác GPU thì không có người thắng (`winner_run_id: null`) kèm cảnh báo. Bước nào còn thiếu số hoặc không áp dụng cho một run của tập thì bị bỏ qua cho cả tập; `decided_by` ghi bước đã chọn người thắng. (4) Run khác protocol không so được (`ncore-0.3` với `0.5`) chỉ được liệt kê. (5) R4, R6, R7 không đổi thứ hạng.

**Lý do.** Các thực nghiệm tới tuần 03 mỗi lần đọc kết quả bằng tay từ `summary.json`. Thiết kế benchmark cần những thứ mà vòng render đang có dữ liệu nhưng chưa lưu (PSNR từng ảnh, độ sâu render và độ sâu LiDAR), nên đo thêm ngay trong `recon/rendering/videos.py::render` thay vì viết một stage render lần hai: ảnh test chỉ phải vẽ một lần, và số mới đo bằng đúng code cũ, nên PSNR, SSIM, LPIPS của camera đã train không đổi. R2 dùng camera stereo không train thay cho KID ở ±1/±2/±3 m vì không cần render camera dịch ngang, `torch-fidelity` hay trọng số Inception: ảnh thật của `image_01` có sẵn, PSNR và LPIPS đã có trong vòng render. Chỉnh màu affine là cần vì camera chưa train không có ma trận chỉnh màu học được (`AffineTransform`); thiếu nó PSNR của camera đó lẫn sai lệch phơi sáng giữa hai camera vào lỗi hình học.

**Cách làm.**
- **Split có camera chỉ test** (`d2s-split/0.2`, `test_only_cameras`; CONTRACTS mục 3.1): camera đó chỉ có mặt ở `test`. `train.drivestudio` đổi tên camera thành vị trí trong `data.pixel_source.cameras` rồi đặt `data.pixel_source.test_only_cameras`; `DrivingDataset.split_train_test` (qua `recon/data/split_indices.py`) không đưa ảnh của camera đó vào `train_indices`, và `project_lidar_pts_on_images` không lấy màu hay độ hiển thị LiDAR từ nó (vẫn tính độ sâu LiDAR để đo R4). Option chỉ được đặt khi khác rỗng, nên run cũ không đổi lệnh. Một run cho cả R1 (`image_00` ở khung test) và R2 (`image_01`): `d2s split create ... --test-only-cameras image_01 --split every8_stereo`.
- `recon/rendering/depth_metrics.py` (numpy thuần): AbsRel, RMSE, `delta < 1,25` trên điểm ảnh có LiDAR. `recon/rendering/color_match.py` (numpy thuần): khớp affine màu 3×4 bình phương tối thiểu cho từng ảnh (trả `None` khi suy biến: ảnh một màu, dưới 100 điểm hợp lệ), mask nền tĩnh `valid & ~sky & ~dynamic`, và `export_gap`. `render` ghi từng ảnh test vào `metrics/frames_test_*.jsonl`: vị trí camera, `psnr`, `ssim`, `lpips`, `psnr_cc`, `lpips_cc`, `psnr_static`, `depth`.
- `eval.standard` (protocol `0.5`, `d2s-summary/0.7`) chép thành `frames.jsonl`; khi split có camera chỉ test, `overall` chỉ tính trên camera đã train và camera chỉ test vào `shifted`. Run cũ không có `psnr_cc` được đo lại từ checkpoint như với protocol 0.3 và 0.4.
- `eval.ply` (R3): xuất một `.ply` chỉ nền tĩnh, vẽ bằng gsplat (3DGS cho pinhole, 3DGUT cho fisheye) ở ảnh test của camera đã train, so với ảnh thật trên cùng mask với render gốc (`psnr_static`). Gap = PSNR gốc trừ PSNR `.ply`; kèm số Gaussian và dung lượng. Stage là stage cuối của các approach DriveStudio (sau `export.ply_world` và `export.preview`); method không xuất được `.ply` (SLAM dạng anchor và MLP) là "không áp dụng", khác "chưa đo".
- `engine/benchmark.py` chỉ đọc file kết quả của run (không GPU): đoạn hỏng theo nhóm camera và bỏ camera chỉ test (R7), quãng đường và chi phí mỗi 100 m (R6), xếp hạng và phân xử như trên, ngưỡng hoà từ khối `calibration` (một cấu hình × 3 seed trên KITTI-360 A1, một lần). `d2s benchmark <file.yaml>` in bảng; định dạng ở CONTRACTS mục 6.5.
- Thay đổi kèm: `summary_path` và bảng `d2s report` đọc `summary.json` của cả `eval.ncore`, và PLY của `export.nurec_ply`; trước đó run Instant NuRec không có metric nào trong `d2s report` và Studio. `eval.ncore` ghi `protocol.version` là `ncore-0.3` vì SSIM và vùng hợp lệ của nó khác `eval.standard`.

**Study: scalability và sensitivity (từ 28/11/2026).** Nhóm benchmark xếp hạng các run cùng cảnh, split để chọn người thắng; hai loại phân tích sau cần thứ khác: một chuỗi run **chỉ khác nhau một yếu tố**, và đường cong metric theo yếu tố đó. *Scalability* xét chi phí (VRAM, thời gian train, số Gaussian, dung lượng `.ply`, chi phí mỗi 100 m) khi cảnh lớn dần, để biết mỗi loại GPU dựng được tối đa bao nhiêu mét và khi nào phải chia chunk. *Sensitivity* xét chất lượng nhạy với một yếu tố đầu vào (số camera, độ phân giải, sai số calibration), để ra yêu cầu cụ thể cho dữ liệu. File benchmark có thêm khối `studies` (CONTRACTS mục 6.5): mỗi study liệt kê các điểm `{run, value}`; `run_study` dựng mỗi điểm bằng `build_row` (cùng trường với dòng của nhóm), xếp theo giá trị và cảnh báo khi các điểm khác nhau ở thứ khác ngoài biến.
- *Lý do không gộp vào nhóm:* nhóm bắt buộc cùng split, mà scalability dùng các split dài dần; nhóm có người thắng, study thì không. Dùng chung file, `build_row` và trang Benchmark để không có hai hệ thống so sánh.
- *Lý do không tự chạy run:* study chỉ đọc kết quả, như benchmark; run thường không đổi và không chậm đi. Tạo các run cho study (split dài dần, `--set train.drivestudio.calib_rot_deg=...`) vẫn bằng `d2s run start`; lệnh tạo cả loạt là việc sau, cùng lệnh chạy ma trận benchmark.
- *Biến tự đọc:* `distance_m`, `num_cameras`, `calib_rot_deg`, `calib_trans_m` lấy từ chính run, để giá trị không bị gõ nhầm; biến khác người dùng ghi tay.
- *Lệch calibration có kiểm soát* (cho sensitivity theo calibration): tham số `calib_rot_deg`, `calib_trans_m`, `calib_cameras`, `calib_seed` của `train.drivestudio` (mặc định 0: không lệch, config và cache key của run cũ không đổi). Mỗi camera được chọn nhận một phép lệch cố định trong hệ của chính nó (quay quanh một trục ngẫu nhiên, dời theo một hướng ngẫu nhiên, chọn theo `[seed, chỉ số camera]`), mọi khung như nhau, như lỗi extrinsic thật. Áp ở `recon/data/calib_perturb.py` ngay sau khi pixel source nạp pose (`DrivingDataset.build_data_source`), trước khi chiếu LiDAR lên ảnh: một chỗ cho mọi loader vì đầu ra của loader cùng dạng; dữ liệu chuẩn trên đĩa không đổi. Tham số phẳng, không lồng (`--set` chỉ nhận `<stage_id>.<tham số>`), và trùng tên biến study để study tự đọc. **Khung test cũng dùng pose đã lệch**, vì lỗi calibration thật có mặt cả lúc train lẫn lúc dùng; PSNR giảm vì các camera, LiDAR không còn khớp nhau. Hệ quả: số đo là độ tự nhất quán của cảnh dựng với dữ liệu lệch, không phải sai số so với pose thật; `calib_*` nằm trong `config.yaml` của run nên viewer, eval lại, renderer L2 cũng thấy cùng phép lệch. Camera không thuộc split trong `calib_cameras` làm stage lỗi khi bắt đầu chạy (chưa có chỗ kiểm tham số theo split sớm hơn). Đã kiểm trên loader thật (bảng tiến độ mục 7.1); **chưa train thật**, nên chưa biết PSNR giảm bao nhiêu theo độ lệch.
- *Nhược điểm:* mỗi điểm thường một seed, nên chênh lệch dưới ngưỡng hoà (mục này, R8) không đủ để kết luận; trang và `d2s benchmark` chưa tự đánh dấu điều đó. Cảnh báo "khác ở thứ khác" so cả `options` của run, nên hai run khác đúng tham số đang xét qua `--set` (không phải mục cấu hình) không bị cảnh báo nhầm, nhưng khác nhau ở tham số `--set` khác thì cũng không bị phát hiện.

**Ô A-0 (không LiDAR, không box).** `train.drivestudio` có tham số `lidar` (mặc định `true`). `lidar=false`, chỉ cho `pvg` và `deformablegs` (OmniRe, Street GS lấy điểm xe và người từ LiDAR trong box): bỏ `model.Background.init.from_lidar` (nền chỉ còn điểm ngẫu nhiên gần và xa), bỏ loss `depth` so với LiDAR, và tính aabb từ vị trí camera (`data.lidar_source.aabb_from_cameras`; trước đây LiDAR quyết định cả biên cảnh). `inverse_depth_smoothness` không dùng LiDAR nên giữ nguyên. LiDAR vẫn được nạp để đo `depth` lúc đánh giá (R4), nên A-0 vẫn so được depth với A-L; hệ quả là cảnh không có LiDAR vẫn bị khoá. `Stage.lidar_used(params)` làm `lidar_usage` của run A-0 rỗng. PVG cần thời gian cho mỗi điểm nên `trainers/single.py` khởi tạo tensor thời gian rỗng khi không có LiDAR (trước đây `None` làm PVG lỗi), và cho điểm ngẫu nhiên thời gian rải đều trong [0, 1]: PVG chỉ giữ Gaussian có `marginal_t > 0.05` quanh khung hiện tại, nên nếu mọi điểm có thời gian 0 (như điểm ngẫu nhiên cạnh điểm LiDAR) thì ở khung xa 0 không còn Gaussian nào, và gsplat chia cho 0 ở bước train đầu tiên (SIGFPE; run #4 đợt 2 tuần 04 hỏng vì vậy, tìm ra bằng `PYTHONFAULTHANDLER=1` và in `gs.means.shape`, bản vá thử ở máy thuê train được). Run `lidar=true` giữ nguyên hành vi (điểm ngẫu nhiên vẫn thời gian 0). **Chưa chạy thật:** không biết chất lượng và độ ổn định của PVG, DeformableGS khi chỉ khởi tạo ngẫu nhiên.

**Ưu điểm.** Không thêm lần render cho R1, R2, R7; dữ liệu từng ảnh dùng được cho các phân tích sau; phần gom bảng test được ở `.venv` nhẹ; một run train cho cả R1 và R2.

**Nhược điểm.**
- Run đã train mà không còn checkpoint thì không có `frames.jsonl` mới, và `d2s benchmark` ghi "chưa đo" cho R2, R3 và đoạn hỏng.
- R2 đo camera lệch 0,59 m **theo một hướng**, không phải lệch làn; nó cho biết model có giữ hình học khi camera dịch một chút hay không, không thay thế KID ở ±3 m (hoãn). Chỉnh màu affine 12 hệ số mỗi ảnh có thể che một phần lỗi màu thật của model; bản thô (`shift_psnr`) vẫn được báo để đối chiếu.
- Bỏ camera chỉ test khỏi khởi tạo LiDAR làm vài điểm ở rìa vùng nhìn của nó biến mất; chưa đo ảnh hưởng. Trainer có thành phần riêng theo camera (embedding, affine) có thể không vẽ được camera chưa train: cần chạy thử 3k bước trước khi chạy ma trận (Task 11 của plan).
- `eval.ply` nằm trong danh sách stage mặc định của năm approach DriveStudio mà chưa chạy thật trên GPU, nên đặt **cuối** danh sách stage: nếu nó lỗi thì run báo lỗi ở stage cuối, `export.preview` đã xong. Gap gồm cả phần mất do không có ma trận chỉnh màu từng ảnh và do renderer chung khác renderer lúc train, không chỉ do `.ply`.
- `depth` đo ở khung test nên LiDAR của khung đó có thể dính xe đang chạy mà cảnh nền không có; chưa kiểm ảnh hưởng.
- Ngưỡng hoà hiệu chỉnh từ 3 seed có σ ước lượng thô; sàn 0,3 dB giữ ngưỡng không nhỏ hơn mặc định.
- **Chủ ý không làm hoặc đã bỏ (25/11/2026, đã cân nhắc theo AGENTS mục 2.1):**
  - `ghost_ratio`: chưa có định nghĩa, PVG và DeformableGS không tách lớp nền nên không đo được; bỏ cả tiêu chí "độ sạch cảnh nền" khỏi chuỗi phân xử.
  - `static_psnr` như một yêu cầu xếp hạng: bỏ. PSNR trên vùng nền tĩnh vẫn được ghi (`psnr_static` trong `frames.jsonl`) nhưng chỉ để tính export gap R3 trên cùng mask.
  - "Kết quả xác định" của R8: bỏ; thay bằng một lần đo dao động theo seed để đặt ngưỡng hoà.
  - KID khi lệch làn: ngoài phạm vi tuần này (cần render camera dịch ngang, `torch-fidelity` và tải trọng số Inception).
  - ATE: chỉ áp dụng cho method tự ước lượng pose (MCGS-SLAM); ghi số method tự báo (`mcgs_eval.json`), không tính lại.
- **Chunk (R6):** chunk là các split có `frame_range` chồng nhau, mỗi chunk một run thường (`core/split.py`), nên không cần code train mới. Nhóm "chunked" của `d2s benchmark` (mục `chunked` của file định nghĩa, `d2s-benchmark/0.3`; `drive2sim/engine/chunked.py`, CONTRACTS mục 6.5) gộp `frames.jsonl` các chunk lên một trục quãng đường theo `ego_pose` của cảnh, chia đôi đoạn chồng để mỗi ảnh đếm một lần, và báo PSNR quanh chỗ nối (thêm 27/11/2026, trước run chunk đầu tiên của #11; chưa chạy trên run thật). Gộp `.ply` của các chunk chưa có thiết kế; R3 của track B để trống. Với stride 10 hai khung test cách nhau cỡ 15 m (KITTI-360 drive_0003: 1.289 m trên 864 khung), nên độ phân giải ở chỗ nối chỉ cỡ đó. R1 của track B chỉ tính trên khung chưa đưa vào method (MCGS-SLAM: `held_out=true`; `prep.mcgs`, `train.mcgs` chưa có).
- **Chưa chạy thật trên GPU (mục 7.1):** camera chỉ test, `psnr_cc`, `eval.ply`, hiệu chỉnh seed. Kiểm tra đầu tiên: KITTI-360 A1, `pvg` và `omnire` 3.000 bước trên split `every8_stereo`.

### 2.18 Chạy trên GPU thuê (vast.ai) bằng SSH và rsync, không thêm executor

**Khái niệm.** vast.ai cho thuê máy có GPU theo giờ, truy cập bằng SSH; mỗi máy là một container Linux có toàn quyền root và ổ đĩa riêng.

**Lý do.** Benchmark 13 run cần khoảng 23 GPU-giờ trên RTX 4090 (báo cáo tuần 03 mục 7), vượt quota Kaggle. Trên máy thuê, tool chạy như trên máy cá nhân (`--executor local`): không cần gói job, notebook hay API riêng, và run tạo trên máy thuê ghi đúng GPU vào `env.json`, nên thời gian, VRAM, FPS so được giữa các run cùng loại máy.

**Cách làm.** `envs/vast.sh` (và `make vast-*`): `setup` chép cây code (cả file chưa commit, ghi commit và số file bẩn vào `COMMIT`), tạo conda env từ `envs/main.yml` và chạy `envs/install_main.sh` ở nền với `TORCH_CUDA_ARCH_LIST` theo GPU và wheel cache; `push-scene` chép `data/<scene_id>/`; `run` chạy `d2s run start ...` ở nền; `pull` kéo `runs/` và `cache/` về (chạy giữa chừng được).

**Ưu điểm.** Không đổi engine, không sửa CONTRACTS cho gói job; Studio đọc thẳng run đã kéo về.

**Nhược điểm.**
- Không có trạng thái hay chạy tiếp tự động như Kaggle, Colab: máy bị thu hồi (loại interruptible) thì mất phần chưa `pull`; chạy tiếp bằng `d2s run resume` trên máy thuê.
- Image phải có nvcc 12.x và GPU không phải Blackwell (RTX 50xx): `install_main.sh` ghim `torch 2.4.1+cu121` và build gsplat-geer, pytorch3d... từ mã nguồn (hàng chục phút ở lần đầu).
- Dữ liệu lái xe có license riêng: chỉ để trên máy thuê ở chế độ riêng tư và xoá máy khi xong.
- **Chưa chạy thật** (chưa có máy thuê); script mới kiểm cú pháp và chạy khô (`VAST_DRY_RUN=1`).

### 2.19 MCGS-SLAM như codebase ngoài (đã có code và test cả ba stage; đã chạy thật một lần trên RTX 4090 vast.ai, 27/11/2026, kết quả rất thấp)

**Khái niệm.** MCGS-SLAM (`github.com/mcgs-slam/mcgs-slam`, MIT, revision chốt `147eb3a`) là SLAM đa camera dùng 3DGS. Đây là method chọn cho track B (quãng đường dài) của benchmark (báo cáo tuần 03 mục 5.4).

**Điều đọc được từ mã nguồn (25/11/2026), ảnh hưởng tới cách tích hợp.**
- Môi trường khác hẳn môi trường chính: Python 3.8+, PyTorch 2.1.2, CUDA 11.8, gcc-11, build `droid_backends`, `lietorch_backends`, `simple-knn`, `diff-gaussian-rasterization`. `setup.py` chỉ biên dịch sm_60 tới sm_86: T4 của Kaggle (sm_75) chạy được; RTX 40xx (sm_89) cần thêm, `envs/install_mcgs.sh` tự vá. Nên là env riêng (`D2S_MCGS_DIR`), như Instant NuRec. Nhóm đã chạy thật MCGS-SLAM trên Kaggle T4 (notebook 12 trong thư mục `Phase 3/kaggle`, mẫu Waymo 100613, 17,4 phút, đỉnh 8,8 GB VRAM, ATE 1,19 m); `install_mcgs.sh` theo đúng script cài của lần chạy đó (micromamba, PyTorch pip `2.1.2+cu118`, mmcv dựng sẵn, PyGLM, `bdist_wheel -k` vì `setup.py` gọi `setup()` hai lần), không theo README từng chữ.
- Chỉ camera pinhole, ảnh nhập là **thư mục ảnh theo camera**, tên file chứa timestamp, các camera phải trùng timestamp (sai lệch dưới 0,02 s); calib YAML có `intrinsic`, `baseline`, `T_cami_cam0`. Không hỗ trợ fisheye. KITTI-360 chỉ có 2 camera pinhole (cặp stereo), nên track B trên KITTI-360 chạy ở chế độ stereo, **không dùng được ưu điểm đa camera** làm lý do chọn method này.
- Đầu ra: `traj_mcgs.txt` (TUM, **chỉ keyframe**), `3dgs_final.ply` (3DGS chuẩn), `psnr/after_opt/final_result_kf.json`. PSNR đó đo trên **keyframe đã dùng để train**, không phải ảnh giữ lại, nên con số 26,81 dB ở báo cáo tuần 03 mục 5.4 không so được với PSNR test của các method khác. Bản đồ Gaussian dùng pose và độ sâu đã nhân 0,2 so với quỹ đạo (`POSE_SCALE`).
- Muốn có PSNR trên ảnh giữ lại thì phải bỏ khung test khỏi đầu vào, căn quỹ đạo về hệ cảnh (`external/mcgs/align.py`: Umeyama, ATE), nội suy pose khung test và render bản đồ bằng rasterizer của chính nó trong env của nó.

**Đã có:** `envs/install_mcgs.sh` (4 bước, chạy tiếp được; công thức đã chạy trên Kaggle và trên vast.ai RTX 4090; sau khi cài, bước 1 sửa mã MCGS-SLAM một chỗ: bước nhảy mốc thời gian giữa các camera 500 → 100000, vì chuỗi dài hơn 500 khung làm mốc hai camera trùng nhau và bước tinh chỉnh toàn cục chết ở `process_global_track_data`), `drive2sim/external/mcgs/` (`__init__.py`: đường dẫn, tên file đầu ra; `align.py`: Umeyama, ATE; `views.py`: `ScenePoses`, dựng view test; `calib.py`: thứ tự thư mục ảnh và `calib.yml`), ba stage `prep.mcgs`, `train.mcgs`, `eval.mcgs` và approach `mcgs` (`approaches/mcgs.yaml`); đều có test bằng cảnh và pose giả.

**Hỗ trợ dataset (kiểm bằng `tests/drive2sim/engine/test_dataset_support.py`, 25/11/2026).**

| Dataset | BezierGS: engine cho chạy (pinhole, có box) | BezierGS: đã train thật | MCGS-SLAM: `eval.mcgs` đọc được pose, ảnh |
|---|---|---|---|
| nuScenes, Waymo, Argoverse 2, PandaSet, nuPlan | Có, mọi số camera có config | Chỉ Waymo 017 (chuyển từ định dạng BezierGS, không qua ingest của tool) | Có, qua `get_camera2worlds` của loader. **Loader Waymo đã chạy thật** trên `waymo_017` (49 khung, CPU, 25/11/2026): ma trận xoay hợp lệ, xe đi 0,65 m mỗi khung, khớp ghi chú của BezierGS; **loader nuScenes cũng đã chạy thật** trên `nuscenes_scene-0061` (191 khung): quãng đường 91,0 m, khớp số 91 m ở `docs/datasets/overview.md`; Argoverse 2, PandaSet, nuPlan chưa (không có cảnh). Đường đọc trực tiếp của KITTI-360 chạy trên 200 khung của `kitti360_2013_05_28_drive_0003_sync`: định thức bằng 1, hai camera pinhole cách nhau 0,59 m (đúng baseline stereo KITTI-360) |
| KITTI | Có (1, 2 camera) | Chưa | Có (đọc trực tiếp) |
| KITTI-360 | Có, chỉ split gồm 2 camera pinhole; split có camera mắt cá bị khoá | Chưa | Có (đọc trực tiếp, đã test bằng cảnh giả); chấm được cả camera mắt cá |
| PhysicalAI (F-theta) | Bị khoá (renderer 3DGS chỉ nhận pinhole) | Không | Không: SLAM chỉ nhận pinhole |

BezierGS thiếu box 3D thì bị khoá ngay lúc chọn approach (`requires.cuboids: required`), không chạy rồi mới lỗi. "Engine cho chạy" chỉ nói điều kiện và config dataset có đủ, không nói train thành công: BezierGS dùng chung nạp dữ liệu và `get_init_objects` với OmniRe, nên bằng chứng huấn luyện thật của họ OmniRe (nuScenes, KITTI-360) là bằng chứng gián tiếp. Approach `mcgs` có đủ ba stage nhưng chưa chạy thật, nên chưa dataset nào có số đo MCGS-SLAM qua tool; camera mắt cá không đi vào SLAM ở mọi dataset, và split có camera mắt cá bị khoá (`requires.camera_models` chỉ có pinhole).

**`eval.mcgs` (mức A; chạy thật một lần ở run #8 đợt 2 tuần 04):** chấm `3dgs_final.ply` trên khung test của split. Căn quỹ đạo keyframe vào pose camera tham chiếu (`reference_camera`, mặc định `image_00`): từ 0.4.0 (`alignment: pose`, mặc định) phép quay lấy từ hướng camera của keyframe, rồi tỉ lệ và phép dịch bình phương tối thiểu trên vị trí; `alignment: position` là Umeyama trên vị trí như trước. Trên đoạn gần thẳng, Umeyama không ràng buộc góc quay quanh hướng đi: W1 tuần 04 lệch 40°, ảnh test vẽ nghiêng (PSNR 13,5 dB so với 19,6 dB khi căn theo hướng, Kaggle 01/12/2026). `ate_rmse_m` vẫn là Umeyama trên vị trí như evo; `mcgs_eval.json` ghi thêm `alignment`, `ate_rmse_m_render`, `orientation_error_deg`. Sau đó đổi pose thật của khung test sang hệ bản đồ (`world → slam = Rᵀ(p − t)/scale`, rồi co 0,2 lần), ghi `views.npz` và chạy `ncore_eval_render.py` của NuRec (gsplat, 3DGUT cho fisheye trong môi trường chính). Ghi `summary.json` (protocol `ncore-0.3`, cùng bộ đo với `eval.ncore`), `frames.jsonl` và `mcgs_eval.json` (ATE, tỉ lệ căn, `held_out`, giới hạn). Chạy sau `train.mcgs` thì `held_out` và camera tham chiếu lấy từ `mcgs_prep.json` trong thư mục model; chạy tay với `--set eval.mcgs.model_dir=<output của demo.py>` (không có file này) thì giữ mặc định cũ (`held_out` `false`, `image_00`). Ghi thêm `coverage` (tỉ lệ điểm ảnh được chấm: chỉ điểm có alpha > 0,9 ngoài mask thân xe) vào `summary.json`, `frames.jsonl`, `mcgs_eval.json`; view không có điểm hợp lệ ghi `null`, không ghi `NaN`. Split có camera chỉ test thì `overall` chỉ tính trên camera đã train và camera chỉ test vào `shifted`, như `eval.standard` (protocol 0.5; `psnr_cc`, `lpips_cc` trống vì không chỉnh màu). Điểm cần đọc kèm: bản đồ chỉ dựng từ ảnh pinhole nên fisheye bị alpha thấp; pose test là pose thật đã căn; SH bậc 0; khung test chỉ "chưa thấy" khi `held_out`. `ncore_eval_render.py` ghi thêm `per_view.json` (kết quả từng view) để dựng `frames.jsonl`; `d2s benchmark` đọc `frames.jsonl` cạnh `summary.json` của stage `eval.*` đã ghi nó.

**Quy ước đầu vào của MCGS-SLAM (đọc mã @147eb3a, 25/11/2026; `external/mcgs/calib.py` dựng theo đó).**
- `streams.py::image_stream`: mỗi thư mục ảnh liệt kê bằng `os.listdir`, sắp theo **số cuối cùng trong tên file**, lấy `[::stride]`; các thư mục ghép theo vị trí trong danh sách, kiểm `|timestamp − t0| < 2e-2` với `timestamp = số trong tên / timescale`. Mọi thư mục phải cùng số ảnh. `options.py`: `--stride` mặc định **3** (phải truyền `--stride 1`), `--stereo` luôn `True`, ảnh co về khoảng 384×512 trừ khi calib có `ht`, `wd`; chế độ đa camera chỉ bật khi có **hơn 2** thư mục.
- `calib.yml`: `intrinsic` một hàng mỗi thư mục `[fx, fy, cx, cy]` (thêm `k1 k2 p1 p2 k3` thì SLAM gọi `cv2.undistort`, nên ảnh đã rectified như KITTI-360 giữ 4 cột), `camera: pinhole`, `baseline`, `T_cami_cam0`, `timescale`. Bảy số SE3 theo lietorch `tx ty tz qx qy qz qw`, biến điểm từ hệ camera tham chiếu (thư mục 0) sang hệ camera đó; hàng 0 của `T_cami_cam0` là đơn vị. Mọi phép biến đổi theo **trục camera OpenCV** (x phải, y xuống, z trước): `prep.mcgs` lấy camera → ego qua `views.rig_cam_to_ego`, nhân `extrinsics/<chỉ số>.txt` với `OPENCV2DATASET` của loader dataset đó (Waymo lưu theo trục camera Waymo; KITTI, KITTI-360, Argoverse, nuPlan là đơn vị). nuScenes, PandaSet lưu extrinsics theo khung nên `prep.mcgs` báo lỗi. Không lấy từ pose camera → world của loader, vì loader Waymo có thể dùng thời điểm chụp riêng từng camera. `prep.mcgs` 0.1.1 đọc thẳng file, nên với Waymo yaw giữa camera thành roll: run #8 tuần 04 (W1) mất thang đo, ATE 78,6 m; cùng đầu vào với trục đúng (Kaggle, 01/12/2026) ATE 3,59 m. Sửa ở 0.1.2.
- Thứ tự thư mục: `[ref, partner, các camera còn lại..., partner]` như mẫu Waymo `calib/100613.yml`, thư mục thứ hai là camera đối tác stereo và nó lặp ở cuối (không phải lỗi gõ); `baseline = T(ref → partner)`, `T_cami_cam0 = [đơn vị, T(ref → thư mục 2), ...]`. Hai camera cũng lặp: `[ref, partner, partner]` (KITTI-360: `image_00`, `image_01`, `image_01`, `baseline ≈ [-0,59, 0, 0, 0, 0, 0, 1]`), vì MCGS-SLAM @147eb3a chỉ bật nhánh nhiều camera khi có hơn hai thư mục, còn nhánh kia gọi `FactorGraph.update(use_scaling=...)` không tồn tại (run #8 tuần 04 hỏng vì vậy). `partner` mặc định là camera gần `ref` nhất theo khoảng cách tâm.

**Đường chạy approach `mcgs` (`prep.mcgs` → `train.mcgs` → `eval.mcgs`; local hoặc GPU thuê, Kaggle và Colab từ chối codebase ngoài).**
- `prep.mcgs` (cache được): chọn camera pinhole của split **trừ camera chỉ test** (tham số `cameras` đặt tay; chọn thẳng camera chỉ test hoặc fisheye là lỗi), xuất `images/<camera_id>/<khung:06d>.<đuôi>` (symlink, không được thì chép), ghi `calib.yml` và `mcgs_prep.json`. Mặc định `held_out: true`: bỏ khung test của camera đã train khỏi mọi thư mục, để điểm đo là điểm trên ảnh SLAM chưa thấy (trước đây `eval.mcgs` mặc định `held_out: false`, điểm là điểm trên ảnh đã thấy). Khung thiếu ảnh ở một camera thì bị bỏ ở mọi thư mục và ghi vào `dropped_frames`, vì MCGS-SLAM đòi mọi thư mục cùng số ảnh. Split có dưới 2 camera pinhole đã train bị khoá ở lúc chọn approach (`Stage.unavailable_reason`).
- `train.mcgs`: `demo.py --calib --imagedir ... --stride 1 --output` trong env MCGS (`mode`: `full` = `--prgbd --jdsa`, `prgbd`, `minimal`; `--buffer` = số khung của `mcgs_prep.json` cộng một, vì bộ đệm video mặc định 215 làm global BA cuối run chết ở `video.nets[ii, ...]` khi số keyframe vượt bộ đệm: run #8 đợt 2 tuần 04 có 757 keyframe; bộ đệm 865 cho cảnh 864 khung dùng khoảng 9,4 GB VRAM lúc tracking, đo bằng `nvidia-smi` trên RTX 4090 24 GB), chép `mcgs_prep.json`, ghi `train_stats.json` (`train_time_s`, `num_gaussians`, `mode`).
- Không có stage xuất `.ply`: bản đồ nằm trong hệ riêng của SLAM, nên R3 "không áp dụng" (`export_applicable: false`).

**Giới hạn cần đọc kèm số đo.** `coverage` thấp nghĩa là PSNR đo trên phần ảnh nhỏ (cao hơn thực tế); pose khung test là pose thật đã căn bằng quỹ đạo keyframe, không phải pose SLAM ước lượng; SH bậc 0; chưa có kiểm tra môi trường `external:mcgs` ở `environment_check` (thiếu bản cài thì `train.mcgs` báo lỗi và chỉ `envs/install_mcgs.sh`).

**Chưa kiểm (cần một lần chạy thật, kế hoạch Task 7):** chiều của `baseline` và `T_cami_cam0` đã khớp với mẫu 100613 và đã chạy được (Kaggle W1, 01/12/2026), nhưng thang đo mét của SLAM trên Waymo vẫn nhỏ hơn thật khoảng 5,4 lần, không trôi (căn Sim(3) nên không chặn eval); `demo.py` có đọc symlink và `calib.yml` do `yaml.safe_dump` ghi không; chạy Waymo 017 (49 khung, `every8`, ba camera trước) rồi KITTI-360 `drive_0003` khung 0–863 (B2); so với số Kaggle (Waymo 100613: ATE 1,19 m, PSNR keyframe 26,81 dB; PSNR test phải thấp hơn PSNR keyframe). Notebook Kaggle cho MCGS-SLAM chưa làm.

### 2.20 Renderer L2 của dòng DriveStudio bọc `trainer.forward(novel_view=True)`; video quỹ đạo mới là stage `render.novel`, mỗi lần render giữ trong thư mục riêng

**Khái niệm.** L2 (SPEC mục 4) là render được ảnh từ pose camera bất kỳ qua `Renderer` (CONTRACTS mục 8). Code đã có ba đường render từ pose tuỳ ý:
- `trainer.forward(image_infos, camera_infos, novel_view=True)` (`recon/trainers/base.py`): đường mà video novel của train (`recon/rendering/videos.py`, `render_novel_views`) dùng; `image_infos`, `camera_infos` cho camera ảo do `PixelSource.prepare_novel_view_render_data` (`recon/data/base/pixel_source.py`) dựng: co K theo kích thước, đổi mô hình camera (pinhole, fisheye OpenCV, F-theta), tia từng pixel, `egocar_masks` cho tia không hợp lệ, `img_idx`, `frame_idx`, `normed_time`. Bỏ CamPose với pose mới, gom Gaussian mọi lớp, rasterize theo `render_cfg` của run (3DGS, 3DGUT, 3DGEER), cộng bầu trời, áp `AffineTransform`; nhận `camera_to_world_end` và `shutter_type` cho rolling shutter (`process_camera`).
- `make_viewer_render_fn` (`recon/tools/viewer.py`): viewer GPU và frame server (`recon/tools/frame_server.py`) dùng; tự gom Gaussian và gọi `rasterization` với tham số lấy từ giao diện viser.
- `Scene.render` của server gRPC (`sim/server/sensorsim.py`): chỉ cho PLY của Instant NuRec.

**Lý do.**
- Đường thứ nhất là đường đánh giá dùng (eval gọi cùng `trainer.forward`), nên ảnh L2 tại pose gốc phải trùng ảnh đánh giá; bọc nó thì không phải tách code khỏi `viewer.py` (2.523 dòng) và không đụng viewer đang chạy.
- Thời gian: `MultiTrainer`, `SingleTrainer` chọn khung bằng `argmin |normalized_timestamps - normed_time|` với `normalized_timestamps = linspace(0, 1, F)`, tức là khung gần nhất. Renderer đổi `timestamp_us` sang chỉ số khung gần nhất theo dòng thời gian của cảnh (`timestamps.txt` khi có), rồi đưa đúng `normed_time` của khung đó; không nội suy giữa hai khung, vì người SMPL và Gaussian biến dạng không nội suy được.
- Hệ toạ độ: ở L2, pose đi vào và ra `Renderer` ở **hệ world gốc của run** (`drivestudio_world` với dòng DriveStudio, như `cameras.json` và PLY; CONTRACTS mục 7), không phải hệ `world` theo quy ước NCore của CONTRACTS mục 1. Đầu ra của mọi loader đã cùng một dạng (`camtoworlds` trục OpenCV, mét, cùng `cam_infos`, `image_infos`), nhưng gốc và trục của world vẫn tuỳ loader (nuScenes: camera trước ở khung đầu, trục lên `-y`; Argoverse 2, PhysicalAI: xe ở khung đầu; Waymo: trục lên `+z`). Mọi quỹ đạo L2 dựng từ pose camera của chính run (`cameras.json`), nên không cần đổi hệ. Đổi sang hệ NCore làm ở L4 bằng **một** hàm chung tính từ đầu ra của loader, như `reports/rig.json` đã làm (CONTRACTS mục 3.3), không cần hàm riêng cho từng loader; độ chính xác của trục tới và gốc rig (giữa trục sau, trên mặt đất) xét lúc đó.
- Video quỹ đạo mới là một stage thêm vào run đã xong (như `render.carla`, `render.nurec_video`), chạy qua `reset_stage` và hàng đợi run: có sẵn log, huỷ, đo thời gian và VRAM, và GPU không bị tranh với run đang train vì hàng đợi chạy lần lượt từng run. Để so được nhiều quỹ đạo trên cùng một run, mỗi lần render ghi vào một thư mục con `render.novel/<render_id>/`, và stage khai `keep_outputs = True` (CONTRACTS mục 5.1): `reset_stage` chỉ xoá file `done` của stage, không xoá thư mục, nên các lần render trước còn nguyên. Stage đồng thời khai `affects_run_status = False` (CONTRACTS mục 5.1, 6.2): một lần render lỗi (hết VRAM, huỷ giữa chừng, quỹ đạo sai) chỉ ghi `failed`/`cancelled` và `error` lên chính stage `render.novel`, không làm run đã train thành công bị đánh dấu lỗi trong danh sách run và không làm mất nút render trên Studio. Xoá một lần render bằng `d2s render delete` hoặc nút trên Studio. Không làm thành việc nền riêng (`BackgroundJobs`), vì việc nền chạy song song với hàng đợi run và sẽ tranh GPU với run đang train.

**Ưu điểm.**
- Một đường render cho eval, video novel và L2; ảnh L2 tại pose gốc so được từng pixel với ảnh đánh giá.
- `DriveStudioRenderer` là lớp mỏng; năm approach `codebase: drivestudio` dùng chung.
- Stage mới không đòi sửa engine, Studio hay server cho từng approach (nguyên tắc O).

**Phát quỹ đạo đã render trong viewer.** `ViewerPage.tsx` đọc `trajectory_url` từ API danh sách render; `viewer/renderedTrajectory.ts` đổi pose quaternion wxyz sang ma trận OpenCV theo hàng, kiểm hệ `drivestudio_world`, camera nguồn và phạm vi khung. Bộ đếm phát chạy theo thứ tự pose và FPS của video; chỉ số `poses[].frame` quyết định thời gian của xe/người và chỉnh màu, nên đoạn bắt đầu sau khung 0 hoặc thưa khung không bị lệch. Đọc lại file đã lưu, không tái dựng đường từ offset và không thêm worker; đổi lựa chọn bỏ phản hồi tải cũ. Viewer phối cảnh chỉ tái hiện đường đi, không tái tạo méo fisheye. Bộ chọn đường camera xếp 2×2 để nhãn không xuống dòng; danh sách quỹ đạo và thông báo dùng control, `Note`/`ErrorBox` của Studio. Panel kính luôn dùng cả nền lẫn màu nhấn của bảng màu tối, kể cả khi trang chính ở chế độ sáng.

**Nhược điểm.**
- Viewer GPU và frame server vẫn dùng đường riêng; ảnh của chúng có thể khác ảnh L2. Chuyển chúng sang `Renderer` là việc sau.
- Thêm một thuộc tính stage (`keep_outputs`) vào engine; chỉ `reset_stage` dùng nó. Khi model của run đổi (chèn stage như `train.nurec_refine`), `insert_stage` vẫn xoá cả thư mục `render.novel`, vì video cũ không còn đúng model.
- Mỗi lúc một run chỉ render một quỹ đạo: bấm render lần hai khi lần trước chưa xong thì bị từ chối (`409`), như mọi việc khác trên run.
- Script tiền xử lý gốc của DriveStudio (nuScenes, Waymo, Argoverse 2, PandaSet, nuPlan, KITTI) không ghi mốc thời gian, vì trainer DriveStudio chỉ dùng chỉ số khung (`normalized_timestamps = linspace(0, 1, F)`); chỉ converter do nhóm viết (KITTI-360, PHENIKAA) và PhysicalAI ghi `timestamps.txt`. Từ 28/11/2026 mọi converter ghi file này (CONTRACTS mục 2.1): sửa thêm vào script gốc, không đổi ảnh, pose, LiDAR. Cảnh ingest trước đó ghi bù bằng `d2s scene timestamps`; trong lúc chưa ghi bù, renderer dùng mốc giả 10 Hz ở bên trong (ảnh không đổi, vì trainer chỉ dùng chỉ số khung) và `trajectory.json` chỉ ghi `frame`.
- Pose càng xa quỹ đạo đã quay thì ảnh càng xấu; đó là giới hạn của model, Studio ghi rõ để người xem không hiểu nhầm là lỗi renderer.
- Nạp trainer cần dữ liệu cảnh trên máy (pose, calib, mask, SMPL trong cache) như viewer GPU; run Kaggle cần `d2s kaggle scene-files` trước.

**Chase camera, đo vùng trống và Fixer cho `render.novel` (02/12/2026).** Ba tuỳ chọn thêm vào `render.novel`, đều mặc định tắt hoặc chỉ ghi thêm số đo:
- `preset: chase` (`sim/chase.py`): camera bay sau xe kiểu dashsplat/Tesla Reality View, công thức lấy từ `viewer/README.md` của repo R44VC0RP/dashsplat (commit 56c652f): pivot 0,8 m trên mặt đường, 1 m sau camera nguồn; camera cách pivot 16,2 m cộng 0,4 % mỗi m/s tốc độ (tối đa 25 m/s), góc nâng 16,9°, ngẩng thêm 5,3° (pitch −11,6°), hướng xe làm mượt Gaussian σ 0,25 s, ảnh mặc định 1024×576 (cỡ Fixer), FOV dọc 50°. Pose dựng từ quỹ đạo camera nguồn trong `cameras.json`, không đổi hệ (giữ quy tắc "mọi quỹ đạo L2 dựng từ pose của chính run"). Độ cao mặt đường: render độ sâu của camera nguồn ở cỡ nhỏ (rộng 320 px) tại khoảng 20 khung, lấy dải ảnh sát đáy, trung vị các điểm thấp hơn camera 0,5–4 m, nội suy và làm mượt; renderer không trả độ sâu hoặc camera nguồn không phải pinhole thì giả định camera cao 1,6 m (`coverage.assumed_road_height`). Trục lên suy từ `cameras.json` như `export.ply_world`.
- Đo vùng trống (`sim/coverage.py`): `DriveStudioRenderer` trả thêm `alpha` (độ phủ của Gaussian trước khi cộng trời, `opacity` của trainer). Mỗi lần render ghi `coverage` vào `novel.json`: tỉ lệ pixel alpha < 0,5 ("trống") của cả ảnh, và với camera pinhole, tỉ lệ pixel mặt đất trong 40 m bị trống hoặc mỏng (alpha < 0,9). Đây là con số dashsplat dùng ("53,1 % mặt đất trong 40 m là predicted") và cho biết mô hình sinh phải vẽ bao nhiêu.
- `fixer: true` (`external/fixer`, `sim/novel_fixer.py`): stage ghi ảnh render và alpha từng khung ra `fixer_frames/`, chạy Fixer (venv riêng, như `train.nurec_refine`), rồi `python -m drive2sim.sim.novel_fixer` trộn và ghi `novel_fixer.mp4`, thêm mục `fixer` vào `novel.json`; `fixer_frames/` bị xoá khi xong, trừ khi đặt `keep_frames: true` (CLI `--keep-frames`) để `scripts/novel_metrics.py` đo. Với `preset: chase`, `chase_distance_m`, `chase_elevation_deg`, `chase_shift_right_m` (CLI `--chase-distance --chase-elevation --chase-shift-right`) đổi rig chase mặc định, dùng để dựng rig "chưa thấy" (lùi 12 m, cúi 24°, dời phải 1,5 m). `fixer_mode: full` dùng nguyên ảnh Fixer; `holes` trộn `alpha · render + (1 − alpha) · Fixer`, chỉ thay chỗ splat phủ ít. `fixer_dtype`: script gốc của Fixer cố định bf16 và `torch.compile`, không chạy được trên T4 (không bf16, Triton không biên dịch bf16 cho sm_75), nên `run_fixer.py --dtype` chạy vòng lặp riêng không compile; `auto` dùng bf16 nếu GPU hỗ trợ, không thì fp16 rồi fp32 khi ảnh ra phẳng (NaN, đen).

Lý do và số liệu (thử nghiệm ngoài repo, `Claude outputs/dashsplat_lite/` trong thư mục Phase 3: renderer numpy trên gói `export.preview`, khớp gsplat 35,2 dB; Fixer trên Kaggle T4):
- Chase view trên W1 (`182d`, Waymo) và A3 (`67b7`, KITTI-360): mặt đất trống 3,8 % và 7,4 % (bỏ 2 giây đầu: 2,2 % và 5,4 %), mỏng khoảng 19 %; dời ngang ±2 m gần như không trống. Phần mặt đất trong chase view chưa camera nào chụp (bỏ qua che khuất) gần 0 % sau 2 giây đầu. Nghĩa là chase view của run OmniRe chủ yếu nhoè, không thủng; khác 53 % của dashsplat vì dashsplat tính mọi hướng quanh xe. 2 giây đầu trống nhiều (59–80 % ở khung 0) vì camera đứng sau điểm bắt đầu ghi.
- Fixer trên T4: fp16 ra ảnh đen, fp32 chạy 1,5 s/ảnh 1024×576, VRAM đỉnh 3,3 GB. Fixer sửa vùng trống mạnh gấp 3–4 lần vùng đã phủ (|Δ| 0,082 so với 0,028 trên W1). Dọn nhoè tốt trên đường cao tốc, nhưng vẽ lại vạch kẻ đường (vạch dài hơn, vạch lề thành liền), biến ruộng thành hoa văn ô lưới, xe thành khối trơn trên A3, và chỉ tô xám phẳng chỗ trống lớn. Vì vậy có chế độ `holes`, và video Fixer ghi riêng, không thay `novel.mp4`.

Ưu điểm: không thêm stage hay route (tham số mới của `render.novel`, đi qua `POST /api/runs/{id}/renders` sẵn có); `chase.py`, `coverage.py` chỉ cần numpy nên test được ở `.venv` nhẹ; số đo vùng trống có cho mọi lần render, kể cả render cũ không đổi (trường tuỳ chọn).

Nhược điểm và giới hạn:
- Thêm khoảng 20 lần render độ sâu nhỏ mỗi lần render (ước tính dưới 2 giây; chưa đo trên GPU). Ước lượng mặt đường giả định dải sát đáy giữa ảnh camera nguồn là mặt đường; có xe ngay trước mặt ở nhiều khung thì độ cao lệch (lấy trung vị, làm mượt để giảm).
- Chase chỉ có pose; chưa có mô hình xe ego như dashsplat (người xem thấy chỗ trống dưới xe), và với run có `DeformableNodes`/người, người vẫn được render vì đi qua `trainer.forward`.
- Fixer có thể vẽ sai nội dung (xem trên); điểm có Fixer không vào bảng benchmark. Vòng Fixer chưa chạy thật trong `render.novel` trên GPU (chỉ thử ngoài repo trên Kaggle); `run_fixer.py --dtype` dựa trên `load_and_compile_model`, `process_single_image` của Fixer commit `b39dfca`.
- Chưa có Difix-ref (dùng ảnh thật gần nhất làm tham chiếu, ít bịa vạch sơn hơn theo dashsplat: precision 0,54 so với 0,32); để sau.
- Ở chế độ viewer (`viewer=True`), loader (`StandardCameraData`) không nạp ảnh RGB nên không dò `dark_angle` từ ảnh. Đo thực tế (28/11/2026, Quadro T2000 4 GB, env `drive2sim`):
  - KITTI-360 (`runs/kitti360_drive0003_v3/omnire/20261121-030815-omnire-82bc`, 700×700, so với loader `viewer=False` trên `data/kitti360_0003_local` cùng calib `intr_diff=0`): `image_02` có `lens_limit = 1,678 rad` (96,14°), `dark_angle = 1,763 rad` (101,00°), `fisheye_renderer_max_angle = 1,536 rad` (88,01°) → `max_angle` hiệu lực ở viewer và lúc train đều là `1,536 rad` (315.925/490.000 px `valid`, chênh **0 pixel**); `image_03` có `lens_limit = 1,615 rad` (92,53°), `dark_angle = 1,763 rad` (101,00°) → hiệu lực đều là `1,536 rad` (316.694/490.000 px `valid`, chênh **0 pixel**). Ảnh pose gốc khung 20 kiểm viền: `/home/lqaq/.gemini/antigravity-cli/brain/bc8469bf-f13a-429c-aa27-fb7fef95f025/scratch/l2_acceptance/kitti360_82bc_f20_image_02_orig_border_check.png` và `.../kitti360_82bc_f20_image_03_orig_border_check.png`.
  - PHENIKAA (`data/phenikaa_complex-city`, `CAM_F_F`, 10 khung đầu): `lens_limit = 1,571 rad` (90,00°), `dark_angle = 1,580 rad` (90,50°), `fisheye_renderer_max_angle = 1,536 rad` (88,01°) → hiệu lực đều là `1,536 rad` (chênh **0 pixel**).
  - Vì vậy chưa ghi `max_angle` hiệu lực vào `cameras.json` (tránh thêm cảnh báo thừa cho run cũ). Phải làm lại (ghi `max_angle` hiệu lực vào `cameras.json` lúc train và ưu tiên đọc trong `DriveStudioRenderer.camera()`) khi gặp camera mắt cá có `dark_angle` dưới 88° hoặc khi renderer bỏ trần 88°.

**Số đo nghiệm thu (28/11/2026, Quadro T2000 4 GB, env `drive2sim`):**
- OmniRe 3DGS (`runs/nuscenes_scene-0061/omnire/20261114-123210-omnire-f8a6`, split `front3`, 800×450): khớp đường eval trên 3 khung test × 3 camera với PSNR 97,33–inf dB (lệch tối đa 1/255), khớp đường video novel cũ với PSNR inf dB (lệch 0); nạp 4,72 s, render trung bình 125,8 ms/khung, VRAM đỉnh 1043,0 MiB; từ chối `opencv_fisheye` bằng `ValueError`; `synthetic_timeline = False` (`dt0 = 99,98 ms`).
- StreetGS 3DGS (`runs/nuscenes_scene-0061/streetgs/20261116-043455-streetgs-ccec`, split `front3`, 800×450): khớp đường eval trên 3 khung test × 3 camera với PSNR 94,32–108,47 dB (lệch tối đa 1/255), khớp video novel cũ với PSNR inf dB (lệch 0); nạp 1,30 s, render trung bình 75,4 ms/khung, VRAM đỉnh 712,8 MiB; từ chối `opencv_fisheye`.
- OmniRe 3DGUT (`runs/kitti360_drive0003_v3/omnire/20261121-030815-omnire-82bc`, split `every10_fisheye2`, 700×700, cảnh Kaggle không có `images/`): nạp 3,56 s, render được cả camera `image_02` gốc và camera ảo `opencv_fisheye` 640×640 `fov=150°` ở 155,2 ms/khung, VRAM đỉnh 672,9 MiB (`synthetic_timeline = False`, `dt0 = 100,00 ms`).

### 2.21 Kiểm tra package ở biên reader và giữ kết quả chính khi hậu xử lý lỗi

**Vấn đề:** bộ chọn CARLA chỉ kiểm phiên bản và camera, trong khi reader dùng danh sách phiên
bản riêng; package thiếu chuyển động vẫn được chọn. `render.novel` dùng cùng rollback cho render
và Fixer nên lỗi bước sau xoá cả video gốc đã xong.

**Quyết định (04/12/2026):** `sim/package_validation.py::validate_package` dùng schema `Preview`
và quy tắc cùng loại/major của tool, kiểm đặc tính reader hỗ trợ, tham chiếu file nằm trong gói,
pose/nội tham số hữu hạn, số khung, track và timeline. Bộ chọn CARLA, bộ dựng USDZ và
`PackageScene` cùng gọi nó; không kiểm theo tên method. `omitted` ngoài những thiếu sót trình bày
đã định nghĩa (`fisheye`, `sky`, `per_camera_color`), hoặc actor chỉ có box, chặn đường package.
Run L2 còn checkpoint được dùng đường `--run`; không tự làm mất chuyển động để tiếp tục render.
File Gaussian và các mảng binary được kiểm sâu lúc reader nạp, không nạp GPU trong danh sách run.
Đường chọn tự động yêu cầu thiết lập render được ghi tường minh; reader legacy với USDZ sẵn có
giữ mặc định cũ. Timestamp thật của package phải khớp giá trị trong USDZ.

Với `render.novel`, video, quỹ đạo và metadata hoàn tất là ranh giới kết quả chính. Lỗi/hủy trước
ranh giới vẫn dọn thư mục dở; sau ranh giới giữ video và ảnh trung gian, ghi `postprocess_error`
vào `novel.json`, đồng thời stage vẫn `failed`/`cancelled`. Chạy tiếp cùng `render_id` và đúng
tham số tái sử dụng kết quả chính; yêu cầu khác không được ghi đè kết quả đó. Hậu xử lý thành công
xoá lỗi trong metadata. `d2s render novel` vẫn trả lỗi khi chưa hoàn thành tất cả đầu ra yêu cầu; Studio hiện
video gốc và cảnh báo riêng trên kết quả.

**Ưu điểm:** cùng quyết định ở UI/stage/reader; bảo toàn nguồn cho mọi lỗi bước dẫn xuất, không
chỉ OOM của Fixer; không thêm workflow engine hoặc đổi thuật toán thời gian.

**Chi phí và giới hạn:** đọc thêm JSON metadata khi chọn package, từ chối package mất chuyển
động thay vì giả vờ đầy đủ. Không chứng minh độ khớp ảnh hoặc hỗ trợ thêm biểu diễn mới. Không
nội suy thời gian, không đổi môi trường CARLA, SPZ hay thuật toán Fixer trong đợt này.

**Kiểm thử:** `.venv` nhẹ dùng `pytest.importorskip` ở test cần thư viện tùy chọn. Extra
`test-numeric` và `make test-numeric NUMERIC_PYTHON=...` kiểm NumPy, imageio, ffmpeg, OpenCV trước
khi chạy test số học/video CPU; thiếu phụ thuộc làm lệnh lỗi, không bỏ qua âm thầm. `make test-gpu`
kiểm phụ thuộc số học/render rồi chạy cả suite trong môi trường GPU.

### 2.22 Nối artifact chuẩn bị cảnh, đường CARLA và video L3 (05/12/2026)

- **Vấn đề:** Studio/CLI chưa truyền artifact vào `prep.road`; writer CARLA chưa dùng road;
  worker FCOS3D dùng contract camera/API cũ; video L3 bị buộc qua kiểm gói mô phỏng đầy đủ.
- **Quyết định:** chọn đầu vào theo khoá cache tường minh qua `SceneEnricher.resolve_inputs`.
  Kiểm cùng cảnh, đúng loại và hoàn tất trước khi chạy; khoá đầu vào tham gia khoá cache stage.
  `render.carla.road_cache_key` đi qua cả nguồn package và renderer L2. `road.store.road_for_run`
  suy T_scene_run từ camera chung tại đầu/giữa/cuối split, kiểm sai số vị trí ≤ 0,05 m và ma trận
  quay với atol 1e-3; chỉ nhận phép căn cứng giữ z-up. Không căn được thì báo lỗi, không xuất map lệch.
- **Video:** `prepare_video_scene` chỉ dựng metadata camera/timeline cho video xem trước.
  `PackageScene(preview_only=True)` cho vẽ phần đã xuất, vẫn kiểm file, pose và số khung.
  Cấu hình render thiếu được khôi phục từ config của chính run; renderer 3DGS cũ lấy từ lựa chọn
  đã lưu trong run.json. Camera cũ lấy loại ống kính và hệ số méo từ cảnh gốc. Không đoán dữ liệu
  vắng. `validate_package` mặc định vẫn kiểm nghiêm ngặt cho mô phỏng.
- **Ưu điểm:** giữ nguyên gói/nhãn gốc, chọn artifact tái lập được, khép hai đường xuất CARLA,
  video dùng được với package cũ mà không cần nạp checkpoint hoặc train lại.
- **Nhược điểm và giới hạn:** phục hồi video cũ cần config và calibration gốc; thiếu thì phải
  xuất lại gói. World đổi trục trọng lực hoặc CamPose không cùng phép căn cứng bị từ chối khi gắn
  road. Video xem trước vẫn thiếu thành phần mà exporter đã bỏ, có ghi rõ trong provenance.
- **FCOS3D:** worker nhắm API MMDetection3D 1.4.0: `CameraFrame.intrinsics` → K,
  `data_list/images/CAM_FRONT/cam2img`, kết quả là một Det3DDataSample. Chỉ nhận pinhole đã khử
  méo; box camera bottom-center đổi về tâm hình học world, yaw quanh z. Cross-camera NMS dùng
  BEV AABB xấp xỉ. Chưa có phép đo chất lượng suy luận model thật trong đợt sửa này.

### 2.23 NuRec đầy đủ chạy bằng Apptainer khi không dùng được Docker (08/12/2026)

- **Khái niệm:** Apptainer (trước là Singularity) chạy container bằng chính user của máy, không
  cần daemon hay quyền root; dựng image từ image Docker/OCI và một file định nghĩa `.def`; `--nv`
  gắn driver NVIDIA của máy vào container. Có bản cài không cần root
  (`install-unprivileged.sh`), cần user namespace không đặc quyền của nhân Linux.
- **Vấn đề:** NuRec của NVIDIA chỉ hướng dẫn chạy trong Docker. Máy lab dùng chung có Docker
  nhưng tài khoản không thuộc nhóm `docker` và không có sudo, nên nút cài NuRec đầy đủ báo lỗi
  và nhánh Hybrid "Instant NuRec + NuRec" không chạy được.
- **Quyết định:** `full.container_runtime` chọn Docker khi dùng được và đã có image
  `nurec_dev:local`, sau đó Apptainer khi có `nurec_dev.sif` (thư mục `<D2S_NUREC_FULL_DIR>-apptainer`);
  `tools/nurec_dev.sh` có hai nhánh với cùng lệnh bazel. `envs/install_nurec_full.sh` bước 2 tự
  chọn: Docker như cũ, hoặc cài Apptainer không cần root (kèm `tools/rpm2cpio.py` khi máy thiếu
  `rpm2cpio`), tải image nền bằng `tools/fetch_oci.py` (tải tiếp được; `apptainer pull` lỗi
  `PROTOCOL_ERROR` ở lớp 6,2 GB), dựng `nurec_dev.sif` từ `tools/nurec_dev.def` (bản Apptainer của
  `Dockerfile-dev.build`, bỏ phần tạo user, sudo). Máy chỉ cài phần tính toán của driver thì thiếu
  `libnvidia-encode`, mà `nurec_tools` nạp ngay khi khởi động: bộ cài giải nén thư viện này từ gói
  driver cùng phiên bản (không cài driver) và gắn vào container.
- **Sửa chung cho cả hai nhánh:** `nurec_dev.sh` ghi `nurec.bazelrc` như script của NVIDIA (mở thư
  mục ccache và HOME build cho sandbox của bazel); trước đây file rỗng nên CMake của gsplat dừng ở
  `ccache: error: Read-only file system`. Clip liên kết vào `data/` của stage nên thư mục đích
  của liên kết (cache `prep.ncore`) cũng được gắn vào container. Clip KITTI-360 không có thông số
  cấu tạo LiDAR nên `train.nurec_full` 0.2.0 dùng preset `car2sim_6cam_unstructured_lidar` (tia đo
  được), góc nhìn dọc HDL-64E −24,8°…+2,0° (datasheet, chưa kiểm với tài liệu KITTI-360) và tắt mẫu
  bắn tia khi xuất USDZ (cần tia không phản hồi, clip không có; chỉ dùng khi mô phỏng LiDAR). Từ
  0.2.1, việc tắt này phải do người dùng đặt `export_lidar_firing_patterns=false` tường minh
  (CONTRACTS, mục tham số xuất mẫu tia); để mặc định thì stage báo lỗi trước khi chạy NuRec.
- **Riêng Apptainer:** không tách không gian tiến trình, nên server bazel còn sống sau khi
  container tắt mà mất hệ file; `--max_idle_secs=10` cho server tự tắt.
- **Ưu điểm:** chạy được trên máy dùng chung không có sudo; cùng mã nguồn, cùng lệnh, cùng cache
  bazel với nhánh Docker; Docker vẫn là đường chính khi dùng được.
- **Nhược điểm:** bộ cài dài và phụ thuộc mạng hơn (Apptainer từ EPEL, image nền 11 GB, gói driver
  khoảng 400 MB khi thiếu NVENC); lúc dựng cần khoảng 40 GB trống, giữ lại `.sif` 12 GB;
  `nurec_dev.def` phải sửa theo khi NVIDIA đổi `Dockerfile-dev.build`; cần user namespace không đặc
  quyền.
- **Kiểm chứng:** máy lab (RTX 6000 Ada 48 GB, driver 580.126.20, 07–08/12/2026): cài Apptainer
  1.5.5 không cần root, dựng `.sif`, build `//:run //apps:nurec_tools`; `install_nurec_full.sh
  --from 2` tự chọn Apptainer, bỏ qua phần đã có, build xong. Run `nurec_hybrid_full` qua
  `d2s run start` đi trọn 5 stage trên KITTI-360 0002 (41 phút; PSNR 16,50, SSIM 0,635, LPIPS
  0,569 trên khung test chưa thấy; runbook mục E). Lần chạy đó lộ thêm lỗi Apptainer không gắn
  được thư mục chưa có (`outputs/`), đã sửa bằng `mkdir -p` trước khi gắn. Chưa chạy: nhánh Docker
  của bộ cài, các bước cài Apptainer, tải image nền và lấy NVENC trên một máy sạch (đã làm tay
  từng bước trên máy lab).

## 3. Cấu trúc repo đích

```
drivestudio_plus/                          branch drive2sim
├── data/                                  (không commit) dữ liệu
│   ├── <dataset>/raw/                     dữ liệu gốc tải về, giữ nguyên cấu trúc chính thức (vd. data/nuscenes/raw/, data/kitti360/raw/); đưa cho d2s scene ingest
│   └── <scene_id>/                        cảnh đã ingest (CONTRACTS mục 2.1), vd. data/nuscenes_scene-0061/
├── cache/  runs/                          (không commit) kết quả dùng chung của stage, kết quả từng run (CONTRACTS mục 5, 6)
├── pyproject.toml                         package drive2sim; pip install -e .
├── README.md, README_VN.md               giới thiệu tool và hướng dẫn bắt đầu (tiếng Anh, tiếng Việt)
├── requirements.txt                       thư viện nặng (PyTorch, gsplat-geer, ...)
├── docs/
│   ├── datasets/                          hướng dẫn tải và tiền xử lý: <dataset>.md, human_pose.md; overview.md (so sánh camera, độ dài cảnh, quãng đường)
│   ├── experiments/                       SUMMARY.md: tổng hợp benchmark, thí nghiệm và quy trình chạy trên máy thuê; local/*.json: số đo laptop
│   ├── methods/                           ghi chú phương pháp: 3dgeer.md, fastgs.md, fastergs.md, densify_3dgut.md (densify và ngưỡng của 3DGUT), omnire_node_gather.md (gom Gaussian theo node của OmniRe)
│   ├── media/                             hình cho README
│   ├── drivestudio.md                     dùng thẳng script DriveStudio, ghi chú bản fork (chuyển từ README cũ)
│   └── drive2sim/                         SPEC.md, ARCHITECTURE.md, CONTRACTS.md, SIM_PACKAGE.md, ROAD_DATA.md
├── drive2sim/
│   ├── paths.py                           đường dẫn tới assets/ và configs/ trong package
│   ├── assets/                            ego_masks/<dataset>/<camera>.png, scene_lists/<dataset>_*.txt
│   ├── configs/
│   │   ├── methods/                       config method: <method>[_<biến thể>].yaml; paper_legacy/
│   │   └── datasets/                      <dataset>/<số camera>cams.yaml
│   ├── recon/                             mã tái dựng (từ DriveStudio)
│   │   ├── data/                          đọc dữ liệu đã tiền xử lý để train
│   │   │   ├── base/                      pixel_source, lidar_source, scene_dataset, split_wrapper
│   │   │   ├── loaders/                   standard.py (KITTI-360, PHENIKAA) và loader riêng của dataset DriveStudio (mục 2.4)
│   │   │   ├── driving_dataset.py
│   │   │   ├── split_indices.py           chỉ số ảnh train/test, có camera chỉ test (thuần Python)
│   │   │   └── dataset_meta.py
│   │   ├── preprocess/                    dữ liệu gốc → thư mục DriveStudio
│   │   │   ├── run.py                     điểm vào: python -m drive2sim.recon.preprocess.run --dataset <dataset>
│   │   │   ├── <dataset>/                 process.py, human.py, preview.py; waymo/download.py; utils.py khi cần
│   │   │   ├── masks/                     segformer_mmseg.py, segformer_hf.py
│   │   │   ├── smpl/                      run.py, extract.py, postprocess.py
│   │   │   └── multiprocess.py
│   │   ├── models/                        gaussians/, nodes/, modules.py, losses.py, human_body.py
│   │   ├── trainers/                      base.py, single.py, scene_graph.py, screen_grad.py (densify 3DGUT theo gradient tương đương pixel)
│   │   ├── rendering/                     videos.py
│   │   ├── utils/                         camera, geometry, logging, misc, visualization, backup
│   │   └── tools/                         train.py, eval.py, viewer.py, export_ply.py, gather_results.py (thay dần bằng stage và CLI)
│   ├── road/                              backends.py, lidar_traj.py, xodr.py, store.py (G4)
│   ├── core/                              identifiers.py, schema.py, files.py, split.py, camera.py (khớp Mei → OpenCV fisheye), sensors.py (CanonicalSensorReader universal cho LiDAR đa cột và 4 mô hình camera) (đã có); transforms.py (chưa có)
│   ├── ingest/                            detect.py (source inspect), dispatch.py (chọn chuỗi), drivestudio.py (converter chung cho 7 dataset), kitti360.py, kitti360_boxes.py, phenikaa.py, phenikaa_tracking.py, custom.py, custom_boxes.py (chuẩn hoá lớp, tracking, mask động kể cả ftheta), probe.py, checklist.py (bảng kiểm 12 vai trò & kiểm định role_overrides), readers/, ego_masks.py, images.py, manifest.py, reports.py, validate.py, maps/ (nuplan.py, geopackage.py, projection.py: HD map → map/lanes.json)
│   ├── stages/                            commands.py, scene_view.py; prep/ (masks_segformer, smpl, smpl_release, ncore, mcgs, observations), train/ (drivestudio, nurec, nurec_refine, mcgs, xsim), eval/ (standard, ply, ncore, mcgs, xsim), export/ (ply_world, nurec_ply, preview), render/ (carla, novel, nurec_video); init/ (khung)
│   ├── engine/                            stage.py, registry.py, resolve.py, approaches.py, workdir.py, scenes.py, cache.py, enrich.py (SceneEnricher chạy stage cấp cảnh dùng chung cache với run), run.py, report.py, benchmark.py, chunked.py, readiness.py, housekeeping.py (xoá, dọn cache), pack.py (gói bàn giao), remote.py (phần chung của executor Kaggle và Colab)
│   ├── approaches/                        omnire.yaml, streetgs.yaml, pvg.yaml, deformablegs.yaml, beziergs.yaml, nurec.yaml, mcgs.yaml, xsim.yaml (tạm tắt)
│   ├── kaggle/                            client.py, bundle.py, executor.py, packing.py (gói output), ingest.py (ingest trên Kaggle), names.py (tên notebook và dataset, CONTRACTS mục 10.1), setup.py, templates/run.ipynb, templates/ingest.ipynb
│   ├── colab/                             client.py, executor.py, setup.py, accounts.py, account_helper.py, drive.py, templates/job.sh (mục 2.16)
│   ├── sim/                               renderer.py, drivestudio_renderer.py (L2), package_scene.py (cảnh từ gói xem trước), package_validation.py (kiểm hợp đồng gói), package_check.py (đo PSNR gói vs renderer theo camera), carla_scene.py, carla_package.py, carla_drivestudio.py, carla_nurec.py, carla_drive.py, road_map.py (bản đồ làn vào gói), opendrive_lanes.py (map.xodr nhiều làn), trajectory.py, chase.py, coverage.py, render_video.py, novel_fixer.py, model_files.py, server/sensorsim.py (L4); actors.py (L3 gói), package_video.py (video gói có phiên bản)
│   ├── studio/                            api/ (app.py, state.py, events.py, jobs.py, kaggle_watch.py, colab_watch.py, remote_watch.py, carla_drive.py, ego_mask_tool.py, sam2_worker.py, routes/<nhóm>.py); frontend/ (Vite + React: src/pages/, src/components/, src/viewer/, src/live.tsx, src/locales/, src/api/generated/, dist/ đã build); viz/ (khung)
│   ├── external/                          nurec/ (Instant NuRec, tools/ chạy bằng Python của NuRec; full.py và tools/nurec_dev.sh, nurec_dev.def, fetch_oci.py: NuRec đầy đủ qua Docker hoặc Apptainer, mục 2.23), mcgs/ (MCGS-SLAM), fixer/ (run_fixer.py, te_shim/), xsim/ (tạm tắt)
│   ├── scripts/                           công cụ phát triển chạy một lần: make_demo.py, check_kitti360_projection.py, convert_custom_scene.py, data_acceptance.py, fisheye_angle_bands.py, setup_benchmark_week04.py, video_layouts.py, setup_long_fullopt.py, chunked_novel.py, novel_metrics.py, compare_long.py, nurec_sky_eval.py
│   └── cli/                               main.py, output.py; source.py, scene.py, split.py, approach.py, run.py, render.py, report.py, benchmark.py, export.py, pack.py, cache.py, libraries.py, kaggle.py, colab.py, studio.py, schema.py
├── third_party/                           smplx (pip -e, import smplx); Humans4D (submodule, import hmr2); ncore (submodule, tag v19.9.0: converter NCore); gsplat-geer (submodule, fork `awun0105/3dgeer` nhánh `drive2sim`: gsplat-geer của Bosch `f15cee2` + `glm` + kỹ thuật kernel Faster-GS, cài bằng `envs/install_main.sh` bước 4)
├── envs/                                  main.yml (conda: Python 3.10), install_main.sh (cài môi trường chính, dùng chung cho Kaggle), install_cuda.sh (CUDA 12.8 riêng khi nvcc của máy khác major), install_nurec.sh, install_mcgs.sh, install_sam2.sh, vast.sh (GPU thuê); bộ cài một lệnh: install.sh (Linux, macOS), install.ps1 (Windows), install.mjs (lệnh Node `npx github:thaianh20021/drive2sim`, khai trong package.json ở gốc) (mục 2.9, docs/install.md)
└── tests/drive2sim/                       cùng cây thư mục với drive2sim/; fixtures/
```

Khi dựng USDZ, `carla_scene.write_usdz` ưu tiên HD map của dataset, rồi artifact
`prep.road`, cuối cùng là đường bám quỹ đạo; giữ được cả hai nguồn đường khi ghép nhánh.
Nguồn đã chọn được ghi trong `data_info.json.road_source` (CONTRACTS mục 2.3, G4).

`sim/package_validation.py` là bộ kiểm hợp đồng package dùng chung, không cần NumPy/PyTorch.

Chú thích: **(khung)** là thư mục đã tạo nhưng chưa có code: package Python chỉ có `__init__.py` rỗng, thư mục khác giữ bằng `.gitkeep`. **(chưa có)** là file chưa tạo. Tên file liệt kê trong các thư mục (khung) là tên dự kiến theo CONTRACTS mục 10, tạo khi viết code.

Ở gốc repo chỉ còn những thứ không phải code của package: `docs/`, `tests/`, `third_party/`, `envs/`, `pyproject.toml`, `requirements.txt`, `package.json` (chỉ để `npx` tìm lệnh cài `envs/install.mjs`). Config method, config dataset, file approach và assets đều nằm trong package, nên cài bằng `pip install` là có đủ; code tìm chúng qua `drive2sim/paths.py`, không phụ thuộc thư mục đang đứng.

Phân chia trong `drive2sim/recon/`:
- `preprocess/` chỉ chạy một lần trên dữ liệu gốc, ghi ra thư mục DriveStudio; `data/` chỉ đọc thư mục đó khi train. Loader không import gì từ `preprocess/`.
- Trong một nhóm, file đặt theo vai trò (`process.py`, `human.py`, `preview.py`), không lặp tên dataset trong tên file vì thư mục đã mang tên dataset.

Chạy script bằng `python -m`, ví dụ `python -m drive2sim.recon.tools.train --config_file drive2sim/configs/methods/omnire.yaml`, `python -m drive2sim.recon.preprocess.run`. Chuỗi import trong config theo đường dẫn mới, ví dụ `drive2sim.recon.models.nodes.RigidNodes`, `drive2sim.recon.data.loaders.nuscenes.NuScenesPixelSource`.

### 3.1 Code mới đặt ở đâu

| Cần thêm | Đặt ở | Tên file, tên lớp | Đăng ký hoặc khai báo ở |
|---|---|---|---|
| Dataset đã có script tiền xử lý của DriveStudio | `drive2sim/ingest/drivestudio.py` | Một dòng `DriveStudioSource` trong `SOURCES` (camera, LiDAR, cách đổi tên chuỗi sang `--scene_ids`) | Hàm `_detect_<dataset>` trong `drive2sim/ingest/detect.py`, thêm vào `_DETECTORS` |
| Nguồn dữ liệu mới chưa có script (CARLA, dữ liệu hãng xe riêng) | `drive2sim/ingest/` và `drive2sim/ingest/readers/` | Bộ đọc định dạng trong `readers/` (`pointcloud.py`, `calib.py`, `poses.py`, `boxes.py`, `colmap.py`, `nerfstudio.py`), bộ quét tự động `probe.py`, bảng kiểm 12 mục & kiểm định file chọn tay `checklist.py`, và converter chuẩn `custom.py`; COLMAP, Nerfstudio và thư mục tự thu đi trực tiếp qua `d2s scene ingest` | Nhánh trong `drive2sim/ingest/dispatch.py` và hàm nhận dạng trong `detect.py` |
| Đọc cảm biến chuẩn hoá cho stage `prep.*` / `init.*` (LiDAR đa cột, 4 mô hình camera) | `drive2sim/core/sensors.py` | `CanonicalSensorReader`, `LidarFrame`, `CameraCalibration` | Các stage G1–G4 đọc trực tiếp từ `manifest.yaml` qua lớp này, không rẽ nhánh theo tên dataset |
| Chạy stage làm giàu cấp cảnh độc lập (dùng chung cache với run) | `drive2sim/engine/enrich.py` | `SceneEnricher`, `EnrichmentResult` | Trang Cảnh, CLI và luồng mô phỏng gọi trực tiếp; dùng chung `CacheStore` và khoá cache với `engine/run.py` |
| HD map của dataset (làn, đoạn nối) cho CARLA | `drive2sim/ingest/maps/` | `<dataset>.py` có `write_scene_map` ghi `map/lanes.json` (CONTRACTS mục 2.3); định dạng dùng chung `geopackage.py`, `projection.py` | Gọi từ converter của dataset khi ingest và từ `d2s scene map`; dataset mới có world khác pose xe ở khung đầu thì thêm cách đổi vào `sim/road_map.py` |
| Chuyển tiếp HTTP/websocket của viewer GPU | `drive2sim/studio/api/viewer_proxy.py` | `fetch_http`, `bridge_websocket`; route lấy địa chỉ từ `GpuViewers` | `studio/api/app.py`, mode Render GPU của Studio |
| Đánh giá độ sẵn sàng theo từng method | `drive2sim/engine/readiness.py` | `assess_scene_readiness`, `assess_probe_readiness` | `d2s scene validate/show/ingest`, `d2s source inspect`, `GET /api/scenes/{scene_id}` |
| Quỹ đạo dựng sẵn và số đo cho render L2 (chỉ numpy) | `drive2sim/sim/` | `chase.py` (preset `chase`), `coverage.py` (vùng trống); quỹ đạo dựng sẵn mới thêm hàm vào `chase.py` hoặc file `<tên>.py` cùng chỗ | Giá trị mới của `NovelParams.preset`, nhánh trong `render_video.py`; CONTRACTS mục 8.1 |
| Phát quỹ đạo đã render trong viewer trình duyệt | `drive2sim/studio/frontend/src/viewer/` | `renderedTrajectory.ts`: đọc pose, nội tham số, ánh xạ bước phát sang khung cảnh | `ViewerPage.tsx`; API danh sách render cung cấp `trajectory_url` (CONTRACTS mục 11.1) |
| Stage mới | `drive2sim/stages/<nhóm>/` | `<tên>.py`, lớp `<Nhóm><Tên>Stage`, `stage_id` là `<nhóm>.<tên>` | `@register_stage("<nhóm>.<tên>")` trong chính file đó |
| Lớp đường cấp cảnh | `drive2sim/road/`, `stages/prep/road.py` | `RoadFile`, `PrepRoadStage`, backend `lidar_traj` | CONTRACTS 5.4; ROAD_DATA.md |
| Loại artifact mới | `drive2sim/core/schema.py` | giá trị mới của `artifact_type` | Bảng CONTRACTS mục 5.4 |
| Approach mới | `drive2sim/approaches/` | `<approach_id>.yaml` | Tự nạp khi engine khởi động |
| Lựa chọn mới cho một mục cấu hình (ví dụ `init.slam`) | Stage mới như trên | | Thêm vào `options.<mục>.choices` của approach |
| Method, node, loại Gaussian mới | `drive2sim/recon/models/nodes/` hoặc `drive2sim/recon/models/gaussians/` | `<tên>.py`; lớp theo quy ước sẵn có (`<Tên>Nodes`, `<Tên>Gaussians`) | Config method trong `drive2sim/configs/methods/`; giá trị mới cho tham số `method` của `train.drivestudio` |
| Loader dữ liệu | `drive2sim/recon/data/loaders/` | Không thêm loader cho nguồn mới: KITTI-360, PHENIKAA và cảnh tự chuẩn hoá (`custom`) dùng chung `standard.py` kế thừa `kitti.py`, đọc camera (pinhole, ideal_pinhole, fisheye, ftheta) từ manifest (mục 2.4) | `drive2sim/configs/datasets/standard.yaml` (hoặc `<dataset>/<k>cams.yaml` riêng); dòng trong `DRIVESTUDIO_DATASETS` (`drive2sim/stages/scene_view.py`); hướng dẫn & script mẫu ở `docs/datasets/custom.md`, `drive2sim/scripts/convert_custom_scene.py` |
| Tiện ích dùng chung của phần tái dựng | `drive2sim/recon/utils/` | `<chủ_đề>.py` | |
| Config method | `drive2sim/configs/methods/` | `<method>.yaml`; biến thể `<method>_<biến thể>.yaml` kế thừa từ config gốc, chỉ ghi phần khác | |
| Bước tiền xử lý dữ liệu gốc cho DriveStudio (tạm, cho tới khi có `ingest/`) | `drive2sim/recon/preprocess/<dataset>/` hoặc `drive2sim/recon/preprocess/<loại>/` | `process.py`, `human.py`, `preview.py`; loại chung: `masks/`, `smpl/` | Nhánh `--dataset` trong `drive2sim/recon/preprocess/run.py` |
| Hàm render, video | `drive2sim/recon/rendering/` | `<chủ_đề>.py` | |
| Hướng dẫn dataset, ghi chú phương pháp | `docs/datasets/`, `docs/methods/` | `<tên>.md` chữ thường | |
| File đi kèm package (mask thân xe, danh sách cảnh) | `drive2sim/assets/<loại>/` | | Truy cập qua `drive2sim/paths.py`, không dùng đường dẫn tương đối theo thư mục đang chạy |
| Trainer mới chạy trong môi trường chính, không qua trainer DriveStudio (ví dụ gsplat 3DGUT) | `drive2sim/recon/tools/` | `train_<tên>.py`, đọc thẳng thư mục cảnh và split; ghi kết quả theo tên file của `train.drivestudio` (CONTRACTS mục 5.4, loại `model`) | Stage `train.<tên>` trong `drive2sim/stages/train/`; giá trị mới khai báo trong `IN_PACKAGE_CODEBASES` và `CODEBASE_ENV` |
| Codebase ngoài | `drive2sim/external/<codebase>/` | `worker.py`; môi trường ở `envs/<codebase>.yml` | Stage `train.external` với tham số `codebase: <tên>` |
| Gói kết quả để bàn giao | `drive2sim/engine/pack.py` | `plan_pack`, `write_pack` | CLI gọi qua `cli/pack.py`; CONTRACTS 10.4 |
| Lệnh CLI mới | `drive2sim/cli/<nhóm>.py` | hàm `<hành_động>` | Theo CONTRACTS mục 10.4 |
| Gom kết quả nhiều run thành bảng benchmark | `drive2sim/engine/benchmark.py` | `run_benchmark`, `bad_segments`, `order_group`; CLI `cli/benchmark.py` | CONTRACTS mục 6.5 |
| Metric đo thêm trong vòng render (numpy thuần, test được ở `.venv` nhẹ) | `drive2sim/recon/rendering/depth_metrics.py`, `drive2sim/recon/rendering/color_match.py` | `compute_depth_metrics`; `fit_color_affine`, `apply_color_affine`, `static_region_mask`, `export_gap` | `render` trong `recon/rendering/videos.py`; `recon/tools/eval_ply.py` (`export_gap`) |
| Chạy trên GPU thuê (vast.ai) | `envs/vast.sh`, target `vast-*` trong `Makefile` | | Mục 2.18 |
| Codebase ngoài chạy trong env riêng (MCGS-SLAM) | `drive2sim/external/<codebase>/` (đường dẫn, `align.py`, `calib.py`), `envs/install_<codebase>.sh`, `approaches/<codebase>.yaml`, stage `prep/mcgs.py`, `train/mcgs.py`, `eval/mcgs.py` | | Mục 2.19 |
| Chọn artifact chuẩn bị cảnh và căn road theo run | `drive2sim/engine/enrich.py`, `drive2sim/road/store.py` | `resolve_inputs`, `road_for_run` | Studio/CLI và hai writer CARLA; mục 2.22 |
| Video L3 từ metadata camera của gói | `drive2sim/sim/package_video.py` | `prepare_video_scene`, `render_package_video` | Tách kiểm xem trước khỏi kiểm mô phỏng; mục 2.22 |
| Gán nhãn chỉ camera FCOS3D | `drive2sim/autolabel/camera_worker.py`, `backends.py` | `camera_matrix`, `Fcos3dBackend` | Worker MMDetection3D 1.4.0; không cần LiDAR |
| Kiểm tra gói cảnh trước khi chọn nguồn hoặc nạp | `drive2sim/sim/package_validation.py`, `drive2sim/sim/package_check.py` | `validate_package` (schema, năng lực, tham chiếu, camera, track, timeline); `package_check` (đo PSNR gói vs renderer theo từng camera) | Bộ chọn CARLA, `carla_package.package_parts`, `PackageScene`; CONTRACTS mục 7 |
| Chỉnh actor của gói và phiên bản | `drive2sim/sim/actors.py`, `engine/edits.py`, `studio/api/routes/edits.py`, `cli/edit.py` | delta world, phiên bản bất biến, nháp; CONTRACTS mục 7.2 | Viewer và CLI |
| Render video gói có phiên bản | `drive2sim/sim/package_video.py` | `render_package_video`, `video.mp4`, `video.json`, `edit.json` | `d2s edit render`; GPU local |
| API cho Studio | `drive2sim/studio/api/routes/<nhóm>.py` | đường dẫn `/api/<nhóm số nhiều>/...`, verb, lỗi và sự kiện theo CONTRACTS mục 11 | `app.py` |
| Màn hình Studio | `drive2sim/studio/frontend/src/pages/` | `PascalCase.tsx`; chuỗi giao diện trong `src/locales/vi.json`, `en.json` (CONTRACTS mục 10.6) | Router của frontend |
| Gói output notebook Kaggle | `drive2sim/kaggle/packing.py` | `pack_output`, `unpack_output`, `pack_file_pattern` | Ô cuối notebook và `executor.pull_run`; CONTRACTS 9.2 |
| Mẫu notebook Kaggle | `drive2sim/kaggle/templates/` | `<tên>.ipynb` | `bundle.py` |
| Script job chạy trên VM Colab | `drive2sim/colab/templates/` | `job.sh` | `colab/executor.py` |
| Phần dùng chung của các executor chạy ở máy khác | `drive2sim/engine/remote.py` | | Kaggle và Colab gọi |
| Test | `tests/drive2sim/<cùng đường dẫn>/` | `test_<module>.py` | |
| Fixture dữ liệu nhỏ cho test | `tests/drive2sim/fixtures/<scene_id>/` | | |
| Công cụ phát triển chạy một lần | `drive2sim/scripts/` | `<động_từ>_<đối_tượng>.py` | Không dùng trong luồng chính; việc dùng thường xuyên phải thành lệnh CLI |
| Tài liệu | `docs/drive2sim/` | `UPPER_CASE.md` cho tài liệu chính | Cập nhật cả ba tài liệu chính khi đổi thiết kế |

Quy tắc viết code (PEP 8, đặt tên, chú thích kiểu, docstring tiếng Việt, SOLID, KISS, kiểm thử, commit) nằm trong `AGENTS.md` ở gốc repo.

Quy tắc chung:
- Mọi mã nằm trong package `drive2sim/`; không thêm thư mục mã mới ở gốc repo.
- Import luôn theo đường dẫn đầy đủ (`from drive2sim.recon.models.nodes import RigidNodes`), không import tương đối giữa các nhóm lớn.
- Một file một việc. Stage, converter, nhóm lệnh CLI, nhóm route API: mỗi cái một file.
- Tên file, tên định danh và tham số theo CONTRACTS mục 10.

## 4. Các khối

### 4.1 core

Schema Pydantic v2 cho manifest, split, artifact, approach (stage, mục cấu hình, ràng buộc, preset), run, metric (CONTRACTS); phép biến đổi toạ độ theo quy ước NCore; đọc dữ liệu chuẩn qua `nvidia-ncore`. Không nạp model.

### 4.2 ingest

`d2s scene ingest` chuyển một nguồn thành thư mục cảnh `data/<scene_id>/` (CONTRACTS mục 2.1), ghi `manifest.yaml` và báo cáo kiểm tra.

**Python riêng cho Waymo (02/12/2026).** Có thể đặt `D2S_WAYMO_PYTHON` để chỉ định Python
chạy script tiền xử lý Waymo khi TensorFlow/Waymo SDK cần môi trường khác với Studio. Không
đặt hoặc đặt rỗng thì dùng Python đang chạy tool; dataset khác giữ Python hiện tại. Ưu điểm
là tách dependency mà không đổi định dạng cảnh; đổi lại người dùng phải chuẩn bị môi trường
Python đó với đúng mã `drive2sim` và SDK. Không tự cài hoặc kiểm tra đầy đủ môi trường thay thế.
Waymo nhận cả `<segment>.tfrecord` và `training_<segment>.tfrecord`, ưu tiên tên không tiền tố
nếu cả hai tồn tại. Nhận dạng tên và lựa chọn Python đã có test; ingest TFRecord thật bằng
TensorFlow với nhánh sửa này **chưa chạy thật**.

| Nguồn | Converter |
|---|---|
| nuScenes, Waymo, Argoverse 2, KITTI, nuPlan, PandaSet | Gọi script tiền xử lý có sẵn (`python -m drive2sim.recon.preprocess.run --dataset <dataset>`), rồi sinh `manifest.yaml` từ thư mục kết quả |
| NCore (PhysicalAI; CARLA khi có) | Đường PhysicalAI có sẵn (`drive2sim/recon/preprocess/physicalai/`); với CARLA phải bỏ các chỗ gắn cứng 7 camera và F-theta (mục 7.2) |
| KITTI-360 | Tự viết (`drive2sim/ingest/kitti360.py`), ghi theo khung KITTI: đọc calib, `poses.txt` chính thức, đọc thẳng file `.tar` hoặc thư mục đã giải nén; box 3D từ `data_3d_bboxes` hoặc, khi không có, metadata ROSA `ImageSets-rosa-6class/*.pkl` (như Fisheye Fusion Lab) đọc bằng `core/safe_pickle.py: load_numpy_pickle` (chỉ mảng numpy) (`docs/datasets/kitti360.md`) |
| Ảnh kèm pose (COLMAP) | Tự viết, ghi theo khung thư mục của một dataset có sẵn |
| Dữ liệu mentor | Tự viết khi biết định dạng, ghi theo khung thư mục của một dataset có sẵn |

Bảy dataset ở hai dòng đầu dùng chung một converter, `drive2sim/ingest/drivestudio.py`: mỗi dataset chỉ khác nhau ở một dòng mô tả (tên camera theo thứ tự chỉ số, tên LiDAR, cách đổi tên chuỗi sang `--scene_ids` của script). Converter chạy script trong thư mục tạm, tìm thư mục cảnh duy nhất có `images/` mà script vừa ghi (mỗi script đặt ở một chỗ khác nhau), chuyển tới `data/<scene_id>/`, rồi ghi manifest và báo cáo. `drive2sim/ingest/dispatch.py` chọn phiên bản và chuỗi từ kết quả nhận dạng; CLI và Studio cùng gọi nó. Với Argoverse 2, PandaSet, nuPlan, PhysicalAI, script không ghi tên cảm biến LiDAR nên manifest ghi tên chung `LIDAR`. Chỉ số chuỗi của nuPlan giả định danh sách log sắp theo tên file `.db`; chưa kiểm với nuplan-devkit.

Converter mới viết theo cách NVIDIA làm với NCore (`skills/ncore-data-conversion/references/adapting-a-converter.md`): chép converter gần nhất *về hình dạng dữ liệu*, chỉ thay phần đọc file nguồn, phần dựng mô hình camera và LiDAR, phần tính mốc thời gian; phần ghi ra giữ nguyên.

`d2s source inspect <thư mục>` xem trước thư mục dữ liệu gốc, không ghi gì. Lệnh nhận ra dataset đã biết theo dấu hiệu trong thư mục (`v1.0-*/scene.json` là nuScenes, `.tfrecord` là Waymo, `<log>/sensors/cameras/` là Argoverse 2, `<3 chữ số>/camera/` là PandaSet, `<ngày>/<ngày>_drive_*_sync/image_02/` là KITTI, `calibration/calib_cam_to_pose.txt` cùng `data_2d_raw/` là KITTI-360, `nuplan-v1.1/splits/<split>/*.db` là nuPlan, `pai_*.json` là PhysicalAI, `sparse/0/cameras.bin` là COLMAP, `.zarr.itar` là NCore khác), báo có bao nhiêu cảnh, camera, có LiDAR và box không, rồi gợi ý lệnh ingest. Với dữ liệu lạ, lệnh chỉ báo thư mục có gì (thư mục ảnh, số ảnh, độ phân giải, file pose, LiDAR); **không đoán quy ước** (trục camera, chiều của pose, đơn vị), vì những thứ đó không suy ra được từ file. `scene ingest` không có `--source-type` thì dùng cùng bước nhận dạng.

**Phiên bản đầu ra của converter.** Mỗi converter có một số nguyên tăng tay khi dữ liệu nó ghi ra đổi (file, toạ độ, intrinsics, mask, mốc thời gian), ghi vào `source.output_version` của manifest (CONTRACTS mục 2.2): `KITTI360_OUTPUT_VERSION` (`3`), `PHENIKAA_OUTPUT_VERSION` (`2`) và `DRIVESTUDIO_OUTPUT_VERSION` (dict theo từng dataset: `2` cho 6 converter gốc từ khi thêm `timestamps.txt` ngày 28/11/2026, `1` cho `physicalai`), trong `drive2sim/ingest/manifest.py`. Cảnh có phiên bản khác phiên bản hiện tại là cảnh cũ (`outdated_output_version`); manifest không có trường này được coi là `1`.
- Lý do: `converter_version` (`<phiên bản>+<commit>`) đổi theo mọi commit, nên không cho biết converter có thật sự đổi đầu ra không; mà đổi khoá cache hay tên dataset cảnh trên Kaggle sang số mới thì cache và dataset đã có mất hiệu lực, tốn giờ GPU. Vì vậy số mới chỉ dùng để cảnh báo và để chọn notebook ingest, **không** vào khoá cache (`input_key_for_scene`) hay tên dataset cảnh (`names.scene_dataset`).
- Dùng ở: mục `converter.outdated` (cảnh báo) của `scene validate`; trường `converter_outdated` của `GET /api/scenes/{scene_id}` và hộp cảnh báo ở trang cảnh của Studio; cảnh báo ra stderr của `approach check`, `run start` (không chặn); `d2s kaggle ingest` dùng notebook `...-c<phiên bản>` khi notebook cũ ingest bằng converter cũ (CONTRACTS mục 9.4).
- Bảng nằm trong `manifest.py` chứ không trong từng file converter vì `validate.py` cần nó, mà converter lại import `validate.py`; file converter có dòng ghi chú chỉ tới bảng.
- Nhược điểm: quên tăng số khi đổi đầu ra thì cảnh cũ không bị báo, như quên tăng `version` của stage (mục 2.7). Notebook ingest đẩy ở commit `188fb9b` (đã có khớp Mei mới nhưng chưa ghi trường này) được nhận theo commit trong `converter_version`.

Bộ kiểm tra (CONTRACTS mục 3.2) theo cách NVIDIA kiểm tra dữ liệu (`skills/ncore-data-conversion/SKILL.md`): không có phép kiểm tra nào đủ một mình, nên đi từ rẻ tới kỹ. Kiểm tra cấu trúc (đủ file, ảnh đọc được, số khung khớp); rồi chiếu LiDAR lên ảnh. Nếu lệch, chiếu lại ở các khung xe đứng yên: còn lệch là lỗi calib, hết lệch là lỗi mốc thời gian.

### 4.3 stages

Mỗi stage là một lớp đăng ký theo tên, theo interface ở CONTRACTS mục 5.1; nơi ghi kết quả ở CONTRACTS mục 5.2.

Bảng gồm cả stage đã có và stage theo thiết kế đích; cột Trạng thái cho biết stage đã đăng ký trong registry chưa (17/11/2026).

| Stage | Trạng thái | Việc | Cache | Mã có sẵn để dựa vào |
|---|---|---|---|---|
| `prep.select` | Chưa có | Chọn camera, đoạn khung, độ phân giải | có | |
| `prep.undistort` | Chưa có | Khử méo về pinhole cho approach chỉ nhận pinhole | có | `data.pixel_source.undistort` của loader PhysicalAI |
| `prep.masks_segformer` | Đã có | Mask bầu trời và mask vật động tinh; cần GPU (`D2S_DEVICE`) | có | `drive2sim/recon/preprocess/masks/segformer_hf.py` |
| `prep.smpl` | Đã có | Tư thế người cho OmniRe; cần GPU, `hmr2` và box 3D. KITTI-360 dùng lại nhánh KITTI (`recon/preprocess/kitti360/human.py`), chỉ trên hai camera pinhole; dataset khung KITTI (KITTI, KITTI-360) có cảnh không có người thì bỏ qua (trả thư mục rỗng, `train.drivestudio` tắt `load_smpl`). Bản 0.2.0 hạ ngưỡng bỏ người nhỏ của PHALP từ 50×100 xuống 20×40 pixel (`PHALP_SMALL_W`, `PHALP_SMALL_H` trong `extract.py`): người đi bộ trên Waymo `segment-10072231702153043603` và KITTI-360 `2013_05_28_drive_0002` có detection trung vị 24×67 đến 40×96 pixel, chỉ 0–15% qua ngưỡng cũ, không track nào đủ 5 khung liên tiếp nên `smpl.pkl` rỗng (`humans: []`, OmniRe dựng người bằng node biến dạng); ngưỡng mới giữ 71–100%. Đánh đổi: thêm người ở xa với tư thế HMR2 kém chính xác hơn (ảnh cắt nhỏ). Cùng bản sửa file kết quả PHALP đọc theo chỉ số camera (`demo_<cam_id>.pkl`), trước đọc theo thứ tự nên `--cameras 2 4` lỗi | có | `drive2sim/recon/preprocess/smpl/run.py`, `extract.py` |
| `prep.smpl_release` | Đã có | Tư thế người lấy từ bản DriveStudio phát hành sẵn (`docs/datasets/human_pose.md`, hiện khai báo 10 cảnh nuScenes v1.0-mini): tải zip một lần mỗi máy (`~/.cache/drive2sim/smpl_release/`, kiểm sha256), đọc pickle bằng `core/safe_pickle.py` (chỉ cho dict và tensor; `torch.storage._load_from_bytes` thay bằng `torch.load(weights_only=True)`), ghi lại `humanpose/smpl.pkl` bằng joblib, cùng loại artifact `smpl`. Không tốn GPU. Cảnh không có trong bản phát hành: `unavailable_reason` báo lý do, lựa chọn bị khoá. Trên `scene-0061` khớp `prep.smpl`: 19 người, mặt nạ trùng hết, tư thế lệch trung bình 1e-4 | có | `drive2sim/stages/prep/smpl_release.py` |
| `init.lidar` | Chưa có (khởi tạo LiDAR vẫn nằm trong loader, mục 7.2) | Điểm khởi tạo từ LiDAR | có | `get_lidar_samples` trong `drive2sim/recon/data/driving_dataset.py` |
| `init.depth` | Chưa có | Điểm khởi tạo từ pose dataset + depth metric | có | Chưa có |
| `init.slam` | Chưa có | Pose và điểm từ SLAM, khi rig không có pose | có | Chưa có |
| `train.drivestudio` | Đã có | Train bằng trainer DriveStudio; method, renderer, FastGS, CamPose chọn qua tham số. Cần LiDAR: config hiện có khởi tạo Gaussian từ LiDAR | không | `drive2sim/recon/tools/train.py` |
| `prep.ncore` | Đã có (KITTI-360) | Đoạn khung của split → clip NCore V4 cho Instant NuRec, bằng converter của Fisheye Fusion Lab chạy trong môi trường NuRec (camera mắt cá resample về F-theta 120° của NVIDIA). 0.3.2 (08/12/2026): pose sensor→rig, rig→world ghi float32 như converter mẫu NCore của NVIDIA (`skills/nurec-onboard/ncore_template` trong NuRec), chỉ world→world_global giữ float64; clip float64 làm NuRec đầy đủ dừng ở "expected scalar type Float but found Double", Instant NuRec đọc được cả hai. World là pose rig đầu tiên nên float32 giữ sai số dưới 1 mm trên đoạn 2,7 km | có | `drive2sim/external/nurec/tools/kitti360_to_ncore.py` |
| `train.nurec` | Đã có | Dựng cảnh bằng Instant NuRec (feed-forward) trong môi trường riêng: `run_inference.py --merge`, camera ngữ cảnh theo thứ tự chuẩn của NuRec; 0.4.0 (05/12/2026): tham số `rectify_front` rectify `image_00` về camera F-theta 120° của NVIDIA trước khi suy luận (`external/nurec/tools/rectify_ncore_camera.py`, chỉ clip của bước suy luận đổi; refine và eval giữ clip gốc). Trên KITTI-360 `drive_0003` (107 khung test) PSNR 18,34 → 21,64; chưa kiểm cảnh khác; 0.5.0: `rectify_front` bật mặc định | không | Instant NuRec `run_inference.py` |
| `prep.mcgs` | Đã có (chạy thật 27/11/2026, vast.ai RTX 4090) | Xuất ảnh pinhole của camera đã train (không có khung test khi `held_out`), `calib.yml`, `mcgs_prep.json` cho MCGS-SLAM | không | `drive2sim/external/mcgs/calib.py` |
| `train.mcgs` | Đã có (chạy thật 27/11/2026, vast.ai RTX 4090; 864 khung, 1539 s, 172k Gaussian) | Chạy `demo.py` của MCGS-SLAM trong môi trường riêng; ghi quỹ đạo, bản đồ Gaussian, `train_stats.json` | không | MCGS-SLAM `demo.py` |
| `eval.mcgs` | Đã có (chạy thật 27/11/2026: PSNR 10,25 dB, ATE 21,1 m, `coverage` 0,79) | Căn quỹ đạo vào pose thật, vẽ bản đồ ở khung test bằng gsplat, PSNR, SSIM, LPIPS, `coverage` → `summary.json`, `frames.jsonl`, `mcgs_eval.json` | không | `tools/ncore_eval_render.py` |
| `eval.ncore` | Đã có | Chấm PLY trên khung test của split: xuất view từ clip NCore, vẽ bằng gsplat, PSNR, SSIM, LPIPS → `summary.json` | không | `tools/ncore_eval_export.py`, `ncore_eval_render.py` |
| `export.nurec_ply` | Đã có | PLY của NuRec đổi từ hệ world của clip NCore sang hệ world của DriveStudio (phép đổi tính từ pose camera của clip và của cảnh), chỉ giữ cột 3DGS chuẩn; kèm `cameras.json` | không | `drive2sim/external/nurec/ply.py` |
| `render.nurec_video` | Đã có | Video đi dọc cả đoạn từ PLY của NuRec: mọi khung của clip NCore, các camera của split, hàng ảnh thật trên hàng ảnh dựng, mặc định đúng tốc độ gốc theo mốc thời gian của khung (tham số `speed`) (`external/nurec/tools/ncore_render_video.py`, như `render_flythrough.py` của Fisheye Fusion Lab); video của `eval.ncore` chỉ có khung test của một camera. Run cũ thêm bằng `d2s export video` hoặc nút trên Studio. 04/12/2026: thêm `preset: chase` (Reality View của camera trước, cùng `sim/trajectory.chase_trajectory` với `render.novel`, rig đổi được, `fixer`; `external/nurec/tools/ncore_render_chase.py`; **chưa chạy thật**, ghép bầu trời từ `*.sky.npz` chưa làm) | không | `drive2sim/stages/render/nurec_video.py` |
| `render.novel` | Đã có (L2, mục 2.20) | Video theo quỹ đạo camera mới (dời, xoay quanh quỹ đạo camera gốc, `preset: chase` hoặc `trajectory.json`) qua `Renderer`; số đo vùng trống trong `novel.json`; tuỳ chọn Fixer ghi `novel_fixer.mp4`; mỗi lần render một thư mục `<render_id>/` (`novel.mp4`, `trajectory.json`, `novel.json`), giữ các lần trước (`keep_outputs = True`); thêm vào run đã train bằng `d2s render novel` hay hộp "Render quỹ đạo mới"; chỉ cho approach từ L2 | không | `drive2sim/stages/render/novel.py`, `drive2sim/sim/render_video.py`, `drive2sim/sim/renderer.py`, `drive2sim/sim/trajectory.py` |
| `train.external` | Chưa có (NuRec dùng `train.nurec`) | Worker chung cho codebase ngoài | không | Chưa có |
| `eval.xsim` | Đã nối; chưa nghiệm thu GPU | Worker XSIM render ảnh test và video; chấm ở môi trường chính bằng ảnh thật, mask đánh giá của gói và scorer của `eval.standard` | có (render) | `external/xsim/evaluation.py`, `scoring.py` |
| `prep.observations` | Đã có, chưa chạy trên cảnh thật | Xuất ảnh, mask, pose, LiDAR, box, SMPL từ `DrivingDataset` dựng như `train.drivestudio`, cho approach ở môi trường khác | không | `drive2sim/recon/tools/export_observations.py` |
| `train.xsim` | Đã nối, chưa chạy thật trên GPU | Train XSIM gốc trên gói quan sát trong môi trường XSIM riêng | có | `external/xsim/worker.py`, `training.py` |
| `eval.standard` | Đã có (chỉ đọc metric do `train.py` ghi) | Đánh giá theo protocol chung (SPEC mục 9) | không | `drive2sim/recon/tools/eval.py` (`do_evaluation`) |
| `render.videos` | Chưa có (video do `train.py` ghi) | Video ảnh gốc, ảnh render, sai khác theo camera | không | `drive2sim/recon/rendering/videos.py` |
| `export.ply_world` | Đã có | PLY 3DGS trong hệ world | không | `drive2sim/recon/tools/export_ply.py` |
| `eval.ply` | Đã có trong code, chưa chạy thật | Export gap của `.ply` nền tĩnh: vẽ lại `.ply` bằng gsplat ở ảnh test của camera đã train, PSNR trên mask nền tĩnh so với render gốc (R3) → `ply_gap.json` | không | `drive2sim/recon/tools/eval_ply.py` |
| `export.preview` | Đã có | Gói xem trước cho Spark | không | Mở rộng `drive2sim/recon/tools/export_ply.py`; dữ liệu cần (`instances_quats`, `instances_trans`, `instances_fv`, `points_ids`) có sẵn trong `state_dict()` của RigidNodes (`drive2sim/recon/models/nodes/rigid.py:483`) |

**Thư mục cảnh ảo.** Script DriveStudio đều đọc và ghi trong một thư mục cảnh `<data_root>/<số>/`, trong khi thư mục cảnh `data/<scene_id>/` không được sửa và stage chỉ được ghi vào thư mục của nó (CONTRACTS mục 5.1). Các stage bọc DriveStudio vì vậy dựng trong thư mục của mình một `view/000/` gồm symlink tới từng mục của thư mục cảnh, cộng các artifact cần thêm (ví dụ `sky_masks/` từ cache), rồi chạy script trên đó (`drive2sim/stages/scene_view.py`). Mục script tạo mới là thư mục thật trong thư mục của stage. View không chứa symlink tới các mục stage sắp ghi, nên script không thể ghi qua symlink vào dữ liệu thật. View có symlink tới `manifest.yaml` (chỉ đọc; loader KITTI-360 đọc mô hình và cỡ camera từ đó), không có `splits/`, `reports/`. Cách này không sửa dòng nào trong mã DriveStudio; đã kiểm `segformer_hf.py` chỉ ghi `sky_masks/`, `fine_dynamic_masks/` và quy trình SMPL chỉ ghi dưới `humanpose/`.

Trong `train.drivestudio`, tổ hợp scene graph, renderer và luật densify vẫn chọn bằng config của DriveStudio. Chỉ tách thêm thành stage riêng khi config không làm được.

### 4.4 Tầng tái dựng (DriveStudio)

Studio và report dùng chung `engine.run.load_summary` để chọn stage đánh giá từ bản ghi run theo CONTRACTS mục 6.3.

Stage `train.drivestudio` train bằng trainer trong `drive2sim/recon/trainers/` với config method và config dataset có sẵn của dataset gốc (`drive2sim/configs/datasets/<dataset>/<k>cams.yaml`), đọc thẳng `data/<scene_id>/` (DriveStudio nhận `data.scene_idx` dạng chuỗi: `data_root/<scene_idx>`). Sau refactor: trainer nhận `points_init` từ stage `init.*`; đánh giá do `eval.standard` gọi, không còn chạy ở cuối `drive2sim/recon/tools/train.py`.

### 4.5 engine và approaches

Engine chạy một approach theo các bước:
1. Đọc file approach; thay preset và lựa chọn của người dùng vào các mục cấu hình; giá trị `auto` được chọn theo manifest.
2. Kiểm tra điều kiện dữ liệu (manifest, split) và `constraints`; sai thì dừng, kèm lý do.
3. Tạo thư mục run, ghi `d2s/run.json` với lựa chọn đã quyết định.
4. Chạy lần lượt từng stage: stage cacheable có sẵn trong cache thì dùng lại; stage trong run đã có `done` thì bỏ qua.
5. Ghi trạng thái từng stage vào `run.json` sau mỗi bước.

Studio và CLI dùng chung bước 1–2 (`engine/resolve.py`), nên chạy từ đâu cũng cho cùng một danh sách stage. `d2s approach check` in ra danh sách đó mà không chạy.

Approach dự kiến:

| Approach | Mục cấu hình | Config DriveStudio dùng làm gốc |
|---|---|---|
| `omnire` | `init`: lidar / depth / auto; `renderer`: 3dgs / 3dgut / 3dgeer; `campose`; `fastgs` | `omnire*.yaml` |
| `streetgs` | như trên | `streetgs*.yaml` |

Các config hiện có của teammate map sang tổ hợp cấu hình:

| Config hiện có | Tổ hợp cấu hình tương ứng |
|---|---|
| `streetgs_nocampose.yaml` / `omnire_nocampose.yaml` | renderer 3dgs, campose tắt, fastgs tắt |
| `streetgs_ut.yaml` / `omnire_ut.yaml` | renderer 3dgut, campose tắt (ngưỡng densify của 3DGS, chưa chỉnh cho 3DGUT) |
| `streetgs_geer.yaml` / `omnire_geer.yaml` | renderer 3dgeer, campose tắt |
| `streetgs_fastgs.yaml` / `omnire_fastgs.yaml` | renderer 3dgs, campose tắt, fastgs bật |
| `streetgs_geer_fastgs.yaml` / `omnire_geer_fastgs.yaml` | renderer 3dgeer, campose tắt, fastgs bật |
| `omnire_ut_fastgs.yaml` | renderer 3dgut, campose tắt, fastgs bật |
| `<config trên>` + `_fastergs` (ví dụ `omnire_fastgs_fastergs.yaml`, `omnire_fastergs_nocampose.yaml`) | như config gốc, fastergs bật (phần Python của Faster-GS, `docs/methods/fastergs.md`) |

Tên renderer theo CONTRACTS mục 10.3 (`3dgs`, `3dgut`, `3dgeer`); engine đổi sang `render_mode` của DriveStudio (`default`, `ut`, `geer`). Ràng buộc đã biết: renderer `3dgeer` và `3dgut` không đi với campose bật, vì hai renderer này không tối ưu được pose camera. OmniRe có đủ 3DGS, 3DGUT, 3DGEER với mọi tổ hợp FastGS và Faster-GS (campose tắt), để so renderer khi giữ nguyên phần còn lại. Các config 3DGEER của teammate còn đổi `densify_grad_thresh: 0.01` và `refine_interval: 300` (README của fork); hai giá trị này đi theo lựa chọn renderer `3dgeer`.

### 4.6 kaggle, colab

Đóng gói job, upload cảnh thành dataset private (một lần, nhận diện theo `scene_id` và phiên bản converter), sinh notebook từ `kaggle/templates/run.ipynb`, cài repo đúng commit và chạy `d2s kaggle run <gói>`, theo dõi bằng lệnh `kaggle`, tải output về và ghép vào `runs/` và `cache/` (CONTRACTS mục 9.2). `client.py` gọi lệnh `kaggle` trong tiến trình con, nên máy không dùng Kaggle không cần cài gì và test thay được Kaggle bằng hàm giả; `bundle.py` dựng và đọc gói; `executor.py` đẩy, hỏi trạng thái, tải về.

Colab (`colab/`) là executor thứ ba (mục 2.16, CONTRACTS mục 9.3): `client.py` gọi lệnh `colab` trong tiến trình con (test thay bằng client giả, VM giả là thư mục tạm); `executor.py` tạo hoặc dùng lại phiên, upload cảnh, SMPL và bản run để chạy tiếp, chạy `templates/job.sh` tách khỏi kết nối, đọc trạng thái và log, gói output trên VM rồi tải về và ghép bằng `engine/remote.py` như Kaggle; `setup.py` kiểm tra cho màn hình thiết lập; `accounts.py` xem, chuyển, thêm tài khoản Google và cập nhật google-colab-cli, phần chạm token nằm ở `account_helper.py` chạy bằng Python của google-colab-cli. Trên VM job chạy đúng `d2s kaggle run` với gói job của Kaggle.

### 4.7 export

Xem các stage `export.*` ở mục 4.3.

### 4.8 sim

- `chase.py`, `coverage.py`, `novel_fixer.py` (L2, mục 2.20): preset `chase` của `render.novel`, số đo vùng trống ghi vào `novel.json`, bước trộn và ghi video của vòng Fixer.
- `renderer.py` (L2, mục 2.20): `CameraSpec`, `ActorState`, `Renderer` (CONTRACTS mục 8), bảng renderer theo `codebase` và `load_renderer(run_dir, workdir)`. `DriveStudioRenderer` (`sim/drivestudio_renderer.py`) nạp trainer như viewer GPU (cảnh ảo và config do `sim/model_files.py: prepare` dựng, hàm nạp `load` của `recon/tools/frame_server.py`), dựng `camera_infos`, `image_infos` cho camera ảo qua `PixelSource.prepare_virtual_camera` + `novel_view_frame` rồi gọi `trainer.forward(novel_view=True)`. Hàm dựng quỹ đạo mới (dịch ngang, đổi độ cao, đổi góc) nằm ở `sim/trajectory.py` (Python thuần + numpy, dùng `core/pose.py`); tiến trình con render video ở `sim/render_video.py`. `NuRecRenderer` (bọc `Scene.render` của `server/sensorsim.py`) làm sau.
- `actors.py` (L3 gói): liệt kê actor, kiểm phiên bản, tính delta quỹ đạo world bằng tịnh tiến
  tuyến tính và quaternion slerp. `engine/edits.py` lưu phiên bản bất biến và nháp;
  `studio/api/routes/edits.py`, `cli/edit.py` dùng chung kho lưu. Viewer Spark áp cùng thuật toán
  trong `viewer/actorEdit.ts` với cùng fixtures Python/TS. `package_video.py` dùng `PackageScene`
  để render camera ghi sẵn có edit, không nạp checkpoint. Đường checkpoint `ActorEditor`, thêm
  actor và lấp mặt xe (Asset Harvester, `docs/methods/asset_harvester.md`) chưa làm.

**Quyết định L3 MVP (05/12/2026).** Chỉnh gói bằng pose và trạng thái thay vì sửa trọng số trainer:
không train lại, Studio giữ được môi trường nhẹ và phiên bản có thể áp lại. Giá phải trả là
không dựng được mặt chưa quan sát, bóng/nền không đi theo actor, không đổi dáng SMPL và không
đổi camera/quỹ đạo trong video server ngoài camera ghi sẵn. Chọn CLI `d2s edit render` riêng
thay cho thêm chế độ vào `render.novel`: hai đường có nguồn gói và checkpoint khác nhau, tránh
làm L2 nhận nhầm phiên bản L3. Render chạy trong tiến trình CLI của môi trường GPU; output mới
được ghi `.partial` rồi đổi tên, mang bản sao edit và SHA-256. Chưa xếp hàng render này qua
Studio hoặc executor. Không đổi khai báo mức approach chỉ vì gói hỗ trợ chỉnh actor.

- `server/` (L4): cài `SensorsimService` theo proto của NuRec (giữ nguyên ghi chú license), ánh xạ `render_camera` và `batch_render_camera` sang `renderer.py`, `dynamic_objects` sang `actors.py`; hàm chưa hỗ trợ trả `UNIMPLEMENTED`.

### 4.9 studio

- `api/`: FastAPI phục vụ REST cho cảnh, approach, run, metric; SSE cho tiến độ và log; file tĩnh của frontend, video, ảnh, gói xem trước. Chỉ nghe trên `127.0.0.1`. Hợp đồng ở CONTRACTS mục 11.
- `frontend/`: Vite + React theo luồng sử dụng ở SPEC mục 5; màn hình chọn approach có preset, mục cấu hình, lựa chọn bị khoá kèm lý do, và danh sách stage sẽ chạy (stage nào dùng lại cache); video là thẻ `<video>` MP4 H.264, phát đồng bộ nhiều camera; nút của mức approach không đạt thì ẩn.
- Viewer chế độ chính: hiện là `drive2sim/recon/tools/viewer.py` (viser + nerfview) chạy thành tiến trình con trong môi trường GPU, nghe `127.0.0.1` ở một cổng trống; `studio/api/gpu_viewer.py` bật, tắt nó và trang Xem 3D nhúng bằng iframe qua Studio (`studio/api/viewer_proxy.py`, route `/api/gpu-viewer/proxy`, CONTRACTS mục 11.1). **Vì sao chuyển tiếp qua Studio (07/12/2026):** trước đây iframe trỏ thẳng `127.0.0.1:<cổng>`; mở Studio từ máy khác (server lab qua Tailscale chạy userspace-networking, chỉ chuyển một cổng về Studio) thì trình duyệt không tới được cổng đó, báo "refused to connect". Ưu: chỉ cần vào được cổng Studio, không mở thêm cổng, không phải cấu hình chuyển cổng cho mỗi máy. Nhược: thêm một chặng chuyển tin (websocket ảnh JPEG của viser đi qua Studio), Studio cần `websockets` (đã có cùng viser và uvicorn). Phương án khác: cố định `--viewer-port` rồi mở cổng đó qua Tailscale hoặc SSH (cấu hình ngoài repo, mỗi máy một lần) hoặc cho Studio nghe `0.0.0.0` (lộ Studio không đăng nhập ra LAN); không chọn. Thiết kế đích (worker render giữ model, viser trong tiến trình Studio ở `studio/viz/`, ảnh và depth đẩy lên bằng `set_background_image`) chưa làm; `studio/viz/` còn trống. Hai chế độ:

| | Chế độ chính | Chế độ xem trước |
|---|---|---|
| Cần GPU CUDA | Có | Không |
| Cách render | Renderer của codebase trong tiến trình viewer riêng (hiện tại: `tools/viewer.py`); thiết kế đích: worker render, Studio đẩy ảnh lên viser bằng `set_background_image(ảnh, depth=...)` | Spark vẽ trong trình duyệt từ gói xem trước |
| Đúng với model | Hoàn toàn | Gần đúng (mục 2.13) |

### 4.10 cli

Lệnh dạng `d2s <nhóm> <hành động>`. Danh sách đầy đủ, tuỳ chọn chung, stdout/stderr và mã thoát ở CONTRACTS mục 10.4; kiểu giá trị `--set` ở 10.3; ngôn ngữ thông báo ở 10.6.

| Nhóm | Hành động |
|---|---|
| `scene` | `ingest`, `validate`, `timestamps`, `rig`, `lidar-check`, `list`, `show`, `delete` |
| `split` | `create`, `list`, `show`, `delete` |
| `approach` | `list`, `show`, `check` |
| `run` | `start`, `resume`, `status`, `list`, `cancel`, `delete` |
| `kaggle` | `push`, `status`, `pull` |
| `colab` | `push`, `status`, `logs`, `pull`, `stop` |
| `export` | `ply`, `preview`, `video`, `carla` |
| `render` | `novel`, `list`, `delete` |
| `cache` | `list`, `gc` |
| `report`, `benchmark`, `pack`, `studio`, `serve` | (lệnh đơn) |

## 5. Luồng dữ liệu

```
nguồn ──d2s scene ingest──► data/<scene_id>/ (thư mục DriveStudio + manifest.yaml + reports/validation.json)
                              │
                         d2s split create ──► data/<scene_id>/splits/<split_id>.json
                              │
<approach_id>.yaml + preset + mục cấu hình ──engine──► danh sách stage cố định
                              │
        prep.* · init.* ──► cache/<scene_id>/<stage_id>@<version>-<hash8>/  (dùng chung)
                              │
        train.* · eval.standard · render.* · export.* ──► runs/<scene_id>/<approach_id>/<run_id>/
                                                         d2s/run.json · log DriveStudio · checkpoint · video
                              │
                 Studio (đọc) · server gRPC (L4)
```

## 6. Mức năng lực và interface

| Mức | Interface (CONTRACTS mục 8) | Ai dùng |
|---|---|---|
| L1 | Run ghi đúng `run.json`, metric và ảnh render của tập test | Studio nhóm A–D, `d2s report` |
| L2 | `Renderer.render(camera, pose_start, pose_end, timestamp_us, actors)` | viewer, render quỹ đạo mới |
| L3 | `ActorEditor`: liệt kê, lấy và đặt quỹ đạo, ẩn, xoá | viewer (chỉnh actor), server |
| L4 | Render đúng actor theo từng yêu cầu, không giữ trạng thái giữa các yêu cầu | server, CARLA |

## 7. Hiện trạng và lộ trình refactor

### 7.1 Tiến độ

Số test ghi trong từng dòng là số lúc hoàn thành việc đó. Hiện tại (28/11/2026): `make check` ở
`.venv` nhẹ 840 test đạt, 61 bỏ qua (cần PyTorch hoặc numpy); `make test-gpu` ở conda env GPU
`drive2sim` (Quadro T2000 4 GB) chạy cả các test đó và nghiệm thu GPU L2: 1104 test đạt, 1 bỏ qua,
và 3 lỗi có sẵn của `tests/drive2sim/recon/models/test_bezier_nodes.py` (test CPU gọi
`gsplat.spherical_harmonics` đòi tensor CUDA).

KITTI-360 và PHENIKAA đã dùng chung `StandardPixelSource`; có ánh xạ tên lớp cũ và test hồi quy đường dựng nguồn ảnh. Các loader dataset khác giữ phạm vi hiện có (mục 2.4). Chưa chạy train GPU cho đợt gộp này.

| Việc | Trạng thái | Commit |
|---|---|---|
| Kiểm package dùng chung; bảo toàn render khi hậu xử lý lỗi/hủy; test nhẹ và số học tách phụ thuộc | Đã triển khai; kiểm chứng của đợt này được ghi trong báo cáo bàn giao, không suy ra nghiệm thu CARLA/Fixer đầu cuối | |
| Auto-Intake đa định dạng (`ingest/readers/`, `probe.py`, `custom.py`, COLMAP/Nerfstudio/unstructured, kiểm tra nội dung/chất lượng `validate.py`, `engine/readiness.py`, Studio UI `IngestDrawer` & `ScenePage`) | Xong code, test `.venv` / GPU / Python 3.9, build Studio và docs; chưa chạy train GPU thật trên cảnh tự thu ngoài đời thực | |
| Unified Data Layer cho cảnh chuẩn (`standard.yaml`, fallback số camera, `custom` cho DriveStudio/`prep.smpl`, `ideal_pinhole`/`ftheta` trong `StandardPixelSource`, ghi chú UI Studio, script mẫu `convert_custom_scene.py` và `docs/datasets/custom.md`) | Xong code, test CPU/GPU, build Studio và docs; nhánh `ftheta` của `StandardPixelSource` chưa train GPU thật; hoãn rolling shutter trên `StandardPixelSource` và `canonical_to_ncore` cho NuRec | |
| Giảm RAM ảnh (`uint8`), đánh giá giữa chừng (`retain_images=False`) và giới hạn RAM `ffmpeg` | Test đối chiếu từng bit (CPU/CUDA), bộ nhớ và writer đạt; chạy lại Kaggle từ checkpoint PHENIKAA 15.000 bước | `f7415c0` |
| Nhập nguồn PHENIKAA: calib riêng, camera thiếu ảnh, tên camera viết thường; Studio nhận calib, camera và khoảng khung KITTI-360; thư viện ingest trong bản cài Studio | Đã triển khai và có test hồi quy; nghiệm thu local bằng dataset giả lập từ 30 khung PHENIKAA, không train | |
| XSIM | **Tạm dừng, đã tắt trong tool (28/11/2026, `disabled` trong `approaches/xsim.yaml`)**: pipeline chạy hết trên Kaggle tới `train.xsim` (loss giảm đều) nhưng T4 16 GB hết VRAM ở bước densify khoảng 7.000–7.800/40.000. Code, môi trường riêng (`envs/install_xsim.sh`), gói quan sát chung (`prep.observations`) và scorer chung được giữ. | `0cf5106`, `19e3d5b`, `ab087e3` |
| Bàn giao `d2s pack`, ingest và môi trường thân thiện, SMPL theo split | Code và test local hoàn tất; chưa nghiệm thu train GPU cho thay đổi loader; gói 11 run thật đã ghi trên USB và kiểm đủ 15.708 mã băm sau giải nén; Studio đọc 11 run, đã render thử một frame bằng GPU có sẵn | |
| Kaggle: gói output thành tar theo run và mục cache | Code và test local hoàn tất; có đường tải file rời cho notebook cũ và khi gói lỗi; chưa chạy bước gói trên Kaggle thật | |
| Docs thiết kế (SPEC, ARCHITECTURE, CONTRACTS) | Xong, cập nhật theo từng quyết định | |
| Di chuyển mã DriveStudio vào `drive2sim/recon/` (ba lượt) | Xong; kiểm tra tĩnh đạt; chưa chạy thật | `7a7c121`, `726b3ba`, `9f35aff` |
| Sửa chạy tiếp khi train | Xong trong code; chưa chạy thật | `7851701` |
| Khung thư mục của tool, submodule NCore (pin `v19.9.0`, mục 2.2) | Xong; các thư mục còn trống | `ceacb2c` |
| `core`: định danh, schema mọi file trong CONTRACTS (kể cả `job.json`, `result.json`), đọc ghi, split | Xong; 66 test đạt trên Python 3.9 và 3.12; test đọc mọi ví dụ trong CONTRACTS; qua `ruff check` | `9bb7bbc`, `96876ad` |
| `core`: mô hình camera (`core/camera.py`: khớp Mei của KITTI-360 sang OpenCV fisheye, chiếu điểm) | Xong; test trên máy có numpy; đã kiểm trên chuỗi KITTI-360 0003 thật (xem dòng KITTI-360 bên dưới) | |
| `core`: phép biến đổi toạ độ dùng chung | Chưa làm; mỗi converter và loader còn tự đổi toạ độ | |
| `engine`: interface stage và registry | Xong; kiểm tra khai báo stage lúc đăng ký | `35bc590` |
| `engine`: resolve (mục cấu hình, preset, `auto`, điều kiện dữ liệu, ràng buộc, nối đầu vào) | Xong | `37d5159` |
| `engine`: thư mục làm việc, cache, tạo và chạy run (chạy tiếp, huỷ, ghi lỗi) | Xong; chạy với stage giả; 108 test đạt trên Python 3.9 và 3.12 | |
| `engine`: huỷ run đang chạy (file `cancel`, dừng nhóm tiến trình con), chạy lại một stage, xoá run, split, cảnh, liệt kê và dọn cache | Xong; test huỷ dùng tiến trình con thật | |
| Stage bọc DriveStudio: `train.drivestudio`, `eval.standard`, `export.ply_world`; approach `omnire`, `streetgs` | Xong trong code; dựng lệnh có test. Trainer chạy thật trên máy 14/11/2026: Street GS, nuScenes `scene-0061` CAM_FRONT, ảnh thu 4 lần, 3000 bước, FastGS + đủ 6 kỹ thuật Faster-GS (bản fork gsplat-geer), PSNR test 27,3 dB (19 ảnh), 389 s, 2,4 GB VRAM. Kaggle T4 16 GB 15/11/2026: OmniRe 3 camera (`front3`) qua `prep.masks_segformer`, `prep.smpl`, rồi hết bộ nhớ GPU ở bước ~8800 (2,7 triệu Gaussian nền) vì config DriveStudio nạp mọi ảnh, mask, lidar lên GPU (`preload_device: cuda`); nay stage mặc định `preload_device=cpu` (thử trên máy: kết quả chạy đủ, tốc độ gần như cũ) và `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Lỗi tìm ra và đã sửa: fused Adam với tham số cắt từ tensor lớn (`d202c9b`), profiler với số bước numpy. Ở 1600×900 (thu 2 lần) hết VRAM trên GPU 4 GB. `eval.standard`, `export.*` qua engine **chưa chạy thật** | `d202c9b` |
| CLI `d2s`: `scene list/show`, `split create/list/show`, `approach list/show/check`, `run start/resume/status/list` | Xong; 138 test đạt trên Python 3.9 và 3.12 | |
| CLI: `scene ingest/validate/delete`, `split delete`, `run cancel/delete`, `report`, `export`, `cache list/gc`, `studio` | Xong | |
| CLI còn lại: `serve` | Chưa làm; làm cùng `sim/server/` | |
| Studio API (`studio/api`): cảnh, split, approach (`check` kèm lựa chọn bị khoá), run chạy nền, SSE, log, video, bảng so sánh, `/files/`; lệnh `d2s studio` | Xong; 163 test đạt trên Python 3.9 và 3.12; đã chạy thử server thật | |
| Studio API: nhận dạng và ingest nền (`/api/sources`, `/api/jobs`), huỷ, xoá, export run, xoá cảnh và split, kiểm tra lại cảnh, cache | Xong; 182 test đạt trên Python 3.9 và 3.12 | |
| Studio giao diện (`studio/frontend`): nhóm A (tổng quan cảnh, camera, ảnh đồng bộ theo khung, split trên thanh thời gian, báo cáo kiểm tra, tạo split), chạy mới (mục cấu hình bị khoá kèm lý do, xem trước stage và cache), nhóm B và C (làn đường stage theo SSE, metric theo năm nhóm, đường cong train, artifact từng stage kèm mở thư mục, video, log, chạy tiếp), nhóm D (một bảng xếp hạng có tab nhóm metric và bộ sắp xếp theo cột, chiều tăng hoặc giảm, biểu đồ PSNR theo thời gian, VRAM, tốc độ render, số Gaussian có đường Pareto, PSNR theo vùng, phân rã thời gian, đường cong train, CSV, video cạnh nhau); tiếng Việt và tiếng Anh; chế độ sáng, tối; màn hình hẹp | Xong; đã xem bằng trình duyệt trên dữ liệu mẫu (không phải dữ liệu thật) | |
| Studio giao diện làm lại: tổng quan (việc đang chạy, dẫn đầu theo PSNR, run gần đây), thêm cảnh từ thư mục gốc (ingest nền), xoá cảnh, split, run, kiểm tra lại cảnh, huỷ và chạy tiếp từ danh sách, xuất PLY và gói xem trước, Kaggle (trạng thái, đẩy, tải), lưu trữ (cache, dọn cache có xem trước), xem 3D bằng Spark (gói xem trước có phát lại xe theo khung, `scene.ply`, kéo thả file splat trên máy), tìm nhanh, thông báo nổi | Xong; đã xem bằng trình duyệt trên dữ liệu mẫu và splat tổng hợp (không phải dữ liệu thật) | |
| Trình phát video so sánh (SPEC 8C; `studio/frontend/src/components/VideoCompare.tsx`, `engine/videos.py`, `GET /api/runs/{id}/video_sets`): ảnh gốc, render, sai khác, độ sâu, các lớp (nền, xe, người, vật động) cùng khung, phát đồng bộ (video chính dẫn nhịp, video phụ lệch quá 0,04 s thì kéo về), thanh trượt hai kênh hoặc nhiều kênh cạnh nhau, cả khung ghép hoặc từng camera (`layout.json`), lùi tiến từng khung, tốc độ, chú thích thang màu; đánh giá cuối ghi thêm video sai khác (thang cố định, vùng không tính tô xám) và độ sâu; `scripts/video_layouts.py` tạo bù layout cho run cũ | Xong; test Python (gom bộ, khung camera nuScenes, KITTI-360, bản đồ sai khác); đã xem trên trình duyệt với run `28e5` (nuScenes 3 camera) và `fe92` (KITTI-360 mắt cá). Video sai khác, độ sâu chưa xem trên run thật (run đầu tiên có chúng: `d9ee`) | |
| Sơ đồ camera và quỹ đạo xe (SPEC 8A; `recon/tools/scene_rig.py`, `engine/rig.py`, `reports/rig.json` CONTRACTS mục 3.3, `d2s scene rig`, `GET/POST /api/scenes/{id}/rig`, `components/SceneRig.tsx` ở tab Camera): pose lấy qua loader DriveStudio ở chế độ viewer, không đọc riêng file pose từng dataset; hướng xe đo từ hướng xe chạy trên cả cảnh; quỹ đạo có thanh khung, hướng xe, thước tỉ lệ | Xong; test toán với xe chạy vòng cung chỉ có camera nhìn ngang, test chạy loader thật trên cảnh KITTI-360 giả; đã tạo và xem trên trình duyệt cho `nuscenes_scene-0061`, `kitti360_0003_local`, `kitti360_drive0003` (cảnh Kaggle chỉ có pose, calib) | |
| Xuất hình cho báo cáo (SPEC 8D; `studio/frontend/src/components/figureExport.tsx`): nút SVG, PNG (2x) dưới mỗi biểu đồ của trang so sánh; hình luôn theo giao diện sáng (đọc màu khi tạm đặt `data-theme="light"`, ghi thẳng vào từng phần tử), gồm tiêu đề, chú giải, cảnh báo của biểu đồ (trộn split, khác GPU) và dòng nguồn (cảnh, split, số iteration, ngày) | Xong; đã xuất thử SVG và PNG trên trình duyệt khi trang ở giao diện tối | |
| Nghiệm thu tầng dữ liệu (SPEC mục 13; `drive2sim/scripts/data_acceptance.py`): dựng `DrivingDataset` bằng mã DriveStudio gốc (worktree tạm của ref `main`, config dataset gốc cùng lựa chọn camera, split của run) và bằng đường của tool (`config.yaml` của run) trên cùng thư mục cảnh ảo, so mọi tensor loader giữ; khác biệt cố ý ghi ở `KNOWN` | **Đạt** 20/11/2026: run `28e5` (nuScenes `scene-0061`, `front3`), 74 mảng, 71 giống từng bit, 3 bản đồ độ sâu LiDAR khác đúng do giữ điểm gần nhất (cùng tập pixel, khác dưới 0,03 % pixel, đường mới gần hơn ở mọi pixel đó, trung vị 12–16 m). Test phép so: lệch pose 1 µm bị bắt, độ sâu xa hơn bị báo chưa giải thích. KITTI-360 không có đường cũ (loader mới) | |
| Studio còn thiếu: viewer chế độ chính theo thiết kế đích (worker render + viser trong Studio, `studio/viz`, mục 2.12; hiện dùng `tools/viewer.py` chạy riêng); chồng box, mask, LiDAR lên ảnh và độ dài cảnh ở trang cảnh (SPEC 8A); hiện người và vật biến dạng bằng box trong viewer Spark; nhóm E | Chưa làm | |
| Kaggle (`kaggle/`): upload cảnh, notebook có gói job, đẩy, trạng thái, tải về, chạy tiếp qua output notebook trước; `run start --executor kaggle`; Studio `/api/kaggle` | Chạy thật 14/11/2026 với nuScenes `scene-0061`: upload cảnh và dataset SMPL, đẩy notebook, chạy tiếp lần 2 đều chạy. Đã sửa: chờ dataset vừa tạo (Kaggle trả 403 vài giây đầu), báo lỗi khi `kernels push` thoát 0 mà không tạo notebook (giới hạn 2 phiên GPU cùng lúc), cài trong venv Python 3.10. **Chưa có run chạy hết** (xem dòng môi trường) | `ccdb6f5`, `8a44539`, `a939c21` |
| Ingest trên Kaggle (`kaggle/ingest.py`, `templates/ingest.ipynb`, `d2s kaggle ingest`): notebook CPU gắn dữ liệu gốc trên Kaggle, chạy `scene ingest`, máy chỉ tải file nhỏ (`manifest.yaml`, báo cáo, pose, calib: `kaggle/scene_files.py`), ghi `kaggle_scene.json`; `d2s kaggle scene-files` lấy bù pose, calib cho cảnh ingest trước đó (notebook CPU `d2s-files-...`, `templates/scene_files.ipynb`); `kaggle push` gắn output notebook ingest thay vì upload cảnh; chặn chạy cảnh đó trên máy, Colab | Xong trong code, test với Kaggle giả; dữ liệu gốc đã lên Kaggle 15/11/2026: dataset `d2s-raw-nuscenes-mini` (nuScenes v1.0-mini nguyên bản), notebook `d2s-kitti360-0003-raw` (KITTI-360 0003 đủ 1031 khung, 4 camera, LiDAR) cùng dataset `d2s-raw-kitti360-meta` (calib, pose, box 3D); notebook ingest chạy thật 15/11/2026: `d2s-ingest-nuscenes-mini-0061` ingest nuScenes `scene-0061` trên CPU Kaggle, báo cáo 0 lỗi, manifest trùng cảnh ingest trên máy (bỏ qua phiên bản converter). Lần tải đầu gặp 429 của Kaggle, chạy lại lệnh thì tải xong. Chưa train run nào từ cảnh ingest trên Kaggle | |
| Phiên bản đầu ra của converter (`source.output_version`, `d2s-manifest/1.1`): cảnh báo cảnh cũ ở `scene validate`, Studio (trang cảnh), `approach check`, `run start`; `kaggle ingest` tự dùng notebook `-c<phiên bản>` mới, không đẩy lại notebook cũ (mục 4.2) | Xong trong code, test với Kaggle giả (17/11/2026); chưa chạy thật trên Kaggle | |
| Colab (`colab/`): phiên GPU, upload cảnh, SMPL và bản run theo phần có sha256, job tách khỏi kết nối, trạng thái và log, tải về và ghép như Kaggle (`engine/remote.py`), mất phiên và chạy tiếp; `run start --executor colab`; Studio `/api/colab` và theo dõi tự tải về (`studio/api/colab_watch.py`, vòng hỏi chung với Kaggle ở `remote_watch.py`) | Xong trong code; test với Colab giả (mã chạy trên VM được chạy thật trong thư mục tạm); cờ lệnh `colab` đọc từ `--help` và mã nguồn google-colab-cli 0.7.5; **chưa chạy thật** | |
| Colab: tài khoản Google và phiên bản CLI trên Studio (`colab/accounts.py`, `account_helper.py`, route `/api/colab/accounts`, `/login`, `/cli`, `d2s colab account`, `d2s colab update`) | Xong trong code; test với helper giả; đăng nhập thật đã chạy trên google-colab-cli 0.8.0 ở Fisheye Fusion Lab, chưa chạy thật qua Studio | |
| Studio: tải dữ liệu gốc từ máy người dùng qua trình duyệt (`studio/api/uploads.py`, `uploads/<tên>/`, route `/api/sources/uploads`, ô nạp cảnh) | Xong trong code; test; chưa tải bộ dữ liệu thật qua port forward | |
| Studio: lấy dữ liệu gốc từ Google Drive qua phiên Colab CPU (`colab/drive.py`, route `/api/colab/drive/...`, việc `colab_session` và `drive_pull` có tiến độ, ô nạp cảnh) | Xong trong code; test với VM giả chạy thật đoạn code đọc Drive; đã duyệt và tải một thư mục nhỏ (2,3 MB) qua Studio từ phiên đã mount sẵn, và lấy được trang cấp quyền Google thật; chưa đi hết bước đồng ý trên phiên mới, chưa tải bộ dữ liệu lớn | |
| Studio: nút cài môi trường chính trên máy chạy Studio (`engine/env_install.py`, route `/api/environment/install`, ô môi trường ở trang tạo run) | Xong trong code; test với script cài giả chạy thật (bước, log, cài tiếp, dừng nhóm tiến trình); chưa cài thật hết 8 bước qua Studio | |
| Studio: trợ lý hỏi đáp (`studio/api/assistant.py`, route `/api/assistant`, ngăn Trợ lý; Anthropic qua SDK, OpenAI, Gemini, OpenRouter, endpoint tự đặt; đề xuất cấu hình mở trang tạo run) | Xong trong code; test với nhà cung cấp giả (cả gói `anthropic` giả); chưa gọi nhà cung cấp thật | |
| Studio: thời gian còn lại của stage đang chạy (`frontend/src/eta.ts`: từ sự kiện `progress`, còn lại = đã chạy × (1 − f) / (f − f0) tính từ lần báo đầu của stage; hiện ở ngăn Hoạt động và đường stage của trang run) và của việc nền có `progress` (tải từ Drive) | Xong trong code; kiểm công thức bằng script; chưa xem trên run train thật | |
| Approach Instant NuRec (`approaches/nurec.yaml`, `external/nurec/`, stage `prep.ncore`, `train.nurec`, `eval.ncore`, `export.nurec_ply`, `render.nurec_video`; môi trường `nurec` cài bằng `envs/install_nurec.sh` hoặc nút trên Studio; notebook Colab, Kaggle) | Chạy thật trên máy lab với KITTI-360 `drive_0005` (120 khung, 4 camera): xem `docs/methods/nurec.md`. Chỉ có đường KITTI-360; `pq-front` chưa chọn được  Bổ sung 30/11: train.nurec 0.3.0 giới hạn context theo split.train; đã kiểm sampler CPU, chưa dựng lại NuRec đầy đủ.| |
| Approach PVG, DeformableGS (`approaches/pvg.yaml`, `deformablegs.yaml`: mặc định là config DriveStudio có sẵn, 3DGS, CamPose; từ 26/11/2026 thêm renderer 3DGUT, 3DGEER (vẽ được mắt cá, tắt CamPose), CamPose tắt được, Faster-GS, và FastGS chỉ cho DeformableGS vì PVG refine theo cách riêng không áp mask của FastGS; `ut_densify=screen` chỉ cho OmniRe, Street GS vì trainer của nó là MultiTrainer; không cần box 3D, mask không có vật động) và lựa chọn OmniRe nhiều camera (`extended_cam`, `omnire_extended_cam.yaml`). `train.drivestudio` tự tắt `data.pixel_source.load_dynamic_mask`, `load_objects` khi cảnh không có mask vật động, box; `export_preview.py` bỏ node RigidNodes rỗng | PVG chạy thật (thử nhanh) trên KITTI-360 không box: đủ năm stage, PSNR 13,8 (`docs/methods/nurec.md`). DeformableGS, OmniRe nhiều camera chưa chạy thật. Các biến thể 3DGUT, 3DGEER, FastGS, Faster-GS của PVG, DeformableGS mới kiểm `approach check` và test config, chưa chạy thật | |
| Approach BezierGS (`approaches/beziergs.yaml`, method `beziergs` của `train.drivestudio`, `configs/methods/beziergs.yaml`): node `BezierNodes` (`recon/models/nodes/bezier.py`, toán ở `bezier_math.py`) thay `RigidNodes`, `BezierTrainer` (`recon/trainers/bezier.py`) thêm lần vẽ vật động, bản đồ vận tốc và ba loss; renderer 3DGS (đã chạy thật), 3DGUT và 3DGEER (có config từ 30/11/2026, chưa chạy thật), không CamPose, cần box 3D và mask động (`docs/methods/beziergs.md`) | Xong trong code; test CPU (với `pytorch3d`, `gsplat` giả); đã chạy 30k iteration trên Kaggle T4 với Waymo 017: PSNR 27,2–27,8 so với 29,9 của BezierGS gốc; StreetGS cùng cảnh, cùng quy trình đạt 27,4, nên khoảng cách nằm ở phần chung với framework, chưa rõ nguyên nhân; thử biến thể `fastgs` (`beziergs_fastgs.yaml`): ít hơn 7 lần Gaussian, PSNR gần như giữ nguyên; `make test-gpu` chưa chạy. Từ 30/11/2026: `export.preview` ghi vật động như xe cứng (pose khớp từ vị trí Gaussian, `recon/tools/bezier_export.py`), `export.ply_world --rigid_frame` đặt được vật động; tool `recon/tools/check_bezier_motion.py` so chuyển động đã học với box; chưa chạy trên checkpoint thật | |
| Studio: trang Thư viện (`engine/libraries.py`, route `/api/libraries`): môi trường chính, Instant NuRec, renderer CUDA, NCore, công cụ dựng người, SegFormer, SDK 7 dataset, uv, Colab CLI, Anthropic SDK, Node.js; trạng thái và nút cài qua `InstallFlow` (`start_command` cho lệnh pip, tải weight, `uv tool`) | Danh mục đọc đúng trạng thái trên máy lab; test với lệnh cài thật (Python) và route; chưa bấm cài SDK nào thật | |
| Studio: trang Benchmark (`#/benchmark`, `frontend/src/pages/BenchmarkPage.tsx`, route `GET /api/benchmarks[/{name}]` ở `studio/api/routes/benchmarks.py`) hiện kết quả `run_benchmark`; dữ liệu mẫu có `benchmarks/demo.yaml` | Test API và dữ liệu mẫu; trang đã dựng và chụp màn hình bằng Firefox với dữ liệu mẫu (chưa có số R2, R3 thật vì chưa có run GPU) | |
| Nối trang So sánh với Benchmark: nút "Lưu thành benchmark" (`components/SaveBenchmark.tsx`, `POST /api/benchmarks/{name}/entries`, `engine/benchmark.py` `save_entry`); link "Xem trên trang So sánh" ở mỗi nhóm, trang So sánh nhận tham số `runs` để chỉ hiện các run đó | Test engine và API (tạo file, thay nhóm, giữ `calibration`, run lạ, tên lạ); kiểm kiểu TypeScript; chưa bấm thử trên trình duyệt | |
| Study scalability, sensitivity (mục 2.17): khối `studies` của file benchmark (`d2s-benchmark/0.3`, `d2s-benchresult/0.5`), `run_study`, `save_study`, `POST /api/benchmarks/{name}/studies`, bảng study của `d2s benchmark`, khối Study trên trang Benchmark (bảng, đường PSNR, VRAM, thời gian train), chế độ Study của hộp "Lưu thành benchmark" | Test schema, engine, API (sắp theo giá trị, đọc giá trị từ run, cảnh báo khác approach, cấu hình, GPU, lỗi run lạ, thay study cùng tên); đã bấm thử trên Studio với dữ liệu mẫu (lưu study, xem trang Benchmark, link sang So sánh). Chưa có study với số thật | |
| Lệch calibration có kiểm soát (mục 2.17): `train.drivestudio.calib_rot_deg`, `calib_trans_m`, `calib_cameras`, `calib_seed`; `recon/data/calib_perturb.py` áp trong `DrivingDataset.build_data_source` trước khi chiếu LiDAR | Test hàm lệch (đúng góc, đúng độ dời, cố định theo seed, chỉ camera được chọn, cả `cam_to_worlds_start`), test lệnh train (đặt khoá config chỉ khi có lệch, camera ngoài split lỗi), study đọc `calib_rot_deg`. Đã kiểm trên loader thật (`DrivingDataset` từ config của run `f8a6`, nuScenes 3 camera, 191 khung, 28/11/2026): `calib_rot_deg=1, calib_trans_m=0.05, calib_cameras=[1]` làm camera 1 lệch 1,0001° và 0,050 m, cùng một phép lệch ở mọi khung, khớp `perturbation()`; camera 0, 2 không đổi. **Chưa train thật** | |
| Studio: ghép video hai run thành một MP4 ở trang So sánh (`studio/api/video_compare.py`, route `/api/compare/videos`) | Ghép thật hai video run PVG, NuRec trên máy lab (`docs/methods/nurec.md`); test | |
| Studio: công cụ kiểm tra dữ liệu ở trang Cảnh: ảnh toàn cảnh 360° và LiDAR chồng ảnh (`studio/api/frame_tools.py`). Các phần khác của trang legacy Fisheye Fusion Lab đã có sẵn ở drive2sim: nhập KITTI-360 (ingest), dữ liệu demo (`make_demo`), train GEER nhỏ (run 3DGEER, thử nhanh), trang Experiment (So sánh, báo cáo), gói zip Colab, Kaggle (executor), tập con (split theo đoạn khung, camera; `d2s pack`) | Chạy thật trên KITTI-360 `drive_0005`: toàn cảnh phủ 79% (2048×1024, 1,9 s), LiDAR khít mép nhà, xe trên camera pinhole và mắt cá; khi merge nhánh `feat/studio-fisheye-lab` (20/11/2026) ghép với ảnh chồng do loader tạo (`recon/tools/lidar_overlay.py`): cùng thang màu, điểm trên thân xe tô xám, test phép chiếu nhanh trùng loader, dataset cách nhanh chưa đọc được thì dùng ảnh của loader cho các khung có sẵn | |
| Studio: nhận dạng dataset khi duyệt Google Drive (cùng `inspect_source` trên cây dựng lại, như Fisheye Fusion Lab nhận ra gốc KITTI-360 trên Drive), chỉ tải một chuỗi KITTI-360 (`kitti360.sequence_prefixes`) hoặc vài mục đã tick (`include` của `pull_folder`) | Chạy thật trên Drive của người dùng: `datasets/kitti360_full` nhận ra KITTI-360 | |
| Studio: bản xem trước video cho trình duyệt (`studio/api/preview.py`); Colab tải qua `colab exec` khi API nội dung lỗi | Xong; test; chưa phát thử với run thật | `b1983fb`, `6fb4609` |
| Trang Môi trường: quét bỏ cache, import worker có timeout, kiểm lại sau cài, danh mục MCGS/SAM2/SLAM/autolabel/SMPL | Test hồi quy checker và hàng đợi; build UI và kiểm trình duyệt local. Chưa cài toàn bộ trên máy GPU sạch | |
| `envs/main.yml`, `envs/install_main.sh`, ô cài phụ thuộc trong notebook Kaggle dùng chung script; kiểm tra môi trường (`engine/environment.py`, `GET /api/approaches/{id}/environment`, `d2s approach check`) | Đã cài thử trên máy cá nhân (Quadro T2000, CUDA toolkit 12.8); notebook Kaggle chạy thật 14/11/2026: qua bước PyTorch và `requirements.txt` trong venv 3.10, lỗi ở bước build gsplat-geer vì image Kaggle chỉ có `nvcc` 13.0, khác major với torch cu121; nay `install_main.sh` thấy khác major thì cài CUDA 12.8 riêng (`envs/install_cuda.sh`, gói conda của NVIDIA, ~3 GB, không cần root) rồi build bằng bản đó | |
| Cài một lệnh: `envs/install.sh` (Linux: chế độ `full` khi có GPU NVIDIA, venv Python 3.10 rồi `d2s libraries install --all`; macOS, Linux không GPU: `studio`, venv Python 3.11), `envs/install.ps1` (Windows, `studio`), `envs/install.mjs` (Node: `install`, `start` chạy nền cho máy chủ không màn hình, `status`, `stop`; lấy mã nguồn bằng git clone hoặc gói nén của bản phát hành); nút **Cài tất cả** (`InstallFlow.start_all`, `POST /api/libraries/install-all`) và `d2s libraries` | Windows 10: `install.ps1`, `drive2sim-studio`, lệnh Node `install --start`, `status`, `stop` chạy hết. Máy lab: `install.sh --studio-only` và lệnh Node chạy hết; Cài tất cả cài 4 mục, bỏ Argoverse 2 (thiếu Rust), không đổi numpy, torch, matplotlib, OpenCV. Chưa chạy trọn `install.sh --full` từ máy trắng (build CUDA cỡ 1,5 giờ); chưa kiểm tra macOS | |
| Stage `prep.masks_segformer`, `prep.smpl` (cache, thư mục cảnh ảo); đầu vào tuỳ chọn của stage; approach `omnire`, `streetgs` có stage prep | `prep.masks_segformer` chạy thật trên máy (nuScenes `scene-0061`, 1146 ảnh, ~58 phút trên T2000; cache dùng lại được). `prep.smpl`: đã cài phụ thuộc (bước 8) và trỏ SMPL vào cache của PHALP, 4D-Humans; chạy tới bước tải weight 4D-Humans (2,6 GB, quá chậm trên máy này), **chưa ra `smpl.pkl`** | `3ab565b` |
| Tầng dữ liệu: `source inspect`; `scene ingest` cho nuScenes (gọi script có sẵn, sinh manifest); kiểm tra cấu trúc | Chạy thật với nuScenes v1.0-mini `scene-0061` (191 khung, 6 camera, 0 lỗi, ~2 phút) | |
| Stage `export.preview` (`recon/tools/export_preview.py`: nền, từng xe, pose theo khung) | Xong trong code; test với lệnh giả; **chưa chạy thật** (cần checkpoint và PyTorch) | |
| Viewer chính (mục 2.12) trong Studio: trang Xem 3D, mode Render GPU kiểm tra máy rồi bật `tools/viewer.py --host 127.0.0.1` cho một run và nhúng vào trang qua route chuyển tiếp `/api/gpu-viewer/proxy` (`studio/api/gpu_viewer.py`, `studio/api/viewer_proxy.py`) | Xong; test với viewer giả và server giả giống viser (`test_viewer_proxy.py`); chuyển tiếp đã chạy thật trên server lab (07/12/2026): viewer run `a6cd` (KITTI-360) hiện qua cổng Studio trong Chrome, websocket `viser-v1.0.30` nối được | |
| Xem 3D đúng hệ toạ độ (mục 2.13): PLY của tool ghi trục lên trong header, file ngoài tự đoán trục lên, khung nhìn bao phần lõi cảnh, mở ở pose camera gốc từ `cameras.json` | Xong; đã thử trong trình duyệt với một `scene.ply` thật từ nơi khác (đoán ra Z−, cảnh đứng thẳng) và run mẫu; `cameras.json` do `train.py` ghi **chưa chạy thật** (cần GPU), nên chỉ run train sau thay đổi này mới có góc camera gốc | |
| Bộ kiểm tra: chiếu LiDAR lên ảnh (`recon/tools/lidar_overlay.py`, `ingest/reports.py`, `projection_checks` trong `ingest/validate.py`, `d2s scene lidar-check`, `GET/POST /api/scenes/{id}/lidar`, `components/LidarOverlay.tsx` ở tab Kiểm tra; CONTRACTS mục 3.4): ảnh LiDAR chồng lên ảnh camera (3 khung) để người xem, không phải bước duyệt; kiểm tra thô tự động: camera gần như không có điểm (`projection.camera_sparse`), độ sâu vô lý (`projection.depth_range`), camera nghiêng bất thường so với các camera khác (`projection.camera_tilt`, từ `tilt_deg` của `rig.json`) | Xong; test cả ba cảnh báo; thử làm hỏng calib bản sao `kitti360_0003_local`: đổi vị trí camera sang mm bị bắt (`camera_sparse`), xoay `image_03` 100 độ bị bắt (`camera_tilt`; kiểm mật độ không bắt được vì camera mắt cá vẫn thấy nửa số điểm). Trên bản sao `nuscenes_scene-0061` (calib mỗi khung một file): `CAM_FRONT_LEFT` xoay 100 độ bị bắt (`camera_sparse` và `camera_tilt`), vị trí gắn ghi theo mm bị bắt (`camera_sparse`); calib `CAM_FRONT_LEFT` và `CAM_FRONT_RIGHT` đổi chỗ cho nhau **không** bị bắt (số liệu bình thường), chỉ thấy trên ảnh chồng (vạch LiDAR không khớp cây, toà nhà). Bốn cảnh thật không có cảnh báo (camera nghiêng dưới 5 độ). **Lệch nhỏ vài pixel không đo tự động:** đã thử tỉ số gradient ảnh tại mép độ sâu và cách của Levinson & Thrun (2013) trên ảnh, cả hai không tìm lại được độ lệch (4, −3) px cố ý đưa vào nuScenes, KITTI-360 (đỉnh luôn ở biên vùng tìm); muốn đo cần thứ tự vòng quét của LiDAR như `scripts/check_kitti360_projection.py` | |
| `scene ingest` cho Waymo, Argoverse 2, KITTI, nuPlan, PandaSet, PhysicalAI (converter chung, nhận dạng từng dataset) | Xong trong code; có test với dữ liệu giả; **chưa chạy thật** (cần dữ liệu và devkit của từng dataset) | |
| `scene ingest` cho KITTI-360 (`ingest/kitti360.py`, 2 pinhole + 2 mắt cá + LiDAR + pose); khớp Mei → OpenCV fisheye (`core/camera.py`) | Xong; test với dữ liệu giả; **đã chạy thật** trên chuỗi 0003 (30 khung): pose camera 0 khớp `cam0_to_world.txt` (lệch 6e-7 xoay, 0,45 mm tịnh tiến, bằng độ làm tròn của file), chiếu LiDAR khớp chuỗi chính thức tới 2e-10 px (pinhole), 0,8 px (mắt cá, do phép khớp Mei) bằng công cụ `drive2sim/scripts/check_kitti360_projection.py` (`docs/datasets/kitti360.md`). Box 3D (`ingest/kitti360_boxes.py`): đọc `data_3d_bboxes`, ghi `instances/` và `dynamic_masks/` theo định dạng KITTI của DriveStudio; test với dữ liệu giả, chạy thật 15/11/2026 trên 40 khung của chuỗi 0003 (9 xe), box chiếu lên ảnh pinhole và mắt cá trùng xe | |
| Loader DriveStudio cho KITTI-360 (`recon/data/loaders/kitti360.py`, lớp con của loader KITTI): mô hình, cỡ camera đọc từ `manifest.yaml`, ảnh PNG, camera mắt cá vẽ theo mô hình OpenCV fisheye (không khử méo), vùng ngoài góc dùng được của camera (mục 2.15) bị loại khỏi loss; config `kitti360/4cams`, `kitti360/2cams`; `train.drivestudio` tự chọn config theo manifest | Xong trong code; test với cảnh giả trên CPU (tia, góc tia so với `cv2.fisheye`, chiếu điểm, camera pinhole giữ đường cũ, `DrivingDataset` dựng được với LiDAR); **chưa chạy thật** (chưa train OmniRe, Street GS trên cảnh KITTI-360 thật) | |
| Chạy local trọn đường (`d2s run start --executor local`) cho OmniRe và Street GS trên nuScenes | **Đã chạy thật** 16/11/2026 trên Quadro T2000 (4 GB), `scene-0061`, split `front1`, 500 bước, FastGS + Faster-GS, mask và SMPL dùng lại cache: Street GS `03b6` xong mọi stage (train 250 giây, PSNR 23,66); OmniRe `3740` xong mọi stage (train 534 giây, VRAM đỉnh 2,9 GB, PSNR 23,57, gói xem trước có 18 người và trời). Lần chạy OmniRe trước đó (`aaa7`) hết VRAM vì frame server của trang Xem 3D còn giữ 984 MB trên cùng GPU. Chưa kiểm: `prep.smpl` tính từ đầu ở local (lần thử 14/11 kẹt ở bước tải weight 4D-Humans 2,6 GB; chạy được trên Kaggle), cài môi trường từ đầu trên máy mới; 30 000 bước với `front3` không vừa GPU 4 GB (Kaggle đo đỉnh 3,4–4,7 GB) | |
| Densify bằng MCMC cho OmniRe (`recon/densify/mcmc.py`, tham số stage `train.drivestudio.densify=mcmc`; nền, xe, vật biến dạng; người giữ nguyên) | Đã gỡ khỏi lựa chọn của approach: hai run 30 000 bước (`a022` 3DGS, `44d8` 3DGUT) thấp hơn mốc 1,6 dB (3DGS, so `8d9c`) và 0,8 dB (3DGUT, so `60e5` có FastGS); code, test giữ cho run cũ (`docs/methods/densify_mcmc.md`) | |
| Metric theo camera và theo vùng hợp lệ (protocol `0.3`): `train.py` ghi PSNR, SSIM, LPIPS theo từng camera, `eval.standard` đổi chỉ số camera sang `camera_id` để điền `per_camera`; khi loader có `valid_masks` (mắt cá KITTI-360, Waymo, PhysicalAI) SSIM và LPIPS chỉ tính trên điểm ảnh hợp lệ như PSNR (trước đây vùng không hợp lệ bị tô đen ở cả hai ảnh nên SSIM, LPIPS bị đẩy lên tốt hơn thực tế); ảnh không có điểm hợp lệ bị bỏ qua thay vì làm trung bình thành NaN | Xong trong code; test trên CPU (`tests/drive2sim/recon/rendering/test_image_metrics.py`); **đã chạy thật** 17/11/2026 trên Quadro T2000: OmniRe + 3DGUT + FastGS + Faster-GS, KITTI-360 0003 ingest lại trên máy 20 khung, split `every5_mixed4` (68 ảnh train, 12 test, cả 4 camera), 500 bước: mọi stage xong (SMPL bỏ qua vì đoạn không có người), `per_camera` đủ 4 camera (PSNR `image_00` 18,7, `image_01` 18,9, `image_02` 16,2, `image_03` 15,0; chỉ để kiểm đường chạy, 500 bước chưa hội tụ), train 120 giây, VRAM đỉnh 2,2 GB. Loader KITTI-360 mắt cá, `export.ply_world`, `export.preview` cũng chạy qua trong run này. Run cũ giữ `summary.json` protocol `0.2`: SSIM, LPIPS của camera có `valid_masks` không so trực tiếp được với run mới | |
| `converter_version` thêm hậu tố `.dirty-<hash8>` khi mã converter (`ingest/`, `recon/preprocess/`, `core/`) có thay đổi chưa commit, để khoá cache không trùng giữa hai bản code chưa commit | Xong; test với repo git tạm | |
| `make test-gpu`: chạy toàn bộ test bằng conda env GPU, gồm test cần PyTorch mà `make check` bỏ qua | Xong | |
| Benchmark lõi (mục 2.17): protocol `0.5` (`frames.jsonl` có `psnr_cc`, `lpips_cc`, `psnr_static`, `depth` so với LiDAR; `d2s-summary/0.8` có `shifted`, `coverage`), split có camera chỉ test (`d2s-split/0.2`), stage `eval.ply`, `engine/benchmark.py` (chuỗi phân xử R2, R3, thời gian train cùng GPU, hiệu chỉnh ngưỡng theo seed), `d2s benchmark`, `d2s-benchmark/0.2`, `d2s-benchresult/0.4`; `d2s report` đọc cả `eval.ncore` | Code và test local hoàn tất; phần đo trong `render` (`videos.py`), `train.drivestudio` với camera chỉ test, `eval.ply` và `tools/eval_ply.py` **chưa chạy thật** vì máy phát triển không có GPU (kiểm đầu tiên: KITTI-360 A1, 3.000 bước). Chưa làm: KID lệch làn. PSNR quanh chỗ nối chunk có từ 27/11/2026 (`engine/chunked.py`, `d2s-benchmark/0.3`, `d2s-benchresult/0.5`), chưa chạy trên run thật. Chủ ý không làm: `ghost_ratio`, `static_psnr` như tiêu chí xếp hạng, ATE tự tính | |
| Chạy trên GPU thuê vast.ai (`envs/vast.sh`, mục 2.18) | Script kiểm cú pháp và chạy khô; **chưa chạy trên máy thuê** | |
| MCGS-SLAM ngoài (mục 2.19): `envs/install_mcgs.sh`, `external/mcgs/` (căn quỹ đạo, dựng view test, calib), stage `prep.mcgs`, `train.mcgs`, `eval.mcgs`, approach `mcgs`; `coverage` ở `summary.json` | Có test (cảnh, pose, ảnh giả; bước vẽ và `demo.py` giả); script cài, `demo.py`, bước vẽ bằng gsplat **chưa chạy thật**. **Chưa có** notebook Kaggle, kiểm tra môi trường `external:mcgs`; cần một lần chạy thật để chốt chiều `baseline` (mục 2.19) | |
| Mốc thời gian `timestamps.txt` cho 6 converter gốc của DriveStudio (`recon/preprocess/timestamps.py`, nuScenes, Waymo, Argoverse 2, PandaSet, nuPlan, KITTI; `DRIVESTUDIO_OUTPUT_VERSION` theo dataset = 2 cho 6 dataset này, `d2s scene timestamps [--force]`, kiểm tra `timestamps.missing`/`timestamps.invalid`, nâng `source.output_version` 1 → 2 qua `TIMESTAMPS_ONLY_UPGRADE`) | Xong trong code; chạy thật trên `nuscenes_scene-0061` (`d2s scene timestamps --force`, 191 dòng, tăng ngặt, dt trung bình 100,79 ms, nâng `output_version: 2`, báo cáo kiểm tra lại **0 lỗi, 0 cảnh báo**). 5 dataset còn lại mới có test dữ liệu giả, chưa chạy trên dữ liệu thật | `9bcbdad`, `12a5a0e`, `8ed823b`, `62e54c8`, `172f1a7` |
| `sim/` L2: `core/pose.py`, `sim/renderer.py`, `sim/trajectory.py`, `sim/model_files.py`, `sim/drivestudio_renderer.py`, `sim/render_video.py`, `Stage.keep_outputs`, `Stage.affects_run_status`, stage `render.novel` (log riêng `<render_id>/log.txt`, giữ `failed-<render_id>.log` khi lỗi), `d2s render novel\|list\|delete`, API `/api/runs/{id}/renders`, hộp "Render quỹ đạo mới" và danh sách các lần render trên trang run (`NovelRenders.tsx`) (mục 2.20) | **Xong và đã nghiệm thu GPU (28/11/2026, Quadro T2000 4 GB)**: `omnire` và `streetgs` khai `level: L2` (PSNR khớp eval 97,33–inf dB trên `f8a6`, 94,32–108,47 dB trên `ccec`, khớp video novel inf dB; 3DGUT `opencv_fisheye` chạy trên KITTI-360 `82bc`, đo `max_angle` viewer vs train chênh 0 px; chạy thật `d2s render novel --shift-right 2` và `5`, `list`, `delete` trên `f8a6`, 191 khung ~122 ms/khung). `pvg`, `deformablegs`, `beziergs` giữ `L1` (DeformableGS hết VRAM trên T2000) | `22f285b`..`172f1a7` |
| `render.novel` thêm `preset: chase` (`sim/chase.py`), số đo vùng trống `coverage` (`sim/coverage.py`, đầu ra `alpha` của `DriveStudioRenderer`), vòng Fixer `fixer`, `fixer_mode`, `fixer_dtype` (`sim/novel_fixer.py`, `external/fixer/run_fixer.py --dtype`), CLI `--preset --fixer --fixer-mode --fixer-dtype`, `fixer_video_url` của API, hộp render trên Studio (mục 2.20) | **Code xong, test CPU (02/12/2026); chưa chạy thật trên GPU trong repo.** Số liệu chase và Fixer ở mục 2.20 từ thử nghiệm ngoài repo (renderer numpy, Fixer trên Kaggle T4). Test route Studio (`test_renders_api.py`) chưa chạy ở máy viết code (thiếu fastapi) |
| Viewer phát quỹ đạo đã render (`viewer/renderedTrajectory.ts`, API `trajectory_url`, mục 2.20) | Xong; test logic pose/thời gian và API, build TypeScript; kiểm tra trình duyệt bằng dữ liệu mẫu, chưa nghiệm thu hình ảnh trên checkpoint thật | |
| Nối artifact vào prep.road; gắn road_cache_key vào cả writer CARLA; phục hồi metadata video L3 từ gói cũ; sửa contract FCOS3D 1.4.0 | Đã cài (05/12/2026). Kiểm tĩnh và smoke riêng; không chạy test suite theo yêu cầu. Chưa nghiệm thu CARLA chạy thật hoặc suy luận FCOS3D thật | |
| `sim/` L3 (`actors.py`) | MVP chỉnh gói đã cài; kiểm GPU/UI xem mục 4.9 | Chưa thêm actor, inpainting, edit checkpoint hoặc CARLA |
| `sim/` L4: server gRPC `SensorsimService` (`sim/server/sensorsim.py`), nối CARLA 1.0 (`sim/carla_nurec.py`, stage `render.carla`), trang Lái thử (`sim/carla_drive.py`) | Có cho Instant NuRec (PLY, cảnh tĩnh) và cho mọi approach L2 dòng DriveStudio (OmniRe, Street GS) qua `Renderer` (`sim/carla_drivestudio.py`, `sensorsim --run`; xe, người của model hiện theo mốc thời gian CARLA hỏi) và từ gói xem trước (`sensorsim --package --build-usdz`, `sim/package_scene.py`, `sim/carla_package.py`; stage `render.carla` và trang Lái thử dùng gói khi run có gói 0.3 có ống kính, nên run PVG có gói cũng vào được CARLA); không LiDAR; PVG vào được qua gói 0.3 (nền theo thời gian khớp công thức của run, trời float `sky_cube.npz`: ảnh khớp `--run` 48,7–50,0 dB, Street GS 42,3–43,6 dB; `docs/drive2sim/SIM_PACKAGE.md` mục 6.3); `--package --build-usdz` dựng `scene.usdz` từ gói (`sim/carla_package.py`), khớp usdz dựng từ run tới làm tròn số (mục 6.4), BezierGS và DeformableGS chưa (kế hoạch ở `docs/drive2sim/SIM_PACKAGE.md`); chưa có AD stack, chấm điểm, `d2s serve` Cảnh có HD map (nuPlan, CONTRACTS mục 2.3): `map.xodr` là mạng làn của bản đồ (`sim/opendrive_lanes.py`), các làn cùng nhóm thành một road nhiều làn để Traffic Manager đổi làn; đo ở SIM_PACKAGE mục 6.5, chưa chạy trên cảnh nuPlan đã train. | `3cecceb`, `21c7bd9` |
| Pha 1 nền tảng chuẩn bị cảnh universal: `CanonicalSensorReader` (`core/sensors.py`, LiDAR 4/5/6/14 cột + `lidar_pose`/`ego_pose` + `z_ground` + multi-sweep + 4 mô hình camera), chiếu `ftheta` cho `write_dynamic_masks` (`ingest/kitti360_boxes.py`, `ingest/custom_boxes.py`), `SceneEnricher` (`engine/enrich.py`, dùng chung `CacheStore` và `mask_digest` với `engine/run.py`), `ArtifactType` thêm `instances`/`road` và `LabelSource` (`core/schema.py`), nối artifact `instances` từ cache vào `resolve.py`, `prep.masks_segformer`, `prep.smpl`, `train.drivestudio`, bảng kiểm 12 vai trò + chọn file/thư mục thủ công `role_overrides` (`ingest/checklist.py`, `ingest/probe.py`, `/api/sources/browse?include_files=true`, `/api/sources/inspect`, `/api/sources/ingest`, `IngestDrawer.tsx`) | **Xong trong code (05/12/2026)**; test CPU (`.venv` và Python 3.9), `make types && make build`, `ruff` sạch. Các stage backend G3 (`prep.autolabel`), G4 (`prep.road`), G2 (`init.depth`), G1 (`init.slam`) và giao diện trang Chuẩn bị dữ liệu thuộc Pha 2–5 chưa cài | |

Mã DriveStudio đã có sẵn trong `drive2sim/recon/`: loader 7 dataset; tiền xử lý (mask, SMPL); OmniRe, Street GS, PVG, Deformable-GS; renderer 3DGS / 3DGUT / 3DGEER; rolling shutter ở `ut`/`geer`; FastGS; `tools/eval.py`; video; `tools/viewer.py`; `tools/export_ply.py`; đọc NCore V4 cho PhysicalAI.

### 7.2 Chênh lệch với thiết kế đích (đã kiểm trong code)

| Chênh lệch | Vị trí | Việc cần làm |
|---|---|---|
| Mỗi dataset một loader riêng, phần lớn là mã chép lại | `drive2sim/recon/data/loaders/<dataset>.py` | Giữ nguyên; gộp khi có điều kiện (mục 2.4) |
| Hệ số méo của camera pinhole được ghi vào `intrinsics/*.txt` nhưng không đưa vào renderer: ảnh Waymo, Argoverse 2, PandaSet, nuPlan, KITTI coi như pinhole lý tưởng (DriveStudio: "we did not use distortion parameters for simplicity"); nuScenes có hệ số bằng 0 nên không ảnh hưởng | `drive2sim/recon/data/loaders/{waymo,argoverse,pandaset,nuplan,kitti}.py` (biến `distortions`, `_distortions`); `docs/datasets/overview.md` mục 2.1 | Đo hệ số méo thật của từng dataset và sai số hình học nó gây ra; chưa quyết |
| ~~Giới hạn góc của mô hình ống kính gán cứng~~ **Đã sửa 19/11/2026:** loader KITTI-360 che pixel mắt cá ngoài `MEI_FIT_MAX_ANGLE` viết cứng; nay đọc `cameras[].max_angle` mà converter khai báo trong manifest, tham số stage `train.drivestudio.fisheye_max_angle` đè được | `drive2sim/core/schema.py` (`ManifestCamera.max_angle`), `drive2sim/ingest/kitti360.py`, `drive2sim/recon/data/loaders/kitti360.py`, `drive2sim/stages/train/drivestudio.py` | Xong |
| Đường đọc NCore (nguồn vào) chỉ dành cho PhysicalAI: gắn cứng 7 camera, tìm file `pai_*.json`, chỉ nhận F-theta, bắt buộc có LiDAR | `drive2sim/recon/preprocess/physicalai/process.py` dòng 16, 36, 82–83, 411 | Đọc camera từ dữ liệu; thêm pinhole và fisheye OpenCV; cho phép không có LiDAR |
| Khởi tạo nằm trong dataset và trainer, bắt buộc có LiDAR | `drive2sim/recon/data/driving_dataset.py:189` (`get_lidar_samples`) | Tách thành stage `init.*`; trainer nhận `points_init` |
| Đánh giá chạy ở cuối `drive2sim/recon/tools/train.py` | `do_evaluation` trong `drive2sim/recon/tools/train.py`, `drive2sim/recon/tools/eval.py` | Tách thành stage `eval.standard` |
| Chỉ một kiểu split: test là các khung N, 2N, 3N... với mọi camera; 19 trên 21 config dataset đặt `test_image_stride: 0`, tức không có khung test | `split_train_test` trong `drive2sim/recon/data/driving_dataset.py` | Trước mắt chỉ dùng kiểu `every_nth_frame` (CONTRACTS mục 3.1); sau mới nhận split tuỳ ý |
| ~~Chạy tiếp hỏng~~ **Đã sửa, đã chạy thử trên run thật (05/12/2026):** run `20261205-162515-omnire-829c` (KITTI-360, không có người) chạy tiếp tới `eval.ply` thành công sau khi sửa thêm hai lỗi có từ DriveStudio gốc: node rỗng bị xoá lúc khởi tạo vẫn còn trong trainer khi chạy tiếp, và chia cho 0 khi checkpoint đã ở bước cuối; `SMPLNodes` không lưu `nn_ind` (run `1f43` dừng ở bước 15000) đã sửa và có test cho mọi loại node. Trước đây trước đây khi có `--resume_from` thì không lưu checkpoint nữa; checkpoint chỉ có model; nạp optimizer báo `NotImplementedError`; chạy tiếp lặp lại bước đã lưu. Nay mỗi lần lưu ghi thêm `checkpoint_resume.pth` (model, optimizer, grad scaler; ghi đè, ghi qua file tạm rồi đổi tên), chạy tiếp nạp lại optimizer và bắt đầu từ bước sau bước đã lưu; khi train xong thì xoá file này | `drive2sim/recon/tools/train.py`, `drive2sim/recon/trainers/base.py` (`state_dict`, `load_state_dict`, `initialize_optimizer`, `save_checkpoint`) | Chạy thử trên Kaggle: ngắt giữa chừng, chạy tiếp, so với run không ngắt. Số liệu tích luỹ cho densify giữa hai lần refine và trạng thái ngẫu nhiên của bộ lấy mẫu ảnh chưa được lưu |
| Config chép nguyên file: `streetgs_nocampose.yaml` khác `streetgs.yaml` 9 dòng trên 148; các bản `_ut`, `_geer`, `_fastgs` khác 10–19 dòng | `drive2sim/configs/methods/*.yaml` | Một config gốc cho mỗi method; biến thể chỉ ghi phần khác, ứng với các mục cấu hình |
| Render nằm lẫn trong viewer và trainer | `drive2sim/recon/tools/viewer.py` (2523 dòng), `drive2sim/recon/trainers/base.py` (1125 dòng) | Tách hàm render dùng riêng cho `sim/` |
| Export không có sky, SMPL, vật biến dạng; SH của xe không xoay theo xe | `drive2sim/recon/tools/export_ply.py` | Ghi rõ giới hạn; mở rộng cho `export.preview` |
| Test cho `drive2sim/recon/` mới phủ một phần: loader KITTI-360, densify MCMC, gom node, hướng nhìn SMPL, Faster-GS, FastGS, metric ảnh, export; chỉ chạy ở conda env GPU (`make test-gpu`), `make check` bỏ qua | `drive2sim/recon/`, `tests/drive2sim/recon/` | Thêm kiểm tra hồi quy cho loader các dataset khác; chạy `make test-gpu` trước khi commit thay đổi ở `recon/` |
| Phiên bản PyTorch chưa khớp: `requirements.txt` ghi `torch==2.0.0+cu117`, gsplat-geer ghi đã chạy với 2.4.1 | `requirements.txt` | Đã sửa: `requirements.txt` ghi `torch==2.4.1+cu121`, bỏ `xformers` (không dùng), `numpy 1.23.5` và `open3d 0.17.0` (bản 1.23.1 và 0.16.0 không có cho Python 3.11 của Kaggle) |

### 7.3 Nguyên tắc khi refactor

- Làm trên branch `drive2sim`; `main` cũ của teammate không bị ảnh hưởng. Thay đổi teammate làm trên `main` sau thời điểm tách được chuyển tay sang branch này.
- Mỗi bước refactor một commit riêng: bước di chuyển file chỉ đổi chỗ và sửa import, không đổi hành vi; các bước sau mới đổi hành vi.
- Sau bước di chuyển và sau mỗi bước đổi hành vi ở phần tái dựng: train lại cùng cảnh trên Kaggle, so PSNR (mục 10).
- Loader cũ và config cũ chỉ bỏ sau khi qua kiểm tra hồi quy.

### 7.4 Thứ tự làm

0. **Di chuyển mã DriveStudio vào `drive2sim/recon/`** (đã làm, ba lượt): đổi chỗ file, sửa import trong mã và chuỗi import trong config, thêm `pyproject.toml`, `drive2sim/paths.py` cho `assets/`; lượt hai tách `preprocess/` khỏi `data/loaders/`, chuyển import tương đối sang tuyệt đối, gom config method vào `configs/methods/`, docs vào `docs/datasets/` và `docs/methods/`; lượt ba chuyển `configs/` vào `drive2sim/configs/`. Sau đó tạo khung thư mục của tool và thêm submodule NCore. Đã kiểm tra tĩnh (mọi import `drive2sim...` và mọi chuỗi import trong config trỏ tới lớp có thật); **chưa chạy thật**.
1. **Kaggle chạy tiếp được:** sửa chạy tiếp (mục 7.2; đã sửa trong code, chưa chạy thử) và làm `drive2sim/kaggle/`. Chạy được OmniRe trên cảnh nuScenes mini mà teammate đã dùng; đây cũng là lần kiểm tra hành vi của bước 0.
2. **Engine và stage bọc mã hiện có:** registry, file approach có mục cấu hình, `train.drivestudio`, `eval.standard`, `export.ply_world`, `run.json`, CLI `d2s`. Video vẫn do `train.py` ghi sau đánh giá cuối; chưa tách thành stage `render.videos`. Đạt L1 theo thiết kế; Studio nhóm A–D làm song song.
3. **Tầng dữ liệu:** `source inspect`; `scene ingest` cho nuScenes (gọi script có sẵn, sinh `manifest.yaml`); bộ kiểm tra. Sau bước này `d2s run start omnire` chạy trọn đường. Chạy thật trên Kaggle cùng cảnh nuScenes mini mà teammate đã dùng, so PSNR với đường cũ. Rồi stage `prep.masks_segformer`, `prep.smpl` ghi vào cache.
4. **Tách khởi tạo:** `init.lidar` tách khỏi dataset, rồi `init.depth`. Thí nghiệm có LiDAR so với không LiDAR là đổi mục cấu hình `init`. Chưa làm bước này; ô A-0 của benchmark dùng tạm tham số `train.drivestudio.lidar=false` (mục 2.17), vì tách `init.lidar` là refactor lớn cần so hồi quy trên GPU mà A-0 không cần.
5. **Config kế thừa** thay cho config chép file. Đã cài `extends` (`drive2sim/core/config.py`, CONTRACTS mục 10.5); các biến thể `*_nocampose`, `*_geer`, `*_ut`, `*_fastgs` đã chuyển sang dạng kế thừa; `tests/drive2sim/core/test_config.py` (`VARIANTS`) kiểm mỗi biến thể chỉ khác file cha ở đúng các khoá đã khai. File gốc lấy từ DriveStudio (`omnire.yaml`, `streetgs.yaml`, `omnire_extended_cam.yaml`, `pvg.yaml`, `deformablegs.yaml`) giữ nguyên.
6. **sim/renderer.py** → L2 (mục 2.20): `Renderer` cho dòng DriveStudio, stage `render.novel`, `d2s render novel|list|delete`, hộp trên trang run; khai `level: L2` cho approach đã nghiệm thu. Sau đó: `NuRecRenderer` và server gRPC gọi qua `Renderer`; viewer chế độ chính và frame server dùng `Renderer`.
7. **L3 sau MVP** → thêm actor, inpainting và áp edit vào renderer checkpoint/CARLA.
8. **sim/server/** + CARLA → L4.
9. `scene ingest` cho các dataset còn lại; converter NCore cho CARLA, COLMAP, dữ liệu mentor theo thứ tự cần dùng; `export.ncore` khi làm NuRec hoặc L4; gộp loader khi có điều kiện (mục 2.4).

## 8. Câu hỏi mở

1. Phiên bản PyTorch và CUDA của môi trường chính. Đã chọn PyTorch 2.4.1 + CUDA 12.1 (bản gsplat-geer ghi đã chạy) và ghi vào `requirements.txt`, `envs/install_main.sh`. Còn phải xác nhận ở lần chạy thật đầu tiên trên Kaggle, và hỏi teammate bản PyTorch đã dùng khi train trên Kaggle T4 trước đây.
2. Chế độ `default` của gsplat-geer có cho kết quả giống DriveStudio gốc chạy gsplat 1.3.0 không. Nếu cần baseline đúng DriveStudio gốc thì thêm một môi trường riêng.
3. Cách đóng gói môi trường (`envs/`): hiện dùng conda cho Python và một script pip dùng chung với Kaggle. Còn mở: có lưu sẵn bản đã build (wheel hoặc container) để Kaggle khỏi build lại mỗi phiên không.
4. AD stack và tiêu chí chấm điểm ở mức L4 (SPEC mục 14).
5. Định dạng dữ liệu của mentor.
6. Đưa mọi method vào CARLA bằng một gói cảnh chung (mở rộng gói xem trước lên 0.3, server
   `--package`): đề xuất ở `docs/drive2sim/SIM_PACKAGE.md`, chưa implement.

## 9. License

FCOS3D dùng MMDetection3D 1.4.0 (Apache-2.0, gọi qua worker, không chép mã hoặc weights vào repo).
Checkpoint nuScenes có điều khoản riêng; không suy quyền dùng weights từ license mã. Tham khảo
[model card](https://huggingface.co/LibreYOLO/LibreFCOS3D); không phân phối weights cùng tool.

XSIM và xsimgs dùng Apache-2.0. Checkout XSIM giữ THIRD_PARTY_LICENSES.md cho mã kế thừa gsplat, 3DGUT và OmniRe. Quyền sử dụng weights SMPL được quản lý riêng.


- Repo: MIT (DriveStudio) cộng AGPL-3.0 (patch Bosch, FastGS dựa trên patch), nên phần thêm vào cũng phân phối theo AGPL.
- gsplat-geer đi kèm `3dgs-license.txt` của Inria (phi thương mại).
- `drive2sim/recon/tools/export_ply.py` dùng `plyfile` (GPLv3+).
- Weights SegFormer của NVIDIA dùng trong `drive2sim/recon/preprocess/masks/segformer_hf.py` chỉ cho dùng phi thương mại.
- NCore, proto `SensorsimService`: Apache-2.0; giữ nguyên ghi chú bản quyền khi đưa vào repo.
- viser, nerfview, Spark: MIT.
- websockets (BSD-3-Clause): Studio dùng để chuyển websocket của viewer GPU (`studio/api/viewer_proxy.py`); đã là phụ thuộc của viser và uvicorn.
- BezierGS (LogosIntelligenceLab/BezierGS, commit `6df0a36`): MIT; `recon/models/nodes/bezier_math.py`, `bezier.py` và `recon/trainers/bezier.py` port thuật toán của nó, ghi nguồn ở docstring đầu file.
- Dữ liệu (Waymo, nuScenes...) không nằm trong repo; dataset upload lên Kaggle luôn để private; cảnh upload lên Colab chỉ nằm trên VM của người dùng. KITTI-360: CC BY-NC-SA 3.0.
- google-colab-cli (Apache-2.0) chỉ được gọi như lệnh ngoài, không đi kèm repo.
- Fixer (nv-tlabs/Fixer, commit `b39dfca`): mã Apache-2.0, cài ngoài repo bằng `envs/install_fixer.sh`; weights `nvidia/Fixer` theo NVIDIA Open Model License; cosmos-predict2 Apache-2.0. `drive2sim/external/fixer/te_shim` viết lại phần API Transformer Engine mà cosmos-predict2 gọi, không chép mã TE.

## 10. Kiểm thử

- Kiểm tra hành vi sau khi di chuyển mã (mục 7.4 bước 0): cùng cảnh, cùng config, cùng seed, so PSNR test với kết quả trước khi di chuyển.
- Kiểm tra tầng dữ liệu: train cùng cảnh bằng đường của teammate (gọi `train.py` tay) và bằng `d2s run start`, so PSNR test (SPEC mục 13). Hai đường dùng cùng script và loader nên kết quả phải trùng, trừ sai khác do seed.
- Khi gộp loader (mục 2.4): cho loader cũ và loader chung đọc cùng cảnh giả, so từng giá trị.
- Kiểm tra hồi quy khi tách `init.lidar` và `eval.standard`: cùng cảnh, cùng seed, so với `drive2sim/recon/tools/train.py` gốc.
- Cảnh mẫu nhỏ (vài khung, 2 camera) làm fixture cho `core`, `ingest`, từng stage, `engine`.
- Kiểm tra schema cho mọi file trong `drive2sim/approaches/`, kể cả `constraints` và `presets`.
- Kiểm tra chạy tiếp: ngắt một run giữa chừng rồi chạy lại, so checkpoint và các file `done`.



### Công cụ sửa mask thân xe (26/11/2026)

**Quyết định.** `studio/frontend/src/components/EgoMaskEditor.tsx` hiển thị camera được chọn,
hướng dẫn điểm xanh/đỏ, trạng thái chờ và cọ tẩy. Nét tẩy chuyển theo pixel ảnh gốc tới
`studio/api/routes/scenes.py`, xử lý ở `studio/api/ego_mask_tool.py: erase`, ghi mask nháp.
Mask đã lưu chỉ đổi khi người dùng xác nhận lưu. Chuyển camera bị khoá khi đang xử lý.

**Lý do và ưu điểm.** Tẩy sửa được những mảng SAM2 chọn thừa mà không gọi lại model. Cọ chạy
bằng OpenCV trên mask nhị phân, cùng đường lưu và đọc mask hiện có. Không cần môi trường SAM2
để tẩy mask đã lưu.

**Nhược điểm.** Nét tẩy cần một yêu cầu tới server khi thả chuột; ảnh trung vị và mask nháp
vẫn nằm trong `reports/ego_mask/`. Chọn điểm SAM2 mới sẽ tạo lại mask từ các điểm, nên giao diện
nhắc người dùng về việc này. Endpoint và đơn vị cọ được ghi trong CONTRACTS.


### Chặn tên cảnh trùng trước khi nạp (26/11/2026)

**Quyết định.** Route ingest kiểm tra định danh và thư mục cảnh trước khi tạo job.
`BackgroundJobs.submit` hỗ trợ `exclusive` cho cùng loại việc và `target`; ingest giữ đích
`scene:<scene_id>` trong khi chờ/chạy. Kiểm tra và ghi job dùng cùng khoá luồng. Job lỗi hoặc
hoàn tất không giữ đích. Converter vẫn kiểm tra thư mục đích trước khi ghi.

**Lý do và ưu điểm.** Tên trùng được báo 409 ngay trong hộp thoại, có thể sửa tên và gửi lại.
Giao diện cảnh báo tên đã có từ danh sách cảnh, còn server kiểm tra lại để xử lý nhiều cửa sổ.
Ô tên nhận tên ngắn, thêm tiền tố dataset và hiển thị định danh đầy đủ trước khi gửi,
để người dùng nhập `test` vẫn lưu đúng dạng `phenikaa_test`.

**Nhược điểm.** Giữ đích thuộc vòng đời server Studio; converter tiếp tục chịu trách nhiệm
kiểm tra dữ liệu đích khi có tiến trình ngoài Studio. Không tạo thêm file trạng thái giữ chỗ.


### Tích hợp các nhánh benchmark, Studio và XSIM (26/11/2026)

**Quyết định.** Giữ cả artifact `observations` và `mcgs_input`. Split có camera chỉ test được
chuyển qua đường dựng dữ liệu chung; XSIM xuất đủ camera, chỉ khởi tạo và train từ các cặp train,
chấm camera chỉ test trong `Summary.shifted`, có khớp màu affine như scorer DriveStudio.
`prep.observations` kiểm tra khung test của các camera có train, thay vì gộp cả camera chỉ test.

**Lý do và ưu điểm.** Gộp nguyên thay đổi ở từng nhánh sẽ làm XSIM từ chối split mới hoặc tính
camera chỉ test vào metric tổng. Báo cáo chính được chọn từ stage eval thành công có summary,
để bước chấm PLY bổ sung không che báo cáo chính. NuRec ghi protocol theo cách chấm thực tế;
metric cũ thiếu dấu protocol tiếp tục dùng nhãn `ncore-0.3`.

**Nhược điểm.** Bộ kiểm thử local xác nhận các đường dữ liệu và tương thích; train XSIM, MCGS,
NuRec và kết nối CARLA trên GPU thật còn cần chạy xác minh riêng.


### Snapshot mask và scorer sau tích hợp (26/11/2026)

**Nguyên nhân.** Đầu vào cảnh của cache trước đây chỉ có `scene_id` và phiên bản converter.
Sửa mask trong Studio không đổi khoá, nên observations có thể giữ vùng che cũ. NuRec dùng mask
ước lượng riêng và đưa camera chỉ test vào context/refinement. MCGS bỏ hệ số méo pinhole khi
xuất view nhưng vẫn giữ ảnh méo. Scorer NuRec nhận ảnh thô, trong khi DriveStudio/XSIM đã che
pixel trước khi gọi scorer, gây lệch SSIM tại biên mask. Editor có thể tẩy nhầm nháp còn ẩn.

**Quyết định.** Giữ các module hiện có: `ingest/ego_masks.py` giải mask hiệu lực, băm nội dung
và chụp bản hiệu lực; `engine/run.py` ghi digest vào `d2s-run/0.4`, dựng cảnh ảo với snapshot.
`kaggle/bundle.py` mang các PNG/status nhỏ qua `scene_ref.json` base64, nên dùng lại dataset cảnh
trên Kaggle/Colab được. Cảnh ảo ở `.runtime/<run_id>/` được dựng lại tại máy chạy để không gói
nhầm symlink dữ liệu lớn. Không thêm package hoặc cây thư mục mã mới (mục 3/3.1 giữ nguyên).

`prep.ncore` truyền mask chính thức qua converter và cùng rectifier của RGB. `external/mcgs/views.py`
đọc resolver chung, dùng `initUndistortRectifyMap` với K gốc cho cả RGB và valid mask pinhole;
biên ngoài ảnh bị loại. `train.nurec` loại camera chỉ test khỏi context, refinement xuất đúng
cặp train, `eval.ncore` tách overall/shifted và metric khớp màu. Scorer chung đặt pixel không hợp
lệ về 0 trước bản đồ SSIM; protocol mới 0.6. `engine/benchmark.py` nhận diện `eval.ncore` 0.5 cũ
thành nhóm riêng, giữ khả năng so DriveStudio 0.3–0.6 vốn đã che ảnh trước scorer.

Editor giữ nháp ở `reports/ego_mask/` như quyết định hiện có, thêm discard và revision cùng
nguồn saved/draft tường minh. PNG thay nguyên tử; một RLock trong Studio giữ thao tác kiểm
revision và sửa file liền nhau. Client cũ vẫn dùng được, client Studio mới gửi revision.

**Ưu điểm.** Cache đổi theo mask thật, run resume giữ dữ liệu cũ, remote không phải upload lại
cảnh lớn. Mask cùng hình học với ảnh, camera chỉ test giữ đúng vai trò và editor sửa đúng bản.

**Nhược điểm và lựa chọn khác.** Mỗi run giữ thêm vài PNG và status, chưa đo dung lượng trên toàn
bộ cảnh thật. Base64 làm payload snapshot tăng khoảng một phần ba so với PNG. Đổi digest làm
cache của run mới không dùng khoá cảnh cũ, nên lần đầu phải tính lại. Run cũ không có snapshot
không thể khôi phục mask lịch sử. Xoá cache khi sửa mask không giải quyết resume/remote và phá
cache vẫn còn hữu ích; băm cả thư mục cảnh quá tốn công so với việc chỉ băm mask có thể sửa.
Khoá editor chỉ bảo vệ một tiến trình Studio; chưa có nhu cầu chạy nhiều server cùng workdir.

**Tiến độ (bổ sung mục 7.1).** Đã triển khai các đường code và test hồi quy local cho sáu lỗi.
Chưa nghiệm thu train/render trên GPU hoặc job Kaggle/Colab thật; xem báo cáo kiểm thử của đợt
sửa để phân biệt test bằng dữ liệu giả, CPU và nghiệm thu dữ liệu thật.


Kiểm chứng đợt sửa: bộ local và Python 3.9 cùng đạt 768 passed, 49 skipped; nhóm bổ sung
loader/refinement/benchmark đạt 109 passed trong môi trường conda. `make test-gpu` đạt 1004
passed và 3 lỗi BezierGS đã có trước đợt sửa (các test CPU gọi toán CUDA của gsplat); mã BezierGS
không đổi. Build và sinh kiểu Studio qua. Playwright headless với API thật, cảnh ảnh giả đã
kiểm mở nháp, bỏ nháp trên server, tẩy đúng nguồn saved, quay lại camera vẫn có nháp, từ chối
revision cũ và lưu thành mask chính thức; không có lỗi JavaScript. Đây là kiểm chứng local,
không thay thế train/render bằng dữ liệu thật trên GPU hoặc thực thi cloud.

### Tạm dừng XSIM, tắt approach thay vì xoá (28/11/2026)

**Quyết định.** Không dùng XSIM trong tool ở giai đoạn này. Approach `xsim` được tắt bằng trường
`disabled` của file approach (CONTRACTS mục 4.1): ẩn khỏi Studio, CLI, Trợ lý; mọi đường tạo, chạy
tiếp, xuất lại, đẩy run và cài môi trường riêng đều từ chối kèm lý do. Code (`external/xsim/`,
stage `prep.observations`, `train.xsim`, `eval.xsim`, `envs/install_xsim.sh`) và run cũ được giữ.

**Lý do.** Sau khi sửa các lỗi tích hợp (MPLBACKEND, SMPL PHENIKAA, `workdir` của stage, biến môi
trường của config gốc, bản vá pytoast, chạy tiếp trên Kaggle), XSIM train được trên Kaggle nhưng hết
VRAM của T4 (14,56 GB dùng được) ở bước densify khoảng 7.000–7.800/40.000 trên cả hai split
PHENIKAA. Chiến lược densify `Eval3D` của cấu hình gốc không giới hạn số Gaussian; README XSIM cần
GPU từ 24 GB; Kaggle không cấp L4 (yêu cầu `NvidiaL4` vẫn chạy T4). XSIM là method mô phỏng cảm biến
(camera cùng LiDAR, cảnh sửa được); mục tiêu hiện tại của tool là dựng lại ảnh camera, nơi OmniRe
nhẹ hơn và đã chạy ổn.

**Ưu điểm.** Không mất công tích hợp đã làm; bật lại bằng cách bỏ một dòng; approach khác, run và
API khác không đổi. **Nhược điểm.** Code XSIM vẫn phải giữ biên dịch được và test vẫn chạy phần
adapter; trường `disabled` thêm một điều kiện vào các điểm vào (`resolve`, `execute_run`, push,
cài môi trường). **Phương án khác.** Xoá XSIM (mất công tích hợp, khó bật lại); giữ hiện mà chỉ
cảnh báo (người dùng vẫn tốn GPU vào run sẽ hết VRAM); đổi cấu hình densify sang MCMC có trần (không
còn là XSIM gốc, chưa đo chất lượng).

### Thuật ngữ: hướng tiếp cận và phương pháp (28/11/2026)

**Quyết định.** Người dùng thấy hai tầng: *hướng tiếp cận* (`kind`: tối ưu theo từng cảnh,
feed-forward, SLAM) chứa các *phương pháp* (OmniRe, Street Gaussians, BezierGS, PVG, DeformableGS,
Instant NuRec, MCGS-SLAM). Studio đổi chữ "Approach" thành "Phương pháp" ("Method" trong bản tiếng
Anh) và ghi "Hướng tiếp cận:" trên tiêu đề nhóm ở trang Chạy mới; `d2s approach list` có cột "hướng
tiếp cận" và xếp theo nó. Định danh, file, API và lệnh CLI giữ tên `approach`.

**Lý do.** Trước đây chữ *approach* của tool chỉ thứ mà bài báo và người đọc gọi là *method*, còn
cách giải bài toán lại không có tên riêng, nên dễ hiểu nhầm trên Studio và trong báo cáo.
**Nhược điểm.** Code và tài liệu kỹ thuật vẫn dùng `approach` cho phương pháp, phải đọc ghi chú
thuật ngữ (SPEC mục 3). **Phương án khác.** Đổi tên toàn bộ (`approach_id` → `method_id`, thư mục,
API, `run.json`): phá dữ liệu và API cũ, không chọn.


### Studio workspace theo gallery v2 (01/12/2026)

Code mới nằm trong `drive2sim/studio/frontend/src/`: `workspace.css` (token và bố cục),
`components/ReadinessList.tsx` (đánh giá theo phương pháp), `components/ChunkedResults.tsx`
(kết quả dựng chia chunk). Các file này thuộc nhóm frontend của cây mục 3 và bảng mục 3.1.
Tiến độ mục 7.1: triển khai giao diện workspace trên các trang hiện có, giữ API/pipeline.


### Khung tiền đề L3/L4 universal (G0–G4), lưu artifact trong cache và kế hoạch triển khai (05/12/2026; Pha 1 đã cài, Pha 2–5 thiết kế)

**Quyết định.** Chia tầng chuẩn bị dữ liệu cho log tự thu thành năm nhóm theo đầu ra (**G0**
mask/SMPL đã có, **G1** pose ego, **G2** hình học khởi tạo, **G3** `prep.autolabel` sinh
`instances/`, **G4** `prep.road` sinh `road/` → `map.xodr`). Thiết kế theo kiến trúc **ba lớp
universal** để không viết cứng theo một dataset hay một dòng cảm biến:

1. **Tầng đọc & chuẩn hoá cảm biến dùng chung (`drive2sim/core/sensors.py`):** mọi stage G1–G4 đọc
   dữ liệu qua `CanonicalSensorReader` dựa vào `manifest.yaml`, không đọc thẳng `.bin` cố định 4
   cột và không rẽ nhánh theo tên dataset:
   - *LiDAR đa dạng thức:* tự nhận bố cục nhị phân trong `lidar/` (4 cột KITTI/PHENIKAA/nuScenes/
     custom, 5–6 cột, 14 cột của Waymo, hỗ trợ nhiều cảm biến trong `manifest.lidars`), tự chọn
     đúng pose (`lidar_pose/` nếu có, không thì `ego_pose/`), chuẩn hoá thang `intensity` về
     `[0, 1]` kèm cờ `has_intensity` (khi toàn 0 hoặc thiếu), ước lượng cao độ mặt đất cục bộ
     `z_ground` theo khung (không giả định cố định `-1,65 m`), và hỗ trợ gộp nhiều sweep theo
     ego-motion (`sweep_window`) cho cảm biến thưa (16–32 tia).
   - *Camera đa ống kính:* trả ảnh, nội tham số, hệ số méo và `T_cam_world(t)` thống nhất cho
     `opencv_pinhole`, `ideal_pinhole`, `opencv_fisheye`, `ftheta`, dù extrinsics cố định hay lưu
     theo từng khung.
2. **Backend cắm rút qua Registry + Worker (`drive2sim/stages/prep/autolabel/`, `road/`, `init/`):**
   mỗi nhóm có bảng đăng ký backend khai báo năng lực (`BackendCapabilities`: cảm biến cần, có cần
   `intensity` không, dải mật độ điểm, độ cao gốc mong đợi để tự dịch `z` theo `z_ground` rồi dịch
   ngược về world của cảnh). Backend nặng chạy trong môi trường riêng qua giao thức `d2s-worker`
   (CONTRACTS mục 9); UI/CLI hiển thị tường minh tên từng backend đã đăng ký trong registry thay vì
   gộp chung dưới tên `auto`.
3. **Hậu xử lý chuẩn dùng chung & lưu artifact theo cấp cảnh trong `cache/` (Phương án C):**
   - Mọi backend G3 chỉ trả `Box3D` thô trong world của cảnh rồi đi qua cùng chuỗi hậu xử lý tái sử
     dụng `ingest/custom_boxes.py` (chuẩn hoá lớp, tracking theo tần số khung thực `scaled_gates`,
     đánh lại ID liên tục, chiếu `dynamic_masks/` sau khi bổ sung phép chiếu `ftheta`).
   - Kết quả G3 (`instances/`, `dynamic_masks/`) và G4 (`road/`) là artifact **cấp 1 cảnh** lưu
     trong `cache/` kèm `provenance.json` và báo cáo đo chất lượng khi cảnh có ground truth, không
     ghi đè `data/<scene_id>/` (xem [ROAD_DATA.md](ROAD_DATA.md)).
   - `prep.autolabel` (G3) chạy độc lập được từ trang Cảnh/CLI hoặc chạy trong pipeline run khi chọn
     nguồn nhãn `autolabel` (lựa chọn nguồn nhãn tường minh: `gt` | `autolabel` | `none`).
   - `prep.road` (G4) **đứng ngoài pipeline train** (không khai báo trong `approaches/*.yaml`), chỉ
     chạy từ trang Cảnh/CLI và bước dựng `scene.usdz` (`map.xodr`) cho CARLA.
   - Nếu về sau thêm tính năng chỉnh sửa tay box/làn trên Studio, bản sửa tay lưu riêng ngoài
     `cache/` để `d2s cache clean` không xoá mất công sức của người dùng.
4. **Auto-Intake Checklist có gắn file thủ công (`ingest/probe.py`, `studio/api/routes/sources.py`,
   `IngestDrawer.tsx`):**
   - Mở rộng `ProbeReport` trả thêm danh sách `checklist` cố định cho toàn bộ hạng mục chuẩn của
     `drive2sim` (trạng thái `ok` / `missing` / `invalid`, đường dẫn hiện tại, và `auto_hint` ghi rõ
     tính năng + bước tạo tự động về sau nếu thiếu).
   - API `/api/sources/inspect` và `/api/sources/ingest` nhận thêm `role_overrides: dict[str, str]`
     (ánh xạ vai trò → đường dẫn file/thư mục người dùng chọn thủ công); backend chạy lại reader
     tương ứng để kiểm tra tính hợp lệ, nối vào danh sách nguồn nạp và tính lại `method_readiness`
     trước khi người dùng bấm Xác nhận hoặc Huỷ.
   - Bảng kiểm chỉ báo `ok` cho mục mà converter thực sự chép vào cảnh: `probe.py` giới hạn vai trò
     theo kiểu nguồn (`STRUCTURED_EXTRA_ROLES`; bố cục chuẩn nhận box `instances/` chuẩn và lớp phụ
     trợ, COLMAP/nerfstudio/`scene_spec` không nhận gì thêm), `ingest_canonical` chép các lớp đó
     trước khi dựng manifest, còn mask của nguồn tự do được đổi tên chuẩn bằng
     `map_masks_to_frames`. Có box 3D thì `dynamic_masks/` chiếu từ box như DriveStudio.

**Lý do và ưu điểm.** Hiện trong codebase các dataset đã có định dạng LiDAR khác nhau (KITTI/
PHENIKAA 4 cột + `ego_pose`, nuScenes 4 cột + `lidar_pose`, Waymo 14 cột, log tự thu khác mật độ
và độ cao gắn cảm biến). Tách tầng `CanonicalSensorReader` + `BackendCapabilities` giúp một backend
chạy được trên mọi loại LiDAR/camera mà không nhân đôi code hay lỗi ngầm sai hệ trục/cường độ. Đặt
G3/G4 trong `cache/` giữ dữ liệu canonical bất biến, so sánh trực tiếp được nhãn auto với nhãn
ground truth trên cùng cảnh và đổi backend mà không phải ingest lại.

**Nhược điểm và phạm vi ảnh hưởng.** Khác với `sky_masks/` chỉ gắn vào `scene_view` của
`train.drivestudio`, artifact `instances/` trong `cache/` cần nối qua `ArtifactKind`
(`drive2sim/core/schema.py`), `resolve.py` (nới `cuboids: required` khi có `prep.autolabel`),
`prep.masks_segformer`, `prep.smpl`, `view_extras` của `train.drivestudio` và API Studio. Mở đường
thuần camera cũng cần nới `uses_lidar = True` trong `TrainDrivestudioStage` và bỏ bắt buộc nạp
LiDAR lúc đánh giá khi cảnh không có `lidar/`. **Phương án khác.** Ghi thẳng `instances/` và
`road/` vào `data/<scene_id>/` lúc ingest (Phương án B): ít phải nối pipeline hơn nhưng ghi đè
nhãn gốc và buộc ingest lại khi đổi backend, không chọn.

**Kế hoạch triển khai (5 pha):**
1. **Pha 1 — Nền tảng universal & đường nối `cache/` (đã cài đặt, test CPU ở `.venv` và Python 3.9):**
   - `drive2sim/core/sensors.py` (`CanonicalSensorReader`: LiDAR 4/5/6/14 cột, `lidar_pose`/
     `ego_pose`, chuẩn hoá `intensity`, ước lượng `z_ground`, multi-sweep; camera 4 mô hình ống
     kính) kèm test đơn vị trên đủ các biến thể dữ liệu.
   - `drive2sim/engine/enrich.py` (`SceneEnricher`: chạy stage cấp cảnh độc lập dùng chung
     `CacheStore` và `mask_digest` với `engine/run.py`), bổ sung `instances`, `road` vào
     `ArtifactType` và `LabelSource` (`core/schema.py`); nối `resolve.py` (chấp nhận
     `cuboids: required` khi có stage sinh `instances`), `prep.masks_segformer`, `prep.smpl` và
     `train.drivestudio` (`view_extras` đọc `instances/` + `dynamic_masks/` từ cache).
   - Phép chiếu `ftheta` cho `write_dynamic_masks` (`ingest/custom_boxes.py`,
     `ingest/kitti360_boxes.py`, `ingest/custom.py`).
   - Bảng kiểm 12 vai trò và chọn file/thư mục thủ công (`ingest/checklist.py`, `ingest/probe.py`,
     `/api/sources/browse?include_files=true`, `/api/sources/inspect`, `/api/sources/ingest` và
     `IngestDrawer.tsx`) kèm `role_overrides`, `auto_hint`, cập nhật động `method_readiness` và
     xác nhận/từ chối nạp cảnh.
2. **Pha 2 — G3 (`prep.autolabel`, backend LiDAR trước):**
   - Tạo interface `AutoLabelBackend`, registry backend, stage `prep.autolabel` (hậu xử lý chung qua
     `custom_boxes.py`, tự chấm AP/ID-switch khi cảnh có GT).
   - Cắm backend LiDAR thích nghi đa cảm biến (MS3D++ / OpenPCDet trong môi trường worker riêng, tự
     dịch `z_ground` và gộp sweep khi mật độ thưa). Kiểm chứng trên nhiều kiến trúc LiDAR khác nhau:
     `nuscenes_scene-0061` (32 tia, `lidar_pose`), `kitti360` (64 tia, `ego_pose`), `phenikaa`.
   - Tích hợp Studio: chọn nguồn nhãn (GT / auto-label), xem box/track và báo cáo đo.
3. **Pha 3 — G4 (`prep.road` → `map.xodr`, backend LiDAR trước):**
   - Chốt schema JSON cho `road/`, tạo stage `prep.road` và backend LiDAR (tách mặt đất, trích mép/
     vạch khi `has_intensity = True`, suy chiều từ track G3).
   - Nối `sim/carla_scene.py` đọc `road/` sinh `map.xodr` (fallback về tuyến 2 làn theo quỹ đạo nếu
     chưa có `road/`). Kiểm chứng trên KITTI-360 `0003` và hiển thị BEV trên Studio.
4. **Pha 4 — Mở đường thuần camera (`lidar_source = None` + G2 `init.depth`):**
   - Nới `TrainDrivestudioStage.uses_lidar`, `DrivingDataset` và `eval` để chạy được cảnh không có
     `lidar/` (bỏ qua depth metric thay vì lỗi thiếu file).
   - Tách `init.depth` (depth stereo/đơn mắt/SfM) và sửa bước khởi tạo nền/actor của OmniRe, Street
     GS để nhận điểm khởi tạo từ G2.
5. **Pha 5 — G1 (`init.slam`) và backend chỉ camera cho G3, G4:**
   - Bọc `MCGS-SLAM` / SfM thành stage `init.slam` cho log thiếu pose tốt.
   - Thêm backend chỉ camera cho `prep.autolabel` và `prep.road` trên đúng contract đã khoá ở Pha 2–3.


### G4 tối thiểu: lớp đường độc lập (05/12/2026)

**Quyết định.** `road/` là artifact SceneEnricher, không là node Gaussian. Dùng canonical reader,
đất LiDAR và quỹ đạo xe để dựng một đoạn OpenDRIVE; trường nguồn phân biệt suy luận và giả định.
**Lý do.** Có đường dùng chung mọi approach mà không train lại; không âm thầm thêm làn đối diện
hay vạch kẻ. **Đánh đổi.** Không có HD-map chuẩn, chỉ có kiểm tự nhất quán; chưa có ngã tư và
topology; căn world CARLA phải do caller cung cấp. Phương án giữ tuyến hai làn giả định chỉ còn
là fallback được đánh dấu. **Tiến độ 7.1.** Backend, schema, BEV, map writer và kiểm CPU thật
đã có (ROAD_DATA.md); nhập CARLA và depth metric ngoài trời chưa nghiệm thu.

### Tích hợp proxy viewer và sửa lựa chọn bộ cài NuRec (08/12/2026)

**Quyết định.** Giữ địa chỉ bind của viewer hiện có, nhưng proxy HTTP/websocket kết nối tới
`host` và `port` từ trạng thái `GpuViewers`. Địa chỉ wildcard được đổi thành loopback tương ứng;
IP cụ thể được giữ lại. HTTP upstream bỏ proxy môi trường để không gửi lưu lượng nội bộ qua
proxy bên ngoài. Không lấy địa chỉ upstream từ tham số trình duyệt.

**Lý do.** Chỉ kết nối `127.0.0.1` không tới được viewer khi `--host` là một IP cụ thể. Đổi tất
cả viewer về loopback sẽ làm thay đổi cách dùng địa chỉ/cổng đã hỗ trợ, nên giữ cấu hình bind
và sửa nơi kết nối. Kiểm Host/Origin của websocket giữ cùng chính sách với Studio.

**Ưu điểm.** Máy khách chỉ cần truy cập cổng Studio; vẫn giữ chế độ bind và phân biệt viewer với
frame server. Lựa chọn `install_env` hướng nút cài tới đúng phần NuRec còn thiếu, tránh cài lại
Instant NuRec mà không giải quyết lỗi.

**Nhược điểm.** Studio phải chuyển tiếp lưu lượng viewer và cần thư viện `websockets>=13`.
Kiểm thử proxy dùng server HTTP/websocket giả; chưa nghiệm thu render GPU hoặc kết nối qua
Tailscale/SSH thực tế. Không chạy build image Docker hay huấn luyện NuRec trong đợt tích hợp.

**Cấu trúc và tiến độ.** Module `studio/api/viewer_proxy.py` đảm nhiệm transport; route trong
`studio/api/app.py` lấy địa chỉ viewer từ trạng thái. `engine/environment.py` chọn bộ cài,
`engine/env_install.py` kiểm điều kiện và `external/nurec/full.py` kiểm Docker. Các phần này đã
được tích hợp vào nhánh review, kèm test hồi quy và frontend build chung cho hai bản sửa.

### Chặn lỗi xuất LiDAR của NuRec trước huấn luyện (08/12/2026)

**Nguyên nhân.** Converter KITTI-360 ghi `model_element=None`, khoảng cách đều dương và bỏ điểm
gần cảm biến; dữ liệu không chứa tia đã phát nhưng không có phản hồi. NuRec commit
`ffce3667841691c7fe2ca763c5c10e2949c8ca0e` mặc định xuất firing patterns;
`nurec/utils/lidar_pattern_recovery.py` từ chối bản ghi chỉ có phản hồi khi xuất artifact.

**Quyết định.** Giữ kiểm tra của NVIDIA và mặc định yêu cầu mẫu tia đầy đủ. Stage kiểm sớm nguồn
KITTI-360 đã biết không đáp ứng; thêm lựa chọn tường minh bỏ firing-pattern export khi người
dùng chỉ cần artifact camera. Không sửa converter để bịa tia hoặc khai mô hình LiDAR ước lượng
như calibration thật.

**Ưu điểm.** Tránh tốn cả lượt train rồi mới phát hiện lỗi; có đường thử xuất camera mà vẫn dùng
LiDAR để train. **Đánh đổi.** Bỏ export firing pattern làm artifact không render được model-free
LiDAR, nên chỉ được bật theo lựa chọn người dùng. Muốn giữ năng lực đó phải có nguồn chứa đủ tia
phát hoặc mô hình cảm biến được xác thực.

**Chỗ đặt code.** Kiểm nguồn ở `stages/train/nurec_full.py`; option ở
`approaches/nurec_hybrid_full.yaml`; câu lệnh Hydra vẫn do `external/nurec/full.py` dựng. Không
thêm module hoặc đổi định dạng cache. **Tiến độ.** Sửa đường gọi và thêm test local; chưa chạy
lại Docker/NuRec trên GPU để xác nhận xuất artifact thật.

### Chỉnh bố cục chi tiết cảnh (08/12/2026)

`ScenePage.tsx` giữ các tab, API và state hiện tại; `ScenePreparation.tsx` dùng Panel, field và
Note chung, chia hai nhóm công việc trong details/summary gốc của trình duyệt. Chuẩn bị được
thu gọn ban đầu để ưu tiên xem dữ liệu; người dùng mở lại ngay trên trang. CSS giới hạn trong
trang cảnh và component chuẩn bị ở `appearance.css`, dùng token của Classic/Workspace và
sáng/tối. Ưu điểm là giảm dồn trường và giữ ảnh đúng tỷ lệ; cái giá là thêm một thao tác mở
phần chuẩn bị. Không thêm module, thư viện, API hoặc định dạng lưu trữ.

Hướng dẫn chuẩn bị dùng InfoTip chung cho từng trường và đoạn mô tả nhìn thấy ngay cho từng
nhóm. Cảnh thiếu ảnh/LiDAR được nhắc dựa trên check_id hiện có, không suy từ manifest. Sau
validate chuyển tới tab báo cáo để tránh chỉ hiện một thông báo tổng số. Không đổi backend
kiểm tra hoặc tự khôi phục file. Tên lựa chọn cache được rút gọn, value vẫn là khoá gốc.
