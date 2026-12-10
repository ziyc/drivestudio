# drive2sim: đặc tả yêu cầu

`drive2sim` là tool dựng lại cảnh lái xe thành cảnh 3D Gaussian Splatting (3DGS) để dùng cho mô phỏng. Tool được xây ngay trên repo này (fork của `drivestudio_plus`, vốn là fork của DriveStudio): phần tái dựng dùng lõi DriveStudio, phần còn lại (dữ liệu chuẩn, Kaggle, Studio, chỉnh actor, nối CARLA) là phần thêm vào.

Tài liệu này nói tool phải làm gì. Cách xây dựng nằm trong `ARCHITECTURE.md`; định dạng dữ liệu và interface nằm trong `CONTRACTS.md`. Ba tài liệu được cập nhật cùng nhau.

Tài liệu mô tả **thiết kế đích**. Repo hiện tại chưa làm được hết; phần chênh lệch và lộ trình refactor nằm ở `ARCHITECTURE.md` mục 7.

Trạng thái: bản nháp, ngày 12/11/2026.

## 1. Mục tiêu

- **Một tool, nhiều approach.** Mỗi approach là một cách dựng cảnh. Mọi approach đọc cùng một bộ dữ liệu chuẩn, cùng một split train/test, đánh giá theo cùng một protocol và ghi kết quả theo cùng một định dạng, nên so sánh được với nhau.
- **Thêm approach không phải sửa lõi.** Approach mới chỉ cần khai báo và thêm phần xử lý còn thiếu.
- **Mỗi approach tự chọn mức hoàn thiện** (mục 4). Có approach chỉ dừng ở mức dựng được cảnh; có approach đi tới mức nối CARLA, chỉnh actor và chạy thử AD stack.

## 2. Người dùng và cách triển khai

- Tool chạy **trên một máy, cho một người dùng**. Không có tài khoản, không có cơ sở dữ liệu dùng chung, không có hàng đợi job nhiều người.
- Máy GPU thuê (RunPod, server của lab) cũng được coi là máy local: cài tool lên đó và mở Studio qua port forward.
- Mentor nhận bàn giao và tự chạy trên máy riêng hoặc máy GPU thuê.
- Train còn chạy được trên **Kaggle** khi máy đang dùng không đủ GPU (mục 7).

## 3. Khái niệm

| Khái niệm | Nghĩa |
|---|---|
| Dữ liệu chuẩn | Một định dạng dữ liệu duy nhất mà mọi approach đọc. Mọi nguồn dữ liệu đều được chuyển về định dạng này trước (mục 6.2). |
| Manifest | File đi kèm dữ liệu chuẩn, ghi cảnh có gì và thiếu gì (LiDAR, box, mô hình camera, mask...). |
| Stage | Một bước xử lý có đầu vào và đầu ra rõ ràng, ví dụ sinh mask, khởi tạo điểm, train, đánh giá, export. |
| Hướng tiếp cận | Cách giải bài toán dựng cảnh, trường `kind` của file phương pháp: **Per-scene Optimization-based Reconstruction** (`per_scene`), **Feed-forward Reconstruction** (`feed_forward`), **Hybrid: Feed-forward and Optimization** (`hybrid` — khởi tạo Gaussian bằng Instant NuRec rồi tối ưu offline để tinh chỉnh: Instant NuRec + Refinement (gsplat, `nurec_hybrid`) đã có, Instant NuRec + NuRec (tối ưu đầy đủ của NVIDIA, `nurec_hybrid_full`) đã có code, chưa chạy thật), **Online Incremental Reconstruction (SLAM-based)** (`slam`). Mỗi hướng tiếp cận gồm nhiều phương pháp. |
| Phương pháp | Một thuật toán dựng cảnh cụ thể thuộc một hướng tiếp cận, ví dụ OmniRe, Street Gaussians, BezierGS, PVG, DeformableGS (tối ưu theo từng cảnh), Instant NuRec (feed-forward), MCGS-SLAM (SLAM): danh sách stage chạy lần lượt, kèm mức năng lực và điều kiện về dữ liệu. Renderer (3DGS, 3DGUT, 3DGEER), FastGS, Faster-GS, CamPose là khâu thay được bên trong phương pháp, không phải phương pháp riêng. **Trong code và định dạng file, phương pháp vẫn mang tên `approach`** vì lý do lịch sử (`approaches/<approach_id>.yaml`, `approach_id`, trường `approach` của `run.json`, `/api/approaches`, `d2s approach`); tài liệu này dùng chữ *approach* theo đúng nghĩa đó. Studio và phần chữ của CLI hiển thị "phương pháp" và "hướng tiếp cận". |
| Cấu hình approach, mục cấu hình | Cấu hình approach gồm các *mục cấu hình*: mỗi mục là một khâu có nhiều lựa chọn thay thế được cho nhau, ví dụ khởi tạo (LiDAR hay depth), renderer (3DGS, 3DGUT, 3DGEER), hay một thuật toán phụ trợ bật/tắt (FastGS). Chọn trước khi chạy. |
| Cấu hình sẵn (preset) | Bộ giá trị đặt sẵn cho các mục cấu hình, ví dụ `paper`, `no_lidar`. |
| Chuẩn bị riêng | Các stage lấy bớt, sinh thêm hoặc đổi dạng dữ liệu chuẩn cho vừa một approach (mục 6.3). |
| Codebase | Mã nguồn tái dựng mà approach chạy trên đó. Lõi là DriveStudio trong repo này; approach từ codebase khác (NuRec, feed-forward...) được bọc lại và chạy trong môi trường riêng. |
| Track | Loại rig camera: **pinhole** hoặc **fisheye**, thường 4–8 camera (Argoverse 7, nuPlan 8). Cảnh có ít nhất một camera mắt cá (ví dụ KITTI-360: 2 pinhole, 2 mắt cá) thuộc track fisheye. Một lần dựng chỉ trộn camera pinhole và mắt cá khi renderer của approach vẽ được cả hai (3DGUT, 3DGEER), qua trainer chung của OmniRe và Street GS; còn lại split chỉ chọn camera cùng một loại. Một approach có thể dùng cho cả hai track; preset và lựa chọn (ví dụ renderer) quyết định track nào (CONTRACTS mục 4.1). |
| Run | Một lần chạy một approach trên một cảnh, với một split và một bộ tham số. |

## 4. Mức năng lực của approach

Mỗi approach khai báo mức cao nhất đạt được. Studio chỉ hiện những tính năng thuộc mức đó trở xuống.

| Mức | Approach phải cung cấp | Tính năng mở ra |
|---|---|---|
| **L1 – Dựng cảnh** (bắt buộc) | Chạy hết; ghi kết quả theo định dạng chuẩn, gồm metric và ảnh render của tập test | Theo dõi tiến trình, xem metric, video theo từng camera, so sánh run |
| **L2 – Render tự do** | Render được ảnh từ một pose camera bất kỳ, với mô hình camera bất kỳ mà approach hỗ trợ | Video theo quỹ đạo mới (dịch làn, đổi độ cao, đổi góc) |
| **L3 – Actor** | Liệt kê actor, đặt lại quỹ đạo actor, ẩn, xoá hoặc thêm actor | Chỉnh actor và quỹ đạo actor trong Studio |
| **L4 – Mô phỏng** | Chạy được sau server gRPC theo giao thức `SensorsimService` của NVIDIA NuRec | Nối CARLA, chạy thử AD stack đơn giản theo vòng kín, chấm điểm |

Nối CARLA, chỉnh actor, chỉnh quỹ đạo actor và chạy thử AD stack là tính năng **tuỳ approach**. Approach chỉ đạt L1 vẫn hợp lệ.

## 5. Luồng sử dụng

1. **Input:** chọn thư mục dữ liệu. Tool nhận dạng loại nguồn (dataset nào, CARLA hay dữ liệu riêng) và báo thư mục có gì (`d2s source inspect`).
2. **Ingest và kiểm tra:** chuyển dữ liệu sang dữ liệu chuẩn (mọi camera, LiDAR, box và pose mà script tiền xử lý của dataset đó giữ lại; ví dụ radar không được giữ); kiểm tra đồng bộ thời gian, calib, mô hình ống kính, FOV, ảnh hỏng hoặc thiếu; ghi manifest và báo cáo kiểm tra. Bước này không phụ thuộc approach và chỉ chạy một lần cho mỗi cảnh. Khi converter của một dataset được sửa làm đổi dữ liệu ghi ra, cảnh đã ingest trước đó được báo là cũ: báo cáo kiểm tra lại có mục cảnh báo, trang cảnh của Studio có hộp cảnh báo, `approach check` và `run start` in cảnh báo nhưng vẫn chạy; `d2s kaggle ingest` cùng lệnh tự tạo notebook ingest mới, giữ nguyên notebook cũ cho các run đang dùng nó (CONTRACTS mục 2.2, 9.4).
3. **Chọn đoạn và split:** chọn đoạn khung cần dựng, tạo split train/test. Cảnh chỉ ghi mỗi camera thuộc loại ống kính nào (pinhole, mắt cá); split là chỗ chọn camera nào được dùng. Trang cảnh hiện loại ống kính của từng camera, nhãn "Hỗn hợp" khi cảnh có cả hai loại, chia ô chọn camera theo loại kèm nút chọn nhanh (tất cả, chỉ pinhole, chỉ mắt cá) và báo renderer nào vẽ được camera đã chọn; danh sách split hiện camera của từng split.
4. **Chọn approach:** chọn approach, rồi chọn preset hoặc chỉnh từng mục cấu hình. Approach hoặc lựa chọn không chạy được với dữ liệu đang có (ví dụ `init.lidar` khi cảnh không có LiDAR), hoặc tổ hợp không hợp lệ (ví dụ 3DGEER với CamPose bật), bị làm mờ kèm lý do. Điều kiện camera xét theo camera **của split** (như engine): split KITTI-360 chỉ gồm camera pinhole thì renderer 3DGS vẫn dùng được dù cảnh có camera mắt cá; split có camera mắt cá thì 3DGS bị khoá và màn hình gợi ý tạo split chỉ pinhole. Ô chọn split ghi kèm loại ống kính, ví dụ `every8_mixed4 · 2 pinhole + 2 mắt cá`. Màn hình hiện trước danh sách stage sẽ chạy và stage nào dùng lại kết quả cũ.
5. **Chạy và theo dõi:** chọn nơi chạy (mục 7) và chọn train đầy đủ hay chạy thử nhanh (3000 iteration, để kiểm tra một approach mới chạy được từ đầu tới cuối; metric của run thử nhanh không đưa vào so sánh), rồi theo dõi từng stage. Các stage chuẩn bị riêng (mục 6.3) chạy trước; kết quả của chúng được lưu lại để approach khác dùng chung.
6. **Studio:** xem và so sánh kết quả (mục 8).
7. **Xuất và phục vụ:** đóng gói kết quả; với approach đạt L4, bật server gRPC để nối CARLA.

Muốn thử lựa chọn khác thì quay lại bước 4, đổi mục cấu hình hoặc tham số rồi chạy lại; stage nào không đổi đầu vào thì dùng lại kết quả cũ.

Trên giao diện có thể cho chọn approach sớm để người dùng biết trước, nhưng việc xử lý dữ liệu luôn đi theo thứ tự trên. Mọi bước đều làm được bằng CLI (`d2s <nhóm> <hành động>`, `CONTRACTS.md` mục 10.4), không bắt buộc qua Studio; Studio và CLI dùng chung một bước kiểm tra điều kiện và ràng buộc.

Khi nhập PHENIKAA, bước xem nguồn phải báo camera thực có ảnh, camera bị bỏ vì thiếu ảnh,
LiDAR và nhãn box trên đĩa. Nếu thiếu dữ liệu bắt buộc, CLI yêu cầu khắc phục rồi xem lại nguồn;
Studio khoá nút Nạp. Studio cho chỉ định calib để riêng và camera cần nhập; sửa đường dẫn calib
phải kiểm tra lại trước khi nạp. Với KITTI-360, Studio cho chọn thêm khung đầu và số khung.

Khi dùng gói cảnh cho mô phỏng, Studio, bộ chọn nguồn và reader phải kiểm cùng hợp đồng về
thành phần và tính nhất quán của gói; không suy ra khả năng mô phỏng chỉ từ mức L1/L2 hoặc số
phiên bản. Gói thiếu chuyển động không được âm thầm coi là đầy đủ. Nếu hậu xử lý video lỗi hoặc
bị huỷ sau khi video gốc hoàn thành, kết quả gốc phải còn xem/tải được; lỗi bước sau vẫn được
báo và chạy tiếp cùng yêu cầu không phải render lại nguồn (ARCHITECTURE mục 2.21).

## 6. Dữ liệu

Hiện trạng loader (26/11/2026): KITTI-360 và PHENIKAA cùng dùng loader đọc manifest và khung dữ liệu KITTI. Config run đã lưu với tên loader cũ tiếp tục được hỗ trợ. Các dataset DriveStudio khác vẫn có loader riêng; định dạng chung cho mọi nguồn còn là thiết kế đích (ARCHITECTURE mục 2.4).


### 6.1 Nguồn dữ liệu được hỗ trợ

- Waymo, nuScenes, nuPlan, Argoverse 2, PandaSet, KITTI, PhysicalAI.
- KITTI-360: 2 camera pinhole (đã rectify), 2 camera mắt cá (mô hình Mei, đổi gần đúng sang OpenCV fisheye), LiDAR Velodyne, pose chính thức; box 3D khi nguồn có `data_3d_bboxes` (chuỗi 0003: 45 xe, 1 người đi bộ) (`docs/datasets/kitti360.md`).
- CARLA: dữ liệu sinh từ CARLA cho track fisheye (rig 4–6 camera fisheye, có pose, depth và box ground truth).
- Dữ liệu riêng của mentor: định dạng chưa biết; đi qua một converter riêng khi có thông tin.
- Ảnh kèm pose dạng COLMAP.

### 6.2 Dữ liệu chuẩn

Mọi nguồn được chuyển sang **một** định dạng chung trước khi tới approach. Định dạng phải có:

- **Rig:** từng camera có id, mô hình ống kính, intrinsics, hệ số méo, độ phân giải, extrinsic so với thân xe, loại shutter.
- **Mô hình ống kính:** `opencv_pinhole`, `opencv_fisheye`, `ftheta`; đúng ba loại trong `CameraSpec` của NuRec.
- **Pose của xe** theo thời gian, đơn vị mét, có ghi rõ hệ toạ độ.
- **Ảnh** của từng camera theo từng khung, kèm thời điểm bắt đầu và kết thúc phơi sáng.
- **Tuỳ chọn:** LiDAR, box 3D theo thời gian, mask.
- **Manifest** ghi những gì có và thiếu; bước 4 của luồng sử dụng dựa vào đây để khoá approach.

Thiết kế chọn **thư mục cảnh của DriveStudio** (như script tiền xử lý có sẵn ghi ra) cộng `manifest.yaml` làm định dạng chuẩn. NCore V4 của NVIDIA là một nguồn vào và là định dạng xuất khi nối NuRec hoặc CARLA (lý do ở `ARCHITECTURE.md` mục 2.2).

### 6.3 Chuẩn bị riêng cho approach

Mỗi approach khai báo nó cần gì. Từ dữ liệu chuẩn, các stage chuẩn bị:

- **lấy bớt:** chọn camera, cắt đoạn khung, giảm độ phân giải, khử méo về pinhole;
- **sinh thêm** dữ liệu thiếu: mask bầu trời, mask vật động, tư thế người (SMPL), depth prior, box từ detector;
- **đổi dạng** sang thứ codebase của approach đọc được.

Dữ liệu sinh thêm được lưu lại theo cảnh, stage, phiên bản và tham số, dùng chung giữa các approach.

### 6.4 Split

Mỗi cảnh có file split ghi khung và camera nào để train, khung và camera nào để test. Mọi approach đánh giá trên cùng split. Không đánh giá trên khung đã dùng để train. Codebase có thể chỉ hỗ trợ một số kiểu split; khi đó approach bị khoá với split không hỗ trợ.

Camera mắt cá KITTI-360 dùng mask thân xe cố định đi kèm package, chọn theo tên camera trong manifest. Mask được ghép với vùng tia hợp lệ khi nạp dữ liệu; không cần bước dò mask trong mỗi run. Giới hạn phép đo metric được ghi trong `docs/datasets/kitti360.md`.

## 7. Nơi chạy

| Chế độ | Khi nào dùng | Phạm vi |
|---|---|---|
| **Local** | Máy đang chạy tool có GPU đủ mạnh, kể cả máy GPU thuê | Đầy đủ L1–L4 |
| **Kaggle** | Máy đang dùng không đủ GPU | Ingest, chuẩn bị, train và đánh giá (L1) |
| **Colab** | Máy đang dùng không đủ GPU và hết giờ Kaggle, hoặc cần GPU khác (L4, A100) | Như Kaggle: chuẩn bị, train và đánh giá (L1) |
| **CLI** | Chạy không qua Studio, kể cả trong notebook viết tay | Như chế độ tương ứng |

Yêu cầu riêng cho chế độ Kaggle:

- Tool tự upload dữ liệu lên Kaggle dưới dạng dataset private, tự sinh notebook, đẩy lên và ra lệnh chạy qua Kaggle API. Người dùng chỉ cần cài API token một lần.
- Studio hiện trạng thái job và log; notebook chuyển từng dòng log cài môi trường và chạy pipeline ngay khi nhận được, để theo dõi trong lúc chạy. Khi job xong, tool tự tải kết quả về. Output được gói để tránh tải từng file cache nhỏ; notebook cũ hoặc gói lỗi vẫn tải file rời (CONTRACTS mục 9.2).
- Kết quả được lưu sau từng bước, kể cả checkpoint giữa chừng. Khi một phiên Kaggle hết giờ, lần chạy sau tiếp tục từ chỗ dở.
- Tối ưu thời gian và bộ nhớ khi nạp dữ liệu phải giữ nguyên ảnh, mask và dữ liệu đưa vào loss; không tự giảm số camera, số khung hay độ phân giải của run.
- Bật Studio ngay trong phiên Kaggle qua tunnel chỉ là tính năng phụ, không bảo đảm hoạt động.

Yêu cầu riêng cho chế độ Colab:

- Cùng run như Kaggle cho ra cùng kết quả: cùng gói job, cùng lệnh chạy, cùng cách cài môi trường và ghép kết quả.
- Tool tự tạo phiên Colab có GPU, upload cảnh và file SMPL lên VM (không qua git, không qua chỗ công khai), chạy job tách khỏi kết nối và đọc log theo từng đoạn; kết nối rớt không làm dừng job. Người dùng chỉ cần cài lệnh `colab` và đăng nhập Google một lần.
- Studio hiện trạng thái job và log cuối; khi job xong, tool tự tải kết quả về; run xong thì tắt phiên để không tốn compute unit.
- Mất phiên (VM bị thu hồi) thì báo rõ; đẩy lại thì chạy tiếp từ bản đã tải về, stage đã xong không chạy lại.

## 8. Studio

Studio là giao diện web chạy trên máy đang dùng. Nhóm A–D chỉ cần approach đạt L1. Trừ viewer 3DGS ở chế độ chính, nhóm A–D không cần GPU CUDA.

**Chọn giao diện.** Nút Giao diện mở lựa chọn bộ Classic hoặc Workspace; mỗi bộ có chế độ
Sáng, Tối và Theo hệ thống độc lập với lựa chọn bộ. Studio nhớ cả hai trong trình duyệt,
giữ chế độ sáng/tối đã lưu từ bản cũ và dùng cùng logo Classic hiện tại ở mọi bộ. Đổi giao
diện không thay dữ liệu hoặc cấu hình thí nghiệm.

**Bố cục workspace.** Giao diện theo gallery v2: sidebar theo nhóm công việc, toolbar thống nhất,
nền trung tính và inspector theo đối tượng; sáng/tối, tiếng Việt/Anh, sử dụng được bằng bàn phím.
Inspector chuyển xuống dưới ở màn hẹp. Tổng quan ưu tiên việc cần chú ý và run đang chạy.
Danh sách run cho chọn để xem tóm tắt rồi mở chi tiết. Tab cảnh/run giữ khi reload và Back.
Nạp dữ liệu có nguồn trên server, upload hoặc Drive, kèm probe và xác nhận quy ước;
bảng sẵn sàng theo cảnh giữ ở phần kiểm tra. Kết quả chunked có bảng chunk và chỗ nối riêng,
không xếp hạng cùng nhóm thường. Khi mất cập nhật trực tiếp hoặc phải dùng preview gần đúng,
giao diện nêu rõ trạng thái. Các số trên ảnh mockup chỉ minh hoạ, hành vi theo CONTRACTS.


**A. Dữ liệu đầu vào**

Waymo nhận file TFRecord có hoặc không có tiền tố `training_`. Khi SDK cần môi trường riêng,
có thể chọn Python cho riêng bước tiền xử lý Waymo bằng `D2S_WAYMO_PYTHON`; không đổi môi
trường của Studio hoặc các dataset khác (ARCHITECTURE mục 4.2, CONTRACTS mục 10.4).

- Tổng quan cảnh: nguồn, số khung, thời lượng, những gì có và thiếu (từ manifest).
- Sơ đồ rig nhìn từ trên xuống: vị trí, hướng, FOV, loại ống kính của từng camera.
- Quỹ đạo xe trên bản đồ 2D, có thanh thời gian.
- Lưới ảnh đồng bộ của tất cả camera; chồng được box 3D, mask, điểm LiDAR lên ảnh.
- Báo cáo kiểm tra dữ liệu.
- Split train/test hiện trên thanh thời gian.

**B. Tiến trình**
- Các stage của run với trạng thái (chờ, đang chạy, xong, lỗi, dùng lại kết quả cũ); ghi rõ stage nào dùng LiDAR.
- Thời gian, VRAM, log và loss.
- Trạng thái job khi chạy trên Kaggle.

**C. Kết quả của một run**
- Metric chia năm nhóm, cùng thứ tự ở trang run và trang so sánh: chất lượng ảnh (PSNR, SSIM, LPIPS trên tập test, tách theo camera khi codebase có); chất lượng theo vùng (người, xe, vật động, không phải trời) khi cảnh có box; thời gian (train thực, tổng dựng cảnh, số iteration); tài nguyên và tốc độ (VRAM, tốc độ render, GPU); kích thước model (số Gaussian của model, của file PLY và của gói xem trước, kèm dung lượng).
- Đường cong train (PSNR trên ảnh train, loss, số Gaussian theo bước), xem được cả khi run đã xong.
- Danh sách artifact của từng stage (trong thư mục run hay trong cache dùng chung) cùng dung lượng; mở đúng thư mục đó trong trình quản lý file của máy, hoặc chép đường dẫn.
- Trình phát video theo camera: ảnh gốc, ảnh render, bản đồ sai khác; thanh trượt so sánh; phát đồng bộ tất cả camera.
- Depth render và tách lớp nền, actor nếu approach xuất ra.
- Viewer 3DGS: đi trong cảnh, xem quỹ đạo xe, vị trí camera, bật tắt box actor. Có hai chế độ: chế độ chính render bằng renderer của approach (cần GPU CUDA, đúng hoàn toàn với model); chế độ xem trước vẽ ngay trong trình duyệt (không cần GPU CUDA, gần đúng, chỉ camera pinhole). Trang Xem 3D chia bốn mode cho một run: gói xem trước (trình duyệt vẽ nền và xe chạy theo khung), cảnh tĩnh (`scene.ply`), video (phát video MP4 stage train đã render theo camera gốc, đầy đủ mọi phần nhưng không xoay camera được) và render GPU (chế độ chính). Mode render GPU kiểm tra máy chạy Studio trước (GPU NVIDIA, PyTorch dùng được CUDA, gsplat, checkpoint của run) và ghi rõ mục còn thiếu; đủ điều kiện thì Studio bật viewer GPU của DriveStudio (`drive2sim/recon/tools/viewer.py`, viser) cho run đó trên `127.0.0.1` và trang nhúng nó: tự xoay camera, chọn khung, chọn loại Gaussian, xem độ sâu, nhảy tới camera gốc. Mỗi lúc một viewer. Cảnh trong trình duyệt hiện đúng chiều: PLY của tool ghi trục lên trong header, file ngoài thì tự đoán trục lên từ mặt đường; khung nhìn bao phần lõi cảnh; run có `cameras.json` thì mở ở pose camera gốc, cùng góc với video. Khi phát, xe và camera chuyển động liền (nội suy giữa hai khung); nhấp đúp vào cảnh để bay tới điểm đó. Trang có hai bước: chọn nguồn (một run đã xong, hoặc kéo thả file splat) rồi bấm mở; màn xem phủ cả cửa sổ (che thanh bên và thanh trên của Studio), có nút toàn màn hình, bảng điều khiển và thanh phát nằm nổi trong cảnh với nền trong suốt mờ, bảng điều khiển thu gọn được. Chi tiết ở `ARCHITECTURE.md` mục 2.12, 2.13 và 4.9.

**D. So sánh nhiều run**
- Bảng xếp hạng các approach trên cùng cảnh và cùng split: chọn một cảnh (mặc định cảnh của run hoàn thành gần nhất) và một split hoặc mọi split (mặc định mọi split, kèm cột split). Khi xem mọi split có thể chọn trộn chung hoặc gom theo split (mỗi split một khối, xếp hạng và chọn số tốt nhất trong từng khối). Số tốt nhất của mỗi cột metric in đậm (theo chiều tốt của metric đó); so theo số đang hiện (đã làm tròn), nên mọi ô hiện cùng số tốt nhất đều in đậm, cả cột hiện cùng một số thì không in đậm ô nào. Một bảng, chọn nhóm metric bằng tab (tổng hợp gồm metric chính của mỗi nhóm, rồi năm nhóm như trang run); bảng luôn giữ cột run và cấu hình. Metric của hai split khác nhau không so được, nên khi bảng trộn nhiều split (không gom), tiêu đề các cột đo trên ảnh test (chất lượng ảnh, theo vùng) có dấu tam giác cảnh báo; tương tự khi bảng có run chạy trên nhiều GPU, với các cột phụ thuộc phần cứng (thời gian, VRAM, FPS). Biểu đồ theo cùng cách: trộn chung thì vẽ chung (màu theo approach, một đường Pareto) và biểu đồ có PSNR mang dấu cảnh báo; gom theo split thì màu theo split, mỗi split một đường Pareto, cột và đường cong ghi kèm split. Biểu đồ có trục thời gian, VRAM hay FPS mang dấu cảnh báo khi có nhiều GPU. Khi bảng có run chạy bằng phiên bản PyTorch hoặc gsplat khác nhau, thanh trên bảng có nhãn cảnh báo kèm danh sách phiên bản, vì khác phiên bản có thể làm kết quả lệch dù cùng cấu hình. Mỗi nhóm sắp theo một cột của chính nhóm đó, chiều cao → thấp hoặc thấp → cao; mặc định là cột chính của nhóm theo chiều tốt nhất trước (tổng hợp: Avg tăng dần). Chỉ xếp hạng và vẽ biểu đồ các run đã xong và train đầy đủ; run đang chạy, lỗi, bị huỷ hay chạy thử nhanh được ẩn (vẫn xem ở danh sách run). Run khác số iteration (ví dụ run thử 2.000 bước với run 30.000 bước) hay khác cỡ ảnh lúc train không so được với nhau, nên bảng chia khối theo số iteration và cỡ ảnh train (thêm split khi gom theo split), khối nhiều iteration hơn trước; dòng đầu mỗi khối ghi số iteration, cỡ ảnh train và cỡ ảnh gốc, ví dụ "30k iteration · ảnh train 800×450 (gốc 1600×900)"; mỗi run ghi số iteration dưới tên approach; xếp hạng và in đậm trong từng khối. Biểu đồ chỉ vẽ các run có nhiều iteration nhất, kèm dòng ghi chú khi bảng có run ít bước hơn. Nhóm "Dữ liệu train" (ở trang run và là một tab của bảng so sánh) có cỡ ảnh train, cỡ ảnh gốc, số ảnh train, số ảnh test và cách chọn khung test (`1 / N`: cứ N khung lấy 1 khung làm test).
- Video của nhiều approach đặt cạnh nhau theo cùng camera, cùng thời điểm.
- Biểu đồ PSNR theo thời gian train, VRAM, tốc độ render và số Gaussian (đánh dấu các run trên đường Pareto); PSNR theo vùng; phân rã thời gian dựng cảnh theo nhóm stage; đường cong train của nhiều run.
- Xuất bảng và hình cho báo cáo.
- Trang Benchmark: chọn một file `benchmarks/<tên>.yaml` trong thư mục làm việc; mỗi nhóm run (track, ô, cảnh, split) là một bảng xếp theo Avg, kèm người thắng và bước đã quyết định (Avg, R2, R3, thời gian train cùng GPU), ngưỡng hoà và nguồn của nó, cảnh báo, và các cột R2, R3, độ sâu, đoạn hỏng, chi phí (CONTRACTS mục 6.5). Chỉ đọc file kết quả của run, không chạy GPU. Mỗi nhóm có link mở trang So sánh với đúng các run của nhóm. File định nghĩa viết tay được, hoặc tạo từ trang So sánh: nút "Lưu thành benchmark" ghi các run đang xem (cùng cảnh, split; chọn track, ô và từng run) thành một nhóm của file có sẵn hoặc file mới; nhóm cùng track, ô, cảnh, split thì bị thay. Trang còn hiện các study (scalability, sensitivity): mỗi study một bảng và đường cong PSNR, VRAM, thời gian train theo biến đang xét, kèm cảnh báo khi các điểm khác nhau ở thứ khác ngoài biến; trang So sánh có nút "Lưu thành study" (chọn run, biến và giá trị, hoặc để engine tự đọc quãng đường, số camera, độ lệch calibration).

**E. Tính năng theo mức của approach** (cần GPU CUDA)
- L2: đặt quỹ đạo camera mới và render video; đổi mô hình camera khi render. Bản đầu (ARCHITECTURE mục 2.20): hộp "Render quỹ đạo mới" trên trang run chọn camera nguồn, dời sang phải hoặc lên (mét), xoay ngang hoặc dọc (độ), mô hình camera, góc nhìn, kích thước ảnh, đoạn khung và FPS; video hiện ở tab Video. Trong Xem 3D (Gói xem trước hoặc Cảnh tĩnh), chọn một quỹ đạo đã render để camera chạy theo các pose đã lưu; xe và người theo chỉ số khung cảnh, phát theo FPS của lần render. Viewer vẫn dùng phép chiếu phối cảnh, nên không bảo đảm ảnh giống video fisheye. Quỹ đạo vẽ tay trên bản đồ là việc sau.
- L2, chase camera và Fixer (02/12/2026, ARCHITECTURE mục 2.20): hộp render có thêm lựa chọn quỹ đạo "Reality View" (preset `chase`: camera bay sau xe kiểu Tesla Reality View, công thức từ dashsplat, 1024×576) và "Vá bằng Fixer" (cả ảnh hoặc chỉ chỗ trống, chọn kiểu số cho GPU không có bf16); mỗi lần render hiện tỉ lệ mặt đất trống/mỏng, và phát được video gốc hoặc bản Fixer.
- Bảng viewer nhóm nguồn, camera/quỹ đạo và hiển thị nâng cao; tìm actor, đưa camera tới actor,
  bao quát cảnh, bước từng khung. Có thể tắt ảnh GPU; khi đang chỉnh actor hoặc phiên bản có
  thay đổi actor, chỉ vẽ bản chỉnh trong trình duyệt, không phủ ảnh checkpoint gốc lên.
- L3, MVP trên gói xem trước (05/12/2026): danh sách và chọn actor bằng click hoặc danh sách;
  ẩn, xoá; dời/xoay cả quỹ đạo hoặc sửa các điểm mốc bằng gizmo 3D; vẽ quỹ đạo cũ/mới;
  lưu phiên bản bất biến, rẽ nhánh, so sánh và khôi phục nháp. Quay `.webm` từ canvas kèm nguồn
  chỉnh sửa; `d2s edit render` render camera ghi sẵn từ gói bằng GPU ra MP4 kèm vân tay phiên bản.
  Đây là năng lực của gói có actor tách riêng, chưa nâng mức khai báo của approach hoặc
  `Renderer` checkpoint lên L3. Thêm/nhân bản actor, sửa trên bản đồ 2D, lấp mặt chưa thấy,
  áp edit vào `render.novel`, frame server Kết hợp và CARLA là phần sau MVP. Actor chỉ có hộp
  chỉ đổi trạng thái; người SMPL dời/xoay toàn thân, không đổi dáng. Bóng và nền không đi theo
  actor; chất lượng gói có thể thấp hơn renderer gốc.
- L4: bật server gRPC; nối CARLA; xem đồng thời camera dựng lại và camera CARLA; chạy AD stack đơn giản theo vòng kín; xem quỹ đạo của agent và điểm số; phát lại một lượt chạy.

Nút của mức mà approach không đạt được ẩn đi, kèm ghi chú.

## 9. Đánh giá

Đánh giá giữa các mốc train chỉ giữ metric, giải phóng ảnh sau mỗi lần đo; bộ nhớ ảnh không tăng theo số ảnh test. Đánh giá cuối có xuất video thì ghi từng timestamp. Cách tính metric và tập ảnh được chấm không thay đổi.

Với XSIM, worker train lưu checkpoint theo chu kỳ để có thể tiếp tục một run bị gián đoạn. Approach XSIM nhận gói quan sát xuất từ cùng loader DriveStudio như OmniRe và được chấm bằng cùng hàm, ảnh thật và mask, nên số đo so được với approach DriveStudio trên cùng cảnh, split, độ phân giải. Phần train và render native còn chờ kiểm chứng trên GPU.

Khi pipeline có nhiều bước đánh giá, bảng so sánh hiển thị kết quả của bước đánh giá thành công cuối cùng theo thứ tự pipeline.

- Cùng split, cùng độ phân giải, đo trên ảnh 8 bit.
- PSNR, SSIM, LPIPS; ghi rõ backbone và phiên bản của LPIPS. Đo một lần sau khi train xong, trên mọi ảnh của tập test, rồi lấy trung bình.
- Chỉ số gộp Avg của Mip-NeRF: trung bình nhân của `10^(−PSNR/10)`, `√(1 − SSIM)` và LPIPS (thấp là tốt), dùng để xếp hạng mặc định; không dùng tổng có trọng số tự đặt hay chuẩn hoá theo nhóm run đang so.
- Điểm ảnh không hợp lệ (ngoài vùng nhìn dùng được của camera mắt cá, thân xe) không được tính vào cả PSNR, SSIM và LPIPS, để camera mắt cá và pinhole được đo như nhau (CONTRACTS mục 6.3).
- Metric theo từng camera, ngoài trung bình chung, để so các nhóm camera trong cùng một run.
- PSNR trong vùng vật động, vùng người, vùng xe khi cảnh có box.
- Hai loại thời gian: **thời gian train thực** (chỉ các bước train, cộng qua các lần chạy tiếp, không tính lúc dừng hay nạp lại checkpoint) và **tổng thời gian dựng cảnh** (từ stage chuẩn bị dữ liệu đầu tiên tới khi xuất xong file PLY; stage dùng lại kết quả có sẵn tính thời gian của lần chạy gốc).
- Số iteration, VRAM cao nhất khi train, tốc độ render (FPS) kèm độ phân giải.
- Số Gaussian của cả model, số Gaussian và dung lượng của file PLY xuất ra.
- Cấu hình máy đã chạy run (GPU, VRAM của GPU, driver, CPU, RAM, phiên bản PyTorch và CUDA), vì thời gian, VRAM và tốc độ chỉ so được giữa các run chạy trên cùng loại máy.
- Độ sâu render so với độ sâu LiDAR trên ảnh test (AbsRel, RMSE, `delta < 1,25`), và metric từng ảnh test kèm vị trí camera (CONTRACTS mục 6.3), để tìm đoạn đường hỏng.
- Camera chỉ test: split có thể có camera không bao giờ train (ví dụ `image_01` của KITTI-360); metric trên camera đó (PSNR, LPIPS, thô và sau chỉnh màu affine từng ảnh) là `shifted` trong `summary.json` (CONTRACTS mục 6.3), và các metric chung chỉ tính trên camera đã train.
- Export gap của `.ply` nền tĩnh (PSNR render gốc trừ PSNR render từ `.ply`, cùng mask nền tĩnh, stage `eval.ply`); "không áp dụng" cho method không xuất được `.ply`.
- Benchmark nhiều run (CONTRACTS mục 6.5, `d2s benchmark`): xếp hạng theo Avg trong từng nhóm; run kém run tốt nhất dưới ngưỡng hoà (mặc định 0,3 dB PSNR, hoặc `max(0,3 dB, 2σ)` đo từ ba seed) coi là ngang, rồi phân xử lần lượt bằng PSNR sau chỉnh màu ở camera chỉ test (R2), PSNR của `.ply` nền tĩnh (R3; bỏ qua với PVG, DeformableGS vì `.ply` của chúng chưa phải nền tĩnh), thời gian train (chỉ khi cùng GPU; khác GPU thì không chọn người thắng). Độ sâu so với LiDAR (R4), chi phí mỗi 100 m ở track B (R6), đoạn hỏng theo nhóm camera (R7) báo kèm, không đổi thứ hạng. Đã đo: R1, R4, R7, R8; xong trong code, chưa chạy thật: R2, R3, hiệu chỉnh seed; chưa có: KID khi lệch làn, PSNR quanh chỗ nối chunk (R6); chủ ý không đo: `ghost_ratio`, `static_psnr` như tiêu chí xếp hạng, ATE tự tính.
- Với mỗi run, ghi rõ LiDAR được dùng ở stage nào, hoặc không dùng.
- Ghi rõ các mục cấu hình đã dùng, để so sánh theo từng khâu.

## 10. Kết nối mô phỏng

- Cảnh dựng lại nối với CARLA qua server gRPC theo giao thức `SensorsimService` của NuRec (Apache-2.0), như cách NuRec nối với CARLA. CARLA giữ map, xe ego, actor và vật lý; server của tool chỉ render ảnh cho các camera dựng lại.
- Không cần trích mesh va chạm.
- Khi xe ego đi lệch xa quỹ đạo gốc, ảnh render có thể không khớp với thế giới vật lý của CARLA. Điểm này phải ghi vào danh sách thành phần còn thiếu so với một mô phỏng đầy đủ.

## 11. Yêu cầu chung

- Viewer GPU phải render được khi camera trùng điểm tạm của người SMPL vắng mặt, không lỗi NaN màu.
- Bàn giao kết quả: `d2s pack` đóng gói run được chọn cùng toàn bộ checkpoint, cảnh và cache cần thiết. Mentor giải nén vào workdir riêng và mở Studio; mô hình SMPL được kèm tại smpl_models/SMPL_NEUTRAL.pkl khi run cần dựng người. Lệnh có kiểm kê trước bằng `--dry-run`, không ghi đè gói cũ.
- Ingest gợi ý thư mục dataset đúng và báo thiếu sweeps trước khi chạy. Run local báo thiếu môi trường kèm cách cài. OmniRe tự bỏ SMPL chỉ khi nhãn xác nhận đoạn frame của split không có người; dữ liệu chưa biết không bị xem là không có người.

- Nhẹ: một tiến trình phục vụ cả API lẫn giao diện; trạng thái lưu trong thư mục, không cần cơ sở dữ liệu.
- Approach chạy ở môi trường khác (XSIM) nhận dữ liệu qua gói quan sát xuất từ loader chung, không tự đọc lại thư mục cảnh.
- XSIM hướng tới L1 trên local, Kaggle và Colab. **Tạm dừng từ 28/11/2026**: approach `xsim` bị tắt (ẩn, không tạo hay chạy run) vì train cần GPU từ 24 GB; bật lại bằng cách bỏ khoá `disabled` trong `approaches/xsim.yaml` khi có GPU đủ lớn.
- Approach từ codebase khác chạy trong môi trường riêng; các approach dòng DriveStudio dùng chung môi trường của repo.
- Mọi run ghi kết quả theo cùng một định dạng, kèm cấu hình đầy đủ, phiên bản mã nguồn và thông tin phần cứng để chạy lại được.
- Thêm approach mới chỉ cần khai báo và thêm stage còn thiếu; không sửa engine, Studio hay server.
- Tên file, định danh, tham số và lệnh CLI theo một bộ quy tắc chung (`CONTRACTS.md` mục 10); code mới đặt đúng chỗ theo `ARCHITECTURE.md` mục 3.1.
- Toàn bộ mã, kể cả mã tái dựng lấy từ DriveStudio, nằm trong một package `drive2sim` (`ARCHITECTURE.md` mục 3). Mỗi thay đổi hành vi ở phần tái dựng phải qua kiểm tra hồi quy trên cùng cảnh.

## 12. Ngoài phạm vi

- Nhiều người dùng, tài khoản, phân quyền, lưu trữ đám mây dùng chung.
- Trộn camera pinhole và fisheye trong cùng một lần dựng với renderer chỉ vẽ được một loại (3DGS gốc). Renderer vẽ được cả hai (3DGUT, 3DGEER) thì được trộn (OmniRe và Street GS qua trainer chung).
- Trích mesh va chạm.

## 13. Nghiệm thu

**Nghiệm thu tầng dữ liệu (sau refactor):**
1. nuScenes mini đi qua ingest sang dữ liệu chuẩn, có manifest và báo cáo kiểm tra.
2. Đường dữ liệu chuẩn đưa cho model cùng dữ liệu như loader cũ của DriveStudio trên cùng một cảnh. Kiểm bằng cách so từng tensor mà hai loader giữ (pose, intrinsics, ảnh, mask, box, SMPL, LiDAR, độ sâu, chia khung), không bằng PSNR của hai lần train (có yếu tố ngẫu nhiên, tốn giờ GPU, cần ngưỡng): `drive2sim/scripts/data_acceptance.py`. **Đạt 20/11/2026** với nuScenes `scene-0061`, split `front3` (run `28e5`, ref `main`): 74 mảng, 71 giống từng bit; 3 bản đồ độ sâu LiDAR khác ở 25–187 trên khoảng 600 000 pixel, đều do thay đổi cố ý giữ điểm gần nhất (đường mới gần hơn ở mọi pixel đó).

Thứ tự làm thật (`ARCHITECTURE.md` mục 7.4) là bộ khung trước, tầng dữ liệu sau, vì bộ khung bọc được mã DriveStudio hiện có và cho kết quả sớm hơn; hai phần nghiệm thu độc lập nhau.

**Nghiệm thu bộ khung:**
1. Một approach chạy trọn luồng mục 5 ở chế độ Local và chế độ Kaggle; khi phiên Kaggle bị ngắt, lần sau chạy tiếp từ chỗ dở.
2. Kết quả ghi đúng định dạng chuẩn.
3. Studio hiện đủ nhóm A–D và ẩn nhóm E với approach chỉ đạt L1.
4. Thêm một approach thứ hai, và thêm một lựa chọn mới cho một mục cấu hình, mà không sửa mã của engine, Studio hay server.

## 14. Câu hỏi mở

1. Định dạng bộ dữ liệu riêng của mentor.
2. AD stack dùng để chạy thử ở mức L4 (agent có sẵn của CARLA hay planner tự viết) và tiêu chí chấm điểm (va chạm, lệch làn, hoàn thành tuyến hay tiêu chí khác).
3. ~~Ngưỡng chênh PSNR chấp nhận được ở nghiệm thu tầng dữ liệu.~~ Không cần: nghiệm thu so dữ liệu từng bit (mục 13).


Công cụ mask thân xe của Studio cho biết camera đang sửa, hướng dẫn điểm xanh/đỏ và báo đang
nạp ảnh hoặc tạo mask. Người dùng có thể tẩy mask nháp hay mask đã lưu bằng cọ điều chỉnh
kích thước, xem lại rồi lưu. Mỗi camera dùng một mask cố định cho các khung của cảnh.


Khi nạp cảnh trong Studio, tên cảnh đã tồn tại hoặc đang được nạp phải được báo trước khi
xếp việc. Hộp thoại giữ lựa chọn nguồn để người dùng sửa tên và thử lại. Ô tên nhận tên ngắn và
hiển thị tên đầy đủ có tiền tố dataset trước khi nạp. Việc nạp thất bại
không ngăn người dùng tạo yêu cầu tiếp theo.


Khi hợp nhất benchmark và XSIM, camera chỉ test phải được giữ ngoài dữ liệu train và metric tổng
của camera đã train. Kết quả của nhóm camera này được báo riêng để so khả năng tổng hợp góc nhìn.
Bước đánh giá PLY bổ sung phải giữ khả năng mở báo cáo chính của run.


### Tính nhất quán sau tích hợp (26/11/2026)

- Lưu, xoá hoặc xác nhận không có thân xe ảnh hưởng các run mới. Mỗi run giữ một snapshot mask
  để resume trên local/Kaggle/Colab không đổi dữ liệu giám sát khi người dùng sửa cảnh về sau.
  Mask nháp và ảnh trung vị không ảnh hưởng cache; run cũ chưa có snapshot giữ hành vi lịch sử.
- Mask thân xe ưu tiên bản của cảnh, xác nhận không dùng, rồi asset. Mask cảm biến không hợp lệ
  theo khung vẫn được giữ riêng. NuRec dùng mask chính thức qua cùng rectifier với RGB; MCGS
  dùng mask hiệu lực và khử méo RGB/mask pinhole theo cùng bản đồ OpenCV trước khi chấm.
- `test_only_cameras` không vào context NuRec hoặc refinement. Refinement chỉ dùng các cặp
  `split.train`; điểm test của camera có train vào `overall`, camera chỉ test vào `shifted`,
  kể cả PSNR/LPIPS khớp màu. Nếu `image_00` chỉ test thì approach báo lý do không chạy được.
  Từ `train.nurec` 0.3.0, context suy luận cũng chỉ được chọn từ `split.train`: giữ clip đầy đủ
  cho đánh giá, nhưng lọc timestamp trước khi tìm ảnh context gần nhất. Không còn ảnh train
  cho camera context thì báo lỗi; kết quả cũ chưa được dựng lại theo quy tắc này.
- Protocol `0.6` chuẩn hoá phần ngoài mask ngay trong scorer chung. Benchmark không xếp hạng
  chung NuRec protocol `0.5` cũ với scorer chung; kết quả lịch sử không bị sửa.
- Công cụ mask thiếu thư viện xử lý ảnh phải hiện hướng dẫn cài, không trả lỗi server chung.
- Chuyển camera trong editor rồi quay lại vẫn hiện bản nháp đang có. Bỏ nháp xoá file nháp
  trên server; tẩy dùng đúng overlay đang hiển thị. Nhiều tab sửa cùng camera được phát hiện
  bằng revision và tải lại khi có xung đột.


### Tiền đề L3/L4 cho log tự thu: khung universal G0–G4 (05/12/2026; Pha 1 nền tảng & Ingest Checklist đã cài, G4 tối thiểu đã cài; G1–G3 xem trạng thái từng pha)

- Tầng chuẩn bị dữ liệu cho cảnh tự thu (có LiDAR hoặc chỉ camera) được tổ chức thành năm nhóm
  theo **loại dữ liệu đầu ra**, mỗi nhóm có một định dạng đầu ra duy nhất và nhiều backend theo
  cảm biến:
  - **G0 (Mask và người):** `sky_masks/`, `dynamic_masks/`, ego mask, SMPL — đã có.
  - **G1 (Pose ego):** `ego_pose/` khi log thiếu pose tốt (odometry LiDAR/GNSS hoặc `init.slam`).
  - **G2 (Hình học khởi tạo):** điểm khởi tạo nền và actor (`init.lidar` hoặc `init.depth`), đồng
    thời hỗ trợ chạy cảnh thuần camera không bắt buộc có file LiDAR để đo depth lúc đánh giá.
    Cache `init.depth` phụ thuộc nội dung split: tạo lại cùng tên với tập ảnh train/test khác
    phải sinh lại hình học, tránh dùng điểm từ ảnh đang dành cho đánh giá.
    Job Kaggle/Colab có `init.depth` tự cài worker depth riêng trước khi chạy pipeline.
  - **G3 (Nhãn vật thể):** `instances/` (box 3D, track ID, class) và `dynamic_masks/` từ
    `prep.autolabel` (backend LiDAR, camera hoặc fusion).
  - **G4 (Lớp đường):** `road/` từ `prep.road` để sinh `map.xodr` sát hình học đường thật hơn thay
    cho tuyến 2 làn giả định, và hiển thị BEV trên Studio.
    Khi dựng `scene.usdz`, HD map gốc của dataset (`map_lanes.json`) được ưu tiên hơn artifact
    `prep.road`; nếu thiếu cả hai thì dùng đường một làn bám quỹ đạo. Gói ghi nguồn đã chọn
    trong `data_info.json` (`road_source`).
- **Yêu cầu tổng quát hoá (universal, không viết cứng theo một dataset hay một kiến trúc cảm biến):**
  - Mọi stage G1–G4 đọc cảm biến qua một tầng chuẩn hoá chung từ `manifest.yaml`, không rẽ nhánh
    theo tên dataset (`nuscenes`, `waymo`, `kitti360`, `phenikaa`, `custom`).
  - Với **LiDAR**, phải hỗ trợ nhiều kiến trúc và định dạng dữ liệu khác nhau: số cột nhị phân khác
    nhau trong `lidar/` (4 cột `x,y,z,i`, 5–6 cột, 14 cột của Waymo, và các nguồn `.pcd`/`.ply`/
    `.las`/`.laz` qua ingest), nguồn pose khác nhau (`lidar_pose/` hoặc `ego_pose/`), số tia và mật
    độ khác nhau (16/32/64/128 tia xoay hoặc solid-state, tự gộp nhiều sweep khi thưa), thang cường
    độ `intensity` khác nhau (`[0, 1]`, `[0, 255]` hoặc thiếu), và độ cao gắn cảm biến khác nhau
    (ước lượng mặt đất cục bộ thay vì cố định một chiều cao rig).
  - Với **camera**, phải hỗ trợ đồng nhất cả bốn mô hình ống kính (`opencv_pinhole`, `ideal_pinhole`,
    `opencv_fisheye`, `ftheta`) và cả hai kiểu extrinsics (cố định theo camera hoặc theo từng khung).
- Nhãn tự sinh (G3) và lớp đường tự sinh (G4) là **artifact có cache** trong `cache/`, không ghi đè
  dữ liệu chuẩn trong `data/<scene_id>/`, để giữ song song và so sánh được với nhãn ground truth.
  - `prep.autolabel` (G3) chạy ở mức **1 cảnh (`scene`)**, gọi độc lập được ở trang Cảnh/CLI hoặc
    chạy tự động khi tạo run chọn nguồn nhãn `autolabel`; lựa chọn nguồn nhãn đặt tường minh là
    `gt` | `autolabel` | `none` (không dùng chữ `auto` gây hiểu nhầm), và chọn backend theo tên cụ
    thể trong registry.
  - `prep.road` (G4) chạy ở mức **1 cảnh (`scene`)**, **đứng ngoài pipeline train** (chỉ gọi từ
    trang Cảnh/CLI và bước dựng `map.xodr` cho CARLA).
- **Màn hình xem trước & kiểm tra trước khi nạp cảnh (Ingest Checklist trong Studio):**
  - Hiển thị đầy đủ **cây cấu trúc thư mục** và **bảng checklist toàn bộ các hạng mục dữ liệu mà
    `drive2sim` hỗ trợ** (`images`, `intrinsics`, `extrinsics`, `ego_pose`, `timestamps`, `lidar`,
    `ego_masks`, `sky_masks`, `instances`, `dynamic_masks`, `smpl`, `road`), kèm checkbox trạng
    thái: có & hợp lệ / chưa tìm thấy / không đọc được.
  - Với mục hệ thống chưa tự nhận ra nhưng người dùng có file (tên lạ, thư mục khác): có nút **chọn
    file/thư mục** ngay dòng đó để hệ thống đọc lại, kiểm tra tính hợp lệ, nếu dùng được thì tick
    xanh và nối vào danh sách nguồn nạp. Tick xanh nghĩa là ingest thực sự đưa mục đó vào cảnh:
    nguồn đã có cấu trúc (bố cục chuẩn, COLMAP, nerfstudio) chỉ cho chọn những mục nạp được và báo
    rõ lý do ở mục còn lại (chi tiết CONTRACTS mục *Checklist kiểm tra & gắn file thủ công*).
  - Với mỗi mục còn thiếu: hiện **ghi chú ngay kế bên** cho biết có tạo tự động được về sau không,
    bằng tính năng tên gì và ở bước nào (ví dụ `sky_masks` → `prep.masks_segformer` lúc chạy run;
    `ego_masks` → công cụ *Mask thân xe* SAM2.1 ở trang Cảnh; `instances` / `dynamic_masks` →
    `prep.autolabel` ở trang Cảnh hoặc khi tạo run; `smpl` → `prep.smpl` lúc chạy run; `road` →
    `prep.road` ở trang Cảnh hoặc trước khi chạy CARLA). Tính năng chưa cài ghi "sắp có".
  - Hiển thị bảng **các method/approach hỗ trợ** cập nhật theo đúng danh sách file đã hợp lệ (kể cả
    file người dùng vừa gắn thêm), và ở cuối có nút **Xác nhận nạp cảnh** hoặc **Từ chối (Huỷ)**.
- Khi cảnh có ground truth (như nuScenes `scene-0061`, KITTI-360 `0003`, PHENIKAA), stage phải
  ghi báo cáo đo chất lượng kèm theo kết quả; nghiệm thu G3 bắt buộc chạy kiểm chứng trên ít nhất
  hai kiến trúc LiDAR khác nhau (ví dụ 32 tia `lidar_pose` và 64 tia `ego_pose`).


### G4 tối thiểu (05/12/2026)

`prep.road` đã có backend `lidar_traj`, artifact có cache và sơ đồ BEV ở trang Cảnh. Làn suy từ
quỹ đạo ego/xe khác, đất từ LiDAR; bề rộng mặc định và làn giả định ghi nguồn rõ ràng. Không
nhận dạng vạch, ngã tư hay topology đầy đủ. API CARLA nhận RoadFile đã căn hệ world; tự căn
sang world của run và kiểm nhập CARLA thật còn cần nghiệm thu. Chi tiết và số đo CPU ở ROAD_DATA.md.

### Hoàn thiện điểm nối chuẩn bị cảnh và video L3 (05/12/2026)

- Trang Cảnh cho chọn artifact nhãn và hình học depth khi dựng đường; API/CLI kiểm khoá cùng
  cảnh và đúng loại, không tự lấy bản cache mới nhất để chạy stage.
- Khi xuất CARLA với `render.carla.road_cache_key`, bản đồ phải được căn với world của run bằng
  camera đã ghi; không khớp thì dừng và báo lỗi. Không chọn khoá vẫn giữ tuyến giả định cũ.
- Video L3 phía server vẽ phần đã có trong gói, theo đúng pose và K từng khung. Gói cũ được
  khôi phục thông số từ config và calibration gốc, ghi rõ thành phần thiếu và timeline giả.
  Đây là video xem trước; khả năng dùng gói để mô phỏng vẫn kiểm riêng theo hợp đồng đầy đủ.
- Backend `fcos3d` nhận ảnh pinhole đã khử méo, không cần LiDAR hoặc box GT. Phụ thuộc worker
  MMDetection3D 1.4.0 và checkpoint nuScenes do người dùng cài; không tự gửi job hoặc tải weights.
  Chất lượng camera-only cần đo trên dữ liệu thật trước khi ghi đã nghiệm thu G3.

Trang Môi trường phải bao phủ MCGS, SAM2, SLAM, autolabel và file SMPL ngoài các môi trường
train. Quét lại bỏ cache checker; cài xong phải kiểm lại trước khi báo thành công. Mục cần
chuẩn bị riêng ghi hướng dẫn ngay tại trang. Trạng thái thư viện không thay thế nghiệm thu GPU.

### Kết nối viewer GPU và cài NuRec đầy đủ (08/12/2026)

Studio phục vụ trang và websocket của viewer GPU qua cùng cổng Studio, để người dùng trên máy
khác không phải mở riêng cổng viewer. Địa chỉ upstream lấy từ tiến trình do Studio quản lý;
viewer có thể nghe trên loopback, mọi interface hoặc một IP mạng riêng cụ thể. Frame server
ở chế độ Kết hợp không được nhúng như viewer.

Khi Instant NuRec đã sẵn sàng nhưng thiếu NuRec đầy đủ, nút cài phải chạy đúng bộ cài NuRec đầy
đủ. Công cụ kiểm Docker daemon và quyền truy cập trước khi bắt đầu; tài khoản không dùng được
Docker (máy dùng chung không có sudo) thì cài và chạy bằng Apptainer không cần root
(ARCHITECTURE mục 2.23), chỉ từ chối khi cả hai đều không được. Trạng thái hoàn thành của
một môi trường không được hiển thị như kết quả cài môi trường khác.

### Xuất mẫu tia LiDAR của NuRec đầy đủ (08/12/2026)

`nurec_hybrid_full` có lựa chọn `export_lidar_firing_patterns`, mặc định bật. Converter KITTI-360
hiện chỉ giữ điểm có phản hồi, không có mẫu phát tia đầy đủ hoặc mô hình cảm biến LiDAR. Với đầu
vào này, tool phải báo lỗi trước bước sinh dữ liệu phụ và huấn luyện NuRec, thay vì chạy hết rồi
lỗi khi xuất. Người dùng có thể chủ động tắt lựa chọn để thử xuất cảnh camera; LiDAR vẫn có thể
dùng làm dữ liệu huấn luyện, nhưng artifact không phục vụ render LiDAR model-free. Không tự tạo
tia không phản hồi hoặc âm thầm tắt khả năng LiDAR.

### Trang chi tiết cảnh (08/12/2026)

Trang cảnh hiển thị nguồn, số khung và camera dưới tên cảnh. Phần chuẩn bị cảnh có thể mở/thu
gọn; bên trong tách gán nhãn đối tượng và dựng lớp đường, nêu rõ dữ liệu sẵn có. Thanh phát,
split và công cụ kiểm tra có khu vực riêng; ảnh camera giữ đầy đủ tỷ lệ và xếp hai cột trên
màn rộng, một cột trên màn hẹp. Các tab và hành động hiện có được giữ nguyên.

Phần chuẩn bị nêu rõ đây là bước bổ sung tuỳ nhu cầu, không phải nạp lại dữ liệu hay train
Gaussian. Có hướng dẫn cho mô hình gán nhãn, nhãn dựng đường, hình học và phạm vi lớp đường.
Kiểm tra lại mở tab Kiểm tra; báo cáo giải thích số mục lỗi và số khung bị ảnh hưởng.
