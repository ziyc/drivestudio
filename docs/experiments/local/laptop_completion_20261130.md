# Công việc xử lý trên laptop ngày 30/11/2026

Đã xử lý năm nhóm việc có thể làm với mã nguồn, dữ liệu và checkpoint hiện có.
Không huấn luyện lại mô hình hoặc gửi job tới Kaggle, Colab hay GPU thuê.
Kết quả số và giới hạn của phép đo được giữ trong
[laptop_completion_20261130.json](laptop_completion_20261130.json).

## 1. Điều tra chênh lệch khi xuất PLY

Đối chiếu trên run OmniRe `20261114-123210-omnire-f8a6`, nuScenes scene-0061,
ba khung test 10, 60, 110 × ba camera trước, ảnh 800×450, Quadro T2000 4 GB.
Đọc từng ảnh cần đo để không nạp toàn bộ ảnh và SMPL vào RAM.

- Xuất và đọc lại 388.408 Gaussian nền bằng layout INRIA, không bake xe.
- Ngưỡng opacity 0,005 không loại thêm Gaussian nào ở checkpoint này.
- Đặt cùng renderer và Affine, ảnh PLY khớp phần `Background_rgb` của trainer:
  PSNR ảnh-ảnh thấp nhất khoảng 109,53 dB. Đây là so phần nền với phần nền, không so GT.
- PLY nền không có Sky và vật động; PLY đơn lẻ cũng không giữ Affine của từng ảnh.
  Do đó không dùng chênh lệch với ảnh toàn bộ mô hình để kết luận file bị hỏng.

Máy thiếu mask trời của cảnh này. Các trường `psnr_static` trong JSON chỉ phục vụ chẩn đoán
với mask thực có, **không phải điểm R3 chính thức**. Phép kiểm chưa tái hiện được mức giảm
khoảng 4,2 dB của benchmark KITTI-360 tuần 04: cần đúng checkpoint, ảnh và mask của đợt đó.
Chưa có bằng chứng để sửa định dạng PLY hay đổi cách chấm nhằm làm điểm tốt hơn.

## 2. Sửa và đối chiếu ảnh frame server của trình xem

`make_viewer_render_fn` chặn Sky về 0–1 và chặn ảnh ghép trước Affine, khác trainer.
Sky dạng EnvLight có thể vượt 1, nên thứ tự này làm mất màu dù camera và checkpoint giống nhau.

Đã giữ màu chưa chặn trong lúc ghép và chỉnh màu, chỉ chặn ảnh cuối trước hiển thị.
Không đổi tham số train hoặc file mô hình. Trên chín ảnh thật ở mục 1:

| Phép đối chiếu trước nén JPEG, bỏ pixel thân xe | Trước sửa | Sau sửa |
|---|---:|---:|
| MSE lớn nhất trên thang RGB 0–255 | 6,15583 | 0,00001667 |
| PSNR ảnh-ảnh thấp nhất | 40,24 dB | 95,91 dB |

Đã chạy lại phép đo bằng code sản phẩm sau sửa. Hai test CPU tái hiện trường hợp Sky HDR
đứng riêng và ghép Gaussian, để ngăn việc chặn sớm quay lại. Gói Spark của trình duyệt
vẫn là bản xem trước, không có bảo đảm khớp từng pixel. Không tính độ mượt từ phép đo này.

Script đo mắt cá cũng dùng đường viewer này. Đã chạy lại đúng 11 khung test có ảnh gốc
trên mỗi camera và cập nhật bảng, JSON, báo cáo tuần và bản thảo cuối kỳ.
Xem [bảng dải góc sau sửa](laptop_validation_20261130.md).

## 3. Loại ảnh test khỏi context NuRec

`prep.ncore` giữ clip đầy đủ cho đánh giá; trước đây `train.nurec` chỉ loại camera dành
riêng cho test, còn sampler có thể chọn ảnh test theo thời gian của camera context.

Từ stage 0.3.0, `context_frames.json` lưu timestamp của giao giữa `split.train` và các khung
thực có trong clip. Wrapper lọc trước khi tìm ảnh gần nhất, rồi ánh xạ chỉ số về clip đầy đủ.
Camera không còn ảnh train hợp lệ thì báo lỗi, không dùng ảnh test làm phương án thay thế.
Không sao chép thêm ảnh hoặc đổi mốc thời gian, pose và dữ liệu đánh giá.

Đã kiểm trường hợp clip bắt đầu sau khung 0, thiếu ảnh, mỗi camera có tập train khác nhau,
và khung gần nhất thuộc test. Hai sampler thật của revision
`f2ecafcdf28f2dc8f2cc17447a772571cde558be` đã được kiểm bằng CPU với NumPy;
các import phụ thuộc môi trường NuRec được thay bằng lớp dữ liệu tối thiểu cho phép kiểm này.
Nguồn sampler: mã NVIDIA tại revision đã chốt, không phải bản cài đang chạy trên laptop.

Chưa chạy suy luận NuRec đầy đủ vì máy không có môi trường và trọng số tương ứng, VRAM
cũng hạn chế. Điểm NuRec cũ không tự đổi thành kết quả hợp lệ sau bản sửa; vẫn phải dựng lại.

## 4. Kiểm tra luồng Studio và sửa lỗi thiếu thư viện ảnh

Test hồi quy bao phủ nạp cảnh, trùng tên, lỗi job, artifact và sửa mask. Browser smoke test
dùng Studio riêng ở cổng 8127 và dữ liệu mẫu trong `/tmp`, không sửa cảnh thật:

- Mở cảnh, ảnh các camera, bảng camera và màn hình tạo run; hiển thị cảnh báo thiếu môi trường.
- Chọn run, mở tab Artifact và kiểm đường tải PLY: HTTP 206 khi đọc Range, có tên attachment
  và header PLY đúng. Đây là dữ liệu mẫu, không chứng minh checkpoint thật đã tải đầy đủ.
- Mở phần Kiểm tra phát hiện lỗi 500 khi Studio nhẹ thiếu `cv2`.
  Đã đổi sang `422 env_missing` với hướng dẫn cài OpenCV/NumPy/Pillow hoặc dùng môi trường chính.
  Browser đã hiện thông báo này sau sửa; test kiểm cả ba thư viện bị thiếu.

Không chạy lại SAM2 thật hoặc các thao tác cloud. API và test mask kiểm việc lưu, tẩy,
revision và dữ liệu không hợp lệ; không thay thế nghiệm thu chất lượng tách mask của SAM2.

Trong phép thử Python 3.9, ba test upload ban đầu phụ thuộc dung lượng đĩa thật và lỗi khi
máy còn dưới mức dự phòng 5 GiB. Đã giả lập dung lượng cho test chức năng, giữ test hết
đĩa riêng; **không hạ mức dự phòng của sản phẩm**.

## 5. Chuẩn bị báo cáo cuối kỳ

Giữ cấu trúc báo cáo sẵn có, cập nhật chương quy trình đánh giá và năm chương tổng hợp:
so sánh phương pháp, pipeline, kiểm chứng công cụ, khả năng CARLA và kết luận.
Chỉ đưa số đã có nguồn từ báo cáo tuần và phép đo local; không viết thêm kết quả thực nghiệm.
PDF đã build bằng LuaLaTeX, các trang bảng kết quả và kiểm chứng đã xem trực tiếp.

Các chương nghiên cứu từng phương pháp và một phần nội dung thiết kế vẫn còn khung.
Đầu PDF có ghi phạm vi cập nhật, nên đây là **bản thảo báo cáo cuối kỳ**, chưa phải bản nộp hoàn chỉnh.

## Kiểm chứng

- Bộ test local Python 3.12: **864 passed, 64 skipped**.
- Bộ test Python 3.9: **864 passed, 64 skipped**.
- Trong môi trường NumPy/PyTorch: **208 passed** cho `tests/drive2sim/recon` và test NuRec.
- Ruff check, format check và `git diff --check` đều qua.
- Đã cập nhật graph bằng `graphify update .`; cảnh báo parser ở thư viện bên thứ ba được giữ nguyên.

Các lượt huấn luyện đối chứng, chạy lại NuRec/XSIM, ghép cảnh dài và nghiệm thu CARLA vòng kín
vẫn cần dữ liệu hoặc phần cứng khác. Không đánh dấu các mục đó hoàn thành từ kết quả local.

## Đồng bộ trước khi commit

Remote `drive2sim` có thêm bốn commit tới `eaed203`, gồm Fixer tùy chọn cho NuRec,
đường CARLA cho renderer L2 và hiển thị video. Đã đồng bộ trước khi commit; các chương
tổng hợp được sửa để phân biệt code L2 CARLA mới có với kết quả CARLA thật của NuRec.
Đợt kiểm tra `make test-gpu` sau đồng bộ không nạp hai fixture L2 toàn cảnh để tránh
hết RAM; phép đối chiếu 9 ảnh GPU đã chạy riêng và được ghi ở mục 2.
