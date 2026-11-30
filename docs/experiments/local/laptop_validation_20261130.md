# Kiểm tra trên laptop ngày 30/11/2026

Hai việc được kiểm tra bằng checkpoint và dữ liệu đã có trên máy: đo lại camera mắt cá
theo cùng dải góc và phát quỹ đạo đã render trong Studio. Máy dùng Quadro T2000 4 GB;
không huấn luyện lại mô hình.

## 1. Camera mắt cá: cùng vùng ảnh thay đổi ra sao?

So hai lần chạy OmniRe + 3DGUT + FastGS + Faster-GS, cùng 30.000 bước:

- `20261117-085345-omnire-146b`: cảnh `kitti360_drive0003`, giới hạn huấn luyện 83°.
- `20261121-030815-omnire-82bc`: cảnh `kitti360_drive0003_v3`, giới hạn huấn luyện 88°.

Góc là độ lệch của tia nhìn so với trục của **từng camera**, không phải tổng góc nhìn của
các camera. Mỗi ảnh được dựng đầy đủ rồi chấm riêng từng vành góc, bỏ vùng thân xe.
PSNR được tính từ trung bình sai số bình phương RGB của các ảnh trong từng dải,
không lấy trung bình trực tiếp các giá trị dB.

### Phạm vi và cách đo

Hai run đều dùng camera `image_02`, `image_03`, cửa sổ 200 khung và split
`every10_fisheye2`. Ma trận nội tại, pose và hệ số méo tương ứng của hai camera khớp nhau
giữa hai bộ dữ liệu. Ảnh thật được lấy từ cùng hai file tar gốc KITTI-360.

Mỗi camera đo được **11 khung test**: 10, 20, …, 110 trong cảnh. Đây là phần giao giữa
`split.test`, cửa sổ của run và các PNG hiện có trong tar; không phải toàn bộ 19 khung
test của mỗi camera. Khung 0 thuộc tập train nên được loại khỏi kết quả dưới đây.

Dùng renderer và công thức trong `drive2sim/scripts/fisheye_angle_bands.py`. Script hiện
lấy `range(0, frames, stride)`, nên lần đo này thay riêng vòng lặp đó trong bộ nhớ bằng
các frame của `split.test` cho camera đang đo. Không sửa mã sản phẩm hoặc checkpoint.
Các file JSON đi kèm giữ số đo chưa làm tròn. Trường `max_angle: null` do script đọc
tham số trực tiếp ở stage, không phản ánh ngưỡng được kế thừa; không dùng trường này
để suy ra run không có vùng che góc.

### Kết quả PSNR (dB)

| Dải góc | Camera 02, 83° | Camera 02, 88° | Camera 03, 83° | Camera 03, 88° |
|---|---:|---:|---:|---:|
| 0–60° | 24,11 | 23,94 | 22,90 | 22,79 |
| 60–75° | 24,29 | 23,88 | 22,10 | 22,18 |
| 75–80° | 23,94 | 23,40 | 25,09 | 25,26 |
| 80–83° | 21,45 | 21,42 | 25,17 | 25,60 |
| 83–86° | 18,90 | 19,98 | 22,50 | 26,63 |
| 86–88° | 18,11 | 21,61 | 19,57 | 25,71 |
| 88–90° | 16,75 | 20,19 | 17,89 | 22,62 |
| 90–93° | 13,86 | 15,01 | 14,81 | 16,80 |
| 93–96° | 11,97 | 12,69 | 13,04 | 14,75 |

Ở phần giữa 0–60°, run 88° thấp hơn 0,17 và 0,11 dB. Các vùng 60–83° thay đổi trái chiều,
từ −0,54 đến +0,42 dB. Phần mép 83–88° tốt hơn ở cả hai camera: tăng 1,09–3,50 dB ở
camera 02 và 4,13–6,14 dB ở camera 03. Như vậy điểm tổng giảm của run 88° không đồng nghĩa
toàn bộ ảnh kém đi: phần giữa giảm nhẹ, phần mép tốt hơn và tập pixel chấm tổng đã mở rộng.

Đây là đối chiếu hai checkpoint có sẵn, mỗi cấu hình chỉ một lần chạy; chưa phải thí nghiệm
chỉ thay duy nhất ngưỡng góc để tách nguyên nhân. Các dải trên 88° chỉ để quan sát suy giảm
ở mép, không phải bằng chứng cho phép tăng giới hạn sử dụng hoặc xử lý đúng tia vượt 90°.

Số liệu: [fisheye_angle_bands_20261130.json](fisheye_angle_bands_20261130.json).

## 2. Quỹ đạo đã render trong trình xem 3D

Dùng cảnh thật nuScenes, run `20261114-123210-omnire-f8a6`, gói xem trước có 538.491
Gaussian và 18 xe. Chọn **Đã render → dời phải 2m**; quỹ đạo có 191 pose, 10 FPS, camera
`CAM_FRONT`, trong `render.novel/20261128-092418-b797/trajectory.json`.

Trình duyệt chọn được quỹ đạo, phát tiến thời gian và chuyển được về khung đầu/cuối.
Ghi lại yêu cầu thật tới `/render-frame` bằng wrapper chuyển tiếp `fetch`, không thay
request hay response. Ở khung 0, 152 và 190, server đều trả HTTP 200. Ma trận camera gửi
lên được đối chiếu độc lập với translation và quaternion trong file quỹ đạo bằng SciPy;
sai khác tuyệt đối lớn nhất dưới `1.4e-15`.

Bốn test Node hiện có đều qua, gồm trường hợp bắt đầu khác 0, lấy thưa khung, đảo thứ tự,
quaternion, nội tại và dữ liệu không hợp lệ. Cảnh thật lần này chỉ kiểm quỹ đạo liên tiếp
bắt đầu từ 0; các trường hợp còn lại mới có bằng chứng từ test.

Chưa so pixel giữa ảnh xem trước và video đã render, chưa đánh giá độ mượt hay kiểm
quỹ đạo mắt cá trong trình duyệt. Chụp màn hình bằng công cụ trình duyệt bị quá thời gian,
nên không có ảnh chụp để kết luận chất lượng hình ảnh. Frame server dùng trong phép thử
đã được dừng sau khi kiểm tra; Studio vẫn được giữ chạy.

Bằng chứng: [viewer_trajectory_20261130.json](viewer_trajectory_20261130.json).
