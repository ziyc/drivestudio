| Thuật ngữ | Nghĩa trong báo cáo |
|---|---|
| Phương pháp và cấu hình | Phương pháp là OmniRe, PVG… Cấu hình là phương pháp cộng các lựa chọn như bộ dựng ảnh hoặc kỹ thuật tăng tốc. |
| Gaussian, PLY | Gaussian là phần tử 3D có vị trí, màu, kích thước và độ đục để biểu diễn cảnh. PLY là tệp lưu các phần tử này, có thể chưa chứa đủ chuyển động của mô hình gốc. |
| Bộ dựng ảnh (renderer) | Cách tạo ảnh từ mô hình 3D. 3DGS dùng cho camera thường (pinhole); 3DGUT và 3DGEER dùng được cả camera thường và mắt cá (fisheye). |
| Huấn luyện và đánh giá | Ảnh huấn luyện dùng để tối ưu mô hình. Ảnh giữ lại dùng để kiểm tra chất lượng; nếu muốn đo ảnh chưa thấy thì không đưa chúng vào đầu vào. |
| Track A, B, C | Ba nhóm xếp hạng riêng: A dựng từng cảnh, B quãng đường dài từ 1 km, C dựng tức thì bằng mạng đã học sẵn (feed-forward). |
| Ô A-LB, A-L, A-0 | Cách chia theo đầu vào của track A: có LiDAR và hộp bao 3D; chỉ có LiDAR; không có cả hai. |
| Giới hạn mắt cá 88° | Tính từ hướng nhìn thẳng ra mỗi phía của **từng camera**, giữ góc nhìn tối đa khoảng 176° qua tâm. Có bốn camera thì áp dụng riêng cho từng camera, không chia 176° cho bốn. Phần mép vượt giới hạn không dùng để học và chấm. |
| Hộp bao, ID theo dõi, vùng che | Hộp bao 3D ghi vị trí và kích thước vật. ID theo dõi nối cùng một vật qua nhiều khung. Vùng che (mask) đánh dấu phần ảnh bị bỏ qua, như thân xe thu dữ liệu. |
| Đoạn nhỏ (chunk), tối ưu tiếp (refine) | Chia đoạn là dựng riêng các phần của một chuỗi dài. Tối ưu tiếp là học thêm từ một cảnh đã dựng. Gộp điểm của các đoạn chưa có nghĩa đã ghép được cảnh. |
| PSNR, SSIM, LPIPS | Đo chất lượng ảnh dựng so với ảnh thật. PSNR (dB) và SSIM càng cao càng tốt, LPIPS càng thấp càng tốt. Điểm ảnh cao chưa bảo đảm hình học đúng. |
| ATE, AbsRel, Chamfer | Đo sai số đường xe đi (ATE, mét), độ sâu tương đối (AbsRel) và khoảng cách giữa hai tập điểm 3D (Chamfer). Cả ba càng thấp càng tốt. LiDAR là cảm biến đo khoảng cách để tạo điểm 3D. |
| GPU, VRAM, GiB, FPS | GPU xử lý huấn luyện và dựng ảnh; VRAM là bộ nhớ GPU. Bộ nhớ đo được đổi từ MB sang GiB bằng cách chia 1024. FPS là số khung mỗi giây; tốc độ phát video khác tốc độ tính ảnh. |
| SMPL, FastGS, Faster-GS | SMPL mô hình hóa cơ thể người. FastGS điều chỉnh số Gaussian khi huấn luyện (densify); Faster-GS tăng tốc tính toán. |
| Mô phỏng vòng kín (closed-loop) | Xe nhận dữ liệu cảm biến, bộ điều khiển quyết định cách lái; chuyển động mới lại thay đổi dữ liệu cảm biến ở bước tiếp theo. |
| Mốc M0–M5 | Các mốc của lộ trình dự án, được ghi tên và trạng thái ở mục 2 (Vị trí trên lộ trình). |
