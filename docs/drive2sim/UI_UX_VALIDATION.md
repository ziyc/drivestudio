# Kiểm chứng refactor UI/UX Studio

Ngày kiểm tra: 01/12/2026. Worktree: `/home/lqaq/PROJECT/drivestudio_plus-ui-ux`, branch
`refactor/UI-UX`, nền `f5d8ac9`. Thiết kế tham chiếu: gallery
`output/ui-mockups/redesign-v2/index.html` gồm 12 màn hình. Đây là kiểm chứng local với dữ liệu
mẫu; không phải nghiệm thu GPU hoặc dịch vụ cloud thật.

## Thay đổi được triển khai

- Khung workspace dùng font hệ thống, màu indigo, sidebar thu gọn, toolbar, theme sáng/tối/hệ
  thống; bố cục inspector chuyển xuống dưới trên màn hẹp. Bảng nhiều cột cuộn trong bảng.
- Tổng quan dùng dữ liệu cảnh, run và việc nền thật từ API; thư viện cảnh ưu tiên thumbnail.
  Chi tiết cảnh có inspector và đánh giá readiness, kể cả khi chưa có validation report.
- Tạo thí nghiệm chia dữ liệu, phương pháp và môi trường chạy; phần tóm tắt và pipeline đặt
  riêng. Thay cấu hình lập tức làm kết quả `/check` cũ mất hiệu lực và khoá nút chạy.
- Danh sách thí nghiệm có chọn dòng và inspector; chi tiết run giữ metric, stage, video, log,
  artifact và quản lý provider. Tab chi tiết nằm trong hash URL, giữ được sau reload.
- So sánh và benchmark dùng hệ thống trình bày chung. Benchmark bổ sung kết quả chunked từ
  API: từng chunk, metric gộp, overlap, seam, chi phí và cảnh báo thiếu pose; không tự xếp hạng.
- Viewer giữ các chế độ xem có sẵn, dùng panel điều khiển bên phải và thông báo khi chỉ có
  browser preview. Simulation giữ thao tác CARLA thật; không thêm bản đồ hoặc điều khiển giả.
- Nạp dữ liệu phân nguồn server/upload/Drive; Storage phân cache/uploads; Environment có
  điều hướng thư viện và hộp xác nhận dùng chung.
- Bổ sung trạng thái SSE mất kết nối, lỗi polling và retry; focus trap/restore cho drawer và
  dialog, phím điều hướng tab, skip link và nhãn truy cập khi sidebar thu gọn. Chuỗi mới có VI/EN.
- Bỏ khối Current workspace và đường dẫn dài khỏi sidebar và Tổng quan. Đường dẫn dữ liệu mẫu
  vẫn có trong tooltip của nhãn Dữ liệu mẫu. Viewer dùng token tối cho cả overlay kiểm tra GPU,
  tránh chữ sáng trên nền sáng khi theme của ứng dụng là sáng.
- Demo có thêm hai chunk chồng lấn. Chỉ sao chép metadata và metric mẫu, không nhân bản model
  hay video. Engine gộp kết quả theo cơ chế hiện có. API, schema và thuật toán tái dựng giữ nguyên.

## Kiểm tra tự động

| Kiểm tra | Kết quả |
|---|---|
| `npm run build` trong frontend | Đạt TypeScript và Vite; đã sinh lại `dist/` |
| `npm test` trong frontend | 9 test đạt: trajectory, readiness, chunked, tab markup, bản dịch |
| `uvx --offline ruff check drive2sim tests` | Đạt |
| `git diff --check` | Đạt |
| Nhóm Python Studio/readiness/chunked/contracts | 122 đạt, 2 bỏ qua; 1 cảnh báo deprecation Starlette/httpx |
| Toàn bộ Python, dừng ở lỗi đầu tiên | 69 đạt, 56 bỏ qua, 1 lỗi do dung lượng đĩa |

Lệnh chạy nhóm Python liên quan, từ worktree:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/home/lqaq/PROJECT/drivestudio_plus-ui-ux \
/home/lqaq/PROJECT/drivestudio_plus/.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/drive2sim/studio \
  tests/drive2sim/engine/test_readiness.py \
  tests/drive2sim/engine/test_chunked.py \
  tests/drive2sim/core/test_contracts_examples.py
```

Mượn executable và thư viện của `.venv` có sẵn để chạy code trong worktree qua `PYTHONPATH`;
không cài đặt hoặc sửa môi trường đó. Toàn bộ test dùng client giả theo conftest của repo.

Toàn bộ suite dừng ở `tests/drive2sim/colab/test_drive.py::test_pull_folder_resumes`:
`ValueError: không đủ chỗ: cần 0.0 GiB, còn trống 1.5 GiB (chừa 5 GiB)`.
Test này chạy cơ chế tải giả trên thư mục tạm nhưng vẫn kiểm tra dung lượng ổ đĩa thật.
Code Colab và test đó không nằm trong diff. Chưa có kết quả đạt toàn suite.

Bản build đo được: JS chính khoảng 753 KB (gzip 216 KB), CSS 66,6 KB (gzip 14,1 KB), viewer
nạp lười khoảng 3,30 MB (gzip 1,11 MB). Đây là kích thước artifact, không phải số đo tốc độ tải.

## Kiểm tra trên Chrome

Studio chạy bằng `create_app(Workdir(Path(".demo")))`, cổng riêng `18741`, trong worktree UI.
Chrome dùng context riêng. Không gọi launch run, cài thư viện, GC, training, Kaggle hay Colab thật.

`tests/drive2sim/studio/workspace_browser_checks.js` chứa hàm async có thể chạy bằng Chrome
DevTools `evaluate_script`. Hàm yêu cầu workspace demo và chặn `POST /api/runs` ngay trong
browser. Kết quả sáu mục đều đạt, số POST tạo run bằng 0:

1. Giữ chậm `/check` 1,2 giây, đổi Quick/Full: khoá launch cho đến khi kiểm tra mới hoàn tất.
2. Mở intake drawer, Shift+Tab vòng trong drawer, Escape đóng và trả focus cho nút mở.
3. Giả lập API cảnh không có validation report: readiness vẫn hiện đầy đủ.
4. Phím Home ở tab chuyển lựa chọn và focus về tab đầu tiên.
5. Mở run lỗi bằng `?tab=metrics`: giữ lựa chọn metrics thay vì tự chuyển sang logs.
6. Benchmark hiển thị cả hai chunk mẫu, không có `NaN` khi thiếu metric.

Đã kiểm tra thêm:

- Mở trực quan bản build ở desktop 1440×960 và mobile 390×844, theme sáng/tối, VI/EN;
  kiểm tra 12 route hiện có. Các bảng rộng cuộn trong container, không kéo rộng body.
- Reload URL tab metrics của run lỗi vẫn chọn Training metrics.
- Phát sự kiện `error`/`open` vào EventSource của `/api/events`: banner mất kết nối xuất hiện
  rồi mất khi kết nối phục hồi. Đây là giả lập sự kiện, chưa phải thử mất mạng ngoài thực tế.
- Viewer mở gói mẫu `20261112-081000-omnire-a1b2`, tạo canvas WebGL, hiển thị 138.511 splat
  và 4 xe, có thông báo exact rendering không khả dụng. Đây là preview mẫu trong browser.
- Thông báo GPU chưa sẵn sàng đọc rõ trên cả theme sáng/tối. Đo từ màu thực tế trên browser,
  chữ và nền cảnh báo có độ tương phản khoảng 11:1.

## Kiểm tra lại tính năng masking

Editor mask thân xe vẫn được nối từ tab Kiểm tra của cảnh tới các API cũ: điểm dương/âm,
SAM2, tẩy bằng cọ, undo điểm, bỏ nháp, lưu, xác nhận không có thân xe và xoá mask. Component
và backend masking không bị sửa trong lần refactor. Điều kiện hiển thị cũ vẫn giữ: cảnh cần có
validation report và không phải cảnh Kaggle.

Demo chạy bằng `.venv` nhẹ trả HTTP 422 `env_missing` khi GET trạng thái egomask vì thiếu
`cv2`. Hai module test `test_ego_mask_tool.py` và `test_frame_tools.py` bị bỏ qua do thiếu
`numpy`; bốn test route masking với mock đạt. Vì vậy, 122 test đạt không phải bằng chứng nghiệm
thu phân đoạn, tẩy và lưu mask đầu cuối. Cần kiểm tra lại trong môi trường có dependency xử lý
ảnh và SAM2. Mask bầu trời/vật động vẫn thuộc stage `prep.masks_segformer` của pipeline.

## Phần cần xác nhận với môi trường thật

- GPU exact rendering, train/resume và chất lượng tái dựng với checkpoint thật.
- Upload/download, authentication và job từ Kaggle, Colab, Google Drive thật.
- CARLA chạy thực tế; install thư viện, xoá dữ liệu và GC trên workspace thật.
- Chạy lại toàn bộ Python suite khi ổ đĩa đáp ứng ngưỡng dự phòng của test tải dữ liệu.

Checkout điều phối thí nghiệm `/home/lqaq/PROJECT/drivestudio_plus` không được đổi branch hay
sửa source. Server demo cổng 18741 đã dừng theo yêu cầu người dùng; kiểm tra trước commit không
bật lại server.
