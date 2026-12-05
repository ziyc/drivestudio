# Báo cáo tuần 04 — Bản gộp nguyên văn

Bản nháp gộp ba báo cáo, giữ nguyên nội dung, số liệu và các đoạn trùng nhau để refine sau. Các tiêu đề phân phần và dòng nguồn được thêm để phân biệt báo cáo; đường dẫn hình của báo cáo benchmark được điều chỉnh theo vị trí file này.


---

# Phần I — Báo cáo của Quân

Nguồn: [phan-viec_quan_2026-11-21_2026-11-30.md](phan-viec_quan_2026-11-21_2026-11-30.md).

# Báo cáo tiến độ phần việc · 21/11–30/11/2026

Reconstructing Real-World Driving Scenes (Real2Sim) · Lâm Quang Anh Quân · Dữ liệu, tích hợp XSIM và tool drive2sim

## 1. Tóm tắt

Trong giai đoạn này, phần việc tập trung vào hai điều kiện để cảnh tái dựng dùng được cho mô phỏng: các phương pháp phải nhận dữ liệu và được đánh giá theo cùng quy ước; cảnh đã dựng phải render được từ một quỹ đạo camera khác với quỹ đạo ghi hình.

- **Dữ liệu PHENIKAA:** nhóm đã nạp được ba chuỗi mini vào tool, kiểm tra phép chiếu LiDAR lên ảnh và nối box giữa các khung. COMPLEX CITY và COMPLEX URBAN dùng đủ 10 camera; RESIDENTIAL AREA dùng 6 camera đủ ảnh. Studio cho tạo và sửa mask thân xe, và mỗi lần chạy giữ đúng mask đã dùng để kết quả không thay đổi khi người dùng sửa dữ liệu sau đó.
- **XSIM:** nhóm đã nối phương pháp mô phỏng đồng thời camera và LiDAR vào quy trình chung, và chạy thật trên PHENIKAA. Hai lần train trên Kaggle T4 đều dừng vì hết VRAM ở khoảng 7.000–7.800 trên 40.000 bước; chưa có kết quả chất lượng cuối. Tuần này sẽ chạy lại trên máy thuê đáp ứng yêu cầu phần cứng.
- **Render góc nhìn mới:** OmniRe và Street GS đã render được từ camera dịch chuyển hoặc xoay so với đường gốc, dùng lại checkpoint, không train lại. Một video OmniRe dịch phải 2 m đã xuất đủ 191 khung, trung bình 122,8 ms/khung trên Quadro T2000 4 GB.
- **Đánh giá có đối chứng:** Studio đã lưu được nhóm run để so sánh và vẽ chất lượng, thời gian, VRAM theo quãng đường, số camera hoặc mức sai lệch calibration. Phép tạo sai lệch camera đã được kiểm tra trên dữ liệu thật; chưa có thực nghiệm train lại để kết luận mức độ nhạy của phương pháp.

## 2. Vị trí trên lộ trình

Phần việc này củng cố M1 (chạy được từ dữ liệu đến đánh giá), mở rộng M2 (benchmark nhiều phương pháp), và chuẩn bị một phần của M3 (thế giới sẵn sàng cho mô phỏng). Khả năng render góc nhìn mới là bước cần trước khi nhận camera từ simulator; nó chưa bao gồm điều khiển actor hoặc nối OmniRe, Street GS vào vòng mô phỏng CARLA.

*Ghi chú: bảng chỉ ghi phạm vi phần việc này, không thay cho trạng thái chung của cả nhóm.*

| Mốc | Kết quả trong phần việc | Phần còn thiếu |
|---|---|---|
| M1: dữ liệu đến đánh giá | PHENIKAA vào tool; mask và đầu vào được giữ theo từng lần chạy; XSIM nhận được dữ liệu chung và vào train | XSIM chưa train và đánh giá xong |
| M2: benchmark | Có công cụ so sánh khả năng mở rộng và độ nhạy với calibration | Chưa chạy các nhóm thực nghiệm đối chứng này |
| M3: chuẩn bị cho mô phỏng | OmniRe, Street GS render được pose camera mới; quỹ đạo đã render phát lại được trong viewer | Chưa chỉnh actor và chưa nối hai phương pháp này với CARLA |

## 3. Đối chiếu với kế hoạch tuần trước

Kế hoạch tuần 03 yêu cầu đánh giá PHENIKAA và hoàn thiện điều kiện chạy benchmark. Hai việc được tiếp tục trong giai đoạn này; XSIM và render tự do là các phần bổ sung để mở rộng lựa chọn phương pháp và chuẩn bị cho mô phỏng.

| Công việc | Kết quả thực tế | Trạng thái |
|---|---|---|
| Chuẩn bị PHENIKAA cho dựng cảnh | Nạp ba chuỗi mini, kiểm tra camera–LiDAR, nối ID vật thể và tạo mask thân xe | Xong phần chuẩn bị dữ liệu; chưa kết luận chất lượng tái dựng |
| Hoàn thiện đầu vào và phép so giữa các phương pháp | Giữ mask theo run, thống nhất vai trò camera train/test và vùng ảnh được chấm | Xong phần tool, có kiểm tra hồi quy |
| Bổ sung XSIM | Hoàn tất đường dữ liệu và chạy được train thật, nhưng thiếu VRAM trên T4 | Chưa hoàn thành nghiệm thu phương pháp |
| Render theo camera mới | Có video thật từ checkpoint; Studio chọn và phát lại được quỹ đạo đã lưu | Xong cho OmniRe và Street GS trong phạm vi nêu ở mục 5.2 |

## 4. Chi tiết công việc đã làm

Các nâng cấp dưới đây đi từ dữ liệu đầu vào, điều kiện so sánh, đến khả năng dùng cảnh đã dựng ở góc nhìn mới. Kết quả kiểm chứng được trình bày ở mục 5.

### 4.1 Đưa PHENIKAA vào quy trình dựng cảnh và làm mask thân xe

PHENIKAA phù hợp với mục tiêu dựng cảnh giao thông Việt Nam vì có camera thường, camera fisheye bao quanh xe, LiDAR, pose và box 3D. Tuy nhiên, dữ liệu chưa dùng trực tiếp được: calibration nằm riêng, một chuỗi thiếu ảnh ở một số camera, và box chưa có ID để biết cùng một vật qua nhiều khung. Nhóm đã chuẩn hoá ba chuỗi mini, giữ đúng mô hình của từng camera và nối box thành các quỹ đạo vật thể. Nguồn dữ liệu là [Phenikaa-X Perception Data](https://phenikaa-x.com/perception-data/).

Phần thân xe thu dữ liệu phải được loại khỏi cả train và đánh giá, nếu không mô hình có thể dựng capo hoặc gương thành một phần của cảnh. Studio nay cho chọn camera, tạo mask bằng các điểm trên ảnh, và tẩy phần mask sai. Các camera không nhìn thấy thân xe được xác nhận riêng, thay vì bị coi là thiếu mask. Việc nạp cảnh cũng kiểm tra tên trùng trước khi bắt đầu, để người dùng không phải chờ xử lý rồi mới biết cảnh không thể lưu.

### 4.2 Giữ điều kiện thí nghiệm và mở rộng phép đánh giá

Khi một mask được sửa sau lúc train, dùng mask mới để đọc lại run cũ sẽ làm thay đổi điều kiện đánh giá. Vì vậy mỗi lần chạy giữ một bản mask riêng; dữ liệu dùng lại từ cache cũng phân biệt được các phiên bản mask. Quy ước này được dùng chung khi chạy trên máy và khi chuyển công việc lên Kaggle hoặc Colab.

Nhóm đồng thời thống nhất cách xử lý camera chỉ dùng để test và vùng ảnh hợp lệ giữa đường dữ liệu DriveStudio với NuRec. Mục tiêu là tránh một phương pháp nhìn thấy ảnh test trong đầu vào, hoặc được bỏ qua những pixel khó mà phương pháp khác vẫn phải chấm. Phần này là điều kiện cho phép so công bằng, không phải bằng chứng rằng chất lượng của một phương pháp đã tăng.

Ngoài bảng xếp hạng các cấu hình, Studio đã có nhóm so sánh theo một biến: quãng đường dài dần, số camera, độ phân giải hoặc sai lệch calibration. Người dùng lưu các run đang xem thành nhóm, rồi đọc đường cong chất lượng và chi phí. Tool cảnh báo khi các điểm còn khác nhau ở GPU, cấu hình hoặc số bước. Với calibration, có thể chủ động đặt độ lệch quay và tịnh tiến cho camera, giữ cố định qua toàn cảnh để thí nghiệm chạy lại được.

### 4.3 Tích hợp XSIM cho hướng mô phỏng nhiều cảm biến

XSIM là framework tối ưu từng cảnh, thuộc công trình [Unified Sensor Simulation for Autonomous Driving, IJCAI 2026](https://ijcai.org/proceedings/2026/168). Phương pháp mở rộng 3DGUT để mô phỏng đồng thời camera và LiDAR, xử lý méo ảnh và chênh thời điểm thu giữa các tia quét. Nó dùng độ đục riêng cho màu và hình học để giảm mâu thuẫn giữa ảnh và LiDAR.

**Vì sao đưa vào dự án.** Dự án cần tiến từ dựng lại ảnh sang mô phỏng cảm biến. XSIM là một lựa chọn phù hợp vì có mã nguồn, cảnh nền và vật động được biểu diễn riêng, có thể render lại từ góc nhìn hoặc thời điểm khác. Nhóm đưa XSIM vào cùng quy trình với OmniRe để kiểm tra lợi ích đó trên dữ liệu của dự án, thay vì chỉ dựa vào số của tác giả. [Mã nguồn chính thức XSIM](https://github.com/avision-team/XSIM).

**Vị trí so với SOTA.** Theo Bảng 1 của [paper XSIM](https://arxiv.org/html/2602.05617v1), trên 12 cảnh Waymo ở phép đo góc nhìn chưa dùng để train, XSIM đạt 29,80 dB, so với 27,06 dB của SplatAD và 24,60 dB của OmniRe; sai số Chamfer của LiDAR tương ứng là 0,18, 0,82 và 13,76. XSIM đứng đầu PSNR và sai số LiDAR trong bảng so của tác giả trên Waymo, Argoverse 2 và PandaSet, nhưng không đứng đầu mọi metric: LPIPS trên PandaSet vẫn kém SplatAD. Đây là kết quả công bố của nhóm tác giả, không phải số nhóm đã tái hiện, và không phải bảng xếp hạng chung cho mọi benchmark hiện có.

**Ưu điểm và đánh đổi.** Điểm mạnh của XSIM là hướng tới cả camera lẫn LiDAR và giữ vật thể riêng để phục vụ mô phỏng. Đổi lại, đây vẫn là tối ưu từng cảnh, không phải dựng tức thì; phần cài đặt cần môi trường CUDA riêng và mô hình người SMPL khi dùng dữ liệu người. [Hướng dẫn của tác giả](https://github.com/avision-team/XSIM#installation) yêu cầu GPU từ 24 GB VRAM để train, từ 12 GB để suy luận.

Nhóm đã cho XSIM nhận cùng ảnh, mask, pose, LiDAR, box và dữ liệu người với đường dựng cảnh của DriveStudio, đồng thời đưa đầu ra qua cùng bộ đo. Nhờ đó, khi chạy xong, kết quả sẽ có điều kiện để so trên cùng cảnh và split. Phần đã chạy thật và giới hạn phần cứng được nêu ở mục 5.3.

### 4.4 Render và xem cảnh theo quỹ đạo camera mới

Video theo camera gốc chỉ cho biết mô hình tái tạo lại đường đã quay tới đâu. Để chuẩn bị cho mô phỏng, nhóm bổ sung khả năng đặt camera ở vị trí khác mà vẫn dùng cảnh đã train: dịch ngang, nâng hoặc hạ, đổi hướng nhìn, chọn đoạn cảnh và xuất video. Các lần render được giữ riêng để so sánh, không ghi đè cảnh 3D hay checkpoint.

OmniRe và Street GS đã đạt mức render tự do này. Trong Studio, người dùng còn chọn được quỹ đạo đã render để camera chạy lại trong Xem 3D; xe và người đi theo đúng khung của cảnh. Bước phát lại đã kiểm tra bằng dữ liệu mẫu, gồm đoạn bắt đầu sau khung 0 và quỹ đạo thưa khung. Viewer dùng phép chiếu phối cảnh, nên không coi ảnh của nó là bản thay thế hoàn toàn cho video fisheye render từ model.

## 5. Kết quả kiểm chứng

Giai đoạn này chủ yếu tạo ra năng lực mới của tool, nên kết quả cần đọc theo hai loại: kiểm chứng dữ liệu và chạy thật từ model đã có. Phần này không đưa lại bảng xếp hạng phương pháp do các thành viên khác thực hiện.

### 5.1 PHENIKAA: ba chuỗi đã có dữ liệu chuẩn và ID vật thể

Ba chuỗi mini đã nạp được và có kết quả nối vật thể. COMPLEX CITY và COMPLEX URBAN giữ đủ 6 pinhole, 4 fisheye; RESIDENTIAL AREA chỉ dùng 4 pinhole và 2 fisheye đủ ảnh. Kiểm tra chiếu LiDAR lên ảnh ở cả ba chuỗi cho thấy điểm khớp các cạnh tĩnh như thân cây, tường và lan can.

| Chuỗi | Số box đầu vào | Số vật sau khi nối ID | Độ dài quỹ đạo trung vị |
|---|---|---|---|
| COMPLEX CITY | 32.818 | 451 | 56 khung |
| COMPLEX URBAN | 21.951 | 329 | 54 khung |
| RESIDENTIAL AREA | 19.992 | 203 | 107 khung |

Các số trên xác nhận đầu vào đã được tổ chức để dùng với phương pháp tách vật động. Chúng chưa đo độ chính xác ID theo nhãn chuẩn, cũng chưa chứng minh chất lượng cảnh PHENIKAA sau train. Vật sát nhau vẫn có thể bị đổi ID; vật đang chạy có thể lệch khi chiếu do camera và LiDAR không thu đúng cùng thời điểm.

### 5.2 Render tự do: khớp đường render cũ và đã xuất video lệch quỹ đạo

Renderer mới đã được so với đường đánh giá của chính model trên ba khung test và các camera của split. Thiết lập: Quadro T2000 4 GB, dùng lại checkpoint đã train; OmniRe trên nuScenes dùng 3DGS + FastGS + Faster-GS, Street GS dùng 3DGS + FastGS, ảnh 800×450.

*Ghi chú: PSNR trong bảng là độ khớp giữa hai đường render của cùng checkpoint, không phải PSNR so với ảnh thật và không dùng để xếp hạng phương pháp.*

| Kiểm tra | OmniRe | Street GS |
|---|---|---|
| PSNR nhỏ nhất giữa renderer mới và đường đánh giá cũ | 97,33 dB | 94,32 dB |
| Sai khác pixel lớn nhất | 1 mức trên ảnh 8 bit | 1 mức trên ảnh 8 bit |
| Quỹ đạo novel có sẵn | Ảnh trùng hoàn toàn | Ảnh trùng hoàn toàn |

Ngoài phép đối chiếu, OmniRe + 3DGUT đã render được camera fisheye trên cảnh KITTI-360. Với nuScenes, video dịch camera sang phải 2 m đã xuất đủ 191 khung ở 10 FPS, thời gian render trung bình 122,8 ms/khung, tương đương khoảng 8,1 khung/giây trên GPU thử nghiệm. FPS của file video và tốc độ tính ảnh là hai đại lượng khác nhau; kết quả này chứng minh khả năng xuất video, chưa phải chạy tương tác thời gian thực.

### 5.3 XSIM: vào train trên PHENIKAA nhưng chưa hoàn thành do thiếu VRAM

Hai lần chạy thật dùng cùng chuỗi RESIDENTIAL AREA của PHENIKAA, một split 4 camera pinhole và một split 2 camera fisheye, giữ mỗi khung thứ 10 làm test. Cả hai dùng Kaggle T4 16 GB danh nghĩa, khoảng 14,56 GiB bộ nhớ GPU khả dụng, cấu hình dữ liệu đối chiếu với 3DGUT và kế hoạch train 40.000 bước.

| Bộ camera | Tiền xử lý ảnh, dữ liệu người và gói đầu vào | Kết quả train | Đánh giá cuối |
|---|---|---|---|
| 4 pinhole | Hoàn thành | Hết VRAM quanh bước 7.000 khi tăng số Gaussian | Chưa có |
| 2 fisheye | Hoàn thành | Hết VRAM quanh bước 7.800 khi tăng số Gaussian | Chưa có |

Từ hai lần chạy, nhóm xác nhận được quy trình đã đi qua chuẩn bị dữ liệu và vào vòng tối ưu XSIM thật. Tuy nhiên chưa thể kết luận XSIM hơn hoặc kém OmniRe trên PHENIKAA, vì chưa train xong và chưa có PSNR, SSIM, LPIPS cuối. XSIM hiện được tạm tắt trong lựa chọn phương pháp của tool, giữ lại phần tích hợp để thử tiếp trên GPU đủ lớn.

### 5.4 Kiểm tra phép gây sai lệch calibration

Phép gây sai lệch đã được kiểm tra với bộ nạp dữ liệu thật của cảnh nuScenes 191 khung: camera được chọn quay khoảng 1,0001° và dịch 5 cm, cùng một phép lệch trên mọi khung; hai camera không được chọn giữ nguyên. Kết quả này xác nhận tool tạo đúng điều kiện đầu vào cho thí nghiệm độ nhạy. Chưa có run train với calibration sai lệch, nên chưa có đường cong chất lượng hoặc kết luận về mức sai số mà phương pháp chịu được.

## 6. Phát hiện và quyết định

Các kết quả ở mục 5 dẫn tới những quyết định dưới đây cho bước thử nghiệm tiếp theo.

*Ghi chú: mỗi quyết định đi kèm bằng chứng và giới hạn của bằng chứng đó.*

| Quyết định | Lý do / bằng chứng | Nguồn |
|---|---|---|
| Giữ XSIM là phương pháp cần thử tiếp, chưa đưa vào bảng xếp hạng của nhóm | Đã train thật nhưng cả hai run thiếu VRAM trước khi hoàn thành | Mục 5.3 (XSIM trên PHENIKAA) |
| Chạy lại XSIM trên máy thuê đủ phần cứng trong tuần này | T4 không đạt yêu cầu train tối thiểu 24 GB VRAM của tác giả | Mục 4.3, 5.3; hướng dẫn XSIM |
| Dùng OmniRe và Street GS cho bước thử camera lệch quỹ đạo | Renderer đã khớp đường đánh giá cũ và có video lệch quỹ đạo thật | Mục 5.2 (Render tự do) |
| Giữ mask và điều kiện đầu vào theo từng run | Sửa dữ liệu về sau không được làm thay đổi cách đọc kết quả cũ | Mục 4.2 (Điều kiện thí nghiệm) |
| Chưa kết luận về độ nhạy calibration hoặc khả năng mở rộng chỉ từ công cụ đã có | Phép tạo sai lệch đã kiểm, nhưng chưa train các nhóm đối chứng | Mục 4.2, 5.4 |

## 7. Kế hoạch thực hiện trong tuần này

Trong tuần 05 (29/11–05/12), phần việc ưu tiên hoàn thành lần chạy XSIM trên phần cứng đáp ứng yêu cầu, rồi dùng khả năng render tự do và bộ đánh giá đã có để kiểm tra các câu hỏi còn mở.

*Ghi chú: bảng chỉ là kế hoạch của phần việc này; chưa phải kế hoạch chung của cả nhóm.*

| Công việc | Cách thực hiện và kết quả cần có |
|---|---|
| Chạy lại XSIM trên máy thuê | Chọn GPU có ít nhất 24 GB VRAM theo yêu cầu tác giả; kiểm môi trường CUDA trước khi thuê chạy dài. Theo dõi lượng Gaussian và VRAM qua các mốc tăng mật độ, hoàn thành train và đánh giá ít nhất một cấu hình trên PHENIKAA. Nếu 24 GB vẫn không đủ cho cảnh đã chọn, dùng GPU có dung lượng lớn hơn thay vì mặc định đổi thuật toán. |
| So XSIM với phương pháp đã có | Chỉ so khi hai phía dùng cùng cảnh, camera, split, độ phân giải và vùng ảnh hợp lệ. Ghi cả chất lượng, thời gian và VRAM; tách số nhóm đo khỏi số trong paper. |
| Nghiệm thu phát lại quỹ đạo trên cảnh thật | Đối chiếu pose camera và thời điểm của vật thể với video đã render, gồm cả một đoạn không bắt đầu ở khung 0. |
| Chạy một nhóm thí nghiệm độ nhạy calibration | Giữ nguyên cấu hình và dữ liệu, chỉ đổi mức lệch; có run mốc không lệch để đo phần suy giảm chất lượng. |

## 8. Hạn chế và câu hỏi còn mở

Các năng lực mới chưa đồng nghĩa toàn bộ chuỗi mô phỏng đã hoàn tất. Những giới hạn cần giữ rõ khi tổng hợp báo cáo gồm:

1. **XSIM chưa có kết quả tái dựng cuối.** Số SOTA ở mục 4.3 là công bố của tác giả. GPU từ 24 GB là yêu cầu tối thiểu, không bảo đảm mọi cảnh nhiều camera đều vừa bộ nhớ.
2. **PHENIKAA chưa có đối chứng chất lượng hoàn chỉnh trong phần việc này.** Đếm box và kiểm phép chiếu chỉ xác nhận dữ liệu đã chuẩn bị; chưa đo chất lượng cảnh hoặc độ chính xác ID theo chuẩn gán nhãn.
3. **Render camera mới chưa phải mô phỏng đầy đủ.** Chưa thay quỹ đạo actor, chưa có vòng điều khiển CARLA cho OmniRe và Street GS, và chưa chấm khả năng lái xe tự động.
4. **Góc nhìn xa dữ liệu gốc có thể xấu.** Đường render chạy được không chứng minh cảnh đúng ở mọi vị trí. Phát quỹ đạo trong viewer hiện mới kiểm bằng dữ liệu mẫu; phép chiếu phối cảnh cũng khác ảnh fisheye của video gốc.
5. **Scalability và độ nhạy mới có công cụ, chưa có kết luận thực nghiệm.** Cần các run đối chứng mới trước khi đưa ra khuyến nghị về độ dài cảnh, số camera hoặc sai số calibration.

## 9. Tổng hợp phần việc

Bảng dưới gom trạng thái cuối giai đoạn để ghép với hai phần báo cáo còn lại, không cộng lại các kết quả benchmark hoặc CARLA của thành viên khác.

| Nhóm việc | Kết quả đã có | Trạng thái |
|---|---|---|
| Dữ liệu và mask | Ba chuỗi PHENIKAA đã nạp, có ID vật thể; mask sửa được và giữ theo từng run | Hoàn thành phần chuẩn bị |
| XSIM | Cùng đầu vào và bộ đo; hai lần train thật xác định giới hạn VRAM của T4 | Chờ chạy lại trên máy thuê đủ yêu cầu |
| Render tự do và viewer | OmniRe, Street GS đã nghiệm thu GPU; có video lệch quỹ đạo và bộ chọn quỹ đạo trong Studio | Hoàn thành render; phát lại trên cảnh thật còn cần nghiệm thu |
| Công cụ đánh giá | Lưu nhóm run, so khả năng mở rộng và độ nhạy; kiểm được phép lệch calibration trên dữ liệu thật | Hoàn thành công cụ; chưa có thực nghiệm train đối chứng |


---

# Phần II — Báo cáo của teammate 1

Nguồn: [tuan-04_2026-11-28.md](tuan-04_2026-11-28.md).

# Báo cáo tiến độ tuần 04 · 28/11/2026

Reconstructing Real-World Driving Scenes (Real2Sim) · Tuần 04: 22/11/2026 – 28/11/2026

## Quy ước thuật ngữ

{{thuat-ngu}}

## 1. Tóm tắt

{{tien-do}}

Tuần này nhóm chạy hai đợt đầu của benchmark trên GPU thuê, lần đầu chấm Instant NuRec bằng cùng cách chấm với các method khác, và đưa cảnh tái dựng vào CARLA với xe chạy bằng vật lý.

- **Track A (dựng từng cảnh), camera pinhole, Waymo:** trong ô A-L (có LiDAR, không box), PVG đạt 29,79 dB, hơn DeformableGS 2,85 dB, nên PVG là method thắng ô này. Bỏ LiDAR (ô A-0) chỉ làm PVG mất 0,77 dB (29,02 dB).
- **Track A, gộp pinhole và fisheye, KITTI-360:** OmniRe + 3DGUT đạt 23,17 dB, OmniRe + 3DGEER đạt 22,61 dB. Sau khi sửa lỗi điểm chính lệch tâm, 3DGEER ngang hoặc hơn 3DGUT trên ảnh pinhole (+0,33 dB, LPIPS tốt hơn 0,03–0,04) nhưng kém 1,78 dB trên một camera fisheye. PVG + 3DGEER chỉ đạt 19,24 dB, chưa rõ vì sao.
- **Track B (quãng đường dài):** MCGS-SLAM chạy hết 864 khung (1,29 km) sau ba bản sửa, nhưng chỉ đạt 10,25 dB với quỹ đạo lệch 21,1 m, nên chưa dùng được.
- **Track C (feed-forward):** chấm theo cách chung, Instant NuRec chỉ đạt 9,3–10,2 dB trên ba cảnh KITTI-360. Tối ưu tiếp cảnh NuRec (refine) vài phút trên một GPU nâng lên 13,5–16,0 dB (+4,2 đến +5,9 dB), và trên một cảnh pinhole thì hơn PVG cùng split (16,04 so với 13,80 dB). Dùng không giới hạn số Gaussian (153,6 triệu) thì kém hơn (11,74 dB), vì mô hình học thuộc khung train.
- **CARLA:** cảnh NuRec chạy trong CARLA hết quỹ đạo của cảnh (11.615 khung), xe do vật lý của CARLA lái; 348 xe và người lấy từ box 3D của cảnh thành vật thể có va chạm; người dùng lái tay được trong Studio.
- **Tuần sau:** chạy đợt 3 của benchmark và ra bảng xếp hạng, tìm nguyên nhân ba kết quả bất thường, chạy NuRec trên cảnh benchmark, và dựng cảnh PHENIKAA đầu tiên.

## 2. Vị trí trên lộ trình

Mốc M2 (benchmark) đang làm: tool benchmark đã xong và 8 run của hai đợt đầu đã chạy, nhưng đợt 3 và bảng xếp hạng cuối chưa có. Mốc M3 (thế giới sẵn sàng cho mô phỏng) tiến thêm: cảnh tái dựng được đóng gói thành cảnh CARLA có bản đồ, quỹ đạo và vật thể. Mốc M4 (closed-loop) bắt đầu ở mức bản thử: xe trong CARLA được lái tay hoặc bằng bộ điều khiển bám quỹ đạo, và ảnh được render lại theo vị trí xe ở mỗi bước, nhưng chưa có policy lái tự động.

{{lo-trinh}}

## 3. Đối chiếu với kế hoạch tuần trước

Tuần trước nhóm đặt ra sáu việc, xoay quanh việc dựng và chạy benchmark, cùng với PHENIKAA, Instant NuRec và các method mới. Bảng dưới cho biết từng việc đã đi tới đâu, cùng các việc tiếp tục từ trước và các việc phát sinh trong tuần.

{{thay-doi}}

## 4. Chi tiết công việc đã làm

Các việc trong tuần chia thành ba nhóm. Nhóm thứ nhất là tool benchmark và hạ tầng chạy trên GPU thuê, phục vụ mục 5.1–5.3. Nhóm thứ hai là Instant NuRec và CARLA, phục vụ mục 5.4 và 5.5. Nhóm thứ ba là đưa thêm method, dataset và tính năng vào tool drive2sim.

### 4.1 Tool benchmark

Thiết kế benchmark của tuần 03 (mục 4.2 tuần 03) cần một bộ đo chạy được từ đầu ra của một run tới bảng xếp hạng. Tuần này nhóm dựng bộ đo đó trong drive2sim:

- **Lệnh `d2s benchmark`:** đọc một file định nghĩa liệt kê các ô của benchmark, nhận run đã xong vào từng ô theo cảnh, split và cấu hình, rồi xếp hạng theo quy tắc của tuần 03. Hai run chênh dưới 0,3 dB được coi là ngang nhau; khi ngang nhau, tool xét tiếp ảnh lệch làn (R2), chất lượng `.ply` (R3), rồi chi phí trên cùng loại GPU. Studio có thêm trang Benchmark để xem bảng này.
- **Camera chỉ dùng để đo:** split có thể giữ một camera chỉ để đo, không đưa vào train. Ở KITTI-360, camera pinhole thứ hai (`image_01`) cách camera thứ nhất khoảng 0,6 m theo chiều ngang, nên ảnh của nó cho biết cảnh còn đúng không khi xe đi lệch khỏi quỹ đạo gốc (R2).
- **Chất lượng `.ply` (R3):** tool render lại file `.ply` xuất ra và so với ảnh thật trên vùng nền tĩnh. Từ 26/11, R3 dùng PSNR tuyệt đối của `.ply` thay cho chênh lệch so với ảnh render gốc. Lý do là `.ply` của PVG và DeformableGS chỉ ghi tham số gốc của Gaussian (chưa cộng dao động theo thời gian, chưa qua mạng biến dạng), nên với hai method này R3 không áp dụng và được đánh dấu riêng trong bảng.
- **Ô không có LiDAR (A-0):** train được không cần LiDAR. Khi không có LiDAR, các Gaussian khởi tạo ngẫu nhiên được gán thời gian ngẫu nhiên trong cả đoạn; nếu tất cả mang thời gian 0 như trước thì PVG không còn Gaussian nào ở các khung xa và gsplat chia cho 0.
- **Chạy trên GPU thuê:** một bộ script thuê máy vast.ai, cài môi trường, nạp dữ liệu, chạy hàng đợi run và đẩy kết quả thẳng lên Google Drive, vì đường truyền từ máy thuê về máy nhóm chỉ khoảng 300 KB/s.

Trong lúc chuẩn bị, nhóm quyết định xếp hạng camera pinhole trên Waymo thay cho KITTI-360. Ở KITTI-360, split dành camera pinhole thứ hai để đo R2, nên phần pinhole chỉ train một camera phía trước, khác cách các method và dataset khác dùng nhiều camera quanh xe. Cảnh Waymo được chọn (gọi là W1) có 5 camera và được train cả 5; đổi lại, Waymo không có camera nào giữ lại được để đo R2, vì các camera của Waymo chồng nhau rất ít. KITTI-360 vẫn dùng cho fisheye (A2), cảnh có người (A3), quãng đường dài (B2) và track C.

### 4.2 Instant NuRec: chấm theo cách chung và tối ưu tiếp

Tuần 03 để lại bốn câu hỏi về NuRec (mục 8 tuần 03), và con số khoảng 16 dB khi đó chưa so được với method khác. Tuần này nhóm sửa cách chấm NuRec cho giống hẳn các method khác, rồi thêm một bước tối ưu tiếp sau bước dựng tức thì:

- **Chấm như các method khác:** cách chấm cũ chỉ tính các pixel mà `.ply` của NuRec phủ tới, nên bỏ qua trời và những chỗ cảnh bị trống. Cách chấm mới chỉ dùng đúng các cặp (khung, camera) test của split, ảnh 8 bit, và mọi pixel hợp lệ (ngoài thân xe, trong góc dùng được của fisheye), kể cả chỗ `.ply` bỏ trống. Báo cáo kèm PSNR riêng cho vùng không phải trời, vùng vật động, người và xe (mask lấy từ SegFormer). Nhóm chấm lại 13 run NuRec theo cách mới.
- **Tối ưu tiếp (refine):** lấy file `.ply` của NuRec làm điểm khởi đầu, rồi tối ưu tiếp màu, vị trí, kích thước và độ đục của các Gaussian bằng gsplat trên các khung train (bỏ khung test của split), 30.000 bước. Ảnh fisheye được vẽ bằng 3DGUT. Mặc định số Gaussian giữ nguyên; luật densify MCMC đã thử và bị bỏ (mục 5.4).
- **Không giới hạn số Gaussian và chạy trên nhiều GPU:** NuRec mặc định giữ khoảng 1 triệu Gaussian mỗi lượt dựng. Nhóm thêm lựa chọn giữ mọi Gaussian NuRec sinh ra, tới 153,6 triệu trên cảnh dài nhất. Số Gaussian này không vừa VRAM của một GPU 48 GB khi tối ưu (mỗi Gaussian cần khoảng 300 byte), nên bước tối ưu tiếp chia cảnh theo quãng đường cho mọi GPU còn trống: mỗi GPU tối ưu các Gaussian gần đoạn đường của mình, có phần chồng 50 m với đoạn bên cạnh, rồi ghép lại.

### 4.3 Tích hợp CARLA

Tuần 03 mới có bản thử chạy ngoài tool. Tuần này việc đưa cảnh vào CARLA thành một bước của tool, theo cách NVIDIA nối NuRec với CARLA 1.0:

- **Gói cảnh cho CARLA:** từ một run NuRec, tool dựng `scene.usdz` gồm bản đồ OpenDRIVE, quỹ đạo của xe, thông số camera và danh sách vật thể. Bản đồ hiện dựng theo quỹ đạo (2 làn 3,5 m cộng lề 1,5 m), chưa theo mặt đường thật.
- **Server render Gaussian:** một server nhận vị trí camera từ CARLA ở mỗi bước mô phỏng và trả về ảnh render từ `.ply` của NuRec, cho cả 4 camera của KITTI-360.
- **Xe chạy bằng vật lý:** xe của mình (ego) do vật lý của CARLA điều khiển, bám theo quỹ đạo gốc, nên vị trí camera là vị trí xe thật trong mô phỏng chứ không phải pose ghi sẵn. Trang Lái thử trong Studio cho lái tay bằng bàn phím, hiện ảnh Gaussian cạnh góc nhìn của CARLA, kèm khung hình mỗi giây và tải GPU.
- **Xe và người từ box 3D:** mỗi vật trong box 3D của cảnh thành một vật thể của CARLA có vật lý và va chạm. Để CARLA không bị quá tải, vật đứng yên chỉ được tạo từ 10 giây trước tới 20 giây sau lúc xe đi ngang.

### 4.4 Method mới: BezierGS và XSIM

Hai method được đưa thêm vào tool để benchmark có lựa chọn cho xe động ngoài OmniRe và Street GS:

- **BezierGS:** dựng quỹ đạo vật động bằng đường cong Bézier ([BezierGS, ICCV 2025](https://github.com/fudan-zvg/BezierGS)). Bản trong tool đã chạy thật trên Kaggle T4; kết quả ở mục 5.6.
- **XSIM:** method dựng cảnh có LiDAR, scene graph và quỹ đạo vật riêng. Vì XSIM cần thư viện khác môi trường chính, tool chạy nó trong một môi trường riêng nhưng dùng chung đầu vào với OmniRe (cùng ảnh, mask, LiDAR, box mà bộ nạp dữ liệu của DriveStudio tạo ra) và chấm bằng cùng cách chấm. Phần tích hợp đã xong cho máy local, Kaggle và Colab, và được đánh dấu là thử nghiệm; nhóm chưa có run train XSIM trên GPU.

### 4.5 Dataset PHENIKAA vào tool

Tuần 03 chọn PHENIKAA để đánh giá cho track A (mục 4.3 tuần 03). Tuần này nhóm làm phần nạp dữ liệu, vì đây là điều kiện để dựng cảnh:

- **Nạp dữ liệu:** 6 camera pinhole được khử méo về pinhole lý tưởng; 4 camera fisheye giữ ảnh gốc và được vẽ theo mô hình ống kính Kannala–Brandt. Kiểm tra bằng cách chiếu LiDAR lên ảnh ở cả ba chuỗi và mọi camera: điểm khớp thân cây, cạnh nhà, lan can.
- **Mask thân xe:** tám camera thấy một phần thân xe. Mask được làm từ ảnh trung vị của khoảng 120 khung (cảnh bị xoá, thân xe đứng yên còn lại), rồi tinh chỉnh bằng SAM2.1.
- **ID theo dõi cho box:** nhãn của PHENIKAA là box theo từng khung, không có ID theo dõi. Tool nối box qua các khung bằng dự đoán vận tốc không đổi và ghép Hungarian theo khoảng cách, để OmniRe và Street GS dựng được xe và người.

Bảng dưới là kết quả nối box của ba chuỗi mini:

| Chuỗi | Box nhãn | Vật sau khi nối | Xe / xe máy, xe đạp / người | Độ dài trung vị |
|---|---|---|---|---|
| COMPLEX CITY | 32.818 | 451 | 172 / 240 / 39 | 56 khung |
| COMPLEX URBAN | 21.951 | 329 | 91 / 219 / 19 | 54 khung |
| RESIDENTIAL AREA | 19.992 | 203 | 72 / 88 / 43 | 107 khung |

Trên COMPLEX CITY, ID giữ đúng vật khi vẽ lên ảnh qua nhiều khung; chỉ 3 trên 32.347 bước nối có tốc độ trên 25 m/s, nghi là đổi ID giữa hai xe máy sát nhau. Nhóm chưa dựng cảnh nào trên PHENIKAA, nên chưa kết luận được bộ này có thay được KITTI-360 không.

### 4.6 Tool drive2sim và Studio

Ngoài phần benchmark, tool có thêm các tính năng phục vụ cả nhóm và người ngoài nhóm dùng thử:

- **Mask thân xe sửa được trong Studio**, và mỗi run lưu lại đúng mask đã dùng, để chạy lại cho cùng kết quả.
- **Tải về và đẩy lên Drive:** trang kết quả của run có mục tải `.ply`, gói cảnh cho CARLA, checkpoint và video, và nút đẩy thẳng các file đó lên Google Drive.
- **Mở Studio qua mạng riêng:** cả nhóm mở cùng một Studio trên máy lab qua Tailscale, không cần chuyển cổng SSH.
- **Bộ cài một lệnh:** bản phát hành v0.4.0 có gói cài cho Linux, macOS và Windows, và một lệnh `npx` cho máy chủ không màn hình. Bộ cài đã chạy thật trên Ubuntu và Windows 10; macOS chưa thử.

## 5. Kết quả thực nghiệm

Tuần này có sáu nhóm thực nghiệm. Ba nhóm đầu là hai đợt đầu của benchmark trên GPU thuê, dùng tool ở mục 4.1: track A trên Waymo (mục 5.1), track A với fisheye trên KITTI-360 (mục 5.2) và track B (mục 5.3). Nhóm thứ tư là Instant NuRec cho track C (mục 5.4), nhóm thứ năm là chạy cảnh trong CARLA (mục 5.5), và nhóm cuối là BezierGS (mục 5.6).

Các run benchmark chạy trên một máy vast.ai với một RTX 4090, mỗi lúc một run, nên thời gian train là thời gian thật. Ở đợt 1, máy có hai GPU nhưng container bị giới hạn CPU, nên hai run song song làm nhau chậm đi khoảng bốn lần; thời gian train của đợt 1 vì vậy không dùng để so. Mọi run chạy một lần với một seed, nên chênh dưới 0,3 dB chưa đủ để kết luận.

### 5.1 Track A trên Waymo: PVG thắng ô A-L, bỏ LiDAR chỉ mất 0,77 dB

PVG đạt 29,79 dB trên ô A-L, hơn DeformableGS 2,85 dB, và khi bỏ LiDAR (ô A-0) vẫn đạt 29,02 dB. Thiết lập: Waymo segment `10455472356147194054_1560_000_1580_000`, khung 0–149, 5 camera ở nửa độ phân giải, cứ 8 khung lấy 1 khung làm test, 30.000 bước, renderer 3DGS, codebase drive2sim. Run OmniRe của ô A-LB trên cùng cảnh đã chạy ở đợt 1 nhưng điểm của nó chưa ghi lại trong tài liệu của đợt.

| Ô | Method | LiDAR | PSNR | SSIM | LPIPS | Train | VRAM |
|---|---|---|---|---|---|---|---|
| A-L | PVG | có | 29,79 | 0,911 | 0,126 | chạy chồng, không so được | chưa ghi lại |
| A-L | DeformableGS | có | 26,94 | chưa ghi lại | chưa ghi lại | chạy chồng, không so được | chưa ghi lại |
| A-0 | PVG | không | 29,02 | 0,909 | 0,131 | 1172 s | 2,4 GB |

Từ bảng trên, nhóm rút ra các nhận xét sau:

- **PVG là method thắng ô A-L trên Waymo:** chênh 2,85 dB, lớn hơn nhiều ngưỡng ngang nhau 0,3 dB.
- **LiDAR chỉ đóng góp ít trên cảnh này:** bỏ LiDAR làm PVG mất 0,77 dB PSNR và 0,005 LPIPS. Cảnh Waymo có 5 camera chồng nhau một phần, nên hình học vẫn dựng được từ ảnh. Kết quả này mới trên một cảnh.

### 5.2 Track A với fisheye trên KITTI-360: 3DGEER hơn trên pinhole, 3DGUT hơn trên fisheye

Sau khi sửa lỗi, OmniRe + 3DGEER đạt 22,61 dB, kém OmniRe + 3DGUT (23,17 dB) vì kém trên camera fisheye, nhưng ngang hoặc hơn trên camera pinhole. Thiết lập: KITTI-360 chuỗi 0003, 200 khung (khoảng 124 m), train `image_00` (pinhole) và hai fisheye `image_02`, `image_03`; `image_01` chỉ dùng để đo; cứ 8 khung lấy 1 khung làm test; 30.000 bước; FastGS; vùng che fisheye 88°; RTX 4090.

Trước khi so, nhóm phải sửa một lỗi của 3DGEER: với camera pinhole có điểm chính lệch khỏi tâm ảnh như KITTI-360, 3DGEER không vẽ dải khoảng 25 hàng trên cùng và 18 cột bên phải. Đây là lý do 3DGEER kém trên pinhole ở tuần 03, chứ không phải do phép chiếu hay do gộp camera. Sau khi sửa, hai dải đó có nội dung như phần còn lại của ảnh.

*Ghi chú: hai run chỉ khác renderer; R2 đo trên `image_01`, camera không đưa vào train; R3 là PSNR của file `.ply` trên vùng nền tĩnh, trong ngoặc là chênh với ảnh render gốc.*

| | OmniRe + 3DGUT | OmniRe + 3DGEER |
|---|---|---|
| PSNR / SSIM / LPIPS tổng | **23,17** / 0,792 / 0,191 | 22,61 / 0,793 / **0,165** |
| `image_00` (pinhole) | 25,04 / 0,845 / 0,157 | **25,37** / 0,863 / **0,113** |
| `image_02` (fisheye) | **23,51** / 0,786 / 0,175 | 21,73 / 0,766 / 0,179 |
| `image_03` (fisheye) | 20,96 / 0,745 / 0,241 | 20,72 / 0,749 / 0,202 |
| R2: `image_01` (pinhole, chỉ đo) | 23,77 / 0,823 / 0,167 | 23,65 / 0,838 / 0,128 |
| R3: `.ply` tổng | 18,90 (4,24) | 18,95 (4,21) |
| Số Gaussian | 284 nghìn | 256 nghìn |
| Train / VRAM | 1851 s (đợt 1, chạy chồng) / 3,0 GB | 1639 s / 3,3 GB |

Nhóm cũng chạy PVG + 3DGEER cho ô A-L trên cùng split (không tối ưu pose camera). Run này chỉ đạt 19,24 dB, SSIM 0,703, LPIPS 0,303, kém OmniRe + 3DGEER 3,4 dB, dùng 2,73 triệu Gaussian (gấp 10 lần), 6,9 GB VRAM và 4250 s. PSNR train in trong log chỉ 8–9 dB ở nhiều bước.

Từ bảng trên, nhóm rút ra các nhận xét sau:

- **Trên pinhole, 3DGEER ngang hoặc hơn 3DGUT:** `image_00` hơn 0,33 dB, `image_01` kém 0,12 dB (trong ngưỡng ngang nhau). LPIPS tốt hơn 0,03–0,04 ở cả hai camera, tức 3DGEER giữ chi tiết tốt hơn mà PSNR chưa thể hiện hết.
- **Trên fisheye, 3DGUT tốt hơn ở `image_02` 1,78 dB** (đợt 1 trước khi sửa cũng kém 1,6 dB); ở `image_03` chênh 0,24 dB, trong ngưỡng ngang nhau. Vì hai camera fisheye chiếm nửa số ảnh test nên PSNR tổng của 3DGEER thấp hơn.
- **File `.ply` vẫn kém ảnh render gốc khoảng 4,2 dB** ở cả hai renderer; riêng nhóm camera pinhole chênh 6,9–8,3 dB, chưa rõ vì sao (mục 8).
- **PVG + 3DGEER chưa dùng được cho so sánh:** run chạy xong không lỗi nhưng kết quả bất thường. Nhóm chưa tìm nguyên nhân; nghi vấn là cách PVG chia thời gian cho nền tĩnh, việc tắt tối ưu pose camera, hoặc tương tác của PVG với 3DGEER trên fisheye.

### 5.3 Track B: MCGS-SLAM chạy hết 1,29 km nhưng quỹ đạo lệch 21 m

MCGS-SLAM chạy hết đoạn KITTI-360 dài 864 khung (1.289 m) nhưng chỉ đạt 10,25 dB, SSIM 0,388, LPIPS 0,638, với sai số quỹ đạo ATE 21,10 m. Thiết lập: KITTI-360 chuỗi 0003, khung gốc 167–1030, 2 camera pinhole, cứ 8 khung lấy 1 khung làm test, RTX 4090, 1539 s.

Để chạy hết, nhóm phải sửa ba lỗi của MCGS-SLAM trên chuỗi dài:

| Lỗi | Nguyên nhân | Cách sửa |
|---|---|---|
| Lỗi khi chạy với đúng 2 camera | Nhánh nhiều camera của MCGS-SLAM không chạy với 2 thư mục ảnh | Đưa 3 thư mục ảnh, camera thứ hai lặp lại |
| Chỉ số vượt giới hạn ở bước tinh chỉnh toàn cục | Bộ đệm mặc định 200 khung, trong khi chuỗi có 757 keyframe | Đặt bộ đệm bằng số khung cộng 1 |
| Lỗi khi khớp Gaussian với khung | Mốc thời gian của camera thứ hai là mốc của camera đầu cộng 500, nên trùng nhau ở chuỗi dài hơn 500 khung | Đổi khoảng cách mốc thành 100.000 |

Từ kết quả trên, nhóm rút ra các nhận xét sau:

- **Kết quả là số thật của cấu hình này, không phải lỗi script:** ảnh render mờ nhoè dọc theo hướng đi, đúng với việc bản đồ dựng trên pose bị trôi. PSNR từng khung chỉ 9–13 dB.
- **MCGS-SLAM chưa dùng được cho track B trên KITTI-360:** quỹ đạo trôi 21 m trên 1,29 km. Nhóm chưa tìm nguyên nhân; nghi vấn là không có loop closure, bước lấy khung, hoặc cách đặt camera thứ ba lặp lại. Phương án còn lại cho track B là chia cảnh thành 6 chunk rồi dựng bằng drivestudio (đợt 3).

### 5.4 Track C: Instant NuRec chấm theo cách chung, và tối ưu tiếp

Chấm theo cách chung, Instant NuRec chỉ đạt 9,3–10,2 dB; tối ưu tiếp 2–7 phút trên một GPU nâng lên 13,5–16,0 dB. Thiết lập: ba cảnh KITTI-360 (chuỗi 0006 dài 782 khung, chuỗi 0010 dài 170 khung, chuỗi 0005 dài 120 khung), cứ 8 khung lấy 1 khung làm test, NuRec mặc định khoảng 1 triệu Gaussian mỗi lượt dựng, tối ưu tiếp 30.000 bước không đổi số Gaussian, GPU RTX 6000 Ada 48 GB của máy lab, codebase drive2sim.

*Ghi chú: PSNR theo cách chấm mới; "Phủ" là tỉ lệ pixel hợp lệ mà `.ply` vẽ tới; cột cuối là thời gian tối ưu tiếp.*

| Cảnh, camera | Cấu hình | PSNR | SSIM | LPIPS | PSNR ngoài trời | Phủ | Tối ưu tiếp |
|---|---|---|---|---|---|---|---|
| 0006, 2 pinhole + 2 fisheye | NuRec | 9,27 | 0,348 | 0,828 | 11,18 | 52% | |
| 0006, 2 pinhole + 2 fisheye | NuRec + tối ưu tiếp | **13,46** | 0,502 | 0,694 | 13,79 | 90% | 422 s |
| 0006, 2 pinhole + 2 fisheye | NuRec không giới hạn (153,6 triệu) + tối ưu tiếp trên 2 GPU | 11,74 | 0,413 | 0,672 | 12,21 | 97% | 7578 s mỗi GPU |
| 0010, 2 pinhole + 2 fisheye | NuRec | 9,96 | 0,374 | 0,763 | 12,06 | 35% | |
| 0010, 2 pinhole + 2 fisheye | NuRec + tối ưu tiếp | **15,14** | 0,573 | 0,577 | 15,35 | 87% | 161 s |
| 0005, 2 pinhole | NuRec | 10,17 | 0,324 | 0,751 | 13,62 | 54% | |
| 0005, 2 pinhole | NuRec không giới hạn (9,26 triệu) | 10,50 | 0,322 | 0,671 | 13,93 | 80% | |
| 0005, 2 pinhole | NuRec + tối ưu tiếp | **16,04** | 0,503 | 0,523 | 16,30 | 77% | 126 s |
| 0005, 2 pinhole | PVG (dựng từng cảnh), cùng split | 13,80 | 0,354 | 0,729 | 15,30 | | |

Trên cảnh 0006, sau khi tối ưu tiếp, PSNR vùng vật động là 15,02 dB, vùng người 15,74 dB và vùng xe 15,06 dB. Trên chuỗi 0005 có box (bản ghép metadata ROSA), NuRec đạt 10,32 dB, còn Street GS đạt 19,28 dB; lưu ý Street GS và PVG được chấm ở nửa độ phân giải (704×188), còn NuRec ở đủ độ phân giải, nên hai method dựng từng cảnh được lợi một chút.

Từ bảng trên, nhóm rút ra các nhận xét sau:

- **Con số khoảng 16 dB của tuần 03 không so được với số tuần này:** cách chấm cũ chỉ tính vùng `.ply` phủ. Với cách chấm mới, NuRec chỉ phủ 35–54% pixel hợp lệ, phần còn lại (chủ yếu trời và vùng xa) bị tính là sai, nên PSNR giảm 3,4–4,9 dB so với cách cũ trên cùng run.
- **Tối ưu tiếp là bước nên có:** +4,2 dB trên 0006, +5,2 dB trên 0010 và +5,9 dB trên 0005, với thời gian 2–7 phút. Độ phủ tăng lên 77–90%, và LPIPS giảm rõ (0,83 xuống 0,69 trên 0006). Trên 0005, NuRec + tối ưu tiếp hơn PVG cùng split 2,24 dB.
- **Nhiều Gaussian hơn không tốt hơn:** giữ mọi Gaussian (153,6 triệu) làm PSNR train cao hơn (19,24 so với 18,40 dB) nhưng PSNR test thấp hơn 1,7 dB, tức mô hình học thuộc khung train. Không tối ưu tiếp thì giữ mọi Gaussian chỉ thêm 0,33 dB (0005).
- **Luật densify MCMC khi tối ưu tiếp làm kết quả kém đi:** trên 0006, PSNR train giảm từ 12,2 xuống 11,4 dB sau 15.000 bước, nên nhóm không dùng nó.
- **NuRec vẫn kém method dựng từng cảnh có box:** sau khi tối ưu tiếp, NuRec (16,04 dB) vẫn thấp hơn Street GS trên cùng chuỗi 0005 (19,28 dB) khoảng 3 dB, dù hai run dùng split khác nhau nên con số chỉ để tham khảo. Chi phí tối ưu tiếp cũng làm NuRec không còn "tức thì" hoàn toàn.

Ba trong bốn câu hỏi của tuần 03 về NuRec (mục 8 tuần 03) đã có câu trả lời:

1. **Ảnh đo có phải ảnh NuRec đã nhận làm đầu vào không?** Có, với bước dựng tức thì: NuRec dựng từ mọi khung của đoạn, kể cả khung test. Bước tối ưu tiếp thì bỏ khung test. Vì vậy điểm của track C chưa so trực tiếp được với track A; tuần sau nhóm sẽ bỏ khung test khỏi đầu vào của NuRec (mục 7).
2. **Vì sao ảnh đo không ghép trời?** `.ply` của NuRec không chứa trời. Cách chấm mới tính cả vùng trời, và báo thêm PSNR ngoài trời để thấy phần chênh do trời: 1,9–3,5 dB trước khi tối ưu tiếp, còn 0,2–0,3 dB sau khi tối ưu tiếp.
3. **CARLA là phát lại quỹ đạo hay CARLA điều khiển xe?** Trong các run của tuần này, xe do vật lý của CARLA điều khiển, bám theo quỹ đạo gốc, hoặc do người lái tay (mục 5.5). Xe và người khác chưa được vẽ vào ảnh Gaussian nên chưa có che khuất theo độ sâu.
4. **Vì sao 150 khung kém hơn 40 khung?** Chưa trả lời (mục 8).

### 5.5 Cảnh NuRec chạy trong CARLA

Cảnh NuRec đã chạy trong CARLA hết quỹ đạo của cảnh 0006, với xe do vật lý của CARLA lái và ảnh render cho cả 4 camera. Thiết lập: CARLA 1.0, server render Gaussian từ `.ply` đã tối ưu tiếp ở mục 5.4, độ phân giải ảnh gốc, máy lab RTX 6000 Ada.

| Lượt chạy | `.ply` | Thời lượng | Số khung | Thời gian chạy |
|---|---|---|---|---|
| Thử ngắn, nửa độ phân giải | NuRec chưa tối ưu tiếp | 20 s | 599 | 113 s |
| Hết quỹ đạo, đủ độ phân giải | NuRec + tối ưu tiếp | hết quỹ đạo | 11.615 | 2523 s |

Vật thể lấy từ box 3D của cảnh 0006 gồm 348 vật: 290 xe (21 xe đang chạy), 43 người (21 người đang đi) và 15 xe đạp. Phép đổi hệ toạ độ từ KITTI-360 sang CARLA lệch dưới 1 mm. Từ các lượt chạy trên, nhóm rút ra các nhận xét sau:

- **Vòng mô phỏng chạy ổn định:** CARLA và server render tự tắt khi hết quỹ đạo, không lỗi qua hơn 11 nghìn khung.
- **Vật từ box có vật lý nhưng chưa có trong ảnh:** CARLA biết vị trí và va chạm của các xe, người này, nhưng ảnh Gaussian vẫn là ảnh của cảnh tĩnh, và người chưa có dáng (chưa dùng SMPL). Vẽ vật của CARLA vào ảnh theo độ sâu là việc của tuần sau.
- **Cảnh nhiều Gaussian render chậm:** cảnh 153,6 triệu Gaussian chỉ render được khoảng 6 khung mỗi giây, không đủ cho lái tay mượt. Nhóm chưa đo tốc độ của cảnh khoảng 1 triệu Gaussian theo cùng cách.

### 5.6 BezierGS trong tool: ngang Street GS, kém bản gốc 2,2 dB

Bản BezierGS trong tool đạt 27,2–27,8 dB trên Waymo 017, ngang Street GS cùng quy trình (27,37 dB) nhưng kém bản gốc (29,91 dB). Thiết lập: Waymo 017 khung 61–109, 3 camera phía trước, cứ 4 khung lấy 1 khung làm test (36 ảnh), 30.000 bước, Kaggle T4.

| Cấu hình | PSNR / SSIM / LPIPS | Gaussian | Train |
|---|---|---|---|
| BezierGS, cấu hình đầu | 27,72 / 0,870 / 0,117 | 3,92 triệu | 286 phút |
| BezierGS, LR vị trí quy đổi theo mét, nền khởi tạo như bản gốc | 27,76 / 0,871 / 0,121 | 4,35 triệu | 295 phút |
| BezierGS + FastGS | 27,69 / 0,865 / 0,142 | 0,57 triệu | 162 phút |
| BezierGS + FastGS, pose camera riêng từng camera | 27,16 / 0,859 / 0,148 | 0,57 triệu | 164 phút |
| Street GS + FastGS, cùng quy trình | 27,37 / 0,862 / 0,128 | 0,74 triệu | 113 phút |
| BezierGS bản gốc | 29,91 / 0,894 / 0,082 | 1,87 triệu | 169,5 phút |

Từ bảng trên, nhóm rút ra các nhận xét sau:

- **Khoảng cách với bản gốc nằm ở phần chung của framework, không ở code BezierGS:** Street GS cùng quy trình cũng chỉ đạt 27,4 dB. Sáu thay đổi hyperparameter và pose đều không đổi PSNR quá 0,5 dB. Nghi vấn còn lại là dữ liệu chuyển đổi, rasterizer (gsplat so với bản rasterizer của BezierGS) và lịch độ phân giải đầu train của DriveStudio.
- **BezierGS dựng vật động tốt hơn Street GS:** vùng vật động hơn 1,5 dB (xe hơn 1,6 dB), nhưng LPIPS kém hơn 0,02 và train chậm hơn khoảng 50%.
- **FastGS dùng được với BezierGS:** giữ PSNR với ít hơn 7 lần Gaussian, gần một nửa thời gian train, VRAM 5,4 GB thay vì 14,1 GB.

## 6. Phát hiện và quyết định

Mục này gồm hai phần. Phần đầu gom các nhận xét ở mục 5 thành cấu hình nên dùng cho từng trường hợp. Phần sau là các quyết định khác cho benchmark và tool.

**Cấu hình khuyến nghị theo trường hợp.** Các khuyến nghị dưới đây bổ sung cho bảng cấu hình của tuần 03 (mục 6 tuần 03), không thay thế nó.

*Ghi chú: mỗi dòng là một trường hợp sử dụng; cột "Đánh đổi" ghi cái giá phải trả so với cấu hình khác. Mỗi kết luận mới dựa trên một cảnh và một seed.*

| Trường hợp | Cấu hình khuyến nghị | Vì sao | Đánh đổi | Nguồn |
|---|---|---|---|---|
| Camera pinhole, có LiDAR, không có box (ô A-L) | PVG + 3DGS | 29,79 dB trên Waymo, hơn DeformableGS 2,85 dB | Xe động dựng theo thời gian, không tách được từng xe để chỉnh sửa | Mục 5.1 (Track A trên Waymo) |
| Camera pinhole, không LiDAR, không box (ô A-0) | PVG + 3DGS, không LiDAR | Chỉ mất 0,77 dB so với có LiDAR | Cần LiDAR nếu muốn đo độ sâu (R4) | Mục 5.1 (Track A trên Waymo) |
| Gộp pinhole và fisheye, ưu tiên camera pinhole phía trước | OmniRe + 3DGEER + FastGS | Hơn 3DGUT 0,33 dB và LPIPS tốt hơn 0,03–0,04 trên pinhole | Kém 3DGUT 1,78 dB trên một camera fisheye | Mục 5.2 (Track A với fisheye) |
| Gộp pinhole và fisheye, ưu tiên ảnh fisheye | OmniRe + 3DGUT + FastGS | PSNR tổng cao hơn 0,56 dB nhờ ảnh fisheye | LPIPS kém hơn trên pinhole | Mục 5.2 (Track A với fisheye) |
| Dựng tức thì (feed-forward) để đưa vào CARLA | Instant NuRec + tối ưu tiếp, giữ số Gaussian (khoảng 1 triệu) | +4,2 đến +5,9 dB sau 2–7 phút; đã chạy hết quỹ đạo trong CARLA | Không còn hoàn toàn "tức thì"; vẫn thấp hơn Street GS khoảng 3 dB (khác split) | Mục 5.4 (Track C), 5.5 (CARLA) |
| Không nên dùng | NuRec không giới hạn Gaussian; MCMC khi tối ưu tiếp NuRec; PVG + 3DGEER; MCGS-SLAM cho đoạn dài trên KITTI-360 | Học thuộc khung train (−1,7 dB); PSNR train giảm; 19,24 dB bất thường; quỹ đạo lệch 21 m | | Mục 5.2, 5.3, 5.4 |

**Các quyết định khác.** Từ mục 4 và mục 5, nhóm chốt thêm các quyết định sau.

*Ghi chú: các quyết định chốt trong tuần, mỗi quyết định kèm lý do và nguồn (mục trong báo cáo, paper hoặc tài liệu).*

| Quyết định | Lý do / bằng chứng | Nguồn |
|---|---|---|
| Xếp hạng camera pinhole của track A trên Waymo (W1), không trên KITTI-360 | Ở KITTI-360, phần pinhole chỉ train một camera vì camera thứ hai giữ để đo R2; Waymo train được cả 5 camera | Mục 4.1 (Tool benchmark) |
| PVG là method thắng ô A-L, dùng cho ô A-0 và các bước sau | Hơn DeformableGS 2,85 dB | Mục 5.1 (Track A trên Waymo) |
| Đợt 3 dùng OmniRe + 3DGEER + FastGS cho cảnh A3 | A3 chỉ train camera pinhole `image_00`, nơi 3DGEER ngang hoặc hơn 3DGUT sau khi sửa lỗi | Mục 5.2 (Track A với fisheye) |
| R3 dùng PSNR tuyệt đối của `.ply` trên nền tĩnh; không áp dụng cho PVG và DeformableGS | `.ply` của hai method này không chứa phần biến đổi theo thời gian | Mục 4.1 (Tool benchmark) |
| Chấm NuRec bằng cùng cách với các method khác, tính cả chỗ `.ply` bỏ trống | Cách cũ chỉ tính vùng `.ply` phủ, làm điểm cao hơn thực tế 3,4–4,9 dB | Mục 5.4 (Track C) |
| Run NuRec mặc định có bước tối ưu tiếp, giữ số Gaussian | +4,2 đến +5,9 dB sau vài phút; không giới hạn Gaussian thì kém hơn | Mục 5.4 (Track C) |
| Chạy benchmark trên máy thuê một GPU, mỗi lúc một run | Hai run song song bị giới hạn CPU của container, chậm khoảng bốn lần và làm sai thời gian train (R8) | Mục 5 (Kết quả thực nghiệm) |
| Dùng BezierGS khi cần dựng vật động bằng quỹ đạo, không dùng để báo số "như bản gốc" | Ngang Street GS, vùng vật động tốt hơn 1,5 dB, kém bản gốc 2,2 dB do phần chung của framework | Mục 5.6 (BezierGS); [BezierGS](https://github.com/fudan-zvg/BezierGS) |
| XSIM chạy trong môi trường riêng, dùng chung đầu vào và cách chấm, đánh dấu thử nghiệm | Thư viện của XSIM xung đột với môi trường chính; chưa có run train để xác nhận | Mục 4.4 (Method mới) |

## 7. Kế hoạch tuần sau

Kế hoạch tuần sau đi tiếp từ các kết quả ở mục 5: hoàn thành đợt 3 của benchmark, tìm nguyên nhân của ba kết quả bất thường trước khi đưa chúng vào bảng xếp hạng, và làm cho track C so được trực tiếp với track A. Song song, nhóm dựng cảnh PHENIKAA đầu tiên, chạy XSIM lần đầu và vẽ vật của CARLA vào ảnh.

{{ke-hoach}}

Đợt 3 cần khoảng 6 GPU-giờ trên RTX 4090 thuê (khoảng 3,5 USD). Đợt 2 dùng khoảng 6,5 giờ thuê máy và 4,1 USD, nhiều hơn ước lượng 3–4 USD vì phải chạy lại MCGS-SLAM và các run chẩn đoán lỗi.

## 8. Hạn chế, rủi ro và câu hỏi còn mở

Phần này gồm các giới hạn của kết quả tuần này, các rủi ro cho kế hoạch, và các câu hỏi cần nhóm hoặc mentor trả lời.

1. **Một seed, một cảnh:** mọi run chạy một lần. Các kết luận ở mục 6 dựa trên một cảnh cho mỗi trường hợp, nên chênh dưới 0,3 dB chưa có ý nghĩa.
2. **Ba kết quả bất thường chưa giải thích:** PVG + 3DGEER chỉ 19,24 dB, MCGS-SLAM lệch quỹ đạo 21 m, và file `.ply` của nhóm camera pinhole kém ảnh render gốc 7–8 dB. Nếu không tìm được nguyên nhân, ô A-L với fisheye và track B có thể không có kết quả dùng được trong tuần sau.
3. **Track C chưa công bằng với track A:** bước dựng tức thì của NuRec nhận cả khung test làm đầu vào, và Street GS, PVG được chấm ở nửa độ phân giải còn NuRec ở đủ độ phân giải.
4. **PHENIKAA và XSIM chưa có run nào:** phần nạp dữ liệu và tích hợp đã kiểm trên CPU và bằng chiếu LiDAR, nhưng chưa có kết quả dựng cảnh. Box của PHENIKAA được nối ID bằng thuật toán của nhóm, nên có thể đổi ID giữa hai xe máy sát nhau.
5. **CARLA còn ba giới hạn:** bản đồ dựng theo quỹ đạo chứ không theo mặt đường thật; vật của CARLA chưa có trong ảnh; LiDAR chưa được render cho CARLA.
6. **Chi phí GPU thuê:** credit vast.ai còn khoảng 0,6 USD, cần nạp thêm trước đợt 3. Chi phí của đợt 1 chưa ghi lại.
7. **Câu hỏi còn mở từ tuần 03:** vì sao NuRec dựng 150 khung lại kém hơn 40 khung, nhất là ở camera fisheye `image_03` (13,71 so với 16,19 dB)? Cần thành viên đã chạy thử nghiệm đó xác nhận.
8. **Câu hỏi cho mentor:** track C có nên giữ đúng định nghĩa "tức thì" (không tối ưu tiếp), hay chấp nhận vài phút tối ưu tiếp như một cấu hình riêng của track C?

## 9. Bảng tổng hợp công việc

{{bang-cong-viec}}


---

# Phần III — Báo cáo của teammate 2: benchmark

Nguồn: [benchmark_week04/README.md](benchmark_week04/README.md).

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

![OmniRe + FastGS trên W1](benchmark_week04/01_W1_A-LB_OmniRe-FastGS/render/gt_render_error.jpg)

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

![OmniRe + SMPL trên W1 cũ](benchmark_week04/21_W1old_A-LB_OmniRe-SMPL/render/gt_render_error.jpg)

*#1 cũ, OmniRe + SMPL: người đang đi được dựng rõ cả dáng và màu áo; lỗi chỉ còn ở viền người.*

![PVG trên W1 cũ](benchmark_week04/22_W1old_A-L_PVG/render/gt_render_error.jpg)

*#2 cũ, PVG: người đang đi thành bóng mờ trong suốt; người đứng yên (trái ảnh thứ hai) vẫn rõ.*

![DeformableGS trên W1 cũ](benchmark_week04/23_W1old_A-L_DeformableGS/render/gt_render_error.jpg)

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

![OmniRe 3DGEER trên A2](benchmark_week04/06_A2_A-LB_OmniRe-3DGEER/render/gt_render_error.jpg)

*#6 OmniRe 3DGEER. Hàng trên là hai camera pinhole, dưới là hai camera mắt cá; ba khối GT, render, lỗi.*

- OmniRe 3DGEER (#6) và 3DGUT (#5) ngang nhau theo Avg (0,0744 và 0,0748), R2 và R3 cũng ngang. #6 thắng vì train nhanh hơn, nhưng #5 chạy ở đợt 1 nên phép so thời gian này không chắc.
- Trên **pinhole**, 3DGEER hơn 0,33 dB và LPIPS tốt hơn 0,04. Trên **mắt cá**, 3DGEER kém 1,0 dB (21,23 so với 22,24). Nhóm chốt **3DGEER** cho các run sau, vì A3 và B2 chỉ có pinhole.
- PVG + 3DGEER (#7) kém OmniRe 3,4 dB, dùng 2,73 triệu Gaussian, PSNR lúc train chỉ 8–9 dB: có lỗi chưa tìm ra.

## 7. A3: đoạn có người đi bộ

![OmniRe trên A3](benchmark_week04/10_A3_A-LB_OmniRe-3DGEER/render/gt_render_error.jpg)

#10 đạt 27,45 dB, cao nhất của đợt, với vùng người 24,60 dB và R2 trên camera chưa thấy 25,70 dB sau chỉnh màu. OmniRe dựng người bằng SMPL.

## 8. Track B: quãng đường dài

### 8.1 #11: một run trên cả 864 khung

![#11 trên cảnh dài](benchmark_week04/11_B2_OmniRe-long-864/render/gt_render_error.jpg)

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
| ![](benchmark_week04/16_trial_two-chunks-320/render/chunk1_gt_render_error.jpg) | ![](benchmark_week04/16_trial_two-chunks-320/render/chunk2_gt_render_error.jpg) |

Đọc kết quả:
- Chunk cao hơn khối 0,71 dB, hơn ngưỡng hoà, và LPIPS tốt hơn rõ. Nhưng mỗi chunk train 30.000 bước trên 176 khung, tức mỗi ảnh được nhiều bước hơn khối khoảng 1,8 lần. Chưa tách được lợi ích của việc chia với lợi ích của số bước.
- Chunk 2 kém chunk 1 4,3 dB: chất lượng phụ thuộc đoạn đường nhiều hơn phụ thuộc việc chia.
- Chỗ nối không gây rơi chất lượng rõ.
- VRAM không khác nhau, nên lý do chia chunk ở cỡ cảnh này là chất lượng trên mỗi ảnh, không phải bộ nhớ.

### 8.3 #8: MCGS-SLAM trên W1

![MCGS-SLAM trên W1](benchmark_week04/08_W1_B_MCGS-SLAM/render/FRONT_1_gt_vs_render.jpg)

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
