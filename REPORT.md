# Báo cáo Day 19 · Active Learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), sử dụng chung cho baseline và tất cả các vòng active learning. Cấu hình huấn luyện được giữ cố định giữa các vòng gồm 50 epoch, `imgsz=640`, `freeze=23` nhằm đảm bảo tính nhất quán khi so sánh kết quả.

- **Số ảnh test và số box theo từng lớp:** Sử dụng 30 ảnh từ ba đoạn ghi R04, R05, R06 (10 ảnh mỗi đoạn), gồm 90 box `car`, 6 box `truck`, 12 box `pedestrian`, tổng cộng 108 box. Có một ảnh không chứa đối tượng được gán nhãn là `d19_267`. Phân bố theo đoạn ghi: R04 có 48 car, 3 truck, 3 pedestrian; R05 có 28 car, 3 truck, 9 pedestrian; R06 có 14 car, không có truck và pedestrian. Bộ test được cố định tại commit "Chot bo test", với SHA-256 `8e692b7fc186ec0811d163a8178c2657c289f16cae8b65aae353d232804f7c5c` trong `labels/test.sha256`, trước khi đánh giá bất kỳ model nào.

- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng `al.py init --seed 42` và giữ nguyên danh sách ảnh được hệ thống đề xuất. Bộ ảnh phân bố trên 7 đoạn ghi thuộc pool, gồm R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh và R10 có 2 ảnh. Các ảnh trong cùng đoạn ghi cách nhau ít nhất 3 giây. Tôi giữ nguyên danh sách để đảm bảo tính khách quan, tránh lựa chọn ảnh theo cảm tính và hạn chế việc các ảnh quá giống nhau xuất hiện liên tiếp. Cách lựa chọn này cũng giúp tạo baseline active learning có khả năng tái lập khi chạy lại cùng seed.

- **Quy ước tôi tự thêm khi gán nhãn:**
  - Xe công trình chở cọc giao thông, có bảng mũi tên dựng phía sau → `truck`. Box ôm thân xe và đồ chở trên thùng, không tính bảng mũi tên (ID ảnh: `d19_137`).
  - Rơ-moóc khung lưới nhìn từ phía sau, không thấy xe kéo → không gán nhãn (ID ảnh: `d19_007`, `d19_047`; hai khung hình cùng đoạn R07, áp dụng nhất quán ở cả hai).
  - Xe bị cắt ở mép ảnh, chỉ còn dải hẹp nhưng vẫn nhận ra là xe → giữ box `car` (ID ảnh: `d19_062`, `d19_207` ở vòng 2).

## 2. Kết quả từng phase

AP50 đo chất lượng phát hiện của từng lớp tại ngưỡng IoU 0,50. mAP50 là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model    | Ảnh train | mAP50 | Precision | Recall |    F1 | AP50 car | AP50 truck | AP50 pedestrian |
| -------- | --------: | ----: | --------: | -----: | ----: | -------: | ---------: | --------------: |
| baseline |         0 | 0.634 |     0.806 |  0.731 | 0.767 |    0.821 |      0.379 |           0.701 |
| round0   |        20 | 0.760 |     0.856 |  0.769 | 0.810 |    0.883 |      0.619 |           0.777 |
| round1   |        35 | 0.782 |     0.881 |  0.824 | 0.852 |    0.889 |      0.659 |           0.798 |
| round2   |        50 | 0.782 |     0.840 |  0.824 | 0.832 |    0.892 |      0.604 |           0.849 |

**Số TP / FP / FN theo từng lớp tại confidence 0,25:**

| Model    | car          | truck      | pedestrian |
| -------- | ------------ | ---------- | ---------- |
| baseline | 68 / 7 / 22  | 5 / 10 / 1 | 6 / 2 / 6  |
| round0   | 73 / 6 / 17  | 4 / 8 / 2  | 6 / 0 / 6  |
| round1   | 79 / 7 / 11  | 4 / 4 / 2  | 6 / 1 / 6  |
| round2   | 77 / 14 / 13 | 5 / 3 / 1  | 7 / 0 / 5  |

## 3. Từng vòng active learning

| Vòng   | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân                                                                               |
| ------ | ---------------------------------: | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| round1 |                            15 / 15 | 62 / 2 / 0 / 8 / 2                        | `d19_191` (điểm 0,958), `d19_190` (pre-label đặt cả `car` và `truck` lên cùng một xe SUV, IoU 0,96; tôi giữ `car`, xóa `truck`). |
| round2 |                            15 / 15 | 44 / 2 / 0 / 3 / 3                        | `d19_230` (điểm 0,818), `d19_207` (0,815, xe bị cắt ở mép trái).                                                                 |

**Phân tích lý do model phân vân:**

- **Round1:** Model còn gặp khó khăn trong việc phân biệt các đối tượng có đặc điểm hình ảnh gần nhau. Trường hợp `d19_190` cho thấy dự đoán có sự chồng lấn giữa hai lớp `car` và `truck` trên cùng một xe SUV (IoU 0,96). Tôi giữ nhãn `car` và xóa nhãn `truck` để tránh trùng lặp và sai lệch phân loại.

  Với `d19_191` (điểm lựa chọn 0,958), ảnh có 4 box được gán nhãn, gồm 3 `car` và 1 `truck`. Các phương tiện đều nằm ở khoảng cách xa, kích thước nhỏ, chiều cao box chỉ khoảng 19–28 pixel. Đặc biệt, giữa ảnh xuất hiện một rơ-moóc khung lưới tương tự các trường hợp `d19_007` và `d19_047`, nhưng theo quy ước gán nhãn của tôi, đối tượng này không được gán nhãn khi không nhìn thấy xe kéo. Sự kết hợp giữa phương tiện nhỏ, ít đặc trưng hình ảnh và một đối tượng có hình dạng tương tự phương tiện nhưng không thuộc đối tượng được gán nhãn khiến ảnh trở thành trường hợp đáng chú ý để kiểm tra và đánh giá dự đoán của model.

- **Round2:** `d19_230` có điểm lựa chọn 0,818, cho thấy đây là một trường hợp cần được kiểm tra thêm theo tiêu chí lựa chọn của thuật toán. Với `d19_207`, xe bị cắt ở mép trái khiến hình dạng đối tượng không đầy đủ, có thể làm model khó xác định chính xác phạm vi box và đặc trưng nhận diện. Tôi vẫn giữ nhãn `car` khi đối tượng còn đủ dấu hiệu nhận biết.

Cả hai vòng đều hoàn thành việc duyệt toàn bộ 15/15 ảnh được chọn. Số box giữ, chỉnh, đổi lớp, thêm và xóa là số thao tác xử lý nhãn, không phải tổng số box cuối cùng của mỗi vòng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**

  Model baseline sử dụng weight `yolo26n.pt` pretrained trên COCO, chưa được huấn luyện bổ sung bằng dữ liệu của dự án, đạt mAP50 = 0.634.

  Sau round0, với 20 ảnh được lựa chọn bằng seed cố định (`seed=42`), mAP50 tăng lên 0.760, tương đương +0.126 so với baseline. Precision tăng từ 0.806 lên 0.856, Recall từ 0.731 lên 0.769, F1 từ 0.767 lên 0.810. Đây là mức cải thiện đến từ fine-tuning trên dữ liệu ban đầu của dự án, chưa thể xem là đóng góp của chiến lược active learning vì 20 ảnh này không được chọn dựa trên độ bất định của model.

  Sau round1, model dùng tổng cộng 35 ảnh train và đạt mAP50 = 0.782, tăng thêm 0.022 so với round0. Đây cũng là phase có F1 cao nhất (0.852). Đây là mức cải thiện quan sát được sau vòng chọn ảnh dựa trên model và bổ sung nhãn.

  Sau round2, với tổng cộng 50 ảnh train, mAP50 vẫn giữ ở 0.782, không tăng thêm so với round1. Kết quả theo từng lớp có thay đổi: AP50 của `car` tăng từ 0.889 lên 0.892, `pedestrian` tăng từ 0.798 lên 0.849, trong khi `truck` giảm từ 0.659 xuống 0.604. Precision cũng giảm từ 0.881 xuống 0.840, cho thấy số dự đoán nhầm tăng lên.

  Như vậy, cần phân biệt hai giai đoạn: fine-tuning ban đầu giúp mAP50 tăng 0.126 từ baseline lên round0; hai vòng active learning tiếp theo chỉ tạo mức tăng ròng 0.022 từ round0 lên round2. Mức tăng này chưa đủ để kết luận active learning mang lại cải thiện có ý nghĩa thống kê, đặc biệt khi bộ test chỉ có 30 ảnh. Kết quả round2 cũng cho thấy việc bổ sung dữ liệu không đảm bảo mọi lớp và mọi chỉ số đều được cải thiện. Cần mở rộng bộ test và thực hiện thêm thử nghiệm để đánh giá độ ổn định của phương pháp.

- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**

  Xét mức tăng AP50 từ baseline đến round2:
  - `car`: tăng từ 0.821 lên 0.892, tương đương +0.071.
  - `truck`: tăng từ 0.379 lên 0.604, tương đương +0.225.
  - `pedestrian`: tăng từ 0.701 lên 0.849, tương đương +0.148.

  Xét mức cải thiện tuyệt đối, `truck` là lớp tăng nhiều nhất. Tuy nhiên, đây vẫn là lớp có AP50 thấp nhất ở round2. Nguyên nhân có thể liên quan đến số lượng nhãn truck trong bộ test quá ít, chỉ có 6 box, khiến kết quả đánh giá nhạy với từng trường hợp phát hiện đúng hoặc sai. Ngoài ra, sự tương đồng về hình dạng giữa một số loại phương tiện có thể làm tăng nguy cơ nhầm lớp.

  `pedestrian` có mức cải thiện tốt, đạt AP50 = 0.849 ở round2. `car` có kết quả ổn định nhất, tăng dần qua cả ba phase và đạt AP50 = 0.892.

- **Lỗi theo ID ảnh:**
  Round2 còn 13 FN ở lớp `car`, 1 FN ở lớp `truck`, 5 FN ở lớp `pedestrian`, và 14 FP ở lớp `car`, 3 FP ở lớp `truck`, 0 FP ở lớp `pedestrian` (đối chiếu `results/round2/test_predictions.csv` với `labels/test.xml`, confidence ≥ 0,25, IoU 0,5).
  - Ví dụ bỏ sót (FN): `d19_035`, box `car` cao 16 px (đúng ngưỡng tối thiểu). Cùng kiểu còn có `d19_139` và `d19_280`, đều là `car` cao 16 px. Giả thuyết: đối tượng quá nhỏ, chỉ lệch 1–2 px là IoU rơi dưới 0,5, nên dự đoán gần đúng vẫn bị tính là bỏ sót.
  - Ví dụ nhận nhầm (FP): `d19_280`, model dự đoán `car` với confidence 0,84 trùng gần khít (IoU 0,91) box `truck` của nhãn test ở sát mép trái ảnh. Đây đồng thời là FN duy nhất của lớp `truck`. Giả thuyết: xe bị cắt ở biên ảnh, phần nhìn thấy không đủ đặc trưng để phân biệt `car` và `truck`.

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**

  Vòng 0 sử dụng 20 ảnh do tôi khởi tạo bằng seed cố định, có tổng cộng 47 box gồm 34 `car`, 7 `truck`, 6 `pedestrian` và 4 ảnh không có box. Đây là tập ảnh ban đầu được phân bố theo các đoạn ghi để tạo dữ liệu huấn luyện nền tảng.

  Round1 chọn 15 ảnh với 72 box gồm 62 `car`, 6 `truck`, 4 `pedestrian`. Round2 chọn 15 ảnh với 49 box gồm 46 `car`, không có `truck` và 3 `pedestrian`.

  Điểm khác biệt là vòng 0 được lựa chọn theo seed và phân bố dữ liệu, trong khi các vòng sau được lựa chọn dựa trên kết quả và tiêu chí đánh giá độ bất định của model. Vì vậy, ảnh được chọn ở các vòng sau tập trung vào những trường hợp model cần được kiểm tra và bổ sung nhãn hơn.

  Round1 có số box nhiều nhất, cho thấy các ảnh được chọn chứa nhiều đối tượng cần xử lý. Round2 có ít box hơn và không có truck, cho thấy dữ liệu được chọn ở vòng này chưa bổ sung trực tiếp thêm ví dụ cho lớp truck. Điều này có thể góp phần giải thích tại sao AP50 của truck giảm từ 0.659 xuống 0.604 sau round2.

  Nhìn chung, vòng 0 tạo tập dữ liệu nền tảng, còn round1 và round2 hướng đến việc tìm các trường hợp khó, giúp phát hiện lỗi dự đoán và cải thiện dữ liệu huấn luyện. Tuy nhiên, không thể khẳng định toàn bộ ảnh được chọn sau là khó hơn ảnh vòng 0 nếu chưa đối chiếu trực tiếp độ bất định và đặc điểm hình ảnh.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**

  Bộ test gồm 30 ảnh thuộc R04, R05 và R06, trong khi tập pool gồm R01, R02, R03, R07, R08, R09 và R10. Hai tập không sử dụng chung đoạn ghi, giúp hạn chế hiện tượng model ghi nhớ các khung hình gần nhau từ cùng một video và tạo ra kết quả đánh giá quá lạc quan.

  Tuy nhiên, số lượng ảnh test vẫn còn nhỏ và phân bố nhãn chưa cân bằng. Trong tổng số 108 box, `car` chiếm 90 box, `truck` chỉ có 6 box và `pedestrian` có 12 box. mAP50 là trung bình đều của ba lớp, nên AP50 của `truck` (6 box) có trọng số ngang với `car` (90 box): một box `truck` đúng hoặc sai có thể làm mAP50 thay đổi vài điểm phần trăm. Ngược lại, Precision, Recall và F1 được tính gộp trên mọi box nên chủ yếu phản ánh lớp `car`.

  Ngoài ra, ba đoạn ghi test chưa đại diện đầy đủ cho mọi điều kiện thực tế như góc camera, ánh sáng, mật độ phương tiện và mức độ che khuất. Do đó, kết quả hiện tại chỉ phản ánh hiệu quả trên bộ test đã cố định, chưa đủ cơ sở để khẳng định model có khả năng tổng quát hóa tốt trên mọi video giao thông.

  Một giới hạn khác cần lưu ý là khả năng bộ test chưa gán nhãn đầy đủ tất cả đối tượng thực tế. Trong kết quả round2, có ba dự đoán `car` với confidence tương đối cao nhưng không tìm thấy box ground truth tương ứng: `d19_145` (0.78), `d19_253` (0.76) và `d19_272` (0.55). Đây có thể là các trường hợp bộ test bỏ sót nhãn. Nếu kiểm tra hình ảnh xác nhận các dự đoán này là đối tượng hợp lệ, một số FP đang được tính theo ground truth hiện tại thực chất là đối tượng chưa được gán nhãn, nghĩa là Precision đo được có thể thấp hơn Precision thực tế. Tuy nhiên, tôi không tự ý thay đổi `labels/test.xml`; các trường hợp này được ghi nhận như nghi vấn về độ đầy đủ của ground truth và cần được kiểm tra độc lập.

  Tôi cần mở rộng bộ test với nhiều đoạn ghi độc lập hơn, đặc biệt bổ sung các trường hợp truck và pedestrian để đánh giá đáng tin cậy hơn theo từng lớp.

- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**

  Tôi dừng sau round2 vì đã hoàn thành hai vòng active learning, duyệt toàn bộ ảnh được chọn, cập nhật nhãn, huấn luyện model và nhập kết quả đánh giá vào báo cáo. Model cũng đã thực hiện lựa chọn ảnh cho round3 và lưu danh sách tại `selections/round3.txt`.

  Lý do dừng là cần tổng hợp và phân tích kết quả trước khi tiếp tục bổ sung dữ liệu. Mặc dù mAP50 sau round2 vẫn đạt 0.782, Precision giảm từ 0.881 xuống 0.840 và FP của car tăng từ 7 lên 14. Điều này cho thấy cần kiểm tra nguyên nhân tăng dự đoán nhầm thay vì chỉ tiếp tục tăng số lượng ảnh huấn luyện.

  Nếu có thêm hai giờ, tôi sẽ ưu tiên:
  1. Kiểm tra `selections/round3.txt` và xác định các ảnh được model lựa chọn.
  2. Kiểm tra trực quan `d19_145`, `d19_253`, `d19_272` để xác nhận hoặc loại bỏ nghi vấn bộ test bỏ sót nhãn, và xem lại các FN `car` cao 16 px.
  3. Kiểm tra các lỗi nhầm lớp giữa `car` và `truck`, đặc biệt các trường hợp phương tiện có hình dạng gần giống nhau.
  4. Bổ sung dữ liệu truck và pedestrian nếu pool có các trường hợp phù hợp, tránh tiếp tục mất cân bằng giữa các lớp.
  5. Chỉ thực hiện round3 sau khi hoàn thành việc rà soát, sau đó đánh giá lại trên đúng bộ test cố định để so sánh công bằng với baseline, round0, round1 và round2.

  Mục tiêu là không chỉ cải thiện mAP50 mà còn giảm FP, FN và nâng cao độ ổn định của model giữa các lớp trước khi kết thúc thử nghiệm active learning.
