# Demo phân loại ảnh mô bệnh học đại tràng

Ứng dụng Streamlit với màu xanh dương, xanh ngọc; bố cục chọn ảnh bên trái và kết quả bên phải. Thông báo hỗ trợ tham khảo luôn hiển thị phía trên.

## Chạy trên máy hiện tại

Có thể nhấp đúp `run_demo.bat`, sau đó mở http://localhost:8501. Nếu demo đã chạy, chỉ cần mở địa chỉ đó.

Mở PowerShell trong thư mục `D:\colab\colon_image_sets\streamlit_demo`:

```powershell
.\run_demo.ps1
```

Mở http://localhost:8501. Script ưu tiên Python 3.12 trong LocalAppData (môi trường đã có TensorFlow và Streamlit trên máy này).

Hoặc chạy trực tiếp:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m streamlit run "D:\colab\colon_image_sets\streamlit_demo\app.py" --server.address 127.0.0.1 --server.port 8501
```

Nếu chuyển sang môi trường Python mới, cài `python -m pip install -r requirements.txt` bằng đúng Python sẽ chạy ứng dụng. Các bản TensorFlow/Keras/Streamlit được ghim theo môi trường đã kiểm tra của máy hiện tại.

## Cách sử dụng

1. Tải bản mô hình mới từ Google Drive: `colon_cancer_histopathology_outputs_grouped_v1/models/`. Đây là thư mục của lượt dùng Adam trong notebook `train (1).ipynb`.
2. Tải tệp `.keras` đầy đủ vào ô **Tải mô hình Keras (.keras)** ở thanh bên. Chưa có tệp thì ứng dụng chưa có mô hình để dự đoán.
3. Tải ảnh JPG/PNG/BMP, sau đó nhấn **Phân tích ảnh**.
4. Xem nhãn, xác suất từng lớp và tải JSON kết quả nếu cần. Đổi tệp mô hình để thử lại cùng ảnh.

Theo yêu cầu giao diện, đã bỏ mục chỉnh thứ tự nhãn và lựa chọn ảnh mẫu. Mô hình tải lên dùng thứ tự đầu ra của notebook: `0 = colon_aca`, `1 = colon_n`. Tệp tải lên cần tuân theo đúng thứ tự nhãn này; không dùng mô hình có ánh xạ đảo ngược.

Ứng dụng chỉ dùng mô hình do người dùng tải lên, không quét thư mục máy tính hoặc tự nạp mô hình có sẵn. Cần chủ động chọn đúng bản đã tải từ Drive; ứng dụng không xác minh được nguồn tải của tệp chỉ từ nội dung `.keras`.

## Phạm vi hỗ trợ

- CNN_Baseline, MobileNetV2, ResNet50, DenseNet121, EfficientNetB0, InceptionV3 từ notebook, với hai đầu ra Softmax và tiền xử lý nằm trong mô hình.
- Tải nguyên tệp `.keras`, bao gồm cả cấu trúc; không nhận riêng `.weights.h5`.
- Ảnh được giải mã bằng TensorFlow, chuyển RGB, resize theo kích thước đầu vào và giữ float32 trong khoảng 0–255 như pipeline notebook. Không chia thêm 255 hoặc gọi preprocess lần thứ hai.
- Nạp bằng `compile=False`, giữ chế độ nạp an toàn; không train lại, không đổi trọng số, không tải trọng số ImageNet mới.
- Không thay đổi biểu đồ, số liệu đánh giá hoặc báo cáo train cũ. Ảnh để dự đoán được người dùng tải lên.
- Tối đa 512 MB/tệp mô hình, 25 MB/ảnh. Ứng dụng chạy trên máy của bạn; tệp tải lên được xử lý tại máy chạy Streamlit. Tệp tạm mô hình được xóa sau khi nạp.

## Các tệp cũ đã loại bỏ

Đã xóa theo yêu cầu 7 tệp `.keras` trong `colon_cancer_histopathology_outputs/models`, được xác nhận có ngày lưu trong metadata là 07/11/2026. Không có mô hình nào được đóng gói trong ứng dụng.

Bạn nên dùng **Tải mô hình Keras (.keras)** để chọn bản `MobileNetV2_final.keras` từ lượt train được báo cáo trên Drive. Mô hình cần dùng thứ tự nhãn như notebook ở phần hướng dẫn phía trên.

## Thông báo hiển thị

“Đây là công cụ hỗ trợ tham khảo, không đảm bảo chính xác 100%. Kết quả cần được chuyên gia xem xét, đánh giá và không thay thế chẩn đoán chuyên môn.”

## Kiểm tra đã thực hiện

- Nạp MobileNetV2 và dự đoán ảnh thật của cả hai lớp; xác suất bằng đúng pipeline TensorFlow trong notebook.
- Nạp CNN_Baseline qua luồng tệp tải lên và kiểm tra dự đoán.
- Kiểm tra giao diện bằng Streamlit AppTest: thông báo hỗ trợ, chế độ tải mô hình, xóa kết quả cũ khi đổi ảnh/mô hình.
- Kiểm tra bằng Chrome: tải MobileNetV2_stage1_best.keras, tải ảnh thật, dự đoán, đổi mô hình, giao diện máy tính và màn hình 390 px không tràn ngang.
- Chưa kiểm thử dự đoán thực tế với bốn kiến trúc còn lại vì chưa có tệp final tương ứng trên máy.
- Sau khi bỏ mô hình có sẵn: kiểm tra giao diện không còn bộ chọn mô hình cũ, chưa tải tệp thì nút dự đoán bị khóa. Các kiểm tra dự đoán phía trên được thực hiện với các tệp cũ trước khi xóa; chưa có tệp mới từ Drive để đối chiếu kết quả mới.

Tài liệu API: [Streamlit file uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader), [Keras load_model](https://keras.io/api/models/model_saving_apis/model_saving_and_loading/).
