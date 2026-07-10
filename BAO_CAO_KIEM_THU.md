# Báo cáo kiểm thử và sửa lỗi giao diện HeartGuard AI

## 1. Phạm vi kiểm thử

- Giao diện máy tính và khả năng co giãn theo màn hình.
- Luồng nhập thông tin và dự đoán nguy cơ.
- Tính đúng đắn của mã dữ liệu đầu vào so với bộ dữ liệu Cleveland.
- API dự đoán, API kết quả, API thống kê và API kiểm tra trạng thái.
- Khả năng chạy ngoại tuyến, hiển thị tiếng Việt và tải dữ liệu.
- Kiểm thử đơn vị hiện có và kiểm thử tích hợp mới.

## 2. Lỗi nghiêm trọng đã phát hiện và sửa

### Lỗi 1 — Sai mã loại đau ngực

- Giao diện cũ gửi các giá trị `0, 1, 2, 3`.
- Dữ liệu huấn luyện dùng `1, 2, 3, 4`.
- Hậu quả: mô hình nhận dữ liệu khác phân phối huấn luyện nhưng không báo lỗi.
- Đã sửa: lựa chọn trên giao diện và kiểm tra phía máy chủ đều dùng `1–4`.

### Lỗi 2 — Sai mã độ dốc đoạn ST

- Giao diện cũ gửi `0, 1, 2`.
- Dữ liệu huấn luyện dùng `1, 2, 3`.
- Đã sửa đồng bộ biểu mẫu và API.

### Lỗi 3 — Sai tên và sai mã trường `thal`

- Giao diện cũ gọi trường này là “Thalassemia”.
- Ý nghĩa đúng trong dữ liệu là kết quả nghiệm pháp Thallium.
- Giao diện cũ dùng mã `1, 2, 3`; dữ liệu dùng `3, 6, 7`.
- Đã đổi tên, giải thích và mã giá trị.

### Lỗi 4 — Giao diện phụ thuộc Internet

- Giao diện cũ tải Bootstrap từ CDN.
- Khi máy không có mạng hoặc CDN bị chặn, trang gần như không có định dạng.
- Đã thay bằng CSS và JavaScript cục bộ trong thư mục `static`.

### Lỗi 5 — API thiếu kiểm tra dữ liệu

- Trước đây giá trị ngoài khoảng, thiếu trường hoặc sai mã có thể đi thẳng vào mô hình.
- Đã thêm kiểm tra bắt buộc, kiểu số, khoảng min/max và danh sách mã hợp lệ.
- Dữ liệu sai trả HTTP 400 cùng thông báo tiếng Việt.

### Lỗi 6 — Chạy bằng `flask run` không khởi tạo mô hình

- Pipeline chỉ chạy trong khối `if __name__ == '__main__'`.
- Khi chạy theo cách khác, biến mô hình và bộ chuẩn hóa bị rỗng.
- Đã thêm cơ chế khởi tạo một lần ở lần truy cập đầu tiên và có khóa chống khởi tạo trùng.

### Lỗi 7 — Hàm tiền xử lý tổng hợp bị thiếu cột hút thuốc

- Danh sách đặc trưng yêu cầu cột `hút_thuốc`, nhưng hàm `tiền_xử_lý()` chưa tạo cột này.
- Hậu quả: gọi hàm tổng hợp có thể phát sinh lỗi thiếu cột.
- Đã bổ sung bước tạo cột và bài kiểm thử hồi quy.

### Lỗi 8 — Dự đoán bệnh nhân mẫu bằng Keras lấy nhầm kết quả

- Nhánh Keras cũ lấy các xác suất đầu tiên của tập kiểm tra thay vì dự đoán trên 8 bệnh nhân mẫu.
- Đã sửa để gọi trực tiếp `mô_hình.predict()` trên dữ liệu mẫu đã chuẩn hóa.

### Lỗi 9 — Dữ liệu bệnh nhân mẫu trong `main.py` tiếp tục dùng mã sai

- Các cột đau ngực, độ dốc ST và Thallium vẫn dùng mã cũ.
- Đã thay bằng các mã hợp lệ và thêm kiểm thử tự động.

### Lỗi 10 — Tệp biểu đồ có tên Unicode bị giải nén sai

- Tên tệp trong ZIP có dạng `#Uxxxx`, làm đường dẫn hình không khớp và giao diện báo “Chưa có”.
- Đã khôi phục tên Unicode đúng và chỉ hiển thị những biểu đồ thực sự tồn tại.

## 3. Chức năng được bổ sung

- Bảng tổng quan dữ liệu và mô hình tốt nhất.
- Form chia nhóm rõ ràng, có đơn vị và mô tả từng trường.
- Hai hồ sơ mẫu để kiểm thử nhanh.
- Kết quả dạng đồng hồ phần trăm, mức nguy cơ và so sánh ba mô hình.
- Phân tích các yếu tố đầu vào cần lưu ý và khuyến nghị tham khảo.
- Lịch sử dự đoán lưu cục bộ trên trình duyệt.
- Xuất lịch sử ra CSV.
- Bảng dữ liệu mẫu đã Việt hóa và chức năng tìm kiếm.
- Tải toàn bộ bản dữ liệu hiển thị tiếng Việt dưới dạng CSV.
- Kho biểu đồ có phóng to hình.
- Mục giải thích chỉ số, cấu hình mô hình và hướng dẫn sử dụng.
- API `/api/health`, `/api/results`, `/api/dataset-summary`.

## 4. Kết quả kiểm thử

- Tổng cộng 24 bài kiểm thử đơn vị và tích hợp: đạt 24/24.
- Chạy toàn bộ `main.py` từ tiền xử lý đến dự đoán bệnh nhân mẫu: hoàn tất không lỗi.
- Kiểm tra biên dịch Python: đạt.
- Kiểm tra cú pháp JavaScript bằng Node.js: đạt.
- API dự đoán hợp lệ: HTTP 200, trả đủ ba mô hình.
- API dữ liệu sai: HTTP 400, thông báo tiếng Việt.
- Tệp CSS, JavaScript, hình ảnh và CSV tiếng Việt: truy cập thành công.

## 5. Giới hạn còn lại cần trình bày trung thực

- Dữ liệu chỉ có 303 mẫu, chưa đủ cho ứng dụng y tế thực tế.
- Cột hút thuốc được mô phỏng vì không có trong dữ liệu gốc.
- Đây là hệ thống hỗ trợ học tập, không phải công cụ chẩn đoán.
