# Đánh Giá Nguy Cơ Mắc Bệnh Tim — ANN

## Mô tả

Xây dựng mô hình mạng nơ-ron nhân tạo (ANN) phân loại bệnh nhân thành nhóm có nguy cơ cao/thấp mắc bệnh tim dựa trên 13 chỉ số lâm sàng (tuổi, giới tính, huyết áp, cholesterol, đường huyết, ECG, nhịp tim, v.v.). Kèm so sánh với hai mô hình baseline: Hồi quy Logistic (Logistic Regression) và Rừng ngẫu nhiên (Random Forest).

## Cấu trúc thư mục

```
Đánh Giá Nguy Cơ Mắc Bệnh Tim/
├── data/
│   ├── raw/                   # Dữ liệu gốc (tim.csv)
│   └── processed/             # Mô hình đã huấn luyện + scaler
├── src/
│   ├── __init__.py             # Hằng số cấu hình
│   ├── data_preprocessing.py  # Đọc, làm sạch, chuẩn hóa, chia dữ liệu
│   ├── explore.py             # Phân tích khám phá (EDA) + biểu đồ
│   ├── model.py               # Định nghĩa ANN, Keras, baseline
│   ├── train.py               # Huấn luyện + SMOTE
│   └── evaluate.py            # Đánh giá + biểu đồ kết quả
├── tests/                     # Kiểm thử đơn vị (pytest)
├── report/
│   ├── figures/               # Biểu đồ kết quả
│   └── figures/ly_thuyet/     # Biểu đồ minh họa lý thuyết
├── main.py                    # Điều phối chính
├── generate_theory_figures.py # Sinh biểu đồ lý thuyết (ReLU, Sigmoid,...)
├── generate_pipeline_figures.py # Sinh sơ đồ pipeline & kiến trúc
├── requirements.txt           # Thư viện phụ thuộc
└── README.md                  # Tệp hướng dẫn này
```

## Cài đặt

```bash
pip install -r requirements.txt
```

## Sử dụng

> **Quan trọng:** Trước khi chạy, hãy đảm bảo bạn đã chọn đúng phiên bản Python có cài đầy đủ thư viện (xem hướng dọn chọn phiên bản Python ở mục bên dưới).

### Cách 1 — Chạy bằng nút Play (khuyên dùng)

Mở file `main.py` trong Visual Studio Code hoặc PyCharm, sau đó nháy vào nút **▶ Play** (góc trên bên phải) để chạy toàn bộ pipeline.

Tương tự với các file sinh biểu đồ:
- `generate_theory_figures.py` — sinh biểu đồ lý thuyết (ReLU, Sigmoid, Dropout, SMOTE, kiến trúc ANN)
- `generate_pipeline_figures.py` — sinh sơ đồ pipeline và kiến trúc module

### Cách 2 — Chạy bằng dòng lệnh

```bash
python main.py
python generate_theory_figures.py
python generate_pipeline_figures.py
```

### Cài đặt Python và Extension

**Tải Python:**
- Truy cập https://www.python.org/downloads/
- Tải Python 3.10, 3.11, 3.12 hoặc 3.13 (bản mới nhất ổn định)
- Khi cài, **nhớ tick** chọn **"Add Python to PATH"** ở màn hình đầu tiên

**Extension cho VS Code:**
- **Python** (microsoft) — bắt buộc: hỗ trợ chạy code, gỡ lỗi, IntelliSense
- **Python Debugger** (microsoft) — hỗ trợ gỡ lỗi nâng cao
- **Jupyter** (microsoft) — nếu muốn chạy thử notebook

Sau khi cài extension, mở file `.py` và nháy nút **▶ Play** (góc trên phải) để chạy.

### Hướng dẫn chọn phiên bản Python

VS Code:
1. Mở Command Palette (`Ctrl + Shift + P`)
2. Gõ **Python: Select Interpreter**
3. Chọn phiên bản Python 3.10+ có hiển thị `('venv': venv)` hoặc đường dẫn đến môi trường ảo của bạn

PyCharm:
1. Vào **File → Settings → Project → Python Interpreter**
2. Nháy vào dropdown và chọn Python 3.10+ hoặc **Add Interpreter** để trỏ đến môi trường ảo

Terminal (Windows):
```bash
py -3.13 main.py
```

Để kiểm tra Python đã cài đúng thư viện chưa:

```bash
python -c "import pandas, numpy, sklearn, imblearn, matplotlib, seaborn; print('OK')"
```

Nếu báo lỗi, chạy:

```bash
pip install -r requirements.txt
```

## Pipeline xử lý

1. **Tiền xử lý**: Đọc CSV → đổi tên cột → xóa trùng → xử lý giá trị thiếu (median) → xử lý ngoại lai (IQR clipping) → chuẩn hóa (StandardScaler) → chia train/test (80/20, stratified)
2. **EDA**: 4 biểu đồ (phân bố nhãn, ma trận tương quan, boxplot, histogram)
3. **SMOTE**: Cân bằng dữ liệu bằng cách sinh mẫu nhân tạo cho lớp thiểu số
4. **Baseline**: Huấn luyện Logistic Regression + Random Forest
5. **ANN**: MLPClassifier 3 lớp ẩn (32→16→8), ReLU, Adam, L2, early stopping. Tự động dùng sklearn nếu chưa cài TensorFlow
6. **Đánh giá**: Accuracy, Precision, Recall, F1, AUC-ROC, ma trận nhầm lẫn, đường cong ROC, Precision-Recall
7. **Dự đoán mẫu**: 8 bệnh nhân giả lập với kết quả chi tiết

## Kiến trúc ANN

| Tham số | Giá trị |
|---|---|
| Lớp ẩn | 3 lớp: 32 → 16 → 8 nơ-ron |
| Hàm kích hoạt | ReLU (ẩn), Sigmoid (đầu ra) |
| Bộ tối ưu | Adam, lr = 0,001 |
| Regularization | L2 (alpha = 0,001) |
| Dropout | 30% |
| Batch size | 16 |
| Early stopping | patience = 15 epoch |
| SMOTE | Có, trước khi huấn luyện |

## Dữ liệu

- **Nguồn**: UCI Heart Disease (Cleveland) — ID=45
- **Kích thước**: 303 mẫu, 13 đặc trưng + 1 mục tiêu
- **Giá trị thiếu**: 6 giá trị (cột số_mạch_máu_chính và thalassemia) — xử lý bằng median
- **Trùng lặp**: Không có
- **Ngoại lai**: Phát hiện bằng IQR, xử lý bằng clipping
- **Cân bằng**: SMOTE từ 242 → 262 mẫu trên tập huấn luyện
- **Đặc trưng bổ sung**: hút_thuốc (sinh giả lập dựa trên phân bố tuổi × giới tính)

## Kiểm thử

```bash
python -m pytest tests -v
```

## Chạy giao diện web HeartGuard AI

Cài thư viện rồi chạy:

```bash
pip install -r requirements.txt
python app.py
```

Sau khi thấy thông báo hệ thống sẵn sàng, mở trình duyệt tại:

```text
http://localhost:5000
```

Giao diện web hiện có:

- Tổng quan dữ liệu và hiệu năng ba mô hình.
- Đánh giá cá nhân với kiểm tra dữ liệu đầu vào.
- Hồ sơ mẫu để kiểm thử nhanh.
- Lịch sử dự đoán và xuất CSV.
- Bảng dữ liệu mẫu đã Việt hóa.
- Tải bản dữ liệu hiển thị hoàn toàn bằng tiếng Việt.
- Kho biểu đồ, giải thích chỉ số và cấu hình mạng nơ-ron.

> Lưu ý: trường `thal` trong dữ liệu là kết quả nghiệm pháp Thallium, không phải bệnh Thalassemia. Mã đúng là 3, 6 và 7.

Xem chi tiết các lỗi đã kiểm thử và sửa trong tệp `BAO_CAO_KIEM_THU.md`.
