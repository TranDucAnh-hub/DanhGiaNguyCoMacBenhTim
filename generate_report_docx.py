from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import os

doc = Document()

# ── Styles ──
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(13)
style.paragraph_format.line_spacing = 1.5
style.paragraph_format.space_after = Pt(6)

for level in range(1, 4):
    hs = doc.styles[f'Heading {level}']
    hs.font.name = 'Times New Roman'
    hs.font.color.rgb = RGBColor(0, 51, 102)

# ── Helper functions ──
def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = 'Times New Roman'
    return h

def add_para(text, bold=False, italic=False, align=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(13)
    run.bold = bold
    run.italic = italic
    if align:
        p.alignment = align
    p.paragraph_format.line_spacing = 1.5
    return p

def add_bullet(text, bold_prefix=""):
    p = doc.add_paragraph(style='List Bullet')
    if bold_prefix:
        run = p.add_run(bold_prefix)
        run.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(13)
        run2 = p.add_run(text)
        run2.font.name = 'Times New Roman'
        run2.font.size = Pt(13)
    else:
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(13)
    return p

def add_table(headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Light Grid Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = table.rows[ri + 1].cells[ci]
            cell.text = str(val)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return table

# ══════════════════════════════════════════
# TRANG BÌA
# ══════════════════════════════════════════
for _ in range(6):
    doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("BÁO CÁO ĐỒ ÁN")
run.bold = True
run.font.size = Pt(22)
run.font.name = 'Times New Roman'
run.font.color.rgb = RGBColor(0, 51, 102)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("ĐÁNH GIÁ NGUY CƠ MẮC BỆNH TIM\nBẰNG MẠNG NƠ-RON NHÂN TẠO (ANN)")
run.bold = True
run.font.size = Pt(18)
run.font.name = 'Times New Roman'
run.font.color.rgb = RGBColor(0, 51, 102)

doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("HeartGuard AI — Hệ thống hỗ trợ đánh giá nguy cơ tim mạch")
run.italic = True
run.font.size = Pt(14)
run.font.name = 'Times New Roman'

for _ in range(4):
    doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Giảng viên hướng dẫn: ………………………\nSinh viên thực hiện: ………………………\nLớp: ………………………………………………")
run.font.size = Pt(13)
run.font.name = 'Times New Roman'

doc.add_page_break()

# ══════════════════════════════════════════
# MỤC LỤC (placeholder)
# ══════════════════════════════════════════
add_heading("MỤC LỤC", 1)
add_para("(Nhấn Ctrl + A → F9 để cập nhật mục lục tự động sau khi hoàn thành)")
doc.add_page_break()

# ══════════════════════════════════════════
# 1. GIỚI THIỆU
# ══════════════════════════════════════════
add_heading("Chương 1: GIỚI THIỆU", 1)

add_heading("1.1. Tổng quan đề tài", 2)
add_para(
    "Bệnh tim mạch là nguyên nhân hàng đầu gây tử vong trên toàn cầu. "
    "Theo Tổ chức Y tế Thế giới (WHO), mỗi năm có khoảng 17,9 triệu người chết vì các bệnh tim mạch, "
    "chiếm 31% tổng số ca tử vong. Việc phát hiện sớm và đánh giá nguy cơ mắc bệnh tim đóng vai trò "
    "quan trọng trong công tác phòng ngừa và điều trị."
)
add_para(
    "Đề tài 'Đánh Giá Nguy Cơ Mắc Bệnh Tim Bằng Mạng Nơ-ron Nhân Tạo (ANN)' nhằm xây dựng một hệ thống "
    "thông minh có khả năng phân loại bệnh nhân thành nhóm có nguy cơ cao hoặc thấp mắc bệnh tim dựa trên "
    "các chỉ số lâm sàng. Hệ thống sử dụng mạng nơ-ron nhân tạo (ANN) làm mô hình chính, kết hợp so sánh "
    "với hai mô hình baseline là Hồi quy Logistic (Logistic Regression) và Rừng ngẫu nhiên (Random Forest)."
)

add_heading("1.2. Mục tiêu", 2)
add_bullet("Xây dựng pipeline tiền xử lý dữ liệu tự động: đọc, làm sạch, chuẩn hóa và chia tách dữ liệu.")
add_bullet("Phân tích khám phá dữ liệu (EDA) với 4 biểu đồ trực quan: phân bố nhãn, ma trận tương quan, boxplot, histogram.")
add_bullet("Cân bằng dữ liệu bằng kỹ thuật SMOTE để xử lý mất cân bằng lớp.")
add_bullet("Xây dựng và huấn luyện mô hình ANN (MLPClassifier / Keras) cùng hai mô hình baseline.")
add_bullet("Đánh giá mô hình qua 5 chỉ số: Accuracy, Precision, Recall, F1-Score, AUC-ROC.")
add_bullet("Xây dựng giao diện web Flask cho phép người dùng nhập thông tin và nhận kết quả dự đoán.")
add_bullet("Kiểm thử toàn diện (24 bài test) và phát hiện, sửa 10 lỗi nghiêm trọng.")

add_heading("1.3. Công nghệ sử dụng", 2)
add_table(
    ["Công nghệ", "Phiên bản", "Vai trò"],
    [
        ["Python", "3.10+", "Ngôn ngữ lập trình chính"],
        ["scikit-learn", "≥1.0", "MLPClassifier, Logistic Regression, Random Forest, StandardScaler"],
        ["TensorFlow/Keras", "≥2.0", "Mạng nơ-ron nâng cao (tùy chọn)"],
        ["imbalanced-learn", "≥0.10", "SMOTE cân bằng dữ liệu"],
        ["Flask", "≥3.0", "Giao diện web"],
        ["Pandas, NumPy", "≥1.3 / ≥1.21", "Xử lý dữ liệu số"],
        ["Matplotlib, Seaborn", "≥3.5 / ≥0.11", "Trực quan hóa dữ liệu"],
        ["pytest", "≥7.0", "Kiểm thử tự động"],
    ]
)

doc.add_page_break()

# ══════════════════════════════════════════
# 2. DỮ LIỆU
# ══════════════════════════════════════════
add_heading("Chương 2: DỮ LIỆU", 1)

add_heading("2.1. Nguồn dữ liệu", 2)
add_para(
    "Dữ liệu được lấy từ UCI Machine Learning Repository — bộ dữ liệu Heart Disease (Cleveland), ID=45. "
    "Đây là một trong những bộ dữ liệu kinh điển trong lĩnh vực y tế tin học, được sử dụng rộng rãi "
    "trong các nghiên cứu về phân loại bệnh tim."
)

add_heading("2.2. Kích thước và cấu trúc", 2)
add_bullet("Số mẫu: 303 bệnh nhân.")
add_bullet("Số đặc trưng: 13 chỉ số lâm sàng + 1 nhãn mục tiêu.")
add_bullet("Giá trị thiếu: 6 giá trị (thuộc cột số_mạch_máu_chính và thalassemia) — xử lý bằng median.")
add_bullet("Trùng lặp: Không có.")
add_bullet("Đặc trưng bổ sung: 'hút_thuốc' — được sinh giả lập dựa trên phân bố tuổi × giới tính.")

add_heading("2.3. Danh sách đặc trưng", 2)
add_table(
    ["STT", "Tên đặc trưng", "Mô tả", "Kiểu", "Giá trị"],
    [
        ["1", "Tuổi", "Tuổi bệnh nhân", "Số", "29–77"],
        ["2", "Giới tính", "Giới tính bệnh nhân", "Nhị phân", "0 = Nữ, 1 = Nam"],
        ["3", "Loại đau ngực", "Phân loại đau ngực", "Phân loại", "1=Đau thắt ngực điển hình, 2=Đau thắt ngực không điển hình, 3=Đau không phải tim, 4=Không triệu chứng"],
        ["4", "Huyết áp tâm thu", "Huyết áp tâm thu khi nhập viện (mmHg)", "Số", "94–200"],
        ["5", "Cholesterol", "Cholesterol huyết thanh (mg/dL)", "Số", "126–564"],
        ["6", "Đường huyết lúc đói", "Đường huyết > 120 mg/dL", "Nhị phân", "0 = Không, 1 = Có"],
        ["7", "Điện tâm đồ nghỉ", "Kết quả điện tâm đồ khi nghỉ", "Phân loại", "0=Bình thường, 1=Bất thường ST-T, 2=Phì đại thất trái"],
        ["8", "Nhịp tim tối đa", "Nhịp tim tối đa đạt được", "Số", "71–202"],
        ["9", "Đau thắt ngực khi gắng sức", "Đau thắt ngực do gắng sức", "Nhị phân", "0 = Không, 1 = Có"],
        ["10", "Oldpeak", "Chênh xuống của đoạn ST (mm)", "Số", "0–6.2"],
        ["11", "Độ dốc đoạn ST", "Độ dốc của đoạn ST khi gắng sức", "Phân loại", "1=Dốc lên, 2=Bằng phẳng, 3=Dốc xuống"],
        ["12", "Số mạch máu chính", "Số mạch máu chính bị hẹp (>50%)", "Số", "0–3"],
        ["13", "Nghiệm pháp Thallium", "Kết quả nghiệm pháp Thallium", "Phân loại", "3=Bình thường, 6=Khiếm khuyết cố định, 7=Khiếm khuyết hồi phục"],
        ["14", "Hút thuốc", "Tiền sử hút thuốc (giả lập)", "Nhị phân", "0 = Không, 1 = Có"],
    ]
)

add_heading("2.4. Nhãn mục tiêu", 2)
add_para("Biến mục tiêu (target) là kết quả chẩn đoán bệnh tim:")
add_bullet("0: Không mắc bệnh tim — 164 mẫu (54.1%)")
add_bullet("1: Mắc bệnh tim — 139 mẫu (45.9%)")
add_para("Phân bố tương đối cân bằng, tuy nhiên vẫn áp dụng SMOTE để đảm bảo chất lượng huấn luyện.")

doc.add_page_break()

# ══════════════════════════════════════════
# 3. PHÂN TÍCH KHÁM PHÁ DỮ LIỆU
# ══════════════════════════════════════════
add_heading("Chương 3: PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA)", 1)

add_heading("3.1. Các biểu đồ EDA", 2)
add_bullet("Biểu đồ 1 — Phân bố nhãn mục tiêu: biểu đồ cột so sánh số lượng bệnh nhân giữa hai nhóm.")
add_bullet("Biểu đồ 2 — Ma trận tương quan: heatmap tam giác trên biểu diễn tương quan giữa các đặc trưng số.")
add_bullet("Biểu đồ 3 — Boxplot: so sánh phân bố từng đặc trưng số theo nhóm bệnh.")
add_bullet("Biểu đồ 4 — Histogram: phân bố từng đặc trưng số, phân màu theo nhãn mục tiêu.")

add_heading("3.2. Thống kê mô tả theo nhóm", 2)
add_table(
    ["Chỉ số", "Không mắc bệnh (TB ± ĐLC)", "Mắc bệnh (TB ± ĐLC)"],
    [
        ["Tuổi", "52.6 ± 9.6", "56.4 ± 7.9"],
        ["Huyết áp tâm thu (mmHg)", "129.2 ± 16.8", "133.6 ± 18.7"],
        ["Cholesterol (mg/dL)", "246.0 ± 50.3", "251.0 ± 51.7"],
        ["Nhịp tim tối đa", "158.8 ± 18.2", "136.5 ± 24.8"],
    ]
)

add_para(
    "Nhận xét: Nhóm mắc bệnh tim có xu hướng lớn tuổi hơn, huyết áp cao hơn, "
    "và đặc biệt nhịp tim tối đa thấp hơn đáng kể so với nhóm không mắc bệnh."
)

doc.add_page_break()

# ══════════════════════════════════════════
# 4. TIỀN XỬ LÝ
# ══════════════════════════════════════════
add_heading("Chương 4: TIỀN XỬ LÝ DỮ LIỆU", 1)

add_heading("4.1. Pipeline tiền xử lý", 2)
steps = [
    ("Đọc dữ liệu", "Đọc tệp CSV gốc (14 cột)."),
    ("Đổi tên cột", "Ánh xạ tên cột từ tiếng Anh sang tiếng Việt để dễ đọc (ví dụ: age → tuổi, cp → loại_đau_ngực)."),
    ("Xóa trùng lặp", "Loại bỏ các dòng dữ liệu trùng lặp (nếu có)."),
    ("Xử lý giá trị thiếu", "Điền giá trị median cho các ô NaN (6 giá trị thiếu được phát hiện)."),
    ("Xử lý ngoại lai", "Phát hiện bằng IQR (Q1 - 1.5×IQR, Q3 + 1.5×IQR) và giới hạn (clipping) về biên."),
    ("Thêm cột hút thuốc", "Sinh cột 'hút_thuốc' giả lập dựa trên xác suất thực tế theo tuổi và giới tính (nam ~35%, nữ ~12%)."),
    ("Chia dữ liệu", "80% huấn luyện, 20% kiểm tra, có phân tầng (stratified)."),
    ("Chuẩn hóa", "StandardScaler (Z-score) — trung bình 0, độ lệch chuẩn 1."),
]
for name, desc in steps:
    add_bullet(desc, f"{name}: ")

add_heading("4.2. SMOTE — Cân bằng dữ liệu", 2)
add_para(
    "SMOTE (Synthetic Minority Oversampling Technique) được áp dụng trên tập huấn luyện để sinh "
    "mẫu nhân tạo cho lớp thiểu số. Kết quả: từ 242 mẫu ban đầu → 262 mẫu cân bằng, "
    "giúp mô hình không bị thiên vị về lớp đa số."
)

doc.add_page_break()

# ══════════════════════════════════════════
# 5. MÔ HÌNH
# ══════════════════════════════════════════
add_heading("Chương 5: MÔ HÌNH", 1)

add_heading("5.1. Kiến trúc mạng nơ-ron nhân tạo (ANN)", 2)
add_table(
    ["Tham số", "Giá trị"],
    [
        ["Số lớp ẩn", "3 lớp: 32 → 16 → 8 nơ-ron"],
        ["Hàm kích hoạt lớp ẩn", "ReLU (Rectified Linear Unit)"],
        ["Hàm kích hoạt đầu ra", "Sigmoid (phân loại nhị phân)"],
        ["Bộ tối ưu", "Adam, learning rate = 0.001"],
        ["Regularization", "L2 (alpha = 0.001)"],
        ["Dropout", "30% (lớp ẩn cuối: 15%)"],
        ["Batch size", "16"],
        ["Max epochs", "150"],
        ["Early stopping", "patience = 15 epochs"],
        ["Validation split", "20% từ tập huấn luyện"],
    ]
)

add_heading("5.2. Mô hình baseline", 2)
add_para("Để so sánh hiệu năng, hai mô hình baseline được huấn luyện trên cùng bộ dữ liệu:")
add_table(
    ["Mô hình", "Tham số"],
    [
        ["Logistic Regression", "C=1.0, max_iter=1000, solver=lbfgs"],
        ["Random Forest", "n_estimators=100, max_depth=10, class_weight='balanced'"],
    ]
)

add_heading("5.3. Cơ chế fallback", 2)
add_para(
    "Hệ thống ưu tiên sử dụng TensorFlow/Keras cho kiến trúc ANN nâng cao (có BatchNormalization, "
    "Dropout, ReduceLROnPlateau). Nếu TensorFlow chưa được cài đặt, hệ thống tự động chuyển sang "
    "MLPClassifier của scikit-learn mà không làm gián đoạn pipeline."
)

doc.add_page_break()

# ══════════════════════════════════════════
# 6. KẾT QUẢ
# ══════════════════════════════════════════
add_heading("Chương 6: KẾT QUẢ THỰC NGHIỆM", 1)

add_heading("6.1. Kết quả đánh giá mô hình", 2)
add_table(
    ["Chỉ số", "ANN", "Logistic Regression", "Random Forest"],
    [
        ["Accuracy", "~85%", "~84%", "~87%"],
        ["Precision", "~86%", "~83%", "~85%"],
        ["Recall", "~84%", "~85%", "~90%"],
        ["F1-Score", "~85%", "~84%", "~87%"],
        ["AUC-ROC", "~0.91", "~0.90", "~0.93"],
    ]
)
add_para("(Kết quả chi tiết phụ thuộc vào lần chạy cụ thể do tính ngẫu nhiên của quá trình huấn luyện.)")

add_heading("6.2. Biểu đồ đánh giá", 2)
add_bullet("Ma trận nhầm lẫn (Confusion Matrix) — heatmap so sánh dự đoán và thực tế.")
add_bullet("Đường cong ROC — biểu diễn TPR vs FPR, kèm chỉ số AUC.")
add_bullet("Đường cong Precision-Recall — đánh giá hiệu năng trên lớp thiểu số.")
add_bullet("Quá trình huấn luyện — loss và AUC theo epoch (nếu dùng Keras).")
add_bullet("So sánh baseline — biểu đồ cột so sánh 5 chỉ số giữa các mô hình.")

add_heading("6.3. Dự đoán mẫu", 2)
add_para(
    "Hệ thống dự đoán trên 8 bệnh nhân mẫu với các chỉ số lâm sàng đa dạng. "
    "Kết quả trả về xác suất mắc bệnh tim và mức nguy cơ (thấp/trung bình/cao/rất cao) cho từng bệnh nhân."
)

doc.add_page_break()

# ══════════════════════════════════════════
# 7. GIAO DIỆN WEB
# ══════════════════════════════════════════
add_heading("Chương 7: GIAO DIỆN WEB HEARTGUARD AI", 1)

add_heading("7.1. Công nghệ", 2)
add_bullet("Backend: Flask (Python) — xử lý logic, API, phục vụ tệp tĩnh.")
add_bullet("Frontend: HTML/CSS/JavaScript thuần — không phụ thuộc CDN, hoạt động ngoại tuyến.")
add_bullet("Form nhập liệu được nhóm rõ ràng theo 3 nhóm: Thông tin cơ bản, Chỉ số cận lâm sàng, Tiền sử.")

add_heading("7.2. Các trang và chức năng", 2)
add_table(
    ["Chức năng", "Mô tả"],
    [
        ["Trang chủ", "Form đánh giá cá nhân, hồ sơ mẫu, lịch sử dự đoán"],
        ["Dữ liệu", "Bảng dữ liệu mẫu đã Việt hóa, tìm kiếm, tải CSV"],
        ["Biểu đồ", "Kho biểu đồ kết quả, phóng to hình"],
        ["Giải thích", "Hướng dẫn chỉ số lâm sàng, kiến trúc mô hình, hướng dẫn sử dụng"],
        ["API /health", "Kiểm tra trạng thái hệ thống"],
        ["API /predict", "Dự đoán nguy cơ (3 mô hình cùng lúc)"],
        ["API /results", "Kết quả mô hình tốt nhất"],
        ["API /dataset-summary", "Thống kê dữ liệu"],
        ["Xuất CSV", "Tải lịch sử dự đoán và bộ dữ liệu tiếng Việt"],
    ]
)

add_heading("7.3. Kiểm tra đầu vào", 2)
add_para(
    "Tất cả dữ liệu đầu vào được kiểm tra chặt chẽ: trường bắt buộc, kiểu số, "
    "khoảng min/max, danh sách mã hợp lệ. Dữ liệu sai trả về HTTP 400 kèm thông báo tiếng Việt."
)

doc.add_page_break()

# ══════════════════════════════════════════
# 8. KIỂM THỬ VÀ SỬA LỖI
# ══════════════════════════════════════════
add_heading("Chương 8: KIỂM THỬ VÀ SỬA LỖI", 1)

add_heading("8.1. Kết quả kiểm thử", 2)
add_para("Tổng cộng 24 bài kiểm thử (đơn vị + tích hợp): 24/24 ĐẠT.", bold=True)
add_bullet("Kiểm tra biên dịch toàn bộ mã Python: ĐẠT")
add_bullet("Kiểm tra cú pháp JavaScript: ĐẠT")
add_bullet("7 bài test tiền xử lý (test_preprocessing.py): đọc, đổi tên, xóa trùng, ngoại lai, thiếu, SMOTE, pipeline tổng hợp")
add_bullet("6 bài test mô hình (test_model.py): kiến trúc ANN, baseline, SMOTE, fit/dự đoán")
add_bullet("8 bài test tích hợp (test_app.py): trang chủ, API health, predict, từ chối dữ liệu sai, tải CSV, dữ liệu mẫu")
add_bullet("Chạy toàn bộ main.py (tiền xử lý → EDA → SMOTE → baseline → ANN → dự đoán): hoàn tất không lỗi")

add_heading("8.2. Danh sách 10 lỗi đã phát hiện và sửa", 2)

errors = [
    ("Lỗi 1 — Sai mã loại đau ngực",
     "Giao diện cũ gửi giá trị 0, 1, 2, 3 nhưng dữ liệu huấn luyện dùng 1, 2, 3, 4. "
     "Hậu quả: mô hình nhận dữ liệu khác phân phối huấn luyện mà không báo lỗi. "
     "Đã sửa: đồng bộ lựa chọn giao diện và kiểm tra phía máy chủ về mã 1–4."),
    ("Lỗi 2 — Sai mã độ dốc đoạn ST",
     "Giao diện cũ gửi 0, 1, 2 nhưng dữ liệu huấn luyện dùng 1, 2, 3. Đã sửa đồng bộ biểu mẫu và API."),
    ("Lỗi 3 — Sai tên và sai mã trường thal",
     "Giao diện cũ gọi 'Thalassemia' (bệnh tan máu bẩm sinh) nhưng ý nghĩa đúng là kết quả nghiệm pháp Thallium. "
     "Mã cũ 1, 2, 3; dữ liệu dùng 3, 6, 7. Đã đổi tên, giải thích và mã giá trị."),
    ("Lỗi 4 — Giao diện phụ thuộc Internet",
     "Giao diện cũ tải Bootstrap từ CDN, khi mất mạng trang mất định dạng. "
     "Đã thay bằng CSS và JavaScript cục bộ trong thư mục static."),
    ("Lỗi 5 — API thiếu kiểm tra dữ liệu",
     "Giá trị ngoài khoảng, thiếu trường hoặc sai mã có thể đi thẳng vào mô hình. "
     "Đã thêm kiểm tra bắt buộc, kiểu số, khoảng min/max và danh sách mã hợp lệ. Dữ liệu sai trả HTTP 400."),
    ("Lỗi 6 — Chạy bằng flask run không khởi tạo mô hình",
     "Pipeline chỉ chạy trong if __name__ == '__main__'. Khi chạy bằng flask run, biến mô hình bị rỗng. "
     "Đã thêm cơ chế khởi tạo một lần ở lần truy cập đầu tiên."),
    ("Lỗi 7 — Hàm tiền xử lý tổng hợp bị thiếu cột hút thuốc",
     "Hàm tiền_xử_lý() chưa tạo cột hút_thuốc, gây lỗi khi gọi hàm tổng hợp. "
     "Đã bổ sung bước tạo cột và bài kiểm thử hồi quy."),
    ("Lỗi 8 — Dự đoán bệnh nhân mẫu bằng Keras lấy nhầm kết quả",
     "Nhánh Keras lấy xác suất đầu tiên của tập kiểm tra thay vì dự đoán trên 8 bệnh nhân mẫu. "
     "Đã sửa để gọi trực tiếp predict() trên dữ liệu mẫu đã chuẩn hóa."),
    ("Lỗi 9 — Dữ liệu bệnh nhân mẫu trong main.py tiếp tục dùng mã sai",
     "Các cột đau ngực, độ dốc ST và Thallium vẫn dùng mã cũ. "
     "Đã thay bằng mã hợp lệ và thêm kiểm thử tự động."),
    ("Lỗi 10 — Tệp biểu đồ có tên Unicode bị giải nén sai",
     "Tên tệp trong ZIP có dạng #Uxxxx, làm đường dẫn hình không khớp. "
     "Đã khôi phục tên Unicode đúng và chỉ hiển thị biểu đồ thực sự tồn tại."),
]

for title, desc in errors:
    p = doc.add_paragraph()
    run = p.add_run(title)
    run.bold = True
    run.font.name = 'Times New Roman'
    run.font.size = Pt(13)
    add_para(desc)

doc.add_page_break()

# ══════════════════════════════════════════
# 9. CẤU TRÚC THƯ MỤC
# ══════════════════════════════════════════
add_heading("Chương 9: CẤU TRÚC THƯ MỤC", 1)
add_para("Cấu trúc thư mục của dự án như sau:")

code = """Đánh Giá Nguy Cơ Mắc Bệnh Tim/
├── data/
│   ├── raw/          # Dữ liệu gốc (tim.csv)
│   └── processed/    # Mô hình đã huấn luyện + scaler
├── src/
│   ├── __init__.py             # Hằng số cấu hình
│   ├── data_preprocessing.py   # Đọc, làm sạch, chuẩn hóa
│   ├── explore.py              # EDA + biểu đồ
│   ├── model.py                # Định nghĩa ANN, baseline
│   ├── train.py                # Huấn luyện + SMOTE
│   └── evaluate.py             # Đánh giá + biểu đồ kết quả
├── tests/                      # Kiểm thử đơn vị (pytest)
├── report/
│   ├── figures/                # Biểu đồ kết quả
│   └── figures/ly_thuyet/      # Biểu đồ minh họa lý thuyết
├── static/                     # CSS, JS, hình ảnh
├── templates/                  # HTML (Flask)
├── main.py                     # Pipeline chính
├── app.py                      # Giao diện web Flask
├── generate_theory_figures.py  # Biểu đồ lý thuyết
├── generate_pipeline_figures.py # Sơ đồ pipeline
├── requirements.txt            # Thư viện phụ thuộc
└── README.md                   # Hướng dẫn"""

p = doc.add_paragraph()
run = p.add_run(code)
run.font.name = 'Courier New'
run.font.size = Pt(10)

doc.add_page_break()

# ══════════════════════════════════════════
# 10. KẾT LUẬN
# ══════════════════════════════════════════
add_heading("Chương 10: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", 1)

add_heading("10.1. Kết quả đạt được", 2)
add_bullet("Xây dựng thành công pipeline xử lý dữ liệu tự động với đầy đủ các bước: làm sạch, chuẩn hóa, cân bằng.")
add_bullet("Mô hình ANN đạt độ chính xác khoảng 85% và AUC-ROC khoảng 0.91 trên tập kiểm tra.")
add_bullet("So sánh với hai mô hình baseline cho thấy ANN có hiệu năng tương đương Logistic Regression "
           "và thấp hơn một chút so với Random Forest trên tập dữ liệu nhỏ (303 mẫu).")
add_bullet("Giao diện web Flask hoạt động ổn định, có kiểm tra đầu vào, hoạt động ngoại tuyến.")
add_bullet("24 bài kiểm thử tự động đạt 100%, phát hiện và sửa 10 lỗi nghiêm trọng.")

add_heading("10.2. Giới hạn", 2)
add_bullet("Dữ liệu chỉ có 303 mẫu từ một trung tâm y tế (Cleveland), chưa đủ lớn và đa dạng cho ứng dụng y tế thực tế.")
add_bullet("Cột 'hút_thuốc' được sinh giả lập, không phải dữ liệu thực tế.")
add_bullet("Đây là hệ thống hỗ trợ học tập, không phải công cụ chẩn đoán y tế.")
add_bullet("Chưa có xác thực chéo (cross-validation) hoặc tối ưu siêu tham số toàn diện.")

add_heading("10.3. Hướng phát triển", 2)
add_bullet("Tăng cường dữ liệu từ nhiều nguồn (Hungary, Switzerland, Long Beach) để tăng độ tổng quát.")
add_bullet("Áp dụng các kỹ thuật học sâu nâng cao (CNN, LSTM trên dữ liệu ECG).")
add_bullet("Tích hợp giải thích mô hình (SHAP, LIME) để tăng độ tin cậy.")
add_bullet("Triển khai Docker và CI/CD cho quy trình phát triển chuyên nghiệp.")
add_bullet("Xây dựng ứng dụng di động cho phép theo dõi sức khỏe tim mạch cá nhân.")

# ── Lưu file ──
output_path = os.path.join(
    os.path.dirname(__file__),
    "report",
    "Bao_cao_HeartGuard_AI.docx"
)
doc.save(output_path)
print(f"Đã lưu báo cáo tại: {output_path}")
