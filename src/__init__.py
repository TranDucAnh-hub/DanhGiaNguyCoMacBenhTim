# ─── Module cấu hình toàn cục ───
# Chứa tất cả hằng số, đường dẫn, ánh xạ cột và tham số mô hình
# Các module khác import từ file này để dùng chung cấu hình

import os

# Đường dẫn gốc của project (tự động phát hiện)
ĐƯỜNG_DẪN_GỐC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Đường dẫn đến các tệp dữ liệu và mô hình
ĐƯỜNG_DẪN_DỮ_LIỆU_THÔ   = os.path.join(ĐƯỜNG_DẪN_GỐC, "data", "raw", "tim.csv")
ĐƯỜNG_DẪN_MÔ_HÌNH_KERAS  = os.path.join(ĐƯỜNG_DẪN_GỐC, "data", "processed", "mô_hình_ann.keras")
ĐƯỜNG_DẪN_MÔ_HÌNH_SKL    = os.path.join(ĐƯỜNG_DẪN_GỐC, "data", "processed", "mô_hình_ann_sklearn.pkl")
ĐƯỜNG_DẪN_SCALER         = os.path.join(ĐƯỜNG_DẪN_GỐC, "data", "processed", "scaler.pkl")
THƯ_MỤC_BÁO_CÁO          = os.path.join(ĐƯỜNG_DẪN_GỐC, "report", "figures")

# Ánh xạ tên cột từ tiếng Anh (gốc) sang tiếng Việt
ÁNH_XẠ_CỘT = {
    'age': 'tuổi', 'sex': 'giới_tính', 'cp': 'loại_đau_ngực',
    'trestbps': 'huyết_áp_tâm_thu', 'chol': 'cholesterol',
    'fbs': 'đường_huyết_lúc_đói', 'restecg': 'điện_tâm_đồ_nghỉ',
    'thalach': 'nhịp_tim_tối_đa', 'exang': 'đau_thắt_ngực_khi_gắng_sức',
    'oldpeak': 'oldpeak', 'slope': 'độ_dốc_st', 'ca': 'số_mạch_máu_chính',
    'thal': 'thalassemia', 'target': 'mục_tiêu'
}

# Danh sách các đặc trưng đầu vào (dùng để trích xuất từ DataFrame)
ĐẶC_TRƯNG = ['tuổi', 'giới_tính', 'loại_đau_ngực', 'huyết_áp_tâm_thu',
             'cholesterol', 'đường_huyết_lúc_đói', 'điện_tâm_đồ_nghỉ',
             'nhịp_tim_tối_đa', 'đau_thắt_ngực_khi_gắng_sức', 'oldpeak',
             'độ_dốc_st', 'số_mạch_máu_chính', 'thalassemia', 'hút_thuốc']
NHÃN = 'mục_tiêu'  # Tên cột chứa nhãn mục tiêu

# Tên hiển thị đẹp cho từng cột (dùng trong biểu đồ và output)
TÊN_HIỂN_THỊ = {
    'tuổi': 'Tuổi', 'giới_tính': 'Giới tính', 'loại_đau_ngực': 'Loại đau ngực',
    'huyết_áp_tâm_thu': 'Huyết áp tâm thu', 'cholesterol': 'Cholesterol',
    'đường_huyết_lúc_đói': 'Đường huyết lúc đói', 'điện_tâm_đồ_nghỉ': 'Điện tâm đồ nghỉ',
    'nhịp_tim_tối_đa': 'Nhịp tim tối đa', 'đau_thắt_ngực_khi_gắng_sức': 'Đau thắt ngực khi gắng sức',
    'oldpeak': 'Chỉ số Oldpeak', 'độ_dốc_st': 'Độ dốc đoạn ST',
    'hút_thuốc': 'Tiền sử hút thuốc',
    'số_mạch_máu_chính': 'Số mạch máu chính', 'thalassemia': 'Kết quả nghiệm pháp Thallium',
    'mục_tiêu': 'Mục tiêu'
}
TÊN_NHÃN_HIỂN_THỊ = {0: 'Không mắc bệnh', 1: 'Mắc bệnh tim'}

# Cấu hình chia dữ liệu và ngưỡng quyết định
CHIA_DỮ_LIỆU = {"test_size": 0.2, "random_state": 42, "stratify": True}
NGƯỠNG = 0.5  # Ngưỡng phân lớp: >= 0.5 là nguy cơ cao

# Cấu hình mạng nơ-ron nhân tạo (kiến trúc & siêu tham số)
CẤU_HÌNH_ANN = {
    "lớp_ẩn": [32, 16, 8],  # 3 lớp ẩn giảm dần
    "kích_hoạt": "relu",
    "batch_size": 16,
    "epochs": 150,
    "tỷ_lệ_kiểm_định": 0.2,  # Tỷ lệ dùng làm tập validation
    "dừng_sớm": 15,  # Early stopping patience
    "học_tập": 0.001,
    "dropout": 0.3,
    "reg_l2": 0.001
}

# Cấu hình các mô hình baseline để so sánh
CẤU_HÌNH_BASELINE = {
    "Logistic Regression": {"C": 1.0, "max_iter": 1000, "random_state": 42},
    "Random Forest": {"n_estimators": 100, "max_depth": 10, "random_state": 42}
}
