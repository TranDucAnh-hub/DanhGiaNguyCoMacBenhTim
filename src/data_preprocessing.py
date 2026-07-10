# ─── Module tiền xử lý dữ liệu ───
# Các hàm đọc, làm sạch, chuẩn hóa và chia tách dữ liệu

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src import ĐƯỜNG_DẪN_DỮ_LIỆU_THÔ, ĐƯỜNG_DẪN_SCALER, ÁNH_XẠ_CỘT, ĐẶC_TRƯNG, NHÃN, CHIA_DỮ_LIỆU, TÊN_HIỂN_THỊ


# Đọc tệp CSV chứa dữ liệu gốc
def đọc_dữ_liệu(đường_dẫn=None):
    if đường_dẫn is None:
        đường_dẫn = ĐƯỜNG_DẪN_DỮ_LIỆU_THÔ
    return pd.read_csv(đường_dẫn)


# Đổi tên cột từ tiếng Anh sang tiếng Việt để dễ đọc
def đổi_tên_cột(dữ_liệu):
    return dữ_liệu.rename(columns=ÁNH_XẠ_CỘT)


# Loại bỏ các dòng dữ liệu trùng lặp
def xóa_dữ_liệu_trùng(dữ_liệu):
    số_trước = len(dữ_liệu)
    dữ_liệu = dữ_liệu.drop_duplicates()
    print(f"  Đã loại bỏ {số_trước - len(dữ_liệu)} dòng trùng lặp")
    return dữ_liệu


# Xử lý giá trị thiếu bằng cách điền median (trung vị) cho từng cột
def xử_lý_giá_trị_thiếu(dữ_liệu):
    số_trước = dữ_liệu.isna().sum().sum()
    if số_trước == 0:
        return dữ_liệu
    for cột in dữ_liệu.columns:
        if dữ_liệu[cột].isna().any():
            giá_trị = dữ_liệu[cột].median()
            dữ_liệu[cột] = dữ_liệu[cột].fillna(giá_trị)
            print(f"  - {cột}: {dữ_liệu[cột].isna().sum()} giá trị thiếu → điền median ({giá_trị})")
    print(f"  Đã xử lý {số_trước} giá trị thiếu")
    return dữ_liệu


# Sinh cột 'hút_thuốc' giả lập dựa trên tuổi và giới tính
# Dùng phân bố xác suất thực tế: nam ~35%, nữ ~12%, đỉnh hút thuốc ở tuổi 40-55
def thêm_cột_hút_thuốc(dữ_liệu, seed=42):
    rs = np.random.RandomState(seed)
    kết_quả = []
    for _, hàng in dữ_liệu.iterrows():
        tuổi, gt = hàng['tuổi'], hàng['giới_tính']
        if gt == 1:
            xs = 0.35 * np.exp(-0.5 * ((tuổi - 45) / 30) ** 2)
        else:
            xs = 0.12 * np.exp(-0.5 * ((tuổi - 40) / 30) ** 2)
        kết_quả.append(1 if rs.rand() < xs else 0)
    dữ_liệu['hút_thuốc'] = kết_quả
    số_hút = sum(kết_quả)
    print(f"  Đã thêm cột 'hút_thuốc': {số_hút}/{len(dữ_liệu)} người hút ({số_hút/len(dữ_liệu):.1%})")
    return dữ_liệu


# Phát hiện và giới hạn (clip) giá trị ngoại lai bằng phương pháp IQR
def xử_lý_ngoại_lai(dữ_liệu):
    cột_số = ['tuổi', 'huyết_áp_tâm_thu', 'cholesterol', 'nhịp_tim_tối_đa', 'oldpeak']
    for cột in cột_số:
        if cột in dữ_liệu.columns:
            Q1, Q3 = dữ_liệu[cột].quantile(0.25), dữ_liệu[cột].quantile(0.75)
            IQR = Q3 - Q1
            dưới, trên = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
            n = len(dữ_liệu[(dữ_liệu[cột] < dưới) | (dữ_liệu[cột] > trên)])
            if n > 0:
                print(f"  - {cột}: {n} giá trị ngoại lai (đã giới hạn)")
                dữ_liệu[cột] = dữ_liệu[cột].clip(dưới, trên)
    return dữ_liệu


# Chuẩn hóa dữ liệu bằng StandardScaler (Z-score)
def chuẩn_hóa(X_train, X_test):
    scaler = StandardScaler()
    X_train_đã_chuẩn = scaler.fit_transform(X_train)
    X_test_đã_chuẩn = scaler.transform(X_test)
    joblib.dump(scaler, ĐƯỜNG_DẪN_SCALER)
    return X_train_đã_chuẩn, X_test_đã_chuẩn, scaler


# Chia dữ liệu thành tập huấn luyện (80%) và tập kiểm tra (20%) có phân tầng
def chia_dữ_liệu(dữ_liệu):
    X = dữ_liệu[ĐẶC_TRƯNG]
    y = dữ_liệu[NHÃN]
    strat = y if CHIA_DỮ_LIỆU["stratify"] else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CHIA_DỮ_LIỆU["test_size"],
        random_state=CHIA_DỮ_LIỆU["random_state"], stratify=strat
    )
    print(f"  Tập huấn luyện: {X_train.shape}")
    print(f"  Tập kiểm tra:   {X_test.shape}")
    return X_train, X_test, y_train, y_test


# Tải scaler đã lưu từ tệp
def tải_scaler():
    return joblib.load(ĐƯỜNG_DẪN_SCALER)


# Hàm tổng hợp: chạy toàn bộ pipeline tiền xử lý
def tiền_xử_lý():
    dữ_liệu = đọc_dữ_liệu()
    print(f"  Dữ liệu gốc: {dữ_liệu.shape}")
    dữ_liệu = đổi_tên_cột(dữ_liệu)
    dữ_liệu = xóa_dữ_liệu_trùng(dữ_liệu)
    dữ_liệu = xử_lý_giá_trị_thiếu(dữ_liệu)
    dữ_liệu = xử_lý_ngoại_lai(dữ_liệu)
    dữ_liệu = thêm_cột_hút_thuốc(dữ_liệu)
    X_train, X_test, y_train, y_test = chia_dữ_liệu(dữ_liệu)
    X_train_s, X_test_s, scaler = chuẩn_hóa(X_train, X_test)
    return X_train_s, X_test_s, y_train, y_test, scaler
