# ─── Điều phối chính của toàn bộ pipeline ───
# Kết nối các module: tiền xử lý → EDA → SMOTE → baseline → ANN → đánh giá

import sys, os
sys.path.append(os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_preprocessing import đọc_dữ_liệu, đổi_tên_cột, xóa_dữ_liệu_trùng
from src.data_preprocessing import (xử_lý_ngoại_lai, xử_lý_giá_trị_thiếu,
                                    chuẩn_hóa, thêm_cột_hút_thuốc)
from src.explore import phân_tích_eda
from src.model import xây_dựng_ann, xây_dựng_keras, xây_dựng_baseline
from src.train import huấn_luyện_ann, huấn_luyện_keras, huấn_luyện_baseline, lưu_scaler, cân_bằng_smote
from src.evaluate import (đánh_giá_sklearn, đánh_giá_keras, đánh_giá_baseline,
    vẽ_quá_trình_huấn_luyện_keras, vẽ_quá_trình_huấn_luyện_sklearn, vẽ_so_sánh_baseline,
    vẽ_ma_trận_nhầm_lẫn, vẽ_đường_cong_roc, vẽ_precision_recall)
from src import ĐẶC_TRƯNG, NHÃN, CHIA_DỮ_LIỆU, CẤU_HÌNH_ANN


def main():
    # In tiêu đề
    print("=" * 60)
    print("  ĐỀ TÀI: ĐÁNH GIÁ NGUY CƠ MẮC BỆNH TIM")
    print("  Mô hình: Mạng nơ-ron nhân tạo (ANN) - MLPClassifier/Keras")
    print("=" * 60)

    # Bước 1: Tiền xử lý dữ liệu
    print("\n[1] TIỀN XỬ LÝ DỮ LIỆU")
    print("-" * 40)
    dữ_liệu_gốc = đọc_dữ_liệu()
    print(f"  Dữ liệu gốc: {dữ_liệu_gốc.shape}")
    dữ_liệu_gốc = đổi_tên_cột(dữ_liệu_gốc)
    dữ_liệu_gốc = xóa_dữ_liệu_trùng(dữ_liệu_gốc)
    dữ_liệu_gốc = xử_lý_giá_trị_thiếu(dữ_liệu_gốc)
    dữ_liệu_gốc = xử_lý_ngoại_lai(dữ_liệu_gốc)
    dữ_liệu_gốc = thêm_cột_hút_thuốc(dữ_liệu_gốc)

    # Chia dữ liệu train/test (80/20, stratified)
    X = dữ_liệu_gốc[ĐẶC_TRƯNG].values
    y = dữ_liệu_gốc[NHÃN].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CHIA_DỮ_LIỆU["test_size"],
        random_state=CHIA_DỮ_LIỆU["random_state"],
        stratify=y
    )
    print(f"  Tập train: {X_train.shape[0]} mẫu, Test: {X_test.shape[0]} mẫu")
    # Chuẩn hóa và lưu scaler
    X_train_đã_chuẩn, X_test_đã_chuẩn, bộ_chuẩn_hóa = chuẩn_hóa(X_train, X_test)
    lưu_scaler(bộ_chuẩn_hóa)

    # Bước 2: Phân tích khám phá dữ liệu (EDA)
    print("\n[2] PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA)")
    print("-" * 40)
    phân_tích_eda(dữ_liệu_gốc)

    # Bước 3: Cân bằng dữ liệu bằng SMOTE
    print("\n[+] CÂN BẰNG DỮ LIỆU (SMOTE)")
    print("-" * 40)
    X_train_đã_chuẩn, y_train = cân_bằng_smote(X_train_đã_chuẩn, y_train)

    # Bước 4: Huấn luyện và đánh giá mô hình baseline
    print("\n[3] MÔ HÌNH BASELINE")
    print("-" * 40)
    các_baseline = xây_dựng_baseline()
    các_baseline_đã_train = huấn_luyện_baseline(các_baseline, X_train_đã_chuẩn, y_train)
    kết_quả_baseline = đánh_giá_baseline(các_baseline_đã_train, X_test_đã_chuẩn, y_test)
    vẽ_so_sánh_baseline(kết_quả_baseline)
    print("\n  Bảng so sánh baseline:")
    print(kết_quả_baseline.to_string(float_format=lambda x: f"{x:.4f}"))

    # Bước 5: Xây dựng và huấn luyện mô hình ANN
    print("\n[4] XÂY DỰNG & HUẤN LUYỆN MÔ HÌNH ANN")
    print("-" * 40)

    # Thử dùng Keras trước; nếu không có thì fallback sang sklearn MLPClassifier
    sử_dụng_keras = False
    mô_hình_keras = xây_dựng_keras(số_đầu_vào=X_train.shape[1])
    if mô_hình_keras is not None:
        print("  Kiến trúc: Keras/TensorFlow")
        X_t, X_v, y_t, y_v = train_test_split(
            X_train_đã_chuẩn, y_train, test_size=CẤU_HÌNH_ANN["tỷ_lệ_kiểm_định"],
            random_state=CHIA_DỮ_LIỆU["random_state"], stratify=y_train
        )
        mô_hình, lịch_sử = huấn_luyện_keras(mô_hình_keras, X_t, y_t, X_v, y_v)
        if mô_hình is not None:
            sử_dụng_keras = True
            kết_quả, xác_suất, dự_đoán = đánh_giá_keras(mô_hình, X_test_đã_chuẩn, y_test, "ANN (Keras)")
            vẽ_quá_trình_huấn_luyện_keras(lịch_sử)
    else:
        kích_thước = "→".join(str(x) for x in CẤU_HÌNH_ANN["lớp_ẩn"])
        print(f"  Kiến trúc: MLPClassifier (sklearn) — {len(CẤU_HÌNH_ANN['lớp_ẩn'])} lớp ẩn {kích_thước}")
        print("  Kỹ thuật: L2 regularization, adaptive learning rate, early stopping")

    if not sử_dụng_keras:
        mô_hình_skl = xây_dựng_ann()
        mô_hình_skl = huấn_luyện_ann(mô_hình_skl, X_train_đã_chuẩn, y_train)
        kết_quả, xác_suất, dự_đoán = đánh_giá_sklearn(mô_hình_skl, X_test_đã_chuẩn, y_test, "ANN (MLPClassifier)")
        vẽ_quá_trình_huấn_luyện_sklearn(mô_hình_skl)

    # Bước 6: Trực quan hóa kết quả
    print("\n[5] TRỰC QUAN HÓA KẾT QUẢ")
    print("-" * 40)
    vẽ_ma_trận_nhầm_lẫn(y_test, dự_đoán)
    vẽ_đường_cong_roc(y_test, xác_suất)
    vẽ_precision_recall(y_test, xác_suất)

    # Bước 7: Dự đoán trên dữ liệu bệnh nhân mẫu
    print("\n[6] DỰ ĐOÁN TRÊN BỆNH NHÂN MẪU")
    print("-" * 40)
    dữ_liệu_mẫu = _tạo_dữ_liệu_mẫu()
    dữ_liệu_mẫu_đã_chuẩn = bộ_chuẩn_hóa.transform(dữ_liệu_mẫu[ĐẶC_TRƯNG].values)
    if sử_dụng_keras:
        xác_suất_mẫu = np.asarray(mô_hình.predict(dữ_liệu_mẫu_đã_chuẩn, verbose=0)).reshape(-1)
    else:
        xác_suất_mẫu = mô_hình_skl.predict_proba(dữ_liệu_mẫu_đã_chuẩn)[:, 1]

    for i in range(len(dữ_liệu_mẫu)):
        xs = xác_suất_mẫu[i]
        nguy_cơ = "THẤP" if xs < 0.5 else "CAO"
        mức_độ = "rất cao" if xs >= 0.7 else ("cao" if xs >= 0.5 else ("trung bình" if xs >= 0.3 else "thấp"))
        print(f"\n  Bệnh nhân {i+1}: Tuổi {dữ_liệu_mẫu.iloc[i]['tuổi']}")
        print(f"    Xác suất bệnh tim: {xs:.2%}")
        print(f"    Nguy cơ: {mức_độ.upper()} → {nguy_cơ}")

    # In tổng kết
    print("\n" + "=" * 60)
    print("  HOÀN TẤT!")
    print(f"  Độ chính xác: {kết_quả['độ_chính_xác']:.2%}")
    print(f"  Độ chính xác dự đoán dương: {kết_quả['precision']:.2%}")
    print(f"  Độ nhạy:                   {kết_quả['recall']:.2%}")
    print(f"  Điểm F1:                   {kết_quả['f1_score']:.2%}")
    print(f"  Diện tích dưới đường ROC:  {kết_quả['auc_roc']:.4f}")
    print(f"  Biểu đồ đã lưu tại: report/figures/")
    print("=" * 60)
    print("\n  So sánh với baseline:")
    for tên, hàng in kết_quả_baseline.iterrows():
        print(f"    {tên:25s}: Acc={hàng['độ_chính_xác']:.2%}, AUC={hàng['auc_roc']:.4f}")

    return kết_quả


# Tạo 8 bệnh nhân mẫu với các chỉ số lâm sàng khác nhau để dự đoán thử
def _tạo_dữ_liệu_mẫu():
    return pd.DataFrame({
        'tuổi': [52, 58, 45, 63, 38, 70, 48, 55],
        'giới_tính': [1, 0, 1, 1, 0, 1, 0, 1],
        'loại_đau_ngực': [2, 4, 3, 4, 2, 4, 3, 4],
        'huyết_áp_tâm_thu': [125, 100, 130, 145, 120, 130, 120, 140],
        'cholesterol': [212, 248, 234, 233, 210, 322, 275, 217],
        'đường_huyết_lúc_đói': [0, 0, 0, 1, 0, 0, 0, 0],
        'điện_tâm_đồ_nghỉ': [1, 0, 0, 0, 1, 1, 1, 1],
        'nhịp_tim_tối_đa': [168, 122, 175, 150, 170, 109, 139, 111],
        'đau_thắt_ngực_khi_gắng_sức': [0, 0, 0, 0, 0, 1, 0, 1],
        'oldpeak': [1.0, 1.0, 0.6, 2.3, 0.0, 2.4, 0.2, 5.6],
        'độ_dốc_st': [3, 2, 2, 1, 3, 2, 3, 1],
        'số_mạch_máu_chính': [2, 0, 0, 0, 0, 3, 0, 0],
        'thalassemia': [7, 6, 6, 3, 6, 6, 6, 7],
        'hút_thuốc': [1, 0, 1, 0, 0, 1, 0, 1]  # 1 = có hút thuốc, 0 = không
    })


if __name__ == "__main__":
    main()
