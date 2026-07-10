# ─── Module đánh giá và trực quan hóa kết quả ───
# Tính các chỉ số, in kết quả và vẽ biểu đồ đánh giá mô hình

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve
)
from src import THƯ_MỤC_BÁO_CÁO, NGƯỠNG

os.makedirs(THƯ_MỤC_BÁO_CÁO, exist_ok=True)

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'DejaVu Sans', 'Tahoma', 'Segoe UI'],
                     'axes.unicode_minus': False})


# Đánh giá mô hình Keras: dự đoán, tính chỉ số, in kết quả
def đánh_giá_keras(mô_hình, X_test, y_test, tên_mô_hình="ANN"):
    xác_suất = mô_hình.predict(X_test, verbose=0).flatten()
    dự_đoán = (xác_suất >= NGƯỠNG).astype(int)
    kết_quả = _tính_chỉ_số(y_test, xác_suất, dự_đoán)
    _in_kết_quả(tên_mô_hình, kết_quả, y_test, dự_đoán)
    return kết_quả, xác_suất, dự_đoán


# Đánh giá mô hình sklearn: predict_proba, tính chỉ số, in kết quả
def đánh_giá_sklearn(mô_hình, X_test, y_test, tên_mô_hình="Mô hình"):
    xác_suất = mô_hình.predict_proba(X_test)[:, 1]
    dự_đoán = (xác_suất >= NGƯỠNG).astype(int)
    kết_quả = _tính_chỉ_số(y_test, xác_suất, dự_đoán)
    _in_kết_quả(tên_mô_hình, kết_quả, y_test, dự_đoán)
    return kết_quả, xác_suất, dự_đoán


# Đánh giá tất cả mô hình baseline và trả về DataFrame so sánh
def đánh_giá_baseline(các_mô_hình, X_test, y_test):
    bảng = []
    for tên, mô_hình in các_mô_hình.items():
        kq, _, _ = đánh_giá_sklearn(mô_hình, X_test, y_test, tên)
        kq['tên'] = tên
        bảng.append(kq)
    return pd.DataFrame(bảng).set_index('tên')


# Tính toán 5 chỉ số đánh giá chính
def _tính_chỉ_số(y_thật, xác_suất, dự_đoán):
    return {
        'độ_chính_xác': accuracy_score(y_thật, dự_đoán),
        'precision': precision_score(y_thật, dự_đoán, zero_division=0),
        'recall': recall_score(y_thật, dự_đoán, zero_division=0),
        'f1_score': f1_score(y_thật, dự_đoán, zero_division=0),
        'auc_roc': roc_auc_score(y_thật, xác_suất)
    }


# In kết quả đánh giá ra terminal
def _in_kết_quả(tên, kq, y_test, dự_đoán):
    print(f"\n  KẾT QUẢ: {tên}")
    print(f"    Độ chính xác:  {kq['độ_chính_xác']:.4f}")
    print(f"    Độ chính xác dự đoán dương: {kq['precision']:.4f}")
    print(f"    Độ nhạy:                   {kq['recall']:.4f}")
    print(f"    Điểm F1:                   {kq['f1_score']:.4f}")
    print(f"    Diện tích dưới đường ROC:  {kq['auc_roc']:.4f}")
    mt = confusion_matrix(y_test, dự_đoán)
    print(f"    Âm thật={mt[0,0]} Dương giả={mt[0,1]} Âm giả={mt[1,0]} Dương thật={mt[1,1]}")


# Vẽ biểu đồ quá trình huấn luyện (loss + AUC) cho mô hình Keras
def vẽ_quá_trình_huấn_luyện_keras(lịch_sử, tên_tệp="quá_trình_huấn_luyện.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(lịch_sử.history['loss'], 'b-', label='Mất mát trên tập huấn luyện', linewidth=2)
    ax1.plot(lịch_sử.history['val_loss'], 'r-', label='Mất mát trên tập kiểm định', linewidth=2)
    ax1.set_title('Quá trình huấn luyện (giá trị mất mát)')
    ax1.set_xlabel('Số vòng lặp')
    ax1.set_ylabel('Giá trị mất mát')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    if 'auc' in lịch_sử.history:
        ax2.plot(lịch_sử.history['auc'], 'g-', label='AUC trên tập huấn luyện', linewidth=2)
        ax2.plot(lịch_sử.history['val_auc'], 'orange', label='AUC trên tập kiểm định', linewidth=2)
        ax2.set_title('Quá trình huấn luyện (chỉ số AUC)')
        ax2.set_xlabel('Số vòng lặp')
        ax2.set_ylabel('Giá trị AUC')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp))
    plt.close()
    print(f"  Đã lưu {tên_tệp}")


# Vẽ biểu đồ quá trình huấn luyện (loss) cho mô hình sklearn MLPClassifier
def vẽ_quá_trình_huấn_luyện_sklearn(mô_hình, tên_tệp="quá_trình_huấn_luyện.png"):
    if not hasattr(mô_hình, 'loss_curve_') or mô_hình.loss_curve_ is None:
        return
    plt.figure(figsize=(7, 5))
    plt.plot(mô_hình.loss_curve_, 'b-', label='Mất mát trên tập huấn luyện', linewidth=2)
    plt.title('Quá trình huấn luyện mạng nơ-ron')
    plt.xlabel('Số vòng lặp')
    plt.ylabel('Giá trị mất mát')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp))
    plt.close()
    print(f"  Đã lưu {tên_tệp}")


# Vẽ biểu đồ cột so sánh các chỉ số giữa các mô hình baseline
def vẽ_so_sánh_baseline(dữ_liệu_baseline, tên_tệp="so_sánh_baseline.png"):
    dữ_liệu_baseline = dữ_liệu_baseline.copy()
    chỉ_số = ['độ_chính_xác', 'precision', 'recall', 'f1_score', 'auc_roc']
    tên_vn = ['Độ chính xác', 'Độ chính xác\ndương', 'Độ nhạy', 'Chỉ số F1', 'Chỉ số AUC']
    x = np.arange(len(chỉ_số))
    w = 0.35
    plt.figure(figsize=(10, 6))
    for i, (tên, hàng) in enumerate(dữ_liệu_baseline.iterrows()):
        offset = (i - (len(dữ_liệu_baseline) - 1) / 2) * w
        giá_trị = [hàng[c] for c in chỉ_số]
        plt.bar(x + offset, giá_trị, w, label=tên, alpha=0.8)
    plt.xticks(x, tên_vn)
    plt.ylabel('Giá trị')
    plt.title('So sánh các mô hình phân loại')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.ylim(0, 1.05)
    for i in range(len(chỉ_số)):
        for j, (tên, hàng) in enumerate(dữ_liệu_baseline.iterrows()):
            offset = (j - (len(dữ_liệu_baseline) - 1) / 2) * w
            val = hàng[chỉ_số[i]]
            plt.text(i + offset, val + 0.02, f'{val:.2f}', ha='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp))
    plt.close()
    print(f"  Đã lưu {tên_tệp}")


# Vẽ ma trận nhầm lẫn dạng heatmap
def vẽ_ma_trận_nhầm_lẫn(y_test, dự_đoán, tên_tệp="ma_trận_nhầm_lẫn.png"):
    mt = confusion_matrix(y_test, dự_đoán)
    plt.figure(figsize=(7, 5))
    sns.heatmap(mt, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Nguy cơ thấp', 'Nguy cơ cao'],
                yticklabels=['Nguy cơ thấp', 'Nguy cơ cao'])
    plt.title('Ma trận nhầm lẫn')
    plt.xlabel('Dự đoán')
    plt.ylabel('Thực tế')
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp))
    plt.close()
    print(f"  Đã lưu {tên_tệp}")


# Vẽ đường cong ROC kèm chỉ số AUC
def vẽ_đường_cong_roc(y_test, xác_suất, tên_tệp="đường_cong_roc.png"):
    fpr, tpr, _ = roc_curve(y_test, xác_suất)
    auc = roc_auc_score(y_test, xác_suất)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'Mạng nơ-ron (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Mô hình ngẫu nhiên')
    plt.xlim([0, 1]); plt.ylim([0, 1.05])
    plt.xlabel('Tỷ lệ dương tính giả')
    plt.ylabel('Tỷ lệ dương tính thật')
    plt.title('Đường cong ROC')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp))
    plt.close()
    print(f"  Đã lưu {tên_tệp}")


# Vẽ đường cong Precision-Recall
def vẽ_precision_recall(y_test, xác_suất, tên_tệp="đường_cong_precision_recall.png"):
    prec, rec, _ = precision_recall_curve(y_test, xác_suất)
    plt.figure(figsize=(7, 6))
    plt.plot(rec, prec, 'g-', linewidth=2, label='Mạng nơ-ron')
    plt.xlim([0, 1]); plt.ylim([0, 1.05])
    plt.xlabel('Độ nhạy')
    plt.ylabel('Độ chính xác dự đoán dương')
    plt.title('Đường cong độ chính xác – độ nhạy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp))
    plt.close()
    print(f"  Đã lưu {tên_tệp}")
