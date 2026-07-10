# ─── Module tìm kiếm siêu tham số ───
# Định nghĩa các cấu hình ANN khác nhau, huấn luyện và so sánh kết quả

import sys, os, json, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src import ĐẶC_TRƯNG, NHÃN, CHIA_DỮ_LIỆU
from src.data_preprocessing import (đọc_dữ_liệu, đổi_tên_cột, xóa_dữ_liệu_trùng,
                                     xử_lý_giá_trị_thiếu, xử_lý_ngoại_lai,
                                     thêm_cột_hút_thuốc, chuẩn_hóa)
from src.train import cân_bằng_smote

THƯ_MỤC_KẾT_QUẢ = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                'report', 'figures')
os.makedirs(THƯ_MỤC_KẾT_QUẢ, exist_ok=True)

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'DejaVu Sans', 'Tahoma', 'Segoe UI'],
                     'axes.unicode_minus': False})

# ─── Định nghĩa các cấu hình thử nghiệm ───
DANH_SÁCH_CẤU_HÌNH = [
    {
        "tên": "Baseline (32→16→8)",
        "lớp_ẩn": [32, 16, 8],
        "học_tập": 0.001,
        "batch_size": 16,
        "dropout": 0.3,
        "mô_tả": "Kiến trúc mặc định"
    },
    {
        "tên": "Đơn giản (16→8)",
        "lớp_ẩn": [16, 8],
        "học_tập": 0.001,
        "batch_size": 16,
        "dropout": 0.3,
        "mô_tả": "Giảm số lớp ẩn"
    },
    {
        "tên": "Mở rộng (64→32→16)",
        "lớp_ẩn": [64, 32, 16],
        "học_tập": 0.001,
        "batch_size": 16,
        "dropout": 0.3,
        "mô_tả": "Tăng số nơ-ron mỗi lớp"
    },
    {
        "tên": "Sâu hơn (32→16→8→4)",
        "lớp_ẩn": [32, 16, 8, 4],
        "học_tập": 0.001,
        "batch_size": 16,
        "dropout": 0.3,
        "mô_tả": "Thêm một lớp ẩn thứ tư"
    },
    {
        "tên": "LR thấp (0.0005)",
        "lớp_ẩn": [32, 16, 8],
        "học_tập": 0.0005,
        "batch_size": 16,
        "dropout": 0.3,
        "mô_tả": "Giảm tốc độ học"
    },
    {
        "tên": "Dropout 0.5",
        "lớp_ẩn": [32, 16, 8],
        "học_tập": 0.001,
        "batch_size": 16,
        "dropout": 0.5,
        "mô_tả": "Tăng dropout lên 50%"
    },
]


def chuẩn_bị_dữ_liệu():
    """Tải và tiền xử lý dữ liệu, trả về train/test đã chuẩn hóa + SMOTE."""
    df = đọc_dữ_liệu()
    df = đổi_tên_cột(df)
    df = xóa_dữ_liệu_trùng(df)
    df = xử_lý_giá_trị_thiếu(df)
    df = xử_lý_ngoại_lai(df)
    df = thêm_cột_hút_thuốc(df)

    X = df[ĐẶC_TRƯNG].values
    y = df[NHÃN].values
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=CHIA_DỮ_LIỆU["test_size"],
        random_state=CHIA_DỮ_LIỆU["random_state"], stratify=y
    )
    X_tr_sc, X_te_sc, _ = chuẩn_hóa(X_tr, X_te)
    X_tr_sc, y_tr = cân_bằng_smote(X_tr_sc, y_tr)
    return X_tr_sc, X_te_sc, y_tr, y_te


def huấn_luyện_và_đánh_giá(cấu_hình, X_train, X_test, y_train, y_test):
    """Xây dựng MLPClassifier với cấu hình cho trước, huấn luyện và đánh giá."""
    mô_hình = MLPClassifier(
        hidden_layer_sizes=tuple(cấu_hình["lớp_ẩn"]),
        activation='relu', solver='adam',
        alpha=0.001,
        batch_size=cấu_hình["batch_size"],
        learning_rate_init=cấu_hình["học_tập"],
        learning_rate='adaptive',
        max_iter=150, shuffle=True,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=15,
        verbose=False
    )
    mô_hình.fit(X_train, y_train)

    xác_suất = mô_hình.predict_proba(X_test)[:, 1]
    dự_đoán = mô_hình.predict(X_test)

    return {
        'độ_chính_xác': accuracy_score(y_test, dự_đoán),
        'precision': precision_score(y_test, dự_đoán, zero_division=0),
        'recall': recall_score(y_test, dự_đoán, zero_division=0),
        'f1_score': f1_score(y_test, dự_đoán, zero_division=0),
        'auc_roc': roc_auc_score(y_test, xác_suất),
        'số_vòng_lặp': mô_hình.n_iter_,
    }, xác_suất, dự_đoán, mô_hình


def chạy_thí_nghiệm():
    """Chạy tất cả cấu hình và trả về DataFrame kết quả."""
    print("=" * 60)
    print("  THỬ NGHIỆM SIÊU THAM SỐ ANN")
    print("=" * 60)

    X_train, X_test, y_train, y_test = chuẩn_bị_dữ_liệu()
    print(f"\n  Dữ liệu: {X_train.shape[0]} train, {X_test.shape[0]} test\n")

    kết_quả = []
    for cfg in DANH_SÁCH_CẤU_HÌNH:
        print(f"  [{cfg['tên']}] — {cfg['mô_tả']}")
        kq, _, _, _ = huấn_luyện_và_đánh_giá(cfg, X_train, X_test, y_train, y_test)
        kq['cấu_hình'] = cfg['tên']
        kq['mô_tả'] = cfg['mô_tả']
        kq['kiến_trúc'] = '→'.join(str(x) for x in cfg['lớp_ẩn'])
        kq['học_tập'] = cfg['học_tập']
        kq['batch_size'] = cfg['batch_size']
        kq['dropout'] = cfg['dropout']
        kq['số_lớp_ẩn'] = len(cfg['lớp_ẩn'])
        print(f"    Acc={kq['độ_chính_xác']:.2%}, AUC={kq['auc_roc']:.4f}, "
              f"Prec={kq['precision']:.2%}, Rec={kq['recall']:.2%}, "
              f"F1={kq['f1_score']:.2%}, Epoch={kq['số_vòng_lặp']}")
        kết_quả.append(kq)

    df = pd.DataFrame(kết_quả)
    cols = ['cấu_hình', 'mô_tả', 'kiến_trúc', 'học_tập', 'batch_size',
            'dropout', 'số_lớp_ẩn', 'độ_chính_xác', 'precision', 'recall',
            'f1_score', 'auc_roc', 'số_vòng_lặp']
    df = df[cols].set_index('cấu_hình')
    df.to_csv(os.path.join(THƯ_MỤC_KẾT_QUẢ, 'so_sánh_siêu_tham_số.csv'))
    print(f"\n  Đã lưu kết quả tại report/figures/so_sánh_siêu_tham_số.csv")
    return df


def vẽ_so_sánh_siêu_tham_số(df):
    """Vẽ biểu đồ so sánh các chỉ số giữa các cấu hình."""
    chỉ_số = ['độ_chính_xác', 'precision', 'recall', 'f1_score', 'auc_roc']
    tên_vn = ['Độ chính\nxác', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(chỉ_số))
    w = 0.12
    màu = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800', '#607D8B']

    for i, (tên, hàng) in enumerate(df.iterrows()):
        offset = (i - (len(df) - 1) / 2) * w
        giá_trị = [hàng[c] for c in chỉ_số]
        bars = ax.bar(x + offset, giá_trị, w, label=tên, color=màu[i], alpha=0.85)
        for bar, val in zip(bars, giá_trị):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                    f'{val:.2%}', ha='center', fontsize=7, rotation=45)

    ax.set_xticks(x)
    ax.set_xticklabels(tên_vn, fontweight='bold')
    ax.set_ylabel('Giá trị', fontweight='bold')
    ax.set_title('So sánh hiệu suất các cấu hình ANN', fontweight='bold', fontsize=14)
    ax.legend(loc='lower left', fontsize=8, ncol=2)
    ax.set_ylim(0, 1.08)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    đường_dẫn = os.path.join(THƯ_MỤC_KẾT_QUẢ, 'so_sánh_siêu_tham_số.png')
    plt.savefig(đường_dẫn, dpi=150)
    plt.close()
    print(f"  Đã lưu biểu đồ tại {đường_dẫn}")


def in_bảng_so_sánh(df):
    """In bảng so sánh dạng markdown."""
    print("\n  BẢNG SO SÁNH SIÊU THAM SỐ")
    print("  " + "=" * 100)
    header = f"  {'Cấu hình':<22} {'Kiến trúc':<18} {'LR':<8} {'Drop':<6} {'Acc':<8} {'Prec':<8} {'Recall':<8} {'F1':<8} {'AUC':<8} {'Epoch':<6}"
    print(header)
    print("  " + "-" * 100)
    for tên, hàng in df.iterrows():
        print(f"  {tên:<22} {hàng['kiến_trúc']:<18} {hàng['học_tập']:<8} "
              f"{hàng['dropout']:<6} {hàng['độ_chính_xác']:.2%}     "
              f"{hàng['precision']:.2%}     {hàng['recall']:.2%}     "
              f"{hàng['f1_score']:.2%}     {hàng['auc_roc']:.4f}    "
              f"{hàng['số_vòng_lặp']:<6}")
    print("  " + "=" * 100)


if __name__ == "__main__":
    df = chạy_thí_nghiệm()
    in_bảng_so_sánh(df)
    vẽ_so_sánh_siêu_tham_số(df)
    print("\n  Hoàn tất thử nghiệm siêu tham số!")
