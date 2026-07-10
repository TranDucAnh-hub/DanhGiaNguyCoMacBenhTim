# ─── Module phân tích khám phá dữ liệu (EDA) ───
# Các hàm vẽ biểu đồ và in thống kê mô tả dữ liệu

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from src import THƯ_MỤC_BÁO_CÁO, NHÃN, TÊN_HIỂN_THỊ, TÊN_NHÃN_HIỂN_THỊ

os.makedirs(THƯ_MỤC_BÁO_CÁO, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0, 'font.size': 11,
                     'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'DejaVu Sans', 'Tahoma', 'Segoe UI'],
                     'axes.unicode_minus': False})


# Lấy tên hiển thị đẹp từ từ điển TÊN_HIỂN_THỊ
def _hiển_thị_tên(cột):
    return TÊN_HIỂN_THỊ.get(cột, cột)


# Vẽ biểu đồ cột phân bố nhãn mục tiêu (số bệnh nhân mỗi lớp)
def vẽ_phân_bố_nhãn(nhãn, tên_tệp="phân_bố_nhãn.png"):
    plt.figure(figsize=(6, 4))
    nhãn_đã_đổi = nhãn.replace(TÊN_NHÃN_HIỂN_THỊ)
    đếm = nhãn_đã_đổi.value_counts()
    màu = ["#4CAF50", "#F44336"]
    plt.bar(đếm.index, đếm.values, color=màu, width=0.5, edgecolor='black')
    for i, v in enumerate(đếm.values):
        plt.text(i, v + 1, str(v), ha='center', fontweight='bold')
    plt.ylabel("Số lượng bệnh nhân")
    plt.title("Phân bố nhãn mục tiêu")
    plt.ylim(0, đếm.max() * 1.2)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp))
    plt.close()
    print(f"  Đã lưu {tên_tệp}")


# Vẽ ma trận tương quan giữa các đặc trưng số (heatmap tam giác trên)
def vẽ_ma_trận_tương_quan(dữ_liệu, tên_tệp="ma_trận_tương_quan.png"):
    cột_số = dữ_liệu.select_dtypes(include=[np.number]).columns
    ma_trận = dữ_liệu[cột_số].corr()
    tên_cột_mới = {c: _hiển_thị_tên(c) for c in ma_trận.columns}
    ma_trận = ma_trận.rename(index=tên_cột_mới, columns=tên_cột_mới)
    plt.figure(figsize=(12, 9))
    mặt_nạ = np.triu(np.ones_like(ma_trận, dtype=bool))
    sns.heatmap(ma_trận, mask=mặt_nạ, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    plt.title("Ma trận tương quan giữa các đặc trưng", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp), dpi=150)
    plt.close()
    print(f"  Đã lưu {tên_tệp}")


# Vẽ boxplot so sánh phân bố từng đặc trưng giữa hai nhóm bệnh
def vẽ_boxplot_theo_nhãn(dữ_liệu, đặc_trưng_số=None, tên_tệp="boxplot_đặc_trưng.png"):
    if đặc_trưng_số is None:
        đặc_trưng_số = ['tuổi', 'huyết_áp_tâm_thu', 'cholesterol', 'nhịp_tim_tối_đa', 'oldpeak']
    n = len(đặc_trưng_số)
    hàng = (n + 2) // 3
    plt.figure(figsize=(5 * min(n, 3), 4 * hàng))
    for i, cột in enumerate(đặc_trưng_số, 1):
        if cột not in dữ_liệu.columns:
            continue
        plt.subplot(hàng, min(n, 3), i)
        dữ_liệu_vẽ = dữ_liệu.copy()
        dữ_liệu_vẽ[NHÃN] = dữ_liệu_vẽ[NHÃN].replace(TÊN_NHÃN_HIỂN_THỊ)
        sns.boxplot(x=NHÃN, y=cột, data=dữ_liệu_vẽ, palette=["#4CAF50", "#F44336"],
                    hue=NHÃN, legend=False)
        plt.xlabel("")
        plt.ylabel(_hiển_thị_tên(cột))
        plt.title(f"Phân bố {_hiển_thị_tên(cột).lower()} theo nhóm bệnh")
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp), dpi=150)
    plt.close()
    print(f"  Đã lưu {tên_tệp}")


# Vẽ histogram phân bố từng đặc trưng, phân màu theo nhóm bệnh
def vẽ_histogram(dữ_liệu, đặc_trưng_số=None, tên_tệp="histogram_đặc_trưng.png"):
    if đặc_trưng_số is None:
        đặc_trưng_số = ['tuổi', 'huyết_áp_tâm_thu', 'cholesterol', 'nhịp_tim_tối_đa', 'oldpeak']
    n = len(đặc_trưng_số)
    hàng = (n + 2) // 3
    plt.figure(figsize=(5 * min(n, 3), 4 * hàng))
    for i, cột in enumerate(đặc_trưng_số, 1):
        if cột not in dữ_liệu.columns:
            continue
        plt.subplot(hàng, min(n, 3), i)
        dữ_liệu_vẽ = dữ_liệu.copy()
        dữ_liệu_vẽ[NHÃN] = dữ_liệu_vẽ[NHÃN].replace(TÊN_NHÃN_HIỂN_THỊ)
        sns.histplot(dữ_liệu_vẽ, x=cột, hue=NHÃN, element='step',
                     palette=["#4CAF50", "#F44336"], bins=25, alpha=0.6)
        plt.xlabel(_hiển_thị_tên(cột))
        plt.title(f"Phân bố {_hiển_thị_tên(cột).lower()}")
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC_BÁO_CÁO, tên_tệp), dpi=150)
    plt.close()
    print(f"  Đã lưu {tên_tệp}")


# In bảng thống kê mô tả (trung bình, độ lệch chuẩn) theo từng nhóm bệnh
def in_thống_kê(dữ_liệu):
    print("\n  Thống kê theo nhóm bệnh:")
    print("-" * 60)
    for nhóm in [0, 1]:
        tên = 'Không mắc bệnh tim' if nhóm == 0 else 'Mắc bệnh tim'
        d = dữ_liệu[dữ_liệu[NHÃN] == nhóm]
        print(f"\n  [{tên}] Số lượng mẫu: {len(d)}")
        for c in ['tuổi', 'huyết_áp_tâm_thu', 'cholesterol', 'nhịp_tim_tối_đa']:
            tên_cột = _hiển_thị_tên(c)
            print(f"    {tên_cột}: Trung bình={d[c].mean():.1f}, Độ lệch chuẩn={d[c].std():.1f}")


# Hàm tổng hợp: chạy toàn bộ quy trình EDA (4 biểu đồ + thống kê)
def phân_tích_eda(dữ_liệu):
    print("\n" + "=" * 55)
    print("PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA)")
    print("=" * 55)
    print(f"  Kích thước: {dữ_liệu.shape[0]} mẫu x {dữ_liệu.shape[1]} đặc trưng")
    vẽ_phân_bố_nhãn(dữ_liệu[NHÃN])
    vẽ_ma_trận_tương_quan(dữ_liệu)
    vẽ_boxplot_theo_nhãn(dữ_liệu)
    vẽ_histogram(dữ_liệu)
    in_thống_kê(dữ_liệu)
