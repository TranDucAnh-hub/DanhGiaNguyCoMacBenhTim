#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Giao diện web tiếng Việt cho hệ thống đánh giá nguy cơ mắc bệnh tim.

Chạy: python app.py
Mở:  http://localhost:5000
"""

from __future__ import annotations

import base64
import io
import os
import sys
import threading
import warnings
from datetime import datetime
from typing import Any

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory
from matplotlib import pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


from src import (  # noqa: E402
    CHIA_DỮ_LIỆU,
    CẤU_HÌNH_ANN,
    ĐẶC_TRƯNG,
    NHÃN,
    NGƯỠNG,
    THƯ_MỤC_BÁO_CÁO,
)
from src.data_preprocessing import (  # noqa: E402
    đọc_dữ_liệu,
    đổi_tên_cột,
    xử_lý_giá_trị_thiếu,
    xử_lý_ngoại_lai,
    xóa_dữ_liệu_trùng,
    thêm_cột_hút_thuốc,
)
from src.model import xây_dựng_ann, xây_dựng_baseline  # noqa: E402
from src.train import cân_bằng_smote, lưu_scaler  # noqa: E402

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024

# Dữ liệu dùng chung sau khi khởi tạo.
KẾT_QUẢ: dict[str, dict[str, Any]] = {}
MÔ_HÌNH: dict[str, Any] = {}
BỘ_CHUẨN_HÓA: StandardScaler | None = None
THỐNG_KÊ_DỮ_LIỆU: dict[str, Any] = {}
MẪU_DỮ_LIỆU: list[dict[str, Any]] = []
ĐÃ_KHỞI_TẠO = False
KHÓA_KHỞI_TẠO = threading.Lock()

TÊN_MÔ_HÌNH = {
    "Logistic Regression": "Hồi quy Logistic",
    "Random Forest": "Rừng ngẫu nhiên",
    "ANN (MLPClassifier)": "Mạng nơ-ron nhân tạo (ANN)",
}

# Quy tắc kiểm tra đầu vào phải khớp đúng mã của bộ dữ liệu Cleveland.
QUY_TẮC_ĐẦU_VÀO: dict[str, dict[str, Any]] = {
    "tuổi": {"kiểu": "int", "min": 18, "max": 100, "nhãn": "Tuổi"},
    "giới_tính": {"kiểu": "int", "choices": [0, 1], "nhãn": "Giới tính"},
    "loại_đau_ngực": {"kiểu": "int", "choices": [1, 2, 3, 4], "nhãn": "Loại đau ngực"},
    "huyết_áp_tâm_thu": {"kiểu": "float", "min": 80, "max": 240, "nhãn": "Huyết áp tâm thu"},
    "cholesterol": {"kiểu": "float", "min": 100, "max": 700, "nhãn": "Cholesterol"},
    "đường_huyết_lúc_đói": {"kiểu": "int", "choices": [0, 1], "nhãn": "Đường huyết lúc đói"},
    "điện_tâm_đồ_nghỉ": {"kiểu": "int", "choices": [0, 1, 2], "nhãn": "Điện tâm đồ lúc nghỉ"},
    "nhịp_tim_tối_đa": {"kiểu": "float", "min": 50, "max": 230, "nhãn": "Nhịp tim tối đa"},
    "đau_thắt_ngực_khi_gắng_sức": {"kiểu": "int", "choices": [0, 1], "nhãn": "Đau thắt ngực khi gắng sức"},
    "oldpeak": {"kiểu": "float", "min": 0, "max": 7, "nhãn": "Mức chênh xuống đoạn ST"},
    "độ_dốc_st": {"kiểu": "int", "choices": [1, 2, 3], "nhãn": "Độ dốc đoạn ST"},
    "số_mạch_máu_chính": {"kiểu": "int", "choices": [0, 1, 2, 3], "nhãn": "Số mạch máu chính"},
    "thalassemia": {"kiểu": "int", "choices": [3, 6, 7], "nhãn": "Kết quả nghiệm pháp Thallium"},
    "hút_thuốc": {"kiểu": "int", "choices": [0, 1], "nhãn": "Tiền sử hút thuốc"},
}

DANH_SÁCH_BIỂU_ĐỒ = [
    ("phân_bố_nhãn.png", "Phân bố nhóm có và không có bệnh tim"),
    ("ma_trận_tương_quan.png", "Mức tương quan giữa các đặc trưng"),
    ("boxplot_đặc_trưng.png", "Phân bố và ngoại lai của các đặc trưng"),
    ("histogram_đặc_trưng.png", "Tần suất các giá trị đặc trưng"),
    ("so_sánh_baseline.png", "So sánh các mô hình cơ sở"),
    ("so_sánh_siêu_tham_số.png", "So sánh cấu hình siêu tham số"),
    ("quá_trình_huấn_luyện.png", "Quá trình huấn luyện mô hình"),
    ("đường_cong_roc.png", "Đường cong ROC"),
    ("đường_cong_precision_recall.png", "Đường cong độ chính xác – độ nhạy"),
]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Tahoma", "Segoe UI"],
        "axes.unicode_minus": False,
    }
)
os.makedirs(THƯ_MỤC_BÁO_CÁO, exist_ok=True)
THƯ_MỤC_DỮ_LIỆU_ĐÃ_XỬ_LÝ = os.path.join(os.path.dirname(__file__), "data", "processed")
TỆP_DỮ_LIỆU_TIẾNG_VIỆT = "du_lieu_tim_hien_thi_tieng_viet.csv"
os.makedirs(THƯ_MỤC_DỮ_LIỆU_ĐÃ_XỬ_LÝ, exist_ok=True)


def _ảnh_base64(fig: Any) -> str:
    """Chuyển một biểu đồ Matplotlib thành chuỗi base64."""
    vùng_nhớ = io.BytesIO()
    fig.savefig(vùng_nhớ, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(vùng_nhớ.getvalue()).decode("ascii")


def _chuẩn_hóa_mẫu_dữ_liệu(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Tạo 12 dòng dữ liệu mẫu với tên và giá trị dễ hiểu."""
    mẫu = df.head(12).copy()
    mẫu = mẫu.rename(
        columns={
            "tuổi": "Tuổi",
            "giới_tính": "Giới tính",
            "loại_đau_ngực": "Đau ngực",
            "huyết_áp_tâm_thu": "Huyết áp",
            "cholesterol": "Cholesterol",
            "nhịp_tim_tối_đa": "Nhịp tim tối đa",
            "mục_tiêu": "Kết quả",
        }
    )
    mẫu["Giới tính"] = mẫu["Giới tính"].map({0: "Nữ", 1: "Nam"})
    mẫu["Đau ngực"] = mẫu["Đau ngực"].map(
        {1: "Điển hình", 2: "Không điển hình", 3: "Không do tim", 4: "Không triệu chứng"}
    )
    mẫu["Kết quả"] = mẫu["Kết quả"].map({0: "Không ghi nhận bệnh", 1: "Có bệnh tim"})
    cột = ["Tuổi", "Giới tính", "Đau ngực", "Huyết áp", "Cholesterol", "Nhịp tim tối đa", "Kết quả"]
    return mẫu[cột].to_dict(orient="records")


def _xuất_dữ_liệu_tiếng_việt(df: pd.DataFrame) -> None:
    """Xuất một bản CSV dễ đọc; không dùng tệp này để huấn luyện mô hình."""
    bản_xuất = df.copy()
    bản_xuất = bản_xuất.rename(columns={
        "tuổi": "Tuổi",
        "giới_tính": "Giới tính",
        "loại_đau_ngực": "Loại đau ngực",
        "huyết_áp_tâm_thu": "Huyết áp tâm thu (mmHg)",
        "cholesterol": "Cholesterol (mg/dL)",
        "đường_huyết_lúc_đói": "Đường huyết lúc đói trên 120 mg/dL",
        "điện_tâm_đồ_nghỉ": "Điện tâm đồ lúc nghỉ",
        "nhịp_tim_tối_đa": "Nhịp tim tối đa",
        "đau_thắt_ngực_khi_gắng_sức": "Đau thắt ngực khi gắng sức",
        "oldpeak": "Mức chênh xuống đoạn ST",
        "độ_dốc_st": "Độ dốc đoạn ST",
        "số_mạch_máu_chính": "Số mạch máu chính",
        "thalassemia": "Nghiệm pháp Thallium",
        "hút_thuốc": "Tiền sử hút thuốc",
        "mục_tiêu": "Kết quả",
    })
    bản_xuất["Giới tính"] = bản_xuất["Giới tính"].map({0: "Nữ", 1: "Nam"})
    bản_xuất["Loại đau ngực"] = bản_xuất["Loại đau ngực"].map({
        1: "Điển hình", 2: "Không điển hình", 3: "Không do tim", 4: "Không triệu chứng"
    })
    bản_xuất["Đường huyết lúc đói trên 120 mg/dL"] = bản_xuất["Đường huyết lúc đói trên 120 mg/dL"].map({0: "Không", 1: "Có"})
    bản_xuất["Điện tâm đồ lúc nghỉ"] = bản_xuất["Điện tâm đồ lúc nghỉ"].map({0: "Bình thường", 1: "Bất thường ST–T", 2: "Phì đại thất trái"})
    bản_xuất["Đau thắt ngực khi gắng sức"] = bản_xuất["Đau thắt ngực khi gắng sức"].map({0: "Không", 1: "Có"})
    bản_xuất["Độ dốc đoạn ST"] = bản_xuất["Độ dốc đoạn ST"].map({1: "Dốc lên", 2: "Bằng phẳng", 3: "Dốc xuống"})
    bản_xuất["Nghiệm pháp Thallium"] = bản_xuất["Nghiệm pháp Thallium"].map({3: "Bình thường", 6: "Khuyết tật cố định", 7: "Khuyết tật có thể hồi phục"})
    bản_xuất["Tiền sử hút thuốc"] = bản_xuất["Tiền sử hút thuốc"].map({0: "Không", 1: "Có"})
    bản_xuất["Kết quả"] = bản_xuất["Kết quả"].map({0: "Không ghi nhận bệnh", 1: "Có bệnh tim"})
    đường_dẫn = os.path.join(THƯ_MỤC_DỮ_LIỆU_ĐÃ_XỬ_LÝ, TỆP_DỮ_LIỆU_TIẾNG_VIỆT)
    bản_xuất.to_csv(đường_dẫn, index=False, encoding="utf-8-sig")


def chạy_pipeline() -> None:
    """Chạy tiền xử lý, huấn luyện và đánh giá các mô hình."""
    global KẾT_QUẢ, MÔ_HÌNH, BỘ_CHUẨN_HÓA, THỐNG_KÊ_DỮ_LIỆU, MẪU_DỮ_LIỆU

    dữ_liệu_gốc = đọc_dữ_liệu()
    số_dòng_gốc = len(dữ_liệu_gốc)
    số_trùng = int(dữ_liệu_gốc.duplicated().sum())
    số_thiếu = int(dữ_liệu_gốc.isna().sum().sum())

    df = đổi_tên_cột(dữ_liệu_gốc.copy())
    df = xóa_dữ_liệu_trùng(df)
    df = xử_lý_giá_trị_thiếu(df)
    df = xử_lý_ngoại_lai(df)
    df = thêm_cột_hút_thuốc(df)

    X = df[ĐẶC_TRƯNG].values
    y = df[NHÃN].astype(int).values
    X_huấn_luyện, X_kiểm_tra, y_huấn_luyện, y_kiểm_tra = train_test_split(
        X,
        y,
        test_size=CHIA_DỮ_LIỆU["test_size"],
        random_state=CHIA_DỮ_LIỆU["random_state"],
        stratify=y,
    )

    bộ_chuẩn_hóa = StandardScaler()
    X_huấn_luyện_chuẩn = bộ_chuẩn_hóa.fit_transform(X_huấn_luyện)
    X_kiểm_tra_chuẩn = bộ_chuẩn_hóa.transform(X_kiểm_tra)
    BỘ_CHUẨN_HÓA = bộ_chuẩn_hóa

    X_cân_bằng, y_cân_bằng = cân_bằng_smote(X_huấn_luyện_chuẩn, y_huấn_luyện)

    mô_hình_mới: dict[str, Any] = {}
    for tên_gốc, mô_hình in xây_dựng_baseline().items():
        mô_hình.fit(X_cân_bằng, y_cân_bằng)
        mô_hình_mới[TÊN_MÔ_HÌNH[tên_gốc]] = mô_hình

    ann = xây_dựng_ann()
    ann.fit(X_cân_bằng, y_cân_bằng)
    mô_hình_mới[TÊN_MÔ_HÌNH["ANN (MLPClassifier)"]] = ann
    MÔ_HÌNH = mô_hình_mới

    kết_quả_mới: dict[str, dict[str, Any]] = {}
    for tên, mô_hình in MÔ_HÌNH.items():
        xác_suất = mô_hình.predict_proba(X_kiểm_tra_chuẩn)[:, 1]
        dự_đoán = (xác_suất >= NGƯỠNG).astype(int)
        ma_trận = confusion_matrix(y_kiểm_tra, dự_đoán, labels=[0, 1])
        kết_quả_mới[tên] = {
            "accuracy": float(accuracy_score(y_kiểm_tra, dự_đoán)),
            "precision": float(precision_score(y_kiểm_tra, dự_đoán, zero_division=0)),
            "recall": float(recall_score(y_kiểm_tra, dự_đoán, zero_division=0)),
            "f1": float(f1_score(y_kiểm_tra, dự_đoán, zero_division=0)),
            "auc": float(roc_auc_score(y_kiểm_tra, xác_suất)),
            "tn": int(ma_trận[0, 0]),
            "fp": int(ma_trận[0, 1]),
            "fn": int(ma_trận[1, 0]),
            "tp": int(ma_trận[1, 1]),
            "xác_suất": xác_suất.tolist(),
            "dự_đoán": dự_đoán.tolist(),
            "y_thật": y_kiểm_tra.tolist(),
        }
    KẾT_QUẢ = kết_quả_mới
    lưu_scaler(bộ_chuẩn_hóa)

    mô_hình_tốt_nhất = max(KẾT_QUẢ, key=lambda tên: KẾT_QUẢ[tên]["auc"])
    THỐNG_KÊ_DỮ_LIỆU = {
        "số_mẫu_gốc": số_dòng_gốc,
        "số_mẫu_sau_làm_sạch": int(len(df)),
        "số_đặc_trưng": len(ĐẶC_TRƯNG),
        "số_giá_trị_thiếu": số_thiếu,
        "số_dòng_trùng": số_trùng,
        "số_mẫu_huấn_luyện": int(len(X_huấn_luyện)),
        "số_mẫu_kiểm_tra": int(len(X_kiểm_tra)),
        "số_mẫu_sau_smote": int(len(X_cân_bằng)),
        "không_bệnh": int((y == 0).sum()),
        "có_bệnh": int((y == 1).sum()),
        "mô_hình_tốt_nhất": mô_hình_tốt_nhất,
        "auc_tốt_nhất": KẾT_QUẢ[mô_hình_tốt_nhất]["auc"],
        "cập_nhật_lúc": datetime.now().strftime("%H:%M %d/%m/%Y"),
    }
    MẪU_DỮ_LIỆU = _chuẩn_hóa_mẫu_dữ_liệu(df)
    _xuất_dữ_liệu_tiếng_việt(df)


def bảo_đảm_đã_khởi_tạo() -> None:
    """Khởi tạo đúng một lần, kể cả khi chạy bằng `flask run`."""
    global ĐÃ_KHỞI_TẠO
    if ĐÃ_KHỞI_TẠO:
        return
    with KHÓA_KHỞI_TẠO:
        if not ĐÃ_KHỞI_TẠO:
            chạy_pipeline()
            ĐÃ_KHỞI_TẠO = True


def vẽ_chart_roc() -> str:
    fig, ax = plt.subplots(figsize=(7.2, 5))
    for tên, kq in KẾT_QUẢ.items():
        fpr, tpr, _ = roc_curve(kq["y_thật"], kq["xác_suất"])
        ax.plot(fpr, tpr, linewidth=2, label=f"{tên} (AUC={kq['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", linewidth=1, label="Dự đoán ngẫu nhiên")
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Tỷ lệ báo động giả", ylabel="Độ nhạy")
    ax.set_title("Khả năng phân biệt hai nhóm của mô hình")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.25)
    return _ảnh_base64(fig)


def vẽ_chart_pr() -> str:
    fig, ax = plt.subplots(figsize=(7.2, 5))
    for tên, kq in KẾT_QUẢ.items():
        độ_chính_xác, độ_nhạy, _ = precision_recall_curve(kq["y_thật"], kq["xác_suất"])
        ax.plot(độ_nhạy, độ_chính_xác, linewidth=2, label=tên)
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Độ nhạy", ylabel="Độ chính xác dự đoán dương")
    ax.set_title("Cân bằng giữa độ chính xác và độ nhạy")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    return _ảnh_base64(fig)


def vẽ_chart_confusion(tên: str) -> str:
    kq = KẾT_QUẢ[tên]
    ma_trận = np.array([[kq["tn"], kq["fp"]], [kq["fn"], kq["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    ảnh = ax.imshow(ma_trận, cmap="Blues")
    for hàng in range(2):
        for cột in range(2):
            ax.text(cột, hàng, str(ma_trận[hàng, cột]), ha="center", va="center", fontsize=16, fontweight="bold")
    ax.set_xticks([0, 1], labels=["Không bệnh", "Có bệnh"])
    ax.set_yticks([0, 1], labels=["Không bệnh", "Có bệnh"])
    ax.set_xlabel("Mô hình dự đoán")
    ax.set_ylabel("Kết quả thực tế")
    ax.set_title(tên)
    fig.colorbar(ảnh, ax=ax, fraction=0.046, pad=0.04)
    return _ảnh_base64(fig)


def vẽ_chart_comparison() -> str:
    chỉ_số = ["accuracy", "precision", "recall", "f1", "auc"]
    tên_việt = ["Độ chính xác", "Độ chính xác\ndự đoán dương", "Độ nhạy", "Điểm F1", "AUC"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(chỉ_số))
    độ_rộng = 0.24
    số_mô_hình = len(KẾT_QUẢ)
    for vị_trí, (tên, kq) in enumerate(KẾT_QUẢ.items()):
        độ_lệch = (vị_trí - (số_mô_hình - 1) / 2) * độ_rộng
        giá_trị = [kq[chỉ_số_tên] for chỉ_số_tên in chỉ_số]
        cột = ax.bar(x + độ_lệch, giá_trị, độ_rộng, label=tên, alpha=0.88)
        for thanh, giá_trị_thanh in zip(cột, giá_trị):
            ax.text(
                thanh.get_x() + thanh.get_width() / 2,
                thanh.get_height() + 0.012,
                f"{giá_trị_thanh * 100:.1f}%",
                ha="center",
                fontsize=7,
            )
    ax.set_xticks(x, labels=tên_việt, fontweight="bold")
    ax.set_ylabel("Tỷ lệ")
    ax.set_title("So sánh hiệu năng trên tập kiểm tra")
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.22, axis="y")
    return _ảnh_base64(fig)


def _đọc_và_kiểm_tra_đầu_vào(data: Any) -> dict[str, int | float]:
    if not isinstance(data, dict):
        raise ValueError("Dữ liệu gửi lên không đúng định dạng JSON.")

    kết_quả: dict[str, int | float] = {}
    lỗi: list[str] = []
    for tên_trường, quy_tắc in QUY_TẮC_ĐẦU_VÀO.items():
        giá_trị_gốc = data.get(tên_trường)
        if giá_trị_gốc is None or str(giá_trị_gốc).strip() == "":
            lỗi.append(f"{quy_tắc['nhãn']}: chưa nhập dữ liệu")
            continue
        try:
            giá_trị = int(giá_trị_gốc) if quy_tắc["kiểu"] == "int" else float(giá_trị_gốc)
        except (TypeError, ValueError):
            lỗi.append(f"{quy_tắc['nhãn']}: phải là số hợp lệ")
            continue

        if "choices" in quy_tắc and giá_trị not in quy_tắc["choices"]:
            lỗi.append(f"{quy_tắc['nhãn']}: giá trị không nằm trong danh sách cho phép")
        if "min" in quy_tắc and giá_trị < quy_tắc["min"]:
            lỗi.append(f"{quy_tắc['nhãn']}: không được nhỏ hơn {quy_tắc['min']}")
        if "max" in quy_tắc and giá_trị > quy_tắc["max"]:
            lỗi.append(f"{quy_tắc['nhãn']}: không được lớn hơn {quy_tắc['max']}")
        kết_quả[tên_trường] = giá_trị

    if lỗi:
        raise ValueError("; ".join(lỗi))
    return kết_quả


def _phân_tích_yếu_tố(data: dict[str, int | float]) -> list[str]:
    """Tạo ghi chú dễ hiểu; đây không phải giải thích nhân quả của mô hình."""
    yếu_tố: list[str] = []
    if data["huyết_áp_tâm_thu"] >= 140:
        yếu_tố.append("Huyết áp tâm thu nhập vào ở mức từ 140 mmHg trở lên")
    if data["cholesterol"] >= 240:
        yếu_tố.append("Cholesterol nhập vào ở mức từ 240 mg/dL trở lên")
    if data["đường_huyết_lúc_đói"] == 1:
        yếu_tố.append("Đường huyết lúc đói được đánh dấu trên 120 mg/dL")
    if data["đau_thắt_ngực_khi_gắng_sức"] == 1:
        yếu_tố.append("Có đau thắt ngực khi gắng sức")
    if data["oldpeak"] >= 2:
        yếu_tố.append("Mức chênh xuống đoạn ST từ 2,0 trở lên")
    if data["số_mạch_máu_chính"] >= 1:
        yếu_tố.append("Có mạch máu chính được phát hiện qua soi huỳnh quang")
    if data["thalassemia"] in (6, 7):
        yếu_tố.append("Nghiệm pháp Thallium có ghi nhận khuyết tật")
    if data["hút_thuốc"] == 1:
        yếu_tố.append("Có tiền sử hút thuốc")
    if not yếu_tố:
        yếu_tố.append("Không có yếu tố cảnh báo nổi bật theo các quy tắc hiển thị đơn giản")
    return yếu_tố


def _mức_nguy_cơ(xác_suất: float) -> tuple[str, str]:
    if xác_suất < 0.30:
        return "Thấp", "thap"
    if xác_suất < 0.50:
        return "Trung bình", "trung-binh"
    if xác_suất < 0.70:
        return "Cao", "cao"
    return "Rất cao", "rat-cao"


def _khuyến_nghị(mức: str) -> list[str]:
    if mức in {"Cao", "Rất cao"}:
        return [
            "Nên đặt lịch khám tại cơ sở y tế để được đánh giá trực tiếp và làm xét nghiệm phù hợp.",
            "Chuẩn bị thông tin thuốc đang dùng, tiền sử gia đình và các lần đo huyết áp gần đây.",
            "Nếu đang đau ngực dữ dội, khó thở, vã mồ hôi hoặc choáng, cần gọi cấp cứu ngay.",
        ]
    if mức == "Trung bình":
        return [
            "Nên kiểm tra lại huyết áp, mỡ máu và trao đổi với nhân viên y tế nếu có triệu chứng.",
            "Duy trì vận động phù hợp, ngủ đủ và hạn chế hút thuốc.",
        ]
    return [
        "Kết quả thấp không loại trừ hoàn toàn bệnh tim; vẫn nên khám định kỳ.",
        "Tiếp tục duy trì lối sống lành mạnh và theo dõi khi xuất hiện triệu chứng mới.",
    ]


@app.route("/")
def index():
    bảo_đảm_đã_khởi_tạo()
    charts = {
        "roc": vẽ_chart_roc(),
        "pr": vẽ_chart_pr(),
        "comparison": vẽ_chart_comparison(),
        "confusion": {tên: vẽ_chart_confusion(tên) for tên in KẾT_QUẢ},
    }
    biểu_đồ_có_sẵn = [
        {"tệp": tệp, "tiêu_đề": tiêu_đề}
        for tệp, tiêu_đề in DANH_SÁCH_BIỂU_ĐỒ
        if os.path.isfile(os.path.join(THƯ_MỤC_BÁO_CÁO, tệp))
    ]
    return render_template(
        "index.html",
        kết_quả=KẾT_QUẢ,
        charts=charts,
        cấu_hình_ann=CẤU_HÌNH_ANN,
        thống_kê=THỐNG_KÊ_DỮ_LIỆU,
        mẫu_dữ_liệu=MẪU_DỮ_LIỆU,
        biểu_đồ=biểu_đồ_có_sẵn,
        ngưỡng=NGƯỠNG,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    bảo_đảm_đã_khởi_tạo()
    try:
        data = _đọc_và_kiểm_tra_đầu_vào(request.get_json(silent=True))
        if BỘ_CHUẨN_HÓA is None:
            raise RuntimeError("Bộ chuẩn hóa chưa sẵn sàng.")

        df = pd.DataFrame([data])
        X = df[ĐẶC_TRƯNG].values
        X_chuẩn = BỘ_CHUẨN_HÓA.transform(X)

        kết_quả_dự_đoán: dict[str, dict[str, Any]] = {}
        for tên, mô_hình in MÔ_HÌNH.items():
            xác_suất = float(mô_hình.predict_proba(X_chuẩn)[0, 1])
            dự_đoán = int(xác_suất >= NGƯỠNG)
            mức, mã_mức = _mức_nguy_cơ(xác_suất)
            kết_quả_dự_đoán[tên] = {
                "xác_suất": round(xác_suất, 4),
                "dự_đoán": dự_đoán,
                "mức": mức,
                "mã_mức": mã_mức,
                "nhãn": "Có nguy cơ" if dự_đoán else "Nguy cơ thấp",
            }

        tên_chính = TÊN_MÔ_HÌNH["ANN (MLPClassifier)"]
        kết_quả_chính = kết_quả_dự_đoán[tên_chính]
        return jsonify(
            {
                "success": True,
                "kết_quả": kết_quả_dự_đoán,
                "tóm_tắt": {
                    "mô_hình_chính": tên_chính,
                    "xác_suất": kết_quả_chính["xác_suất"],
                    "dự_đoán": kết_quả_chính["dự_đoán"],
                    "mức": kết_quả_chính["mức"],
                    "mã_mức": kết_quả_chính["mã_mức"],
                    "yếu_tố_cần_lưu_ý": _phân_tích_yếu_tố(data),
                    "khuyến_nghị": _khuyến_nghị(kết_quả_chính["mức"]),
                    "thời_gian": datetime.now().strftime("%H:%M:%S %d/%m/%Y"),
                },
            }
        )
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Lỗi dự đoán")
        return jsonify({"success": False, "error": "Hệ thống chưa thể dự đoán. Vui lòng kiểm tra lại dữ liệu."}), 500


@app.route("/api/results")
def api_results():
    bảo_đảm_đã_khởi_tạo()
    dữ_liệu = {
        tên: {chỉ_số: kq[chỉ_số] for chỉ_số in ["accuracy", "precision", "recall", "f1", "auc", "tn", "fp", "fn", "tp"]}
        for tên, kq in KẾT_QUẢ.items()
    }
    return jsonify({"success": True, "ngưỡng": NGƯỠNG, "kết_quả": dữ_liệu})


@app.route("/api/dataset-summary")
def api_dataset_summary():
    bảo_đảm_đã_khởi_tạo()
    return jsonify({"success": True, "thống_kê": THỐNG_KÊ_DỮ_LIỆU, "mẫu": MẪU_DỮ_LIỆU})


@app.route("/api/health")
def api_health():
    try:
        bảo_đảm_đã_khởi_tạo()
        return jsonify(
            {
                "success": True,
                "trạng_thái": "Sẵn sàng",
                "số_mô_hình": len(MÔ_HÌNH),
                "số_đặc_trưng": len(ĐẶC_TRƯNG),
            }
        )
    except Exception:
        return jsonify({"success": False, "trạng_thái": "Lỗi khởi tạo"}), 500


@app.route("/download/dataset-vietnamese")
def tải_dữ_liệu_tiếng_việt():
    bảo_đảm_đã_khởi_tạo()
    return send_from_directory(
        THƯ_MỤC_DỮ_LIỆU_ĐÃ_XỬ_LÝ,
        TỆP_DỮ_LIỆU_TIẾNG_VIỆT,
        as_attachment=True,
        download_name="du_lieu_benh_tim_tieng_viet.csv",
    )


@app.route("/figures/<path:filename>")
def figures(filename: str):
    return send_from_directory(THƯ_MỤC_BÁO_CÁO, filename)


@app.errorhandler(404)
def không_tìm_thấy(_error: Any):
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": "Không tìm thấy API được yêu cầu."}), 404
    return "Không tìm thấy trang.", 404


if __name__ == "__main__":
    print("Đang khởi tạo hệ thống HeartGuard AI...")
    bảo_đảm_đã_khởi_tạo()
    print("Mở trình duyệt tại: http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
