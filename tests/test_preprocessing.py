# ─── Kiểm thử module tiền xử lý dữ liệu ───
# Đảm bảo các hàm xử lý hoạt động đúng trên dữ liệu thực và giả lập

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
from src.data_preprocessing import (
    đọc_dữ_liệu, đổi_tên_cột, xóa_dữ_liệu_trùng,
    xử_lý_ngoại_lai, xử_lý_giá_trị_thiếu, chuẩn_hóa, chia_dữ_liệu,
    thêm_cột_hút_thuốc
)
from src import ÁNH_XẠ_CỘT, ĐẶC_TRƯNG, NHÃN


# Kiểm tra đọc dữ liệu từ tệp CSV gốc (14 cột)
def test_đọc_dữ_liệu():
    dữ_liệu = đọc_dữ_liệu()
    assert isinstance(dữ_liệu, pd.DataFrame)
    assert dữ_liệu.shape[1] == 14


# Kiểm tra đổi tên cột từ tiếng Anh sang tiếng Việt
def test_đổi_tên_cột():
    dữ_liệu = pd.DataFrame(columns=ÁNH_XẠ_CỘT.keys())
    dữ_liệu_vi = đổi_tên_cột(dữ_liệu)
    assert list(dữ_liệu_vi.columns) == list(ÁNH_XẠ_CỘT.values())


# Kiểm tra xóa dòng trùng lặp
def test_xóa_dữ_liệu_trùng():
    dữ_liệu = pd.DataFrame({"a": [1, 1, 2], "b": [1, 1, 2]})
    dữ_liệu_sạch = xóa_dữ_liệu_trùng(dữ_liệu)
    assert len(dữ_liệu_sạch) == 2


# Kiểm tra xử lý ngoại lai: giá trị quá lớn/nhỏ bị giới hạn về biên IQR
def test_xử_lý_ngoại_lai():
    np.random.seed(42)
    dữ_liệu = pd.DataFrame({
        "tuổi": np.random.normal(50, 10, 100).tolist() + [200, -50],
        "huyết_áp_tâm_thu": np.random.normal(130, 15, 102),
    })
    dữ_liệu_xl = xử_lý_ngoại_lai(dữ_liệu)
    assert dữ_liệu_xl["tuổi"].max() < 200
    assert dữ_liệu_xl["tuổi"].min() > -50


# Kiểm tra xử lý giá trị thiếu: NaN được điền bằng median
def test_xử_lý_giá_trị_thiếu():
    dữ_liệu = pd.DataFrame({"a": [1, 2, None, 4], "b": [5, None, 7, 8]})
    dữ_liệu_sạch = xử_lý_giá_trị_thiếu(dữ_liệu)
    assert dữ_liệu_sạch.isna().sum().sum() == 0
    assert dữ_liệu_sạch["a"].iloc[2] == dữ_liệu["a"].median()


# Kiểm tra sinh cột hút_thuốc: cột mới là nhị phân 0/1
def test_thêm_cột_hút_thuốc():
    dữ_liệu = pd.DataFrame({'tuổi': [30, 50, 70], 'giới_tính': [1, 0, 1], 'a': [1, 2, 3]})
    dữ_liệu = thêm_cột_hút_thuốc(dữ_liệu, seed=42)
    assert 'hút_thuốc' in dữ_liệu.columns
    assert set(dữ_liệu['hút_thuốc'].unique()).issubset({0, 1})
    assert dữ_liệu['hút_thuốc'].dtype in (int, 'int64', 'int32')


# Kiểm tra chuẩn hóa: kết quả có mean ≈ 0 và std ≈ 1
def test_chuẩn_hóa():
    X_train = np.random.rand(80, 5)
    X_test = np.random.rand(20, 5)
    X_train_s, X_test_s, scaler = chuẩn_hóa(X_train, X_test)
    assert X_train_s.shape == X_train.shape
    assert X_test_s.shape == X_test.shape
    assert np.abs(X_train_s.mean()) < 1e-10
    assert np.abs(X_train_s.std() - 1) < 1e-10


# Kiểm tra chia dữ liệu: 80% cho huấn luyện, 20% cho kiểm tra
def test_chia_dữ_liệu():
    n_cols = len(ĐẶC_TRƯNG) + 1
    dữ_liệu = pd.DataFrame(np.random.rand(100, n_cols))
    dữ_liệu.columns = ĐẶC_TRƯNG + [NHÃN]
    dữ_liệu[NHÃN] = (dữ_liệu[NHÃN] > 0.5).astype(int)
    X_train, X_test, y_train, y_test = chia_dữ_liệu(dữ_liệu)
    assert len(X_train) == 80


# Kiểm tra pipeline đầy đủ trên dữ liệu thực tế: tất cả ĐẶC_TRƯNG phải có mặt
def test_pipeline_từ_tệp_thực_tế():
    dữ_liệu = đọc_dữ_liệu()
    dữ_liệu = đổi_tên_cột(dữ_liệu)
    dữ_liệu = xóa_dữ_liệu_trùng(dữ_liệu)
    dữ_liệu = xử_lý_ngoại_lai(dữ_liệu)
    dữ_liệu = thêm_cột_hút_thuốc(dữ_liệu)
    assert not dữ_liệu.empty
    assert NHÃN in dữ_liệu.columns
    for cột in ĐẶC_TRƯNG:
        assert cột in dữ_liệu.columns


# Kiểm tra hàm tiền_xử_lý tổng hợp không bị thiếu cột hút_thuốc
def test_tiền_xử_lý_tổng_hợp_chạy_được():
    from src.data_preprocessing import tiền_xử_lý
    X_train, X_test, y_train, y_test, scaler = tiền_xử_lý()
    assert X_train.shape[1] == len(ĐẶC_TRƯNG)
    assert X_test.shape[1] == len(ĐẶC_TRƯNG)
    assert len(y_train) + len(y_test) == 303
