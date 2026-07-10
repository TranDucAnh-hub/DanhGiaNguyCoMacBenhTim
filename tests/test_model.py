# ─── Kiểm thử module mô hình và huấn luyện ───
# Đảm bảo mô hình được xây dựng đúng kiến trúc, SMOTE cân bằng chính xác

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.model import xây_dựng_ann, xây_dựng_baseline
from src.train import cân_bằng_smote
from src import CẤU_HÌNH_ANN


# Kiểm tra ANN được xây dựng đúng kiến trúc (3 lớp ẩn 32→16→8, relu, adam)
def test_xây_dựng_ann():
    mô_hình = xây_dựng_ann()
    assert mô_hình is not None
    assert mô_hình.hidden_layer_sizes == tuple(CẤU_HÌNH_ANN["lớp_ẩn"])
    assert mô_hình.activation == "relu"
    assert mô_hình.solver == "adam"


# Kiểm tra cả hai mô hình baseline đều được tạo
def test_xây_dựng_baseline():
    các_mô_hình = xây_dựng_baseline()
    assert "Logistic Regression" in các_mô_hình
    assert "Random Forest" in các_mô_hình


# Kiểm tra SMOTE cân bằng đúng (số mẫu hai lớp bằng nhau)
def test_cân_bằng_smote():
    rng = np.random.RandomState(42)
    X = rng.randn(100, 5)
    y = np.array([0] * 80 + [1] * 20)
    X_cân_bằng, y_cân_bằng = cân_bằng_smote(X, y)
    assert X_cân_bằng.shape[0] == y_cân_bằng.shape[0]
    assert np.sum(y_cân_bằng == 0) == np.sum(y_cân_bằng == 1)


# Kiểm tra ANN có thể fit và dự đoán được (output là 0/1)
def test_ann_fit_và_dự_đoán():
    mô_hình = xây_dựng_ann()
    rng = np.random.RandomState(42)
    X = rng.randn(100, 13)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    mô_hình.fit(X, y)
    dự_đoán = mô_hình.predict(X)
    assert len(dự_đoán) == len(y)
    assert set(dự_đoán).issubset({0, 1})


# Kiểm tra các mô hình baseline có thể fit và dự đoán được
def test_baseline_fit():
    các_mô_hình = xây_dựng_baseline()
    rng = np.random.RandomState(42)
    X = rng.randn(100, 13)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    for tên, mô_hình in các_mô_hình.items():
        mô_hình.fit(X, y)
        dự_đoán = mô_hình.predict(X)
        assert len(dự_đoán) == len(y)


# Kiểm tra Keras mặc định lấy đúng số đặc trưng hiện tại (14) khi TensorFlow có sẵn.
def test_số_đầu_vào_keras_theo_danh_sách_đặc_trưng():
    from src import ĐẶC_TRƯNG
    from src.model import xây_dựng_keras
    mô_hình = xây_dựng_keras()
    if mô_hình is not None:
        assert mô_hình.input_shape[-1] == len(ĐẶC_TRƯNG)
