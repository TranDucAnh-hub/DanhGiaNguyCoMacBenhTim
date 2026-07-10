# ─── Module huấn luyện mô hình ───
# Các hàm huấn luyện ANN (sklearn + Keras), baseline và cân bằng SMOTE

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import joblib
import numpy as np
from src import ĐƯỜNG_DẪN_MÔ_HÌNH_KERAS, ĐƯỜNG_DẪN_MÔ_HÌNH_SKL, ĐƯỜNG_DẪN_SCALER, CẤU_HÌNH_ANN


# Huấn luyện ANN bằng MLPClassifier (sklearn) và lưu mô hình
def huấn_luyện_ann(mô_hình, X_train, y_train):
    print(f"  Batch size: {CẤU_HÌNH_ANN['batch_size']}, Max iter: {CẤU_HÌNH_ANN['epochs']}")
    mô_hình.fit(X_train, y_train)
    print(f"  Số vòng lặp đã chạy: {mô_hình.n_iter_}/{CẤU_HÌNH_ANN['epochs']}")
    print(f"  Loss cuối: {mô_hình.loss_:.4f}")
    joblib.dump(mô_hình, ĐƯỜNG_DẪN_MÔ_HÌNH_SKL)
    print(f"  Đã lưu mô hình vào {ĐƯỜNG_DẪN_MÔ_HÌNH_SKL}")
    return mô_hình


# Huấn luyện ANN bằng Keras với callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
def huấn_luyện_keras(mô_hình, X_train, y_train, X_kiểm_định, y_kiểm_định):
    try:
        from tensorflow import keras  # type: ignore
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=CẤU_HÌNH_ANN["dừng_sớm"],
                restore_best_weights=True, verbose=0
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=5,
                min_lr=1e-6, verbose=0
            ),
            keras.callbacks.ModelCheckpoint(
                ĐƯỜNG_DẪN_MÔ_HÌNH_KERAS, monitor='val_loss',
                save_best_only=True, verbose=0
            )
        ]
        print(f"  Batch size: {CẤU_HÌNH_ANN['batch_size']}, Max epochs: {CẤU_HÌNH_ANN['epochs']}")
        lịch_sử = mô_hình.fit(
            X_train, y_train, validation_data=(X_kiểm_định, y_kiểm_định),
            epochs=CẤU_HÌNH_ANN["epochs"], batch_size=CẤU_HÌNH_ANN["batch_size"],
            callbacks=callbacks, verbose=0
        )
        số_epoch = len(lịch_sử.history['loss'])
        print(f"  Hoàn tất: {số_epoch}/{CẤU_HÌNH_ANN['epochs']} epochs")
        print(f"  Loss cuối: train={lịch_sử.history['loss'][-1]:.4f}, val={lịch_sử.history['val_loss'][-1]:.4f}")
        return mô_hình, lịch_sử
    except (ImportError, OSError) as e:
        print(f"  [THÔNG TIN] Không dùng được Keras: {e}")
        return None, None


# Huấn luyện tất cả mô hình baseline (Logistic Regression, Random Forest)
def huấn_luyện_baseline(các_mô_hình, X_train, y_train):
    kết_quả = {}
    for tên, mô_hình in các_mô_hình.items():
        print(f"  Đang huấn luyện {tên}...", end=" ")
        mô_hình.fit(X_train, y_train)
        kết_quả[tên] = mô_hình
        print("OK")
    return kết_quả


# Lưu scaler đã huấn luyện vào tệp để dùng sau
def lưu_scaler(scaler):
    joblib.dump(scaler, ĐƯỜNG_DẪN_SCALER)
    print(f"  Đã lưu scaler vào {ĐƯỜNG_DẪN_SCALER}")


# Cân bằng dữ liệu bằng SMOTE — sinh mẫu nhân tạo cho lớp thiểu số
def cân_bằng_smote(X_train, y_train, random_state=42):
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=random_state)
        X_cân_bằng, y_cân_bằng = smote.fit_resample(X_train, y_train)
        print(f"  SMOTE: {len(X_train)} → {len(X_cân_bằng)} mẫu (cân bằng)")
        return X_cân_bằng, y_cân_bằng
    except ImportError:
        print("  [THÔNG TIN] imbalanced-learn chưa cài đặt. Bỏ qua SMOTE.")
        return X_train, y_train
