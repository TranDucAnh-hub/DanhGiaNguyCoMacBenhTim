# ─── Module định nghĩa mô hình ───
# Xây dựng các kiến trúc ANN (sklearn + Keras) và mô hình baseline

from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from src import CẤU_HÌNH_ANN, CẤU_HÌNH_BASELINE, ĐẶC_TRƯNG


# Xây dựng ANN bằng MLPClassifier (sklearn) — fallback khi không có TensorFlow
def xây_dựng_ann():
    return MLPClassifier(
        hidden_layer_sizes=tuple(CẤU_HÌNH_ANN["lớp_ẩn"]),
        activation=CẤU_HÌNH_ANN["kích_hoạt"],
        solver='adam',
        alpha=CẤU_HÌNH_ANN["reg_l2"],
        batch_size=CẤU_HÌNH_ANN["batch_size"],
        learning_rate_init=CẤU_HÌNH_ANN["học_tập"],
        learning_rate='adaptive',
        max_iter=CẤU_HÌNH_ANN["epochs"],
        shuffle=True,
        random_state=42,
        early_stopping=True,
        validation_fraction=CẤU_HÌNH_ANN["tỷ_lệ_kiểm_định"],
        n_iter_no_change=CẤU_HÌNH_ANN["dừng_sớm"],
        verbose=False
    )


# Xây dựng ANN bằng Keras (TensorFlow) — kiến trúc nâng cao với BatchNorm + Dropout
def xây_dựng_keras(số_đầu_vào=None):
    if số_đầu_vào is None:
        số_đầu_vào = len(ĐẶC_TRƯNG)
    try:
        import os
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf  # type: ignore
        tf.random.set_seed(42)
        from tensorflow import keras  # type: ignore
        from tensorflow.keras import layers, regularizers  # type: ignore

        cấu_hình_lớp = CẤU_HÌNH_ANN["lớp_ẩn"]
        mô_hình = keras.Sequential()
        mô_hình.add(layers.Input(shape=(số_đầu_vào,)))
        for i, số_đơn_vị in enumerate(cấu_hình_lớp):
            mô_hình.add(layers.Dense(số_đơn_vị, activation='relu',
                                     kernel_regularizer=regularizers.l2(CẤU_HÌNH_ANN["reg_l2"])))
            mô_hình.add(layers.BatchNormalization())
            mô_hình.add(layers.Dropout(CẤU_HÌNH_ANN["dropout"] if i < len(cấu_hình_lớp) - 1
                                       else CẤU_HÌNH_ANN["dropout"] / 2))
        mô_hình.add(layers.Dense(1, activation='sigmoid'))
        mô_hình.compile(
            optimizer=keras.optimizers.Adam(learning_rate=CẤU_HÌNH_ANN["học_tập"]),
            loss='binary_crossentropy',
            metrics=['accuracy',
                     tf.keras.metrics.Precision(name='precision'),
                     tf.keras.metrics.Recall(name='recall'),
                     tf.keras.metrics.AUC(name='auc')]
        )
        return mô_hình
    except (ImportError, OSError):
        print("  [THÔNG TIN] TensorFlow chưa được cài. Dùng MLPClassifier (sklearn).")
        return None


# Xây dựng các mô hình baseline: Logistic Regression và Random Forest
def xây_dựng_baseline():
    thông_số_lr = CẤU_HÌNH_BASELINE["Logistic Regression"]
    thông_số_rf = CẤU_HÌNH_BASELINE["Random Forest"]
    return {
        "Logistic Regression": LogisticRegression(
            C=thông_số_lr["C"], max_iter=thông_số_lr["max_iter"],
            random_state=thông_số_lr["random_state"]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=thông_số_rf["n_estimators"],
            max_depth=thông_số_rf["max_depth"],
            random_state=thông_số_rf["random_state"],
            n_jobs=-1, class_weight='balanced'
        )
    }
