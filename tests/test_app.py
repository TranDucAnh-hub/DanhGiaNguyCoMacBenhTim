# ─── Kiểm thử tích hợp giao diện web và API ───

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import app


DỮ_LIỆU_HỢP_LỆ = {
    "tuổi": 52,
    "giới_tính": 1,
    "loại_đau_ngực": 2,
    "huyết_áp_tâm_thu": 130,
    "cholesterol": 250,
    "đường_huyết_lúc_đói": 0,
    "điện_tâm_đồ_nghỉ": 2,
    "nhịp_tim_tối_đa": 150,
    "đau_thắt_ngực_khi_gắng_sức": 0,
    "oldpeak": 1.0,
    "độ_dốc_st": 2,
    "số_mạch_máu_chính": 0,
    "thalassemia": 3,
    "hút_thuốc": 0,
}


def client():
    app.config.update(TESTING=True)
    return app.test_client()


def test_trang_chủ_hiển_thị_tiếng_việt():
    phản_hồi = client().get("/")
    nội_dung = phản_hồi.get_data(as_text=True)
    assert phản_hồi.status_code == 200
    assert "Đánh giá cá nhân" in nội_dung
    assert "Nghiệm pháp Thallium" in nội_dung
    assert "Lịch sử các lần đánh giá" in nội_dung


def test_api_sức_khỏe_hệ_thống():
    phản_hồi = client().get("/api/health")
    dữ_liệu = phản_hồi.get_json()
    assert phản_hồi.status_code == 200
    assert dữ_liệu["success"] is True
    assert dữ_liệu["số_mô_hình"] == 3


def test_dự_đoán_hợp_lệ():
    phản_hồi = client().post("/api/predict", json=DỮ_LIỆU_HỢP_LỆ)
    dữ_liệu = phản_hồi.get_json()
    assert phản_hồi.status_code == 200
    assert dữ_liệu["success"] is True
    assert len(dữ_liệu["kết_quả"]) == 3
    assert "Mạng nơ-ron nhân tạo (ANN)" in dữ_liệu["kết_quả"]


def test_từ_chối_mã_đau_ngực_cũ_bị_sai():
    dữ_liệu_gửi = dict(DỮ_LIỆU_HỢP_LỆ)
    dữ_liệu_gửi["loại_đau_ngực"] = 0
    phản_hồi = client().post("/api/predict", json=dữ_liệu_gửi)
    assert phản_hồi.status_code == 400
    assert "Loại đau ngực" in phản_hồi.get_json()["error"]


def test_từ_chối_mã_thallium_cũ_bị_sai():
    dữ_liệu_gửi = dict(DỮ_LIỆU_HỢP_LỆ)
    dữ_liệu_gửi["thalassemia"] = 1
    phản_hồi = client().post("/api/predict", json=dữ_liệu_gửi)
    assert phản_hồi.status_code == 400
    assert "Thallium" in phản_hồi.get_json()["error"]


def test_từ_chối_dữ_liệu_thiếu():
    phản_hồi = client().post("/api/predict", json={"tuổi": 52})
    assert phản_hồi.status_code == 400
    assert phản_hồi.get_json()["success"] is False


def test_tải_dữ_liệu_tiếng_việt():
    phản_hồi = client().get("/download/dataset-vietnamese")
    assert phản_hồi.status_code == 200
    assert "attachment" in phản_hồi.headers.get("Content-Disposition", "")
    nội_dung = phản_hồi.data.decode("utf-8-sig")
    assert "Giới tính" in nội_dung
    assert "Nghiệm pháp Thallium" in nội_dung


def test_dữ_liệu_mẫu_trong_main_dùng_mã_hợp_lệ():
    from main import _tạo_dữ_liệu_mẫu
    mẫu = _tạo_dữ_liệu_mẫu()
    assert set(mẫu["loại_đau_ngực"]).issubset({1, 2, 3, 4})
    assert set(mẫu["độ_dốc_st"]).issubset({1, 2, 3})
    assert set(mẫu["thalassemia"]).issubset({3, 6, 7})
