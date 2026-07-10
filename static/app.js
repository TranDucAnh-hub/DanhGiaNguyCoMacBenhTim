(() => {
  "use strict";

  const form = document.getElementById("predictForm");
  const resultBox = document.getElementById("predictResult");
  const formError = document.getElementById("formError");
  const submitButton = document.getElementById("submitPrediction");
  const HISTORY_KEY = "heartguard_prediction_history_v2";

  const profiles = {
    thap: {
      "tuổi": 38, "giới_tính": 0, "loại_đau_ngực": 2, "huyết_áp_tâm_thu": 118,
      "cholesterol": 190, "đường_huyết_lúc_đói": 0, "điện_tâm_đồ_nghỉ": 0,
      "nhịp_tim_tối_đa": 176, "đau_thắt_ngực_khi_gắng_sức": 0, "oldpeak": 0.2,
      "độ_dốc_st": 1, "số_mạch_máu_chính": 0, "thalassemia": 3, "hút_thuốc": 0
    },
    cao: {
      "tuổi": 67, "giới_tính": 1, "loại_đau_ngực": 4, "huyết_áp_tâm_thu": 165,
      "cholesterol": 290, "đường_huyết_lúc_đói": 1, "điện_tâm_đồ_nghỉ": 2,
      "nhịp_tim_tối_đa": 110, "đau_thắt_ngực_khi_gắng_sức": 1, "oldpeak": 3.1,
      "độ_dốc_st": 3, "số_mạch_máu_chính": 3, "thalassemia": 7, "hút_thuốc": 1
    }
  };

  function openTab(tabId) {
    document.querySelectorAll(".tab-button").forEach(button => button.classList.toggle("active", button.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach(panel => panel.classList.toggle("active", panel.id === tabId));
    window.scrollTo({ top: document.querySelector(".main-area").offsetTop - 70, behavior: "smooth" });
  }

  document.querySelectorAll(".tab-button").forEach(button => button.addEventListener("click", () => openTab(button.dataset.tab)));
  document.querySelectorAll("[data-open-tab]").forEach(button => button.addEventListener("click", () => openTab(button.dataset.openTab)));

  function fillForm(values) {
    Object.entries(values).forEach(([name, value]) => {
      const field = form.elements.namedItem(name);
      if (field) field.value = String(value);
    });
    hideError();
  }

  document.querySelectorAll("[data-profile]").forEach(button => button.addEventListener("click", () => fillForm(profiles[button.dataset.profile])));
  document.getElementById("resetForm").addEventListener("click", () => {
    form.reset();
    fillForm({
      "tuổi": 52, "giới_tính": 1, "loại_đau_ngực": 2, "huyết_áp_tâm_thu": 130,
      "cholesterol": 250, "đường_huyết_lúc_đói": 0, "điện_tâm_đồ_nghỉ": 2,
      "nhịp_tim_tối_đa": 150, "đau_thắt_ngực_khi_gắng_sức": 0, "oldpeak": 1,
      "độ_dốc_st": 2, "số_mạch_máu_chính": 0, "thalassemia": 3, "hút_thuốc": 0
    });
    resultBox.innerHTML = `<div class="empty-state"><div class="empty-heart">♥</div><h3>Chưa có kết quả</h3><p>Hoàn thành biểu mẫu và nhấn “Phân tích nguy cơ”.</p></div>`;
  });

  function showError(message) {
    formError.textContent = message;
    formError.classList.add("visible");
  }
  function hideError() {
    formError.textContent = "";
    formError.classList.remove("visible");
  }
  function escapeHtml(value) {
    return String(value).replace(/[&<>'"]/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#039;", '"': "&quot;" })[char]);
  }
  function getFormData() {
    return Object.fromEntries(new FormData(form).entries());
  }

  function gaugeClass(code) {
    return ({ "thap": "risk-low", "trung-binh": "risk-medium", "cao": "risk-high", "rat-cao": "risk-very-high" })[code] || "risk-medium";
  }

  function renderResult(payload) {
    const summary = payload["tóm_tắt"];
    const probability = Number(summary["xác_suất"] || 0);
    const percent = Math.round(probability * 1000) / 10;
    const factors = summary["yếu_tố_cần_lưu_ý"].map(item => `<li>${escapeHtml(item)}</li>`).join("");
    const recommendations = summary["khuyến_nghị"].map(item => `<li>${escapeHtml(item)}</li>`).join("");
    const modelRows = Object.entries(payload["kết_quả"]).map(([name, item]) => `
      <div class="model-result-row"><span>${escapeHtml(name)}</span><strong>${(Number(item["xác_suất"]) * 100).toFixed(1)}%</strong></div>`).join("");

    resultBox.innerHTML = `
      <div class="result-header">
        <div class="risk-gauge ${gaugeClass(summary["mã_mức"])}" style="--percent:${Math.min(100, Math.max(0, percent))}">
          <div><strong>${percent.toFixed(1)}%</strong><span>Xác suất của mô hình ANN</span></div>
        </div>
        <span class="result-level">Mức nguy cơ: ${escapeHtml(summary["mức"])}</span>
        <p class="privacy-note">Phân tích lúc ${escapeHtml(summary["thời_gian"])}</p>
      </div>
      <div class="result-section"><h4>Kết quả từng mô hình</h4><div class="model-result-list">${modelRows}</div></div>
      <div class="result-section"><h4>Yếu tố cần lưu ý</h4><ul>${factors}</ul></div>
      <div class="result-section"><h4>Khuyến nghị tham khảo</h4><ul>${recommendations}</ul></div>
      <div class="result-actions"><button class="btn btn-light btn-small" id="printResult">In kết quả</button><button class="btn btn-primary btn-small" id="viewHistory">Xem lịch sử</button></div>`;

    document.getElementById("printResult").addEventListener("click", () => window.print());
    document.getElementById("viewHistory").addEventListener("click", () => openTab("lich-su"));
  }

  function historyLoad() {
    try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); }
    catch (_) { return []; }
  }
  function historySave(items) {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 100)));
  }
  function addHistory(formData, summary) {
    const items = historyLoad();
    items.unshift({
      time: summary["thời_gian"], age: formData["tuổi"], sex: formData["giới_tính"] === "1" ? "Nam" : "Nữ",
      bloodPressure: formData["huyết_áp_tâm_thu"], cholesterol: formData["cholesterol"],
      probability: summary["xác_suất"], level: summary["mức"], levelCode: summary["mã_mức"]
    });
    historySave(items);
    renderHistory();
  }
  function renderHistory() {
    const body = document.getElementById("historyBody");
    const empty = document.getElementById("historyEmpty");
    const items = historyLoad();
    body.innerHTML = items.map(item => `<tr>
      <td>${escapeHtml(item.time)}</td><td>${escapeHtml(item.age)}</td><td>${escapeHtml(item.sex)}</td>
      <td>${escapeHtml(item.bloodPressure)} mmHg</td><td>${escapeHtml(item.cholesterol)} mg/dL</td>
      <td><strong>${(Number(item.probability) * 100).toFixed(1)}%</strong></td>
      <td><span class="risk-badge ${escapeHtml(item.levelCode)}">${escapeHtml(item.level)}</span></td></tr>`).join("");
    empty.style.display = items.length ? "none" : "block";
  }

  form.addEventListener("submit", async event => {
    event.preventDefault();
    hideError();
    if (!form.checkValidity()) {
      form.reportValidity();
      showError("Vui lòng nhập đầy đủ và đúng khoảng giá trị của các trường bắt buộc.");
      return;
    }
    const formData = getFormData();
    submitButton.disabled = true;
    submitButton.querySelector("span").textContent = "Đang phân tích...";
    resultBox.innerHTML = `<div class="loading-state"><div><div class="spinner"></div><strong>Đang chạy ba mô hình</strong><p class="privacy-note">Vui lòng không đóng trang.</p></div></div>`;
    try {
      const response = await fetch(window.HEARTGUARD_CONFIG.predictionUrl, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(formData)
      });
      const payload = await response.json().catch(() => ({ success: false, error: "Máy chủ trả về dữ liệu không hợp lệ." }));
      if (!response.ok || !payload.success) throw new Error(payload.error || "Không thể thực hiện dự đoán.");
      renderResult(payload);
      addHistory(formData, payload["tóm_tắt"]);
    } catch (error) {
      showError(error.message || "Đã xảy ra lỗi không xác định.");
      resultBox.innerHTML = `<div class="empty-state"><div class="empty-heart">!</div><h3>Không thể phân tích</h3><p>${escapeHtml(error.message || "Vui lòng thử lại.")}</p></div>`;
    } finally {
      submitButton.disabled = false;
      submitButton.querySelector("span").textContent = "Phân tích nguy cơ";
    }
  });

  document.getElementById("clearHistory").addEventListener("click", () => {
    if (historyLoad().length && window.confirm("Xóa toàn bộ lịch sử đánh giá trên trình duyệt này?")) {
      localStorage.removeItem(HISTORY_KEY);
      renderHistory();
    }
  });

  document.getElementById("exportHistory").addEventListener("click", () => {
    const items = historyLoad();
    if (!items.length) { window.alert("Chưa có dữ liệu lịch sử để xuất."); return; }
    const header = ["Thời gian", "Tuổi", "Giới tính", "Huyết áp", "Cholesterol", "Xác suất", "Mức nguy cơ"];
    const rows = items.map(item => [item.time, item.age, item.sex, item.bloodPressure, item.cholesterol, `${(Number(item.probability) * 100).toFixed(1)}%`, item.level]);
    const csv = "\ufeff" + [header, ...rows].map(row => row.map(cell => `"${String(cell).replace(/"/g, '""')}"`).join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url; link.download = "lich_su_danh_gia_tim_mach.csv"; link.click();
    URL.revokeObjectURL(url);
  });

  const dataSearch = document.getElementById("dataSearch");
  if (dataSearch) dataSearch.addEventListener("input", () => {
    const query = dataSearch.value.trim().toLowerCase();
    document.querySelectorAll("#sampleDataTable tbody tr").forEach(row => {
      row.style.display = row.textContent.toLowerCase().includes(query) ? "" : "none";
    });
  });

  const modal = document.getElementById("imageModal");
  const modalImage = document.getElementById("modalImage");
  const modalCaption = document.getElementById("modalCaption");
  document.querySelectorAll(".zoomable").forEach(image => image.addEventListener("click", () => {
    modalImage.src = image.src; modalCaption.textContent = image.alt; modal.classList.add("open"); modal.setAttribute("aria-hidden", "false");
  }));
  function closeModal() { modal.classList.remove("open"); modal.setAttribute("aria-hidden", "true"); modalImage.src = ""; }
  modal.querySelector(".modal-close").addEventListener("click", closeModal);
  modal.addEventListener("click", event => { if (event.target === modal) closeModal(); });
  document.addEventListener("keydown", event => { if (event.key === "Escape") closeModal(); });

  renderHistory();
})();
