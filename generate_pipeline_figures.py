"""Sinh hình pipeline và kiến trúc hệ thống cho báo cáo"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

THƯ_MỤC = os.path.join(os.path.dirname(__file__), "report", "figures", "ly_thuyet")
os.makedirs(THƯ_MỤC, exist_ok=True)

plt.rcParams.update({'font.size': 11, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'DejaVu Sans', 'Tahoma'],
                     'axes.unicode_minus': False})

# ─── 1. Pipeline xử lý dữ liệu (Hình 1.1) ───
def ve_pipeline():
    fig, ax = plt.subplots(figsize=(6, 9))
    ax.axis('off')

    steps = [
        ("Đọc dữ liệu\n(tim.csv)", "#4472C4"),
        ("Đổi tên cột\nsang tiếng Việt", "#4472C4"),
        ("Xóa dữ liệu\ntrùng lặp", "#4472C4"),
        ("Xử lý giá trị\nthiếu (median)", "#4472C4"),
        ("Xử lý ngoại lai\n(IQR clipping)", "#4472C4"),
        ("Chia dữ liệu\n80/20 stratified", "#ED7D31"),
        ("Chuẩn hóa\n(StandardScaler)", "#ED7D31"),
        ("Cân bằng SMOTE\n242 → 262 mẫu", "#ED7D31"),
        ("Huấn luyện\nANN/Baseline", "#70AD47"),
        ("Đánh giá &\nTrực quan hóa", "#70AD47"),
    ]

    y_start = 8.5
    y_step = 0.85
    box_w = 2.2
    box_h = 0.55

    for i, (text, color) in enumerate(steps):
        y = y_start - i * y_step
        rect = mpatches.FancyBboxPatch((2.5, y - box_h/2), box_w, box_h,
                                         boxstyle="round,pad=0.08",
                                         facecolor=color, edgecolor='black',
                                         linewidth=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(2.5 + box_w/2, y, text, ha='center', va='center',
                fontsize=8.5, fontweight='bold', color='white')

        # Mũi tên xuống
        if i < len(steps) - 1:
            ax.annotate('', xy=(2.5 + box_w/2, y - box_h/2 - 0.05),
                        xytext=(2.5 + box_w/2, y - box_h/2 - 0.35),
                        arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))

    # Chú giải
    legend_y = y_start - (len(steps) - 1) * y_step - 0.8
    leg_elements = [
        mpatches.Patch(color='#4472C4', alpha=0.85, label='Tiền xử lý'),
        mpatches.Patch(color='#ED7D31', alpha=0.85, label='Chuẩn bị dữ liệu'),
        mpatches.Patch(color='#70AD47', alpha=0.85, label='Huấn luyện & Đánh giá'),
    ]
    ax.legend(handles=leg_elements, loc='center', fontsize=9,
              bbox_to_anchor=(0.5, legend_y / 9), ncol=3)

    ax.set_xlim(0, 7)
    ax.set_ylim(0, 9)
    ax.set_title("Pipeline xử lý dữ liệu và huấn luyện", fontweight='bold', fontsize=13, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC, "pipeline.png"), dpi=150)
    plt.close()
    print("  Đã sinh pipeline.png")


# ─── 2. Sơ đồ kiến trúc module ───
def ve_architecture():
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axis('off')

    # main.py ở trên cùng
    main_rect = mpatches.FancyBboxPatch((3.5, 5.5), 3, 0.8,
                                          boxstyle="round,pad=0.1",
                                          facecolor='#2F5597', edgecolor='black', linewidth=2)
    ax.add_patch(main_rect)
    ax.text(5, 5.9, "main.py", ha='center', va='center',
            fontsize=12, fontweight='bold', color='white')
    ax.text(5, 5.6, "(Điều phối pipeline chính)", ha='center', va='center',
            fontsize=9, color='#D6E4F0')

    # Các module bên dưới
    modules = [
        ("data_preprocessing.py", 0.7, 3.5, "#4472C4",
         "• đọc_dữ_liệu\n• đổi_tên_cột\n• xóa_trùng\n• xử_lý_thiếu\n• xử_lý_ngoại_lai\n• chia_dữ_liệu\n• chuẩn_hóa"),
        ("explore.py", 3.5, 3.5, "#548235",
         "• vẽ_phân_bố_nhãn\n• vẽ_ma_trận_tương_quan\n• vẽ_boxplot\n• vẽ_histogram"),
        ("model.py", 6.3, 3.5, "#C55A11",
         "• xây_dựng_ann\n• xây_dựng_keras\n• xây_dựng_baseline"),
        ("train.py", 0.7, 1.5, "#7030A0",
         "• huấn_luyện_ann\n• huấn_luyện_keras\n• cân_bằng_smote\n• lưu_scaler"),
        ("evaluate.py", 3.5, 1.5, "#C00000",
         "• đánh_giá_keras/sklearn\n• vẽ_ma_trận_nhầm_lẫn\n• vẽ_đường_cong_roc\n• vẽ_precision_recall\n• vẽ_so_sánh_baseline"),
        ("__init__.py", 6.3, 1.5, "#7F7F7F",
         "• Hằng số cấu hình\n• Ánh xạ cột\n• Tham số ANN/baseline"),
    ]

    for name, x, y, color, desc in modules:
        rect = mpatches.FancyBboxPatch((x - 1.2, y - 0.5), 2.4, 1.8,
                                        boxstyle="round,pad=0.08",
                                        facecolor=color, edgecolor='black', linewidth=1.5,
                                        alpha=0.85)
        ax.add_patch(rect)
        ax.text(x, y + 0.5, name, ha='center', va='center',
                fontsize=8.5, fontweight='bold', color='white')
        ax.text(x, y - 0.1, desc, ha='center', va='center',
                fontsize=7.5, color='white', linespacing=1.4)

    # Mũi tên từ main.py xuống các module
    for x_target, y_target in [(1.9, 3.5), (5, 3.5), (5, 1.5)]:
        ax.annotate('', xy=(x_target, y_target + 0.5),
                    xytext=(5, 5.5),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1.2, ls='dashed'))

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.set_title("Kiến trúc module của hệ thống", fontweight='bold', fontsize=14, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC, "kien_truc_module.png"), dpi=150)
    plt.close()
    print("  Đã sinh kien_truc_module.png")


if __name__ == "__main__":
    print("Đang sinh hình pipeline & kiến trúc...")
    print("-" * 40)
    ve_pipeline()
    ve_architecture()
    print("-" * 40)
    print(f"Hoàn tất! Hình được lưu tại: {THƯ_MỤC}")
