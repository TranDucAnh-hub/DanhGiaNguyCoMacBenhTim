"""Sinh các hình vẽ lý thuyết cho báo cáo (ReLU, Sigmoid, Dropout, SMOTE)"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

THƯ_MỤC = os.path.join(os.path.dirname(__file__), "report", "figures", "ly_thuyet")
os.makedirs(THƯ_MỤC, exist_ok=True)

plt.rcParams.update({'font.size': 13, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'DejaVu Sans', 'Tahoma'],
                     'axes.unicode_minus': False})

# ─── 1. Hàm ReLU ───
def ve_relu():
    x = np.linspace(-5, 5, 500)
    y = np.maximum(0, x)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(x, y, 'b-', linewidth=2.5, label='f(x) = max(0, x)')
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.axvline(0, color='gray', linewidth=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("Hàm kích hoạt ReLU", fontweight='bold', fontsize=14)
    ax.set_xlim(-5.5, 5.5); ax.set_ylim(-0.5, 5.5)
    ax.legend(loc='upper left'); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC, "relu.png"), dpi=150)
    plt.close()
    print("  Đã sinh relu.png")

# ─── 2. Hàm Sigmoid ───
def ve_sigmoid():
    x = np.linspace(-8, 8, 500)
    y = 1 / (1 + np.exp(-x))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(x, y, 'r-', linewidth=2.5, label=r'$\sigma(x) = \frac{1}{1+e^{-x}}$')
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8)
    ax.axhline(1.0, color='gray', linestyle=':', linewidth=0.8)
    ax.axhline(0.0, color='gray', linestyle=':', linewidth=0.8)
    ax.axvline(0, color='gray', linewidth=0.8)
    ax.set_xlabel("x"); ax.set_ylabel(r"$\sigma(x)$")
    ax.set_title("Hàm kích hoạt Sigmoid", fontweight='bold', fontsize=14)
    ax.set_xlim(-8.5, 8.5); ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='upper left'); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC, "sigmoid.png"), dpi=150)
    plt.close()
    print("  Đã sinh sigmoid.png")

# ─── 3. Dropout minh họa ───
def ve_dropout():
    rs = np.random.RandomState(42)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    # Vị trí nơ-ron — 2 lớp ẩn, mỗi lớp 6 nơ-ron
    layers = [6, 6, 4]
    pos = []
    for l, n in enumerate(layers):
        for i in range(n):
            pos.append((l, i - (n-1)/2))

    pos_arr = np.array(pos)
    x_all, y_all = pos_arr[:,0], pos_arr[:,1]
    ax1.scatter(x_all, y_all, s=600, c='steelblue', edgecolors='navy', zorder=5, alpha=0.7)
    ax1.set_title("(a) Mạng đầy đủ", fontweight='bold')
    ax1.set_xlim(-0.5, 2.5); ax1.set_ylim(-3.5, 3.5)
    ax1.axis('off')

    # Vẽ kết nối cho mạng đầy đủ
    for l in range(len(layers)-1):
        n1, n2 = layers[l], layers[l+1]
        for i in range(n1):
            for j in range(n2):
                ax1.plot([l, l+1], [i-(n1-1)/2, j-(n2-1)/2],
                         'gray', linewidth=0.3, alpha=0.4)

    # Dropout — loại bỏ ngẫu nhiên 30%
    mask = rs.rand(len(pos)) > 0.3
    colors_drop = ['lightcoral' if m else 'lightgray' for m in mask]
    alphas_drop = [1.0 if m else 0.15 for m in mask]
    sizes_drop = [600 if m else 60 for m in mask]
    ax2.scatter(x_all, y_all, s=sizes_drop, c=colors_drop,
                edgecolors='darkred', zorder=5, alpha=alphas_drop)
    # Vẽ kết nối cho mạng dropout
    for l in range(len(layers)-1):
        n1, n2 = layers[l], layers[l+1]
        for i in range(n1):
            idx_i = sum(layers[:l]) + i
            if not mask[idx_i]:
                continue
            for j in range(n2):
                idx_j = sum(layers[:l+1]) + j
                if not mask[idx_j]:
                    continue
                ax2.plot([l, l+1], [i-(n1-1)/2, j-(n2-1)/2],
                         'gray', linewidth=0.3, alpha=0.4)
    ax2.set_title("(b) Sau khi áp dụng Dropout", fontweight='bold')
    ax2.set_xlim(-0.5, 2.5); ax2.set_ylim(-3.5, 3.5)
    ax2.axis('off')

    legend_elements = [mpatches.Patch(color='steelblue', label='Nơ-ron hoạt động'),
                       mpatches.Patch(color='lightcoral', label='Nơ-ron bị loại bỏ')]
    ax2.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.15),
               ncol=2, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC, "dropout.png"), dpi=150)
    plt.close()
    print("  Đã sinh dropout.png")

# ─── 4. SMOTE minh họa ───
def ve_smote():
    rs = np.random.RandomState(42)
    fig, ax = plt.subplots(figsize=(7, 6))

    # Lớp đa số (blue dots)
    n_major = 40
    major_x = rs.randn(n_major) * 0.8 + 3
    major_y = rs.randn(n_major) * 0.8 + 3
    ax.scatter(major_x, major_y, c='steelblue', s=40, alpha=0.5,
               label='Lớp đa số', edgecolors='navy', linewidth=0.3)

    # Lớp thiểu số (red dots)
    n_minor = 10
    minor_x = rs.randn(n_minor) * 0.4 + 1.5
    minor_y = rs.randn(n_minor) * 0.4 + 1.5
    ax.scatter(minor_x, minor_y, c='crimson', s=60, alpha=0.8,
               label='Lớp thiểu số (gốc)', edgecolors='darkred', linewidth=0.5)

    # SMOTE synthetic — nội suy giữa các cặp
    for _ in range(20):
        i, j = rs.randint(0, n_minor, 2)
        while i == j:
            j = rs.randint(0, n_minor)
        delta = rs.rand()
        sx = minor_x[i] + delta * (minor_x[j] - minor_x[i])
        sy = minor_y[i] + delta * (minor_y[j] - minor_y[i])
        ax.scatter(sx, sy, c='limegreen', s=30, alpha=0.7,
                   edgecolors='darkgreen', linewidth=0.3, zorder=5)
        ax.plot([minor_x[i], sx], [minor_y[i], sy], 'lightgray',
                linewidth=0.5, alpha=0.4)

    # Chú thích
    ax.scatter([], [], c='limegreen', s=30, label='Mẫu SMOTE mới')

    ax.set_title("Minh họa kỹ thuật SMOTE", fontweight='bold', fontsize=14)
    ax.set_xlabel("Đặc trưng 1"); ax.set_ylabel("Đặc trưng 2")
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.2)
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC, "smote.png"), dpi=150)
    plt.close()
    print("  Đã sinh smote.png")

# ─── 5. Kiến trúc ANN ───
def ve_architecture():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')

    layers_config = [
        ("Đầu vào\n13 nơ-ron", "lightblue", 13),
        ("Ẩn 1\n32 nơ-ron", "lightgreen", 32),
        ("Ẩn 2\n16 nơ-ron", "lightgreen", 16),
        ("Ẩn 3\n8 nơ-ron", "lightgreen", 8),
        ("Đầu ra\n1 nơ-ron", "lightcoral", 1),
    ]

    n_layers = len(layers_config)
    x_spacing = 2.0
    x_start = 1.0
    max_neurons = 13

    for idx, (label, color, n) in enumerate(layers_config):
        cx = x_start + idx * x_spacing
        # Giới hạn số nơ-ron vẽ
        display_n = min(n, max_neurons)
        spacing = min(0.18, 3.5 / max(display_n, 1))
        total_h = (display_n - 1) * spacing
        y_center = 0

        for i in range(display_n):
            y = y_center - total_h/2 + i * spacing
            circle = plt.Circle((cx, y), 0.15, color=color, ec='black', linewidth=0.8, zorder=3)
            ax.add_patch(circle)
            if display_n < n and i == display_n - 1:
                ax.annotate('...', (cx, y - spacing * 0.6), ha='center', fontsize=10, color='gray')

        # Tên lớp
        ax.annotate(label, (cx, -2.0), ha='center', fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Kết nối giữa các lớp
        if idx > 0:
            prev_cx = cx - x_spacing
            prev_n = min(layers_config[idx-1][2], max_neurons)
            prev_total_h = (prev_n - 1) * spacing
            for i in range(prev_n):
                for j in range(display_n):
                    y1 = y_center - prev_total_h/2 + i * spacing
                    y2 = y_center - total_h/2 + j * spacing
                    ax.plot([prev_cx, cx], [y1, y2], 'gray', linewidth=0.3, alpha=0.4)

    ax.set_xlim(0, x_start + (n_layers - 1) * x_spacing + 1)
    ax.set_ylim(-2.5, 2.5)
    ax.set_title("Kiến trúc mạng nơ-ron nhân tạo (ANN)", fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(THƯ_MỤC, "kiến_trúc_ann.png"), dpi=150)
    plt.close()
    print("  Đã sinh kiến_trúc_ann.png")

if __name__ == "__main__":
    print("Đang sinh hình lý thuyết...")
    print("-" * 40)
    ve_relu()
    ve_sigmoid()
    ve_dropout()
    ve_smote()
    ve_architecture()
    print("-" * 40)
    print(f"Hoàn tất! Hình được lưu tại: {THƯ_MỤC}")
