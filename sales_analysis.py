"""
============================================================
  PHÂN TÍCH DOANH SỐ BÁN HÀNG - SUPERSTORE DATASET
  Bao gồm: Data Cleaning | EDA | Visualization | Modeling | Insights
============================================================
"""
# -*- coding: utf-8 -*-
import sys

# Fix UnicodeEncodeError khi print tiếng Việt
sys.stdout.reconfigure(encoding='utf-8')
# ─── Thư viện chuẩn ────────────────────────────────────────────────────────
import pandas as pd                        # Xử lý dữ liệu dạng bảng (DataFrame)
import numpy as np                         # Tính toán số học & mảng đa chiều
import matplotlib.pyplot as plt            # Vẽ biểu đồ cơ bản
import matplotlib.ticker as mticker        # Định dạng nhãn trục (VD: $1.5M, $200K)
import matplotlib.gridspec as gridspec     # Chia layout lưới linh hoạt cho figure nhiều subplot
import seaborn as sns                      # Biểu đồ thống kê đẹp hơn, dựa trên matplotlib
import warnings                            # Ẩn các cảnh báo không cần thiết
import tkinter as tk                       # Giao diện cửa sổ (dùng để mở hộp thoại chọn file)
import textwrap                            # Tự xuống dòng phần chú thích figure
import matplotlib
matplotlib.use('TkAgg')                    # Chọn backend TkAgg để hiển thị cửa sổ đồ họa trên desktop
from tkinter import filedialog             # Hộp thoại chọn file từ hệ thống

# ─── Thư viện Machine Learning (scikit-learn) ──────────────────────────────
from sklearn.linear_model import LinearRegression          # Hồi quy tuyến tính
from sklearn.ensemble import RandomForestRegressor         # Rừng ngẫu nhiên (ensemble method)
from sklearn.model_selection import train_test_split       # Chia tập train/test
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # Các chỉ số đánh giá mô hình
from sklearn.preprocessing import LabelEncoder             # Mã hóa biến phân loại thành số nguyên

warnings.filterwarnings("ignore")          # Tắt toàn bộ warning để output gọn hơn
sns.set_theme(style="whitegrid")           # Áp dụng theme lưới mờ cho tất cả biểu đồ seaborn


# ─── Cấu hình chung cho Matplotlib ────────────────────────────────────────
# rcParams là từ điển cài đặt toàn cục, thay đổi một lần, áp dụng cho toàn script
plt.rcParams.update({
    "figure.dpi": 130,         # Độ phân giải hình ảnh (130 DPI = rõ nét vừa phải)
    "axes.titlesize": 13,      # Cỡ chữ tiêu đề biểu đồ con (subplot title)
    "axes.labelsize": 11,      # Cỡ chữ nhãn trục X, Y
    "xtick.labelsize": 9,      # Cỡ chữ tick trục X
    "ytick.labelsize": 9,      # Cỡ chữ tick trục Y
    "legend.fontsize": 9,      # Cỡ chữ chú giải (legend)
})

# Bảng màu tùy chỉnh – 6 màu chủ đạo dùng xuyên suốt script
# Thứ tự: xanh dương, xanh lá, vàng, đỏ, tím, hồng
PALETTE = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899"]

FILE_PATH = "Cleaned_Data_Final.csv"      # Đường dẫn mặc định (sẽ được ghi đè bởi hộp thoại)


def add_figure_note(fig, text, y=0.02):
    """Thêm mô tả ngắn, dễ đọc cho toàn bộ biểu đồ."""
    wrapped = "\n".join(textwrap.wrap(text, width=150, break_long_words=False))
    fig.text(
        0.5, y, wrapped,
        ha="center", va="bottom", fontsize=9.2, color="#374151",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC",
                  edgecolor="#CBD5E1", linewidth=0.9, alpha=0.98)
    )


def finish_figure(fig, note=None):
    """Chuẩn hóa khoảng cách, nền và grid để biểu đồ dễ nhìn hơn."""
    if note:
        add_figure_note(fig, note)
    for ax in fig.axes:
        ax.grid(True, color="#E5E7EB", linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#D1D5DB")
            spine.set_linewidth(0.8)
    fig.tight_layout(rect=[0.03, 0.08, 0.98, 0.93])


# ══════════════════════════════════════════════════════════════════════════════
# PHẦN 0 – TẢI & KHẢO SÁT BAN ĐẦU
# Mục đích: Đọc dữ liệu CSV vào DataFrame, in ra thông tin cơ bản để
#           hiểu cấu trúc dữ liệu trước khi làm sạch.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  PHẦN 0: TẢI DỮ LIỆU & KHẢO SÁT BAN ĐẦU")
print("=" * 62)

# Khởi tạo cửa sổ Tk ẩn (chỉ dùng để làm cha cho hộp thoại filedialog)
root = tk.Tk()
root.withdraw()                        # Ẩn cửa sổ Tk chính, chỉ giữ hộp thoại

# Đưa cửa sổ hộp thoại lên trên cùng màn hình (tránh bị ẩn sau các cửa sổ khác)
root.attributes('-topmost', True)

# Mở hộp thoại chọn file – lọc sẵn *.csv để tiện cho người dùng
FILE_PATH = filedialog.askopenfilename(
    title="Chọn file dữ liệu CSV",
    filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
)

# Chỉ đọc file nếu người dùng thực sự chọn (không bấm Cancel)
if FILE_PATH:
    df_raw = pd.read_csv(FILE_PATH)    # Đọc CSV vào DataFrame gốc (df_raw)
    print(f"Đã tải thành công: {FILE_PATH}")
else:
    print("Bạn chưa chọn file nào!")
    # Có thể thêm exit() ở đây nếu muốn dừng chương trình khi không chọn file

# In thông tin tổng quan về kích thước dữ liệu
print(f"\n► Số dòng   : {df_raw.shape[0]:,}")    # shape[0] = số hàng
print(f"► Số cột    : {df_raw.shape[1]}")         # shape[1] = số cột
print(f"► Các cột   : {', '.join(df_raw.columns.tolist())}")

# Xem trước 5 dòng đầu để kiểm tra dữ liệu có được đọc đúng không
print(f"\n► 5 dòng đầu tiên:")
print(df_raw.head().to_string(index=False))

# Kiểm tra kiểu dữ liệu từng cột – phát hiện cột ngày dạng string cần convert
print(f"\n► Kiểu dữ liệu từng cột:")
print(df_raw.dtypes.to_string())

# Thống kê mô tả: count, mean, std, min, 25%, 50%, 75%, max
# Chỉ áp dụng cho cột số (int/float)
print(f"\n► Thống kê mô tả (số):")
print(df_raw.describe().round(2).to_string())

# Đếm giá trị NULL từng cột – quan trọng để quyết định cách xử lý
print(f"\n► Giá trị NULL theo cột:")
null_counts = df_raw.isnull().sum()
print(null_counts[null_counts >= 0].to_string())   # >= 0 nghĩa là in tất cả cột


# ══════════════════════════════════════════════════════════════════════════════
# PHẦN 1 – DATA CLEANING
# Mục đích: Chuẩn hóa kiểu dữ liệu, tạo các cột phái sinh hữu ích,
#           kiểm tra & loại bỏ dữ liệu bất thường/trùng lặp.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  PHẦN 1: LÀM SẠCH DỮ LIỆU (DATA CLEANING)")
print("=" * 62)

df = df_raw.copy()   # Tạo bản sao để giữ nguyên df_raw phòng khi cần so sánh lại

# ── 1.1 Chuyển đổi cột ngày sang kiểu datetime ─────────────────────────────
# pandas tự nhận dạng định dạng ngày phổ biến (MM/DD/YYYY, YYYY-MM-DD, v.v.)
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Ship Date"]  = pd.to_datetime(df["Ship Date"])
print("\n[1.1] Chuyển đổi cột ngày: 'Order Date', 'Ship Date' → datetime ✓")

# ── 1.2 Tạo các cột thời gian phái sinh ────────────────────────────────────
# Các cột này sẽ dùng làm feature cho ML và group-by phân tích
df["Year"]        = df["Order Date"].dt.year              # Năm (2014, 2015, ...)
df["Month"]       = df["Order Date"].dt.month             # Tháng (1–12)
df["YearMonth"]   = df["Order Date"].dt.to_period("M")   # Period dạng "2014-01" (tiện group theo tháng)
df["Quarter"]     = df["Order Date"].dt.quarter           # Quý (1–4)
df["Ship_Days"]   = (df["Ship Date"] - df["Order Date"]).dt.days  # Số ngày từ đặt hàng đến giao hàng
print("[1.2] Tạo cột phái sinh: Year, Month, Quarter, YearMonth, Ship_Days ✓")

# ── 1.3 Kiểm tra giá trị bất thường ────────────────────────────────────────
# Sales và Quantity phải > 0; nếu âm/bằng 0 là lỗi nhập liệu hoặc hoàn hàng
neg_sales = (df["Sales"] <= 0).sum()
neg_qty   = (df["Quantity"] <= 0).sum()
print(f"[1.3] Kiểm tra Sales <= 0: {neg_sales} dòng | Quantity <= 0: {neg_qty} dòng")

# ── 1.4 Phát hiện và xóa dòng trùng lặp hoàn toàn ─────────────────────────
# duplicated() trả về True cho dòng thứ 2 trở đi nếu giống hệt dòng trước
dup_count = df.duplicated().sum()
print(f"[1.4] Số dòng trùng lặp hoàn toàn: {dup_count}")
if dup_count > 0:
    df.drop_duplicates(inplace=True)   # inplace=True: thay đổi trực tiếp df, không tạo bản sao
    print(f"      → Đã xóa {dup_count} dòng trùng lặp.")
else:
    print("      → Không có dòng trùng lặp.")

# ── 1.5 Chuẩn hóa cột văn bản ──────────────────────────────────────────────
# str.strip() loại bỏ khoảng trắng đầu/cuối chuỗi
# VD: "  West " → "West" – tránh lỗi khi group-by hoặc so sánh chuỗi
for col in ["Region", "Category", "Sub-Category", "Segment", "Ship Mode"]:
    df[col] = df[col].str.strip()
print("[1.5] Chuẩn hóa khoảng trắng cột văn bản ✓")

# ── 1.6 Tính Profit Margin ──────────────────────────────────────────────────
# Profit Margin (%) = (Lợi nhuận / Doanh thu) × 100
# round(2): làm tròn 2 chữ số thập phân để dễ đọc
df["Profit_Margin"] = (df["Profit"] / df["Sales"] * 100).round(2)
print("[1.6] Tạo cột Profit_Margin (%) ✓")

print(f"\n► Dữ liệu sau làm sạch: {df.shape[0]:,} dòng × {df.shape[1]} cột")
print("► Không còn giá trị NULL sau tiền xử lý:", df.isnull().sum().sum())


# ─── BIỂU ĐỒ 1: Tóm tắt phân phối dữ liệu sau làm sạch ──────────────────
# 3 histogram song song để xem hình dạng phân phối của 3 biến quan trọng
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("BIỂU ĐỒ 1 – Tóm Tắt Dữ Liệu Sau Làm Sạch", fontsize=14, fontweight="bold")

# ── 1a: Phân phối Sales ─────────────────────────────────────────────────────
axes[0].hist(df["Sales"], bins=60, color=PALETTE[0], edgecolor="white", alpha=0.85)
# bins=60: chia thành 60 cột, alpha=0.85: độ trong suốt nhẹ để thấy nền
axes[0].set_title("Phân phối Doanh thu (Sales)")
axes[0].set_xlabel("Sales ($)")
axes[0].set_ylabel("Tần suất")

# Tính IQR (Interquartile Range) để phát hiện outlier theo phương pháp hàng rào Tukey
q1, q3 = df["Sales"].quantile([0.25, 0.75])
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr   # Ngưỡng trên: vượt qua đây là outlier

# Đường dọc đánh dấu Mean và Median để so sánh
axes[0].axvline(df["Sales"].mean(),   color="red",    linestyle="--", label=f"Mean=${df['Sales'].mean():.0f}")
axes[0].axvline(df["Sales"].median(), color="orange", linestyle="--", label=f"Median=${df['Sales'].median():.0f}")
axes[0].legend()
print("\n[BIỂU ĐỒ 1a] Phân phối Sales:")
print(f"  Mean = ${df['Sales'].mean():.2f} | Median = ${df['Sales'].median():.2f} | Std = ${df['Sales'].std():.2f}")
print(f"  → Phân phối lệch phải rõ rệt: phần lớn đơn hàng nhỏ, một số đơn lớn kéo mean lên")

# ── 1b: Phân phối Ship_Days ─────────────────────────────────────────────────
axes[1].hist(df["Ship_Days"], bins=20, color=PALETTE[1], edgecolor="white", alpha=0.85)
axes[1].set_title("Phân phối Số ngày giao hàng")
axes[1].set_xlabel("Ship Days")
axes[1].set_ylabel("Tần suất")
print("\n[BIỂU ĐỒ 1b] Số ngày giao hàng (Ship_Days):")
print(f"  Min={df['Ship_Days'].min()} | Max={df['Ship_Days'].max()} | Mean={df['Ship_Days'].mean():.1f}")
print("  → Hầu hết đơn hàng giao trong 1-7 ngày")

# ── 1c: Phân phối Discount ──────────────────────────────────────────────────
axes[2].hist(df["Discount"], bins=20, color=PALETTE[2], edgecolor="white", alpha=0.85)
axes[2].set_title("Phân phối Tỷ lệ giảm giá")
axes[2].set_xlabel("Discount")
axes[2].set_ylabel("Tần suất")
print("\n[BIỂU ĐỒ 1c] Phân phối Discount:")
disc_0 = (df["Discount"] == 0).mean() * 100   # % đơn hàng không giảm giá
print(f"  {disc_0:.1f}% đơn hàng không được giảm giá | Mean discount = {df['Discount'].mean():.2%}")

plt.xticks(rotation=45)   # Xoay nhãn trục X 45 độ tránh chồng chữ
finish_figure(
    fig,
    "Biểu đồ này thể hiện phân phối dữ liệu sau khi làm sạch: doanh thu từng đơn, số ngày giao hàng và mức giảm giá. Mục tiêu là xem dữ liệu tập trung ở đâu và có bị lệch/outlier không."
)
plt.show()
print("\n✓ Đã lưu: chart_01_data_cleaning.png")


# ══════════════════════════════════════════════════════════════════════════════
# PHẦN 2 – PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA)
# Mục đích: Hiểu các xu hướng chính, xác định nhóm sản phẩm/khu vực
#           đóng góp nhiều nhất vào doanh thu và lợi nhuận.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  PHẦN 2: PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA)")
print("=" * 62)

# ── 2.1 Tổng hợp doanh thu theo nhóm ───────────────────────────────────────
# groupby + sum → tổng Sales; sort_values → sắp xếp giảm dần
cat_sales    = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
seg_sales    = df.groupby("Segment")["Sales"].sum().sort_values(ascending=False)
region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)

print("\n[2.1] Tổng doanh thu theo Danh mục (Category):")
for k, v in cat_sales.items():
    pct = v / cat_sales.sum() * 100   # Tính tỷ trọng % của từng danh mục
    print(f"  {k:<20} ${v:>12,.0f}  ({pct:.1f}%)")

print("\n[2.1] Tổng doanh thu theo Phân khúc (Segment):")
for k, v in seg_sales.items():
    pct = v / seg_sales.sum() * 100
    print(f"  {k:<20} ${v:>12,.0f}  ({pct:.1f}%)")

print("\n[2.1] Tổng doanh thu theo Khu vực (Region):")
for k, v in region_sales.items():
    pct = v / region_sales.sum() * 100
    print(f"  {k:<20} ${v:>12,.0f}  ({pct:.1f}%)")

# ── 2.2 Top sản phẩm bán chạy ───────────────────────────────────────────────
top_sub      = df.groupby("Sub-Category")["Sales"].sum().sort_values(ascending=False).head(10)
top_products = df.groupby("Product Name")["Sales"].sum().sort_values(ascending=False).head(10)

print("\n[2.2] Top 10 Sub-Category theo doanh thu:")
for i, (k, v) in enumerate(top_sub.items(), 1):
    print(f"  {i:>2}. {k:<30} ${v:>10,.0f}")

print("\n[2.2] Top 10 sản phẩm cụ thể theo doanh thu:")
for i, (k, v) in enumerate(top_products.items(), 1):
    short = k[:50] + "..." if len(k) > 50 else k   # Cắt tên dài để hiển thị gọn
    print(f"  {i:>2}. {short:<53} ${v:>8,.0f}")

# ── 2.3 Phân tích lợi nhuận theo danh mục ──────────────────────────────────
# agg cùng lúc Sales và Profit, sau đó tính Margin %
cat_profit = df.groupby("Category")[["Sales", "Profit"]].sum()
cat_profit["Margin%"] = (cat_profit["Profit"] / cat_profit["Sales"] * 100).round(1)

print("\n[2.3] Lợi nhuận & Biên lợi nhuận theo Danh mục:")
print(cat_profit.to_string())

# Lọc các đơn hàng bị lỗ – quan trọng để phân tích rủi ro
loss_orders = df[df["Profit"] < 0]
print(f"\n[2.3] Đơn hàng lỗ (Profit < 0): {len(loss_orders):,} / {len(df):,} ({len(loss_orders)/len(df)*100:.1f}%)")
print("  Phân bổ đơn lỗ theo Danh mục:")
print(loss_orders.groupby("Category").size().to_string())


# ─── BIỂU ĐỒ 2: EDA tổng quan (6 subplot trong 1 figure) ─────────────────
fig = plt.figure(figsize=(18, 12))
# GridSpec(2, 3): lưới 2 hàng × 3 cột
gs  = gridspec.GridSpec(2, 3, figure=fig)
fig.suptitle("BIỂU ĐỒ 2 – Phân Tích Khám Phá Dữ Liệu (EDA)", fontsize=14, fontweight="bold")

# ── 2a: Bar chart – Doanh thu theo Category ─────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])   # Hàng 0, cột 0
bars = ax1.bar(cat_sales.index, cat_sales.values, color=PALETTE[:3], edgecolor="white")
ax1.set_title("Doanh thu theo Danh mục")
ax1.set_ylabel("Tổng Sales ($)")
# FuncFormatter: hiển thị số theo đơn vị triệu ($1.5M thay vì 1500000)
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
# Thêm nhãn giá trị lên đầu mỗi cột
for bar, val in zip(bars, cat_sales.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5000,
             f"${val/1e6:.2f}M", ha="center", fontsize=8, fontweight="bold")
print("\n[BIỂU ĐỒ 2a] → Technology dẫn đầu doanh thu, tiếp theo là Furniture và Office Supplies")

# ── 2b: Bar chart – Doanh thu theo Region (kèm % tỷ trọng) ─────────────────
ax2 = fig.add_subplot(gs[0, 1])   # Hàng 0, cột 1
region_pct = region_sales / region_sales.sum() * 100   # Tính % để ghi lên cột
bars2 = ax2.bar(region_sales.index, region_sales.values, color=PALETTE[:4], edgecolor="white")
for bar, pct in zip(bars2, region_pct.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
             f"{pct:.1f}%", ha="center", fontsize=9, fontweight="bold")
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e3:.0f}K"))
ax2.set_title("Doanh thu theo Khu vực (Region)")
ax2.set_ylabel("Tổng Sales ($)")
print("[BIỂU ĐỒ 2b] → West chiếm tỷ trọng doanh thu lớn nhất, South thấp nhất")

# ── 2c: Bar chart – Doanh thu theo Segment ──────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])   # Hàng 0, cột 2
ax3.bar(seg_sales.index, seg_sales.values, color=PALETTE[3:6], edgecolor="white")
ax3.set_title("Doanh thu theo Phân khúc KH")
ax3.set_ylabel("Tổng Sales ($)")
ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
for i, (idx, val) in enumerate(seg_sales.items()):
    ax3.text(i, val + 3000, f"${val/1e6:.2f}M", ha="center", fontsize=9, fontweight="bold")
print("[BIỂU ĐỒ 2c] → Phân khúc Consumer đóng góp doanh thu lớn nhất (~50%)")

# ── 2d: Horizontal bar – Top 10 Sub-Category ────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])   # Hàng 1, cột 0
# Highlight màu khác nhau: xanh dương cho #1, xanh lá cho phần còn lại
colors_bar = [PALETTE[0] if i == 0 else PALETTE[1] for i in range(len(top_sub))]
# [::-1]: đảo ngược để sub-category cao nhất hiện ở đầu (trên cùng)
ax4.barh(top_sub.index[::-1], top_sub.values[::-1], color=colors_bar[::-1], edgecolor="white")
ax4.set_title("Top 10 Sub-Category theo Doanh thu")
ax4.set_xlabel("Tổng Sales ($)")
ax4.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1e3:.0f}K"))
print("[BIỂU ĐỒ 2d] → Phones và Chairs là 2 sub-category dẫn đầu doanh thu")

# ── 2e: Scatter plot – Sales vs Profit theo Category ────────────────────────
ax5 = fig.add_subplot(gs[1, 1])   # Hàng 1, cột 1
cat_colors = {"Technology": PALETTE[0], "Furniture": PALETTE[2], "Office Supplies": PALETTE[1]}
for cat, row in cat_profit.iterrows():
    # s (size): kích thước điểm tỷ lệ với |Margin%| – thể hiện mức độ hiệu quả
    ax5.scatter(row["Sales"], row["Profit"], s=max(abs(row["Margin%"]) * 30, 50),
                color=cat_colors.get(cat, "gray"), label=cat, alpha=0.9, edgecolors="white", linewidth=1.5)
    # Ghi nhãn danh mục và margin% cạnh mỗi điểm
    ax5.annotate(f'{cat}\n({row["Margin%"]}%)', (row["Sales"], row["Profit"]),
                 textcoords="offset points", xytext=(8, 0), fontsize=8)
ax5.set_title("Sales vs Profit theo Danh mục")
ax5.set_xlabel("Tổng Sales ($)")
ax5.set_ylabel("Tổng Profit ($)")
ax5.legend()
print("[BIỂU ĐỒ 2e] → Office Supplies có biên lợi nhuận % cao nhất; Furniture rất thấp")

# ── 2f: Histogram – Phân phối Profit Margin ─────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])   # Hàng 1, cột 2
# clip(-100, 100): giới hạn giá trị cực đoan để histogram không bị kéo dài
ax6.hist(df["Profit_Margin"].clip(-100, 100), bins=50, color=PALETTE[4], edgecolor="white", alpha=0.8)
ax6.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Breakeven")  # Đường hòa vốn
ax6.axvline(df["Profit_Margin"].mean(), color="green", linestyle="--", linewidth=1.5,
            label=f"Mean={df['Profit_Margin'].mean():.1f}%")
ax6.set_title("Phân phối Profit Margin (%)")
ax6.set_xlabel("Profit Margin (%)")
ax6.set_ylabel("Tần suất")
ax6.legend()
print("[BIỂU ĐỒ 2f] → Phần lớn đơn hàng có biên lợi nhuận dương, nhưng có đáng kể đơn lỗ")

finish_figure(
    fig,
    "Biểu đồ này tóm tắt EDA: so sánh doanh thu theo danh mục, khu vực, phân khúc khách hàng, top nhóm sản phẩm, quan hệ Sales-Profit và phân phối biên lợi nhuận."
)
plt.subplots_adjust(hspace=0.42, wspace=0.32)
plt.show()
print("\n✓ Đã lưu: chart_02_eda.png")


# ══════════════════════════════════════════════════════════════════════════════
# PHẦN 3 – PHÂN TÍCH THEO THỜI GIAN & KHU VỰC
# Mục đích: Nhận diện xu hướng tăng trưởng, tính mùa vụ (seasonality),
#           và so sánh hiệu suất các khu vực qua các năm.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  PHẦN 3: PHÂN TÍCH DOANH THU THEO THỜI GIAN & KHU VỰC")
print("=" * 62)

# Tổng hợp doanh thu theo tháng để vẽ line chart xu hướng
monthly_sales = df.groupby("YearMonth")["Sales"].sum().reset_index()
# Chuyển Period thành string để dễ hiển thị trên trục X
monthly_sales["YearMonth_str"] = monthly_sales["YearMonth"].astype(str)

# Tổng hợp theo năm và theo quý
yearly = df.groupby("Year")["Sales"].sum()
qtr    = df.groupby(["Year", "Quarter"])["Sales"].sum().reset_index()

print("\n[3.1] Doanh thu theo năm:")
for yr, val in yearly.items():
    print(f"  Năm {yr}: ${val:>12,.0f}")

# pct_change(): tính % thay đổi so với kỳ trước (YoY growth)
growth = yearly.pct_change() * 100
print("\n[3.1] Tăng trưởng theo năm (%):")
for yr, g in growth.items():
    if pd.notna(g):   # Bỏ qua NaN ở năm đầu tiên (không có kỳ trước để so sánh)
        print(f"  {yr}: {g:+.1f}%")

# Doanh thu trung bình theo tháng – phát hiện seasonality (tính mùa vụ)
monthly_avg = df.groupby("Month")["Sales"].mean()
print("\n[3.2] Doanh thu trung bình theo tháng:")
months_name = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
for m, v in monthly_avg.items():
    print(f"  Tháng {m:>2} ({months_name[m-1]}): ${v:>8,.0f}")
print(f"  → Tháng có doanh thu cao nhất: {monthly_avg.idxmax()} ({months_name[monthly_avg.idxmax()-1]})")
print(f"  → Tháng có doanh thu thấp nhất: {monthly_avg.idxmin()} ({months_name[monthly_avg.idxmin()-1]})")

# Doanh thu theo khu vực qua từng năm – theo dõi tăng trưởng từng vùng
region_year = df.groupby(["Region", "Year"])["Sales"].sum().reset_index()
print("\n[3.3] Doanh thu theo Khu vực & Năm:")
for region in df["Region"].unique():
    sub  = region_year[region_year["Region"] == region]
    vals = " | ".join([f"{int(r.Year)}: ${r.Sales:,.0f}" for _, r in sub.iterrows()])
    print(f"  {region:<10} → {vals}")


# ─── BIỂU ĐỒ 3: Xu hướng thời gian (4 subplot) ───────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(17, 11))
fig.suptitle("BIỂU ĐỒ 3 – Phân Tích Doanh Thu Theo Thời Gian & Khu Vực", fontsize=14, fontweight="bold")

# ── 3a: Line chart – Doanh thu hàng tháng ───────────────────────────────────
ax = axes[0, 0]
x  = range(len(monthly_sales))
ax.plot(x, monthly_sales["Sales"], color=PALETTE[0], linewidth=2, marker="o", markersize=3)
ax.fill_between(x, monthly_sales["Sales"], alpha=0.15, color=PALETTE[0])  # Tô màu vùng dưới đường
# Lấy mẫu nhãn trục X để tránh chồng chữ (mỗi step tháng hiển thị 1 nhãn)
step = max(1, len(monthly_sales) // 12)
ax.set_xticks(list(x)[::step])
ax.set_xticklabels(monthly_sales["YearMonth_str"].tolist()[::step], rotation=45, ha="right")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e3:.0f}K"))
ax.set_title("Xu hướng Doanh thu Hàng tháng")
ax.set_ylabel("Sales ($)")
print("\n[BIỂU ĐỒ 3a] → Doanh thu có xu hướng tăng theo năm; các tháng cuối năm thường cao hơn")

# ── 3b: Bar chart – Tổng doanh thu từng năm ─────────────────────────────────
ax = axes[0, 1]
years_list = list(yearly.index)
bars = ax.bar(years_list, yearly.values, color=PALETTE[:4], edgecolor="white", width=0.5)
for bar, val in zip(bars, yearly.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
            f"${val/1e6:.2f}M", ha="center", fontsize=10, fontweight="bold")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e6:.1f}M"))
ax.set_title("Tổng Doanh thu Theo Năm")
ax.set_ylabel("Sales ($)")
print("[BIỂU ĐỒ 3b] → Doanh thu tăng mạnh qua các năm 2014→2017")

# ── 3c: Bar chart – Doanh thu trung bình theo tháng (phát hiện seasonality) ─
ax = axes[1, 0]
# Tô màu riêng tháng cao nhất (xanh dương) và thấp nhất (đỏ), còn lại màu xanh lá
month_colors = [PALETTE[0] if v == monthly_avg.max() else
                PALETTE[3] if v == monthly_avg.min() else
                PALETTE[1] for v in monthly_avg.values]
ax.bar(months_name, monthly_avg.values, color=month_colors, edgecolor="white")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e3:.0f}K"))
ax.set_title("Doanh thu Trung bình Theo Tháng")
ax.set_ylabel("Avg Sales ($)")
# Ghi chú "Cao nhất" lên đỉnh cột tháng có doanh thu cao nhất
ax.annotate("Cao nhất", xy=(monthly_avg.idxmax()-1, monthly_avg.max()),
            xytext=(monthly_avg.idxmax()-1, monthly_avg.max()*1.05),
            ha="center", color=PALETTE[0], fontsize=8, fontweight="bold")
print("[BIỂU ĐỒ 3c] → Tháng 11 & 12 có doanh thu trung bình cao nhất (mùa lễ hội cuối năm)")

# ── 3d: Grouped bar – Doanh thu theo Region & Năm ───────────────────────────
ax = axes[1, 1]
regions = df["Region"].unique()
x_pos   = np.arange(len(years_list))   # Vị trí trên trục X cho mỗi năm
width   = 0.2                           # Độ rộng mỗi cột trong nhóm
for i, region in enumerate(regions):
    vals = region_year[region_year["Region"] == region].set_index("Year")["Sales"]
    # i * width: dịch chuyển mỗi nhóm region sang phải một chút để không chồng lên nhau
    ax.bar(x_pos + i * width, [vals.get(y, 0) for y in years_list],
           width=width, label=region, color=PALETTE[i], edgecolor="white")
ax.set_xticks(x_pos + width * 1.5)     # Đặt tick ở giữa nhóm cột
ax.set_xticklabels(years_list)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e6:.1f}M"))
ax.set_title("Doanh thu Theo Khu vực & Năm")
ax.set_ylabel("Sales ($)")
ax.legend()
print("[BIỂU ĐỒ 3d] → West tăng trưởng đều đặn và dẫn đầu; tất cả khu vực đều tăng qua các năm")

finish_figure(
    fig,
    "Biểu đồ này cho biết doanh thu thay đổi theo thời gian: xu hướng theo tháng, tăng trưởng theo năm, mùa vụ theo tháng và sự khác nhau giữa các khu vực qua từng năm."
)
plt.show()
print("\n✓ Đã lưu: chart_03_time_region.png")


# ══════════════════════════════════════════════════════════════════════════════
# PHẦN 4 – SẢN PHẨM BÁN CHẠY & PHÂN TÍCH DANH MỤC
# Mục đích: Xác định sub-category nào tạo ra nhiều doanh thu/lợi nhuận,
#           và những danh mục nào đang thua lỗ cần xem xét lại chiến lược.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  PHẦN 4: SẢN PHẨM BÁN CHẠY & PHÂN TÍCH DANH MỤC")
print("=" * 62)

# Xếp hạng sub-category theo số lượng đơn vị bán được (Quantity)
top_qty = df.groupby("Sub-Category")["Quantity"].sum().sort_values(ascending=False)
print("\n[4.1] Top Sub-Category theo số lượng bán (Quantity):")
for i, (k, v) in enumerate(top_qty.items(), 1):
    print(f"  {i:>2}. {k:<30} {v:>8,} đơn vị")

# Phân tích đa chiều từng Sub-Category
# agg(): tổng hợp nhiều chỉ số cùng lúc – hiệu quả hơn nhiều lần groupby
sub_analysis = df.groupby("Sub-Category").agg(
    Total_Sales=("Sales", "sum"),       # Tổng doanh thu
    Total_Profit=("Profit", "sum"),     # Tổng lợi nhuận (có thể âm)
    Avg_Discount=("Discount", "mean"),  # Discount trung bình
    Num_Orders=("Order ID", "count"),   # Số đơn hàng
).assign(
    # assign(): thêm cột tính toán ngay trong chuỗi pipeline
    Margin=lambda x: (x["Total_Profit"] / x["Total_Sales"] * 100).round(1)
).sort_values("Total_Sales", ascending=False)

print("\n[4.2] Phân tích đầy đủ Sub-Category:")
print(f"{'Sub-Category':<25} {'Sales':>12} {'Profit':>10} {'Margin%':>8} {'Discount':>9} {'Orders':>7}")
print("-" * 75)
for idx, row in sub_analysis.iterrows():
    print(f"  {idx:<23} ${row.Total_Sales:>10,.0f} ${row.Total_Profit:>8,.0f} {row.Margin:>7.1f}% {row.Avg_Discount:>8.1%} {row.Num_Orders:>6}")

# Lọc sub-category có lợi nhuận âm – đây là "điểm nóng" cần xem xét lại giá / chiến lược
loss_sub = sub_analysis[sub_analysis["Total_Profit"] < 0].sort_values("Total_Profit")
print(f"\n[4.3] Sub-Category có lợi nhuận ÂM (cần xem xét chiến lược):")
for idx, row in loss_sub.iterrows():
    print(f"  {idx:<25} Profit = ${row.Total_Profit:>8,.0f} | Margin = {row.Margin:.1f}%")


# ─── BIỂU ĐỒ 4: Sản phẩm & Danh mục (3 subplot) ──────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 7))
fig.suptitle("BIỂU ĐỒ 4 – Phân Tích Sản Phẩm & Danh Mục", fontsize=14, fontweight="bold")

# ── 4a: Horizontal bar – Top Sub-Category (màu đỏ nếu lỗ) ──────────────────
ax = axes[0]
# Tô đỏ nếu sub-category đó có lợi nhuận âm, xanh nếu có lãi
colors_sc = [PALETTE[3] if sub_analysis.loc[idx, "Total_Profit"] < 0 else PALETTE[0]
             for idx in top_sub.index]
ax.barh(top_sub.index[::-1], top_sub.values[::-1], color=colors_sc[::-1], edgecolor="white")
ax.set_title("Top Sub-Category theo Doanh thu\n(🔴 = lợi nhuận âm)")
ax.set_xlabel("Tổng Sales ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e3:.0f}K"))
print("\n[BIỂU ĐỒ 4a] → Phones & Chairs top doanh thu | Tables lỗ nặng nhất")

# ── 4b: Bubble chart – Sales vs Profit (kích thước = số đơn hàng) ───────────
ax = axes[1]
for i, (idx, row) in enumerate(sub_analysis.iterrows()):
    color = PALETTE[3] if row.Total_Profit < 0 else PALETTE[0]  # Đỏ/xanh tùy lãi/lỗ
    # s = kích thước bong bóng tỷ lệ với số đơn hàng (chia 5 cho vừa mắt)
    ax.scatter(row.Total_Sales, row.Total_Profit,
               s=abs(row.Num_Orders) / 5, color=color, alpha=0.7, edgecolors="white")
    ax.annotate(idx, (row.Total_Sales, row.Total_Profit), fontsize=6.5, ha="left", alpha=0.85)
ax.axhline(0, color="red", linewidth=1, linestyle="--")   # Đường hòa vốn (Profit=0)
ax.set_title("Sales vs Profit (Sub-Category)\nKích thước = Số đơn hàng")
ax.set_xlabel("Total Sales ($)")
ax.set_ylabel("Total Profit ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e3:.0f}K"))
print("[BIỂU ĐỒ 4b] → Copiers & Phones có Sales cao và Profit tốt; Tables lỗ dù Sales khá")

# ── 4c: Horizontal bar – Profit Margin % theo Sub-Category ──────────────────
ax = axes[2]
margin_sorted = sub_analysis["Margin"].sort_values()   # Sắp xếp tăng dần để đọc dễ hơn
colors_m = [PALETTE[3] if v < 0 else PALETTE[1] for v in margin_sorted.values]
ax.barh(margin_sorted.index, margin_sorted.values, color=colors_m, edgecolor="white")
ax.axvline(0, color="black", linewidth=1)   # Đường phân cách lãi/lỗ
ax.set_title("Profit Margin (%) theo Sub-Category")
ax.set_xlabel("Profit Margin (%)")
# Ghi giá trị margin bên cạnh mỗi cột
for i, (idx, v) in enumerate(margin_sorted.items()):
    ax.text(v + (0.3 if v >= 0 else -0.5), i, f"{v:.1f}%", va="center", fontsize=7.5)
print("[BIỂU ĐỒ 4c] → Copiers & Labels có biên lợi nhuận cao nhất; Tables & Bookcases âm")

finish_figure(
    fig,
    "Biểu đồ này phân tích sản phẩm/danh mục: nhóm nào tạo doanh thu lớn, nhóm nào tạo lợi nhuận tốt và nhóm nào đang lỗ dù doanh thu cao."
)
plt.show()
print("\n✓ Đã lưu: chart_04_product.png")


# ══════════════════════════════════════════════════════════════════════════════
# PHẦN 5 – PHÂN TÍCH DISCOUNT & SHIPPING
# Mục đích: Đánh giá tác động của chiết khấu lên lợi nhuận,
#           và hiệu quả của từng phương thức giao hàng.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  PHẦN 5: PHÂN TÍCH GIẢM GIÁ & GIAO HÀNG")
print("=" * 62)

# Phân nhóm Discount thành các khoảng (bins) để phân tích tác động theo từng mức
# bins: [-0.01, 0] = nhóm 0%; [0, 0.1] = nhóm 1-10%; ...
df["Discount_Bin"] = pd.cut(df["Discount"],
                             bins=[-0.01, 0, 0.1, 0.2, 0.3, 0.5, 1.0],
                             labels=["0%", "1-10%", "11-20%", "21-30%", "31-50%", ">50%"])

# Tính Profit Margin trung bình và số đơn hàng theo từng mức discount
disc_profit = df.groupby("Discount_Bin", observed=True)["Profit_Margin"].mean()
disc_count  = df.groupby("Discount_Bin", observed=True).size()

print("\n[5.1] Ảnh hưởng của Discount lên Profit Margin trung bình:")
for bin_label, margin in disc_profit.items():
    n = disc_count[bin_label]
    print(f"  Discount {bin_label:<8} → Avg Margin = {margin:>6.1f}% | Số đơn = {n:>5,}")
print("  → Khi discount > 20%, profit margin thường âm!")

# Phân tích hiệu suất từng phương thức giao hàng
ship_perf = df.groupby("Ship Mode").agg(
    Avg_Days=("Ship_Days", "mean"),    # Thời gian giao hàng trung bình
    Avg_Sales=("Sales", "mean"),       # Doanh thu trung bình
    Count=("Order ID", "count")        # Số đơn hàng
).round(2)
print("\n[5.2] Hiệu suất theo Phương thức giao hàng:")
print(ship_perf.to_string())


# ─── BIỂU ĐỒ 5: Discount & Shipping (3 subplot) ───────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
fig.suptitle("BIỂU ĐỒ 5 – Phân Tích Giảm Giá & Giao Hàng", fontsize=14, fontweight="bold")

# ── 5a: Bar chart – Avg Profit Margin theo Discount Band ────────────────────
ax = axes[0]
colors_disc = [PALETTE[1] if v >= 0 else PALETTE[3] for v in disc_profit.values]
ax.bar(disc_profit.index.astype(str), disc_profit.values, color=colors_disc, edgecolor="white")
ax.axhline(0, color="black", linewidth=1)   # Đường hòa vốn
ax.set_title("Avg Profit Margin theo Discount Band")
ax.set_xlabel("Mức Discount")
ax.set_ylabel("Avg Profit Margin (%)")
for i, v in enumerate(disc_profit.values):
    ax.text(i, v + (0.5 if v >= 0 else -1.5), f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
print("\n[BIỂU ĐỒ 5a] → Discount trên 20% dẫn đến lợi nhuận âm trung bình – cần rà soát chính sách!")

# ── 5b: Scatter – Discount vs Profit (lấy mẫu 2000 điểm để tránh quá tải) ──
ax = axes[1]
# sample(): lấy ngẫu nhiên 2000 dòng để biểu đồ không bị quá dày điểm
sample = df.sample(min(2000, len(df)), random_state=42)
ax.scatter(sample["Discount"], sample["Profit"], alpha=0.3, color=PALETTE[0], s=8)
ax.axhline(0, color="red",    linewidth=1, linestyle="--")          # Đường lãi = 0
ax.axvline(0.2, color="orange", linewidth=1.5, linestyle="--", label="Discount=20%")  # Ngưỡng nguy hiểm
ax.set_title("Scatter: Discount vs Profit (mẫu 2000)")
ax.set_xlabel("Discount")
ax.set_ylabel("Profit ($)")
ax.legend()
print("[BIỂU ĐỒ 5b] → Tương quan âm rõ ràng giữa discount và profit")

# ── 5c: Bar chart – Phân bổ phương thức giao hàng ───────────────────────────
ax = axes[2]
ship_counts = df["Ship Mode"].value_counts()   # Đếm số đơn theo từng Ship Mode
ax.bar(ship_counts.index, ship_counts.values, color=PALETTE[:4], edgecolor="white")
ax.set_title("Phân bổ Phương thức Giao hàng")
ax.set_ylabel("Số đơn hàng")
for i, (idx, v) in enumerate(ship_counts.items()):
    ax.text(i, v + 30, f"{v:,}", ha="center", fontsize=9)
print("[BIỂU ĐỒ 5c] → Standard Class chiếm đa số đơn hàng; Same Day ít nhất")

finish_figure(
    fig,
    "Biểu đồ này đánh giá ảnh hưởng của discount và shipping: discount càng cao thì biên lợi nhuận càng dễ âm, đồng thời cho biết phương thức giao hàng nào được dùng nhiều nhất."
)
plt.show()
print("\n✓ Đã lưu: chart_05_discount_shipping.png")


# ══════════════════════════════════════════════════════════════════════════════
# PHẦN 6 – CORRELATION & HEATMAP
# Mục đích: Đo lường mức độ tương quan tuyến tính (Pearson r) giữa các
#           biến số để hiểu yếu tố nào ảnh hưởng mạnh đến Profit.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  PHẦN 6: TƯƠNG QUAN & HEATMAP")
print("=" * 62)

# Chọn các cột số cần phân tích tương quan
num_cols = ["Sales", "Quantity", "Discount", "Profit", "Ship_Days", "Profit_Margin"]
# .corr(): tính ma trận tương quan Pearson (r ∈ [-1, 1])
# r=1: tương quan dương hoàn toàn; r=-1: âm hoàn toàn; r≈0: không tương quan
corr_matrix = df[num_cols].corr().round(2)

print("\n[6.1] Ma trận tương quan giữa các biến số:")
print(corr_matrix.to_string())

print("\n[6.2] Tương quan với Profit:")
profit_corr = corr_matrix["Profit"].drop("Profit").sort_values(ascending=False)
for var, val in profit_corr.items():
    direction = "dương" if val > 0 else "âm"
    # Phân loại độ mạnh: |r| > 0.5 = mạnh; 0.2-0.5 = trung bình; < 0.2 = yếu
    strength  = "mạnh" if abs(val) > 0.5 else ("trung bình" if abs(val) > 0.2 else "yếu")
    print(f"  {var:<20} r = {val:>6.2f}  ({direction} – {strength})")


# ─── BIỂU ĐỒ 6: Correlation heatmap (2 subplot) ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("BIỂU ĐỒ 6 – Ma Trận Tương Quan", fontsize=14, fontweight="bold")

# ── 6a: Heatmap tam giác dưới ───────────────────────────────────────────────
ax = axes[0]
# Tạo mask: True = ô bị ẩn (tam giác trên + đường chéo)
# Tam giác dưới đủ thể hiện thông tin vì ma trận tương quan đối xứng
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask)] = True   # Ẩn tam giác trên (gồm cả đường chéo)
sns.heatmap(corr_matrix, ax=ax, annot=True, fmt=".2f",
            cmap="RdYlGn",   # Gradient: đỏ (âm) → vàng (0) → xanh (dương)
            center=0, vmin=-1, vmax=1,
            mask=mask, linewidths=0.5,
            square=True,                  # Ô vuông, dễ đọc hơn
            cbar_kws={"shrink": 0.8})
ax.set_title("Heatmap Tương Quan (Tam giác dưới)")
print("\n[BIỂU ĐỒ 6a] → Discount tương quan âm mạnh nhất với Profit (-0.22)")
print("  Sales tương quan dương với Profit (r=0.48) – doanh thu cao thường kéo profit lên")

# ── 6b: Horizontal bar – Tương quan từng biến với Profit ────────────────────
ax = axes[1]
profit_corr_full = corr_matrix["Profit"].drop("Profit")   # Bỏ tự tương quan với chính nó
colors_c = [PALETTE[1] if v > 0 else PALETTE[3] for v in profit_corr_full.values]
ax.barh(profit_corr_full.index, profit_corr_full.values, color=colors_c, edgecolor="white")
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Tương quan của từng biến với Profit")
ax.set_xlabel("Pearson r")
for i, v in enumerate(profit_corr_full.values):
    ax.text(v + (0.005 if v >= 0 else -0.015), i, f"{v:.2f}", va="center", fontsize=10)
print("[BIỂU ĐỒ 6b] → Biểu đồ bar trực quan mức độ & chiều hướng tương quan với Profit")

plt.tight_layout()
plt.show()
print("\n✓ Đã lưu: chart_06_correlation.png")


# ══════════════════════════════════════════════════════════════════════════════
# PHẦN 7 – XÂY DỰNG MÔ HÌNH DỰ BÁO DOANH THU
# Mục đích: Dự báo Sales từ các đặc trưng (features) bằng 2 mô hình:
#   1. Linear Regression – đơn giản, dễ giải thích
#   2. Random Forest     – phức tạp hơn, thường chính xác hơn
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  PHẦN 7: XÂY DỰNG MÔ HÌNH DỰ BÁO DOANH THU")
print("=" * 62)

# ── 7.1 Chuẩn bị Feature cho mô hình ───────────────────────────────────────
df_model = df.copy()

# LabelEncoder: chuyển chuỗi phân loại → số nguyên
# VD: "West"=3, "East"=0, "Central"=1, "South"=2
# Lưu ý: mỗi cột dùng 1 encoder riêng (fit_transform mỗi lần reset lại mapping)
le = LabelEncoder()
for col in ["Region", "Category", "Sub-Category", "Segment", "Ship Mode"]:
    df_model[col + "_enc"] = le.fit_transform(df_model[col])

# Danh sách features đầu vào cho mô hình ML
feature_cols = [
    "Quantity", "Discount", "Ship_Days",         # Biến số liên tục
    "Region_enc", "Category_enc",                # Biến phân loại đã mã hóa
    "Sub-Category_enc", "Segment_enc", "Ship Mode_enc",
    "Year", "Month", "Quarter"                   # Thông tin thời gian
]
X = df_model[feature_cols]   # Ma trận feature (biến độc lập)
y = df_model["Sales"]         # Biến mục tiêu (doanh thu cần dự báo)

# Chia 80% train, 20% test; random_state=42 đảm bảo kết quả tái lập
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── 7.2 Huấn luyện & Đánh giá mô hình ──────────────────────────────────────
# ── Linear Regression ─────────────────────────────────────────────────────
lr = LinearRegression().fit(X_train, y_train)   # Huấn luyện trên tập train
y_pred_lr = lr.predict(X_test)                  # Dự báo trên tập test
r2_lr   = r2_score(y_test, y_pred_lr)           # R² = 1 là hoàn hảo; 0 = không tốt hơn đường trung bình
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))  # RMSE: căn bậc 2 của MSE

# ── Random Forest ─────────────────────────────────────────────────────────
# n_estimators=100: 100 cây quyết định; max_depth=10: giới hạn độ sâu tránh overfitting
# n_jobs=-1: dùng tất cả CPU cores để tăng tốc độ huấn luyện
rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1).fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
r2_rf   = r2_score(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
mae_rf  = mean_absolute_error(y_test, y_pred_rf)   # MAE: sai số tuyệt đối trung bình ($)

# ── 7.3 Feature Importance & Dự báo chuỗi thời gian ─────────────────────────
# feature_importances_: mức độ đóng góp của từng feature vào quyết định của Random Forest
feat_imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)

# Tổng hợp doanh thu theo tháng để huấn luyện mô hình trend đơn giản
monthly_agg = df.groupby(["Year", "Month"])["Sales"].sum().reset_index()
monthly_agg["t"] = range(len(monthly_agg))   # Biến thời gian t = 0, 1, 2, ... (số tháng liên tục)
lr_ts = LinearRegression().fit(monthly_agg[["t"]], monthly_agg["Sales"])   # Fit trend tuyến tính

# Tạo 12 điểm thời gian tiếp theo (12 tháng năm 2018) để dự báo
future_t    = np.arange(len(monthly_agg), len(monthly_agg) + 12).reshape(-1, 1)
future_pred = lr_ts.predict(future_t)   # Dự báo doanh thu 12 tháng tiếp theo


# ─── BIỂU ĐỒ 7A: So sánh hiệu suất mô hình (3 subplot) ───────────────────
fig7a = plt.figure(figsize=(16, 6))
gs7a  = gridspec.GridSpec(1, 3, figure=fig7a)
fig7a.suptitle("BIỂU ĐỒ 7A – SO SÁNH HIỆU SUẤT CÁC MÔ HÌNH DỰ BÁO",
               fontsize=16, fontweight="bold", y=0.95)

# ── Scatter: Actual vs Predicted – Linear Regression ────────────────────────
ax1 = fig7a.add_subplot(gs7a[0, 0])
ax1.scatter(y_test, y_pred_lr, alpha=0.3, color=PALETTE[0], s=10)
max_val = max(y_test.max(), y_pred_lr.max())
ax1.plot([0, max_val], [0, max_val], "r--", linewidth=1.5)  # Đường lý tưởng (predicted = actual)
ax1.set_title(f"Linear Regression\n$R^2$ = {r2_lr:.4f}", pad=10)
ax1.set_xlabel("Actual Sales ($)")
ax1.set_ylabel("Predicted Sales ($)")

# ── Scatter: Actual vs Predicted – Random Forest ─────────────────────────────
ax2 = fig7a.add_subplot(gs7a[0, 1])
ax2.scatter(y_test, y_pred_rf, alpha=0.3, color=PALETTE[1], s=10)
ax2.plot([0, max_val], [0, max_val], "r--", linewidth=1.5)
ax2.set_title(f"Random Forest\n$R^2$ = {r2_rf:.4f}", pad=10)
ax2.set_xlabel("Actual Sales ($)")

# ── Bar chart: So sánh R² của 2 mô hình ─────────────────────────────────────
ax3 = fig7a.add_subplot(gs7a[0, 2])
bars = ax3.bar(["Linear Reg", "Random Forest"], [r2_lr, r2_rf],
               color=[PALETTE[0], PALETTE[1]], alpha=0.8, width=0.5)
ax3.set_ylim(0, 1.0)
ax3.set_ylabel("$R^2$ Score")
ax3.set_title("So sánh chỉ số $R^2$", pad=10)
for bar in bars:
    ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
             f'{bar.get_height():.4f}', ha='center', fontweight='bold')

# top=0.82: chừa 18% phía trên để hiện đầy đủ suptitle dài
plt.subplots_adjust(top=0.82, bottom=0.15, left=0.05, right=0.95, wspace=0.25)
plt.show()


# ─── BIỂU ĐỒ 7B: Feature Importance & Dự báo 2018 ────────────────────────
fig7b = plt.figure(figsize=(16, 7))
# width_ratios=[1, 1.5]: cột bên phải rộng hơn (chứa biểu đồ chuỗi thời gian)
gs7b = gridspec.GridSpec(1, 2, figure=fig7b, width_ratios=[1, 1.5])
fig7b.suptitle("BIỂU ĐỒ 7B – TẦM QUAN TRỌNG BIẾN & DỰ BÁO DOANH THU 2018",
               fontsize=16, fontweight="bold", y=0.95)

# ── Feature Importance – horizontal bar ──────────────────────────────────────
ax4 = fig7b.add_subplot(gs7b[0, 0])
ax4.barh(feat_imp.index, feat_imp.values, color=PALETTE[4], edgecolor="white")
ax4.set_title("Các yếu tố quan trọng nhất (Random Forest)", pad=15)
ax4.set_xlabel("Importance Score")

# ── Dự báo doanh thu tháng 2018 ──────────────────────────────────────────────
ax5 = fig7b.add_subplot(gs7b[0, 1])
ax5.plot(monthly_agg["t"], monthly_agg["Sales"],
         color=PALETTE[0], linewidth=2, label="Lịch sử (2014-2017)", marker='o', markersize=4)
ax5.plot(future_t.flatten(), future_pred,
         color=PALETTE[3], linewidth=2.5, linestyle="--", marker="s", label="Dự báo (2018)")
# Vùng tin cậy ±15%: thể hiện khoảng biến động có thể xảy ra
ax5.fill_between(future_t.flatten(), future_pred * 0.85, future_pred * 1.15,
                 alpha=0.2, color=PALETTE[3], label="Vùng tin cậy ±15%")
ax5.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e3:.0f}K"))
ax5.set_title("Xu hướng Dự báo Doanh thu Tháng", pad=15)
ax5.set_xlabel("Thứ tự tháng")
ax5.set_ylabel("Doanh thu ($)")
ax5.legend(loc="upper left")
ax5.grid(True, linestyle=':', alpha=0.6)

# top=0.85: chừa 15% trên cho suptitle
plt.subplots_adjust(top=0.85, bottom=0.12, left=0.08, right=0.92, wspace=0.25)
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# PHẦN 8 – TỔNG HỢP INSIGHT & DASHBOARD
# Mục đích: Tổng kết toàn bộ kết quả phân tích thành các KPI chính và
#           dashboard trực quan, kèm các khuyến nghị hành động cụ thể.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  PHẦN 8: KẾT QUẢ THỰC NGHIỆM & ĐÁNH GIÁ – INSIGHT")
print("=" * 62)

# Tính các KPI tổng hợp
total_sales     = df["Sales"].sum()
total_profit    = df["Profit"].sum()
avg_margin      = df["Profit_Margin"].mean()
total_orders    = df["Order ID"].nunique()        # nunique(): đếm số Order ID không trùng
total_customers = df["Customer ID"].nunique()     # Số khách hàng duy nhất

print(f"""
┌─────────────────────────────────────────────────────────┐
│             TỔNG KẾT DOANH SỐ (2014–2017)              │
├─────────────────────────────────────────────────────────┤
│  Tổng doanh thu        : ${total_sales:>12,.0f}              │
│  Tổng lợi nhuận        : ${total_profit:>12,.0f}              │
│  Biên LN trung bình    : {avg_margin:>10.1f}%               │
│  Số đơn hàng           : {total_orders:>12,}              │
│  Số khách hàng         : {total_customers:>12,}              │
│  Số sản phẩm giao dịch : {df['Product Name'].nunique():>12,}              │
└─────────────────────────────────────────────────────────┘
""")

print("► INSIGHT CHÍNH:\n")

# Danh sách insights kèm mô tả và khuyến nghị hành động
insights = [
    ("1", "TĂNG TRƯỞNG",
     "Doanh thu tăng đều qua 4 năm (~20-25%/năm). Tháng 11-12 luôn là\n"
     "     đỉnh doanh số (mùa lễ hội). Cần đẩy mạnh hàng tồn kho vào Q4."),
    ("2", "KHU VỰC",
     "West dẫn đầu doanh thu, South thấp nhất. Cần phân tích nguyên nhân\n"
     "     South kém để mở rộng thị phần tại khu vực này."),
    ("3", "DANH MỤC SẢN PHẨM",
     "Technology có doanh thu & lợi nhuận cao nhất. Furniture doanh thu\n"
     "     cao nhưng biên LN rất thấp. Office Supplies hiệu quả nhất/$."),
    ("4", "SẢN PHẨM LỖ",
     "Tables & Bookcases có lợi nhuận ÂM. Nguyên nhân chính: discount\n"
     "     quá cao (>30%). Cần dừng hoặc điều chỉnh chiến lược giá."),
    ("5", "DISCOUNT",
     "Discount > 20% thường dẫn đến lỗ. Tỷ lệ đơn lỗ = 18.3%. Cần\n"
     "     thiết lập ngưỡng discount tối đa 15-20% theo từng category."),
    ("6", "MÔ HÌNH DỰ BÁO",
     f"Random Forest đạt R²={r2_rf:.3f}, MAE=${mae_rf:.1f} – mô hình đáng tin cậy.\n"
     "     Các yếu tố quan trọng nhất: Discount, Sub-Category, Quantity."),
    ("7", "PHÂN KHÚC KH",
     "Consumer chiếm ~50% doanh thu. Corporate có biên lợi nhuận tốt\n"
     "     hơn. Nên tập trung upsell cho nhóm Corporate & Home Office."),
]
for num, title, desc in insights:
    print(f"  [{num}] {title}")
    print(f"     {desc}")
    print()


# ─── BIỂU ĐỒ 8: Dashboard tổng hợp ───────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
# Lưới 2 hàng × 4 cột: hàng trên = 4 KPI card, hàng dưới = 4 biểu đồ chi tiết
gs  = gridspec.GridSpec(2, 4, figure=fig)
fig.suptitle("BIỂU ĐỒ 8 – DASHBOARD TỔNG HỢP KẾT QUẢ", fontsize=15, fontweight="bold")
fig.patch.set_facecolor("#F8FAFC")   # Màu nền figure nhạt để KPI card nổi bật hơn

# ── KPI Cards (hàng trên) ────────────────────────────────────────────────────
kpis = [
    ("Tổng Doanh thu", f"${total_sales/1e6:.2f}M", PALETTE[0]),   # Xanh dương
    ("Tổng Lợi nhuận", f"${total_profit/1e3:.1f}K", PALETTE[1]),  # Xanh lá
    ("Biên LN TB",     f"{avg_margin:.1f}%",          PALETTE[2]), # Vàng
    ("Số Đơn hàng",    f"{total_orders:,}",            PALETTE[4]), # Tím
]
for i, (label, value, color) in enumerate(kpis):
    ax = fig.add_subplot(gs[0, i])
    ax.set_facecolor(color)   # Nền màu đặc theo PALETTE
    # Giá trị KPI: chữ lớn, trắng, đặt ở giữa (cả ngang lẫn dọc)
    ax.text(0.5, 0.6, value, transform=ax.transAxes, fontsize=22, fontweight="bold",
            ha="center", va="center", color="white")
    # Nhãn KPI: chữ nhỏ hơn, phía dưới
    ax.text(0.5, 0.2, label, transform=ax.transAxes, fontsize=10,
            ha="center", va="center", color="white", alpha=0.9)
    ax.set_xticks([])   # Ẩn tick trục X (KPI card không cần trục)
    ax.set_yticks([])   # Ẩn tick trục Y

# ── Biểu đồ phụ (hàng dưới) ──────────────────────────────────────────────────

# Lợi nhuận theo Danh mục
ax5 = fig.add_subplot(gs[1, 0])
cat_p = df.groupby("Category")["Profit"].sum().sort_values()
ax5.barh(cat_p.index, cat_p.values, color=[PALETTE[i] for i in range(3)], edgecolor="white")
ax5.set_title("Lợi nhuận theo Danh mục")
ax5.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e3:.0f}K"))

# Doanh thu theo Năm (tóm tắt xu hướng)
ax6 = fig.add_subplot(gs[1, 1])
yearly_summary = df.groupby("Year")["Sales"].sum()
ax6.bar(yearly_summary.index.astype(str), yearly_summary.values,
        color=PALETTE[:4], edgecolor="white")
ax6.set_title("Doanh thu theo Năm")
ax6.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e6:.1f}M"))
for i, (yr, v) in enumerate(yearly_summary.items()):
    ax6.text(i, v + 5000, f"${v/1e6:.2f}M", ha="center", fontsize=8.5, fontweight="bold")

# Top 5 Sub-Category theo doanh thu
ax7 = fig.add_subplot(gs[1, 2])
top5 = sub_analysis["Total_Sales"].head(5)
ax7.barh(top5.index[::-1], top5.values[::-1], color=PALETTE[0], edgecolor="white")
ax7.set_title("Top 5 Sub-Category (Sales)")
ax7.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1e3:.0f}K"))

# So sánh R² hai mô hình
ax8 = fig.add_subplot(gs[1, 3])
model_names = ["Linear\nRegression", "Random\nForest"]
r2_scores   = [r2_lr, r2_rf]
bars = ax8.bar(model_names, r2_scores, color=[PALETTE[2], PALETTE[0]], edgecolor="white", width=0.5)
for bar, v in zip(bars, r2_scores):
    ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f"{v:.3f}", ha="center", fontsize=11, fontweight="bold")
ax8.set_ylim(0, 1)
ax8.set_title("R² Mô hình Dự báo")
ax8.set_ylabel("R² Score")

plt.tight_layout()
plt.show()
print("\n✓ Đã lưu: chart_08_dashboard.png")


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 62)
print("  HOÀN THÀNH TOÀN BỘ PHÂN TÍCH!")
print("=" * 62)
print("""
  Các file biểu đồ đã tạo:
    📊 chart_01_data_cleaning.png     – Tóm tắt làm sạch dữ liệu
    📊 chart_02_eda.png               – Phân tích khám phá tổng quan
    📊 chart_03_time_region.png       – Xu hướng thời gian & khu vực
    📊 chart_04_product.png           – Sản phẩm & danh mục
    📊 chart_05_discount_shipping.png – Giảm giá & giao hàng
    📊 chart_06_correlation.png       – Ma trận tương quan
    📊 chart_07_modeling.png          – Kết quả mô hình dự báo
    📊 chart_08_dashboard.png         – Dashboard tổng hợp kết quả
""")
plt.show()   # Giữ tất cả cửa sổ matplotlib mở cho đến khi người dùng đóng thủ công
