import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Thiết lập phong cách biểu đồ thống nhất
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

# -------------------- CẤU HÌNH TRANG --------------------
st.set_page_config(
    page_title="Retail Sales Analytics",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #142B4A;
    --blue: #2563EB;
    --light-blue: #EFF6FF;
    --ink: #172B4D;
    --muted: #64748B;
}
html, body, [class*="css"] {
    font-family: 'Be Vietnam Pro', sans-serif;
}
.stApp {
    background: #F5F7FB;
    color: var(--ink);
}
[data-testid="stHeader"] {
    background: rgba(245,247,251,0.88);
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1440px;
}
.main-title {
    font-size: 2.25rem;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -1px;
    color: #142B4A;
    margin-bottom: 5px;
}
.sub-title {
    color: #64748B;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}
h1, h2, h3 {
    color: #142B4A !important;
    font-weight: 700 !important;
    letter-spacing: -0.4px;
}
h2 {
    margin-top: 1rem !important;
}
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 4px 16px rgba(20,43,74,0.045);
}
[data-testid="stMetricLabel"] {
    color: #64748B !important;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: #142B4A !important;
    font-weight: 800;
}
[data-testid="stMetricDelta"] {
    color: #2563EB !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #142B4A 0%, #1D3D66 100%);
}
[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: rgba(255,255,255,0.09);
    border: 1px dashed rgba(255,255,255,0.45);
    border-radius: 12px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 7px 9px;
    border-radius: 9px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,0.12);
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid #E5EAF2;
    border-radius: 12px;
    overflow: hidden;
}
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    font-weight: 700;
    border: 0;
    padding: 0.6rem 1rem;
}
.stButton > button[kind="primary"] {
    background: #2563EB;
}
div[data-testid="stAlert"] {
    border-radius: 12px;
}
hr {
    border-color: #E5EAF2;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📊 Retail Sales Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Dashboard phân tích dữ liệu kinh doanh và bán hàng · Năm 2023</div>', unsafe_allow_html=True)
st.write("")

# -------------------- HÀM XỬ LÝ DỮ LIỆU --------------------
REQUIRED_COLUMNS = [
    "Date", "Gender", "Age", "Product Category",
    "Quantity", "Price per Unit", "Total Amount"
]

def clean_data(raw_df):
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_columns:
        raise ValueError("File thiếu các cột bắt buộc: " + ", ".join(missing_columns))

    df = raw_df.copy()

    # Chuẩn hóa giới tính và danh mục sản phẩm
    df["Gender"] = df["Gender"].astype("string").str.strip().str.title()
    df["Product Category"] = (
        df["Product Category"].astype("string").str.strip().str.title()
    )

    # Chuyển kiểu dữ liệu
    for col in ["Age", "Quantity", "Price per Unit", "Total Amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Ghi nhận thông tin trước khi làm sạch
    missing_before = int(df[REQUIRED_COLUMNS].isnull().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    df["Calculated Amount"] = df["Quantity"] * df["Price per Unit"]
    revenue_error_count = int(
        (df["Total Amount"].sub(df["Calculated Amount"]).abs() > 1e-8).sum()
    )

    # Loại bỏ dòng thiếu hoặc không hợp lệ, theo notebook
    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df[
        (df["Age"] > 0) &
        (df["Age"] <= 100) &
        (df["Quantity"] > 0) &
        (df["Price per Unit"] > 0) &
        (df["Total Amount"] >= 0)
    ].copy()

    # Chỉ giữ dữ liệu năm 2023 như notebook
    df = df[df["Date"].dt.year == 2023].copy()

    moc_tuoi = [0, 18, 25, 35, 45, 55, 100]
    ten_nhom_tuoi = [
        "Dưới 18", "18-25", "26-35",
        "36-45", "46-55", "Trên 55"
    ]
    df["Age Group"] = pd.cut(
        df["Age"], bins=moc_tuoi, labels=ten_nhom_tuoi,
        right=True, include_lowest=True
    )
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    df["Month Name"] = df["Date"].dt.month_name()

    info = {
        "missing_before": missing_before,
        "duplicates": duplicate_count,
        "revenue_errors": revenue_error_count
    }
    return df, info


def money(value):
    return f"{value:,.0f}"


def show_matplotlib(fig):
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#DCE3ED")
        ax.spines["bottom"].set_color("#DCE3ED")
        ax.tick_params(colors="#52627A", labelsize=9)
        ax.xaxis.label.set_color("#52627A")
        ax.yaxis.label.set_color("#52627A")
        ax.grid(axis="y", color="#E8EDF4", linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=2)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# -------------------- THANH BÊN --------------------
with st.sidebar:
    st.header("⚙️ Điều hướng")
    page = st.radio(
        "Chọn nội dung",
        [
            "Tổng quan",
            "Làm sạch dữ liệu",
            "Phân tích khách hàng",
            "Phân tích sản phẩm",
            "Phân tích doanh thu",
            "Tương quan dữ liệu",
            "Mô hình dự đoán"
        ]
    )
    st.divider()
    st.caption("Dữ liệu phân tích: năm 2023")
    uploaded_file = st.file_uploader("Tải dữ liệu CSV", type=["csv"])

# -------------------- ĐỌC FILE --------------------
if uploaded_file is None:
    st.info("👈 Hãy tải lên file **retail_sales_dataset.csv** ở thanh bên để bắt đầu phân tích.")
    st.markdown("""
    **File CSV cần có các cột:**

    `Date`, `Gender`, `Age`, `Product Category`, `Quantity`,
    `Price per Unit`, `Total Amount`.

    Ứng dụng sẽ tự làm sạch dữ liệu theo quy trình trong notebook và lọc các giao dịch năm 2023.
    """)
    st.stop()

try:
    raw = pd.read_csv(uploaded_file)
    df, cleaning_info = clean_data(raw)
except Exception as e:
    st.error(f"Không thể xử lý dữ liệu: {e}")
    st.stop()

if df.empty:
    st.warning("Không có dữ liệu hợp lệ thuộc năm 2023 sau khi làm sạch. Hãy kiểm tra cột Date và dữ liệu trong file.")
    st.stop()

# Bảng thống kê dùng chung
stats_age = df.groupby("Age Group", observed=False).agg(
    So_giao_dich=("Transaction ID", "count") if "Transaction ID" in df.columns else ("Age", "count"),
    Tong_so_san_pham=("Quantity", "sum"),
    Doanh_thu=("Total Amount", "sum"),
    Tuoi_trung_binh=("Age", "mean")
)
stats_gender = df.groupby("Gender").agg(
    So_giao_dich=("Gender", "count"),
    Tong_so_san_pham=("Quantity", "sum"),
    Doanh_thu=("Total Amount", "sum")
).sort_values("Doanh_thu", ascending=False)
stats_category = df.groupby("Product Category").agg(
    So_giao_dich=("Product Category", "count"),
    Tong_so_san_pham=("Quantity", "sum"),
    Doanh_thu=("Total Amount", "sum"),
    Gia_ban_trung_binh=("Price per Unit", "mean")
).sort_values("Doanh_thu", ascending=False)

# -------------------- 1. TỔNG QUAN --------------------
if page == "Tổng quan":
    st.title("Tổng quan kinh doanh")
    st.caption("Tóm tắt tình hình bán hàng trong năm 2023.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng doanh thu", money(df["Total Amount"].sum()))
    c2.metric("Số giao dịch", f"{len(df):,}")
    c3.metric("Sản phẩm đã bán", f"{int(df['Quantity'].sum()):,}")
    c4.metric("Số nhóm sản phẩm", f"{df['Product Category'].nunique():,}")

    st.subheader("Doanh thu theo tháng")
    revenue_month = df.groupby("Month")["Total Amount"].sum().reindex(range(1, 13), fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(revenue_month.index, revenue_month.values, marker="o", linewidth=2)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Tháng")
    ax.set_ylabel("Doanh thu")
    ax.grid(alpha=0.3)
    show_matplotlib(fig)

    left, right = st.columns(2)
    with left:
        st.subheader("Doanh thu theo danh mục")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(stats_category.index, stats_category["Doanh_thu"])
        ax.set_ylabel("Doanh thu")
        ax.tick_params(axis="x", rotation=25)
        show_matplotlib(fig)
    with right:
        st.subheader("Doanh thu theo giới tính")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(stats_gender.index, stats_gender["Doanh_thu"])
        ax.set_ylabel("Doanh thu")
        show_matplotlib(fig)

# -------------------- 2. LÀM SẠCH DỮ LIỆU --------------------
elif page == "Làm sạch dữ liệu":
    st.title("Kiểm tra và làm sạch dữ liệu")
    st.write("Các chỉ số kiểm tra được tính trên dữ liệu sau khi chuyển kiểu dữ liệu và chuẩn hóa, trước khi lọc dòng không hợp lệ.")
    a, b, c = st.columns(3)
    a.metric("Giá trị thiếu ở cột cần thiết", f"{cleaning_info['missing_before']:,}")
    b.metric("Dòng trùng lặp", f"{cleaning_info['duplicates']:,}")
    c.metric("Doanh thu không khớp phép tính", f"{cleaning_info['revenue_errors']:,}")

    st.subheader("Quy trình làm sạch")
    st.markdown("""
    1. Chuẩn hóa `Gender` và `Product Category`.
    2. Chuyển `Date` sang kiểu ngày tháng và các cột số sang kiểu số.
    3. Loại bỏ dòng thiếu dữ liệu ở các cột cần thiết.
    4. Loại bỏ tuổi không hợp lệ, số lượng hoặc giá bán không dương, doanh thu âm.
    5. Lọc các giao dịch thuộc năm 2023.
    """)
    st.subheader("Thống kê mô tả sau làm sạch")
    st.dataframe(df.describe(include="all").T, use_container_width=True)
    st.subheader("Dữ liệu sau làm sạch")
    st.dataframe(df.head(100), use_container_width=True)
    st.caption(f"Đang hiển thị tối đa 100 dòng đầu tiên trên tổng {len(df):,} dòng.")

    st.subheader("Kiểm tra outliers (IQR)")
    numeric_col = st.selectbox("Chọn cột số", ["Age", "Quantity", "Price per Unit", "Total Amount"])
    q1 = df[numeric_col].quantile(0.25)
    q3 = df[numeric_col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = df[(df[numeric_col] < lower) | (df[numeric_col] > upper)]
    st.write(f"Ngưỡng IQR: từ **{lower:,.2f}** đến **{upper:,.2f}**.")
    st.metric("Số giá trị ngoại lệ phát hiện", f"{len(outliers):,}")
    st.caption("Outliers được thống kê để kiểm tra, không tự động xóa khỏi dữ liệu.")

# -------------------- 3. PHÂN TÍCH KHÁCH HÀNG --------------------
elif page == "Phân tích khách hàng":
    st.title("Phân tích khách hàng")
    left, right = st.columns(2)
    with left:
        st.subheader("Số giao dịch theo nhóm tuổi")
        age_counts = df["Age Group"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(age_counts.index.astype(str), age_counts.values)
        ax.set_xlabel("Nhóm tuổi")
        ax.set_ylabel("Số giao dịch")
        ax.tick_params(axis="x", rotation=20)
        show_matplotlib(fig)
    with right:
        st.subheader("Doanh thu theo giới tính")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(stats_gender.index, stats_gender["Doanh_thu"])
        ax.set_xlabel("Giới tính")
        ax.set_ylabel("Doanh thu")
        show_matplotlib(fig)

    st.subheader("Thống kê theo nhóm tuổi")
    st.dataframe(stats_age.round(2), use_container_width=True)
    st.subheader("Thống kê theo giới tính")
    st.dataframe(stats_gender.round(2), use_container_width=True)

# -------------------- 4. PHÂN TÍCH SẢN PHẨM --------------------
elif page == "Phân tích sản phẩm":
    st.title("Phân tích danh mục sản phẩm")
    st.subheader("Doanh thu theo danh mục")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(stats_category.index, stats_category["Doanh_thu"])
    ax.set_xlabel("Danh mục sản phẩm")
    ax.set_ylabel("Doanh thu")
    ax.tick_params(axis="x", rotation=20)
    show_matplotlib(fig)

    st.subheader("Bảng thống kê sản phẩm")
    st.dataframe(stats_category.round(2), use_container_width=True)

    best = stats_category["Doanh_thu"].idxmax()
    st.success(f"Danh mục có doanh thu cao nhất: **{best}** ({money(stats_category.loc[best, 'Doanh_thu'])}).")

# -------------------- 5. PHÂN TÍCH DOANH THU --------------------
elif page == "Phân tích doanh thu":
    st.title("Phân tích doanh thu theo thời gian")
    revenue_month = df.groupby("Month")["Total Amount"].sum().reindex(range(1, 13), fill_value=0)
    st.subheader("Doanh thu theo tháng năm 2023")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(revenue_month.index, revenue_month.values, marker="o")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Tháng")
    ax.set_ylabel("Doanh thu")
    ax.grid(alpha=0.3)
    show_matplotlib(fig)
    st.dataframe(revenue_month.rename("Doanh thu").to_frame(), use_container_width=True)

    st.subheader("Doanh thu theo danh mục sản phẩm")
    revenue_category = df.groupby("Product Category")["Total Amount"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(revenue_category.index, revenue_category.values)
    ax.set_xlabel("Danh mục")
    ax.set_ylabel("Doanh thu")
    ax.tick_params(axis="x", rotation=20)
    show_matplotlib(fig)
    st.dataframe(revenue_category.rename("Doanh thu").to_frame(), use_container_width=True)

# -------------------- 6. TƯƠNG QUAN DỮ LIỆU --------------------
elif page == "Tương quan dữ liệu":
    st.title("Phân tích mối quan hệ giữa các yếu tố")
    left, right = st.columns(2)
    with left:
        st.subheader("Số lượng sản phẩm và doanh thu")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(df["Quantity"], df["Total Amount"], alpha=0.6)
        ax.set_xlabel("Số lượng")
        ax.set_ylabel("Doanh thu")
        ax.grid(alpha=0.3)
        show_matplotlib(fig)
    with right:
        st.subheader("Giá bán và doanh thu")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(df["Price per Unit"], df["Total Amount"], alpha=0.6)
        ax.set_xlabel("Giá mỗi sản phẩm")
        ax.set_ylabel("Tổng doanh thu")
        ax.grid(alpha=0.3)
        show_matplotlib(fig)

    st.subheader("Hệ số tương quan")
    corr = df[["Quantity", "Price per Unit", "Total Amount"]].corr()
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(corr, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=20)
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    show_matplotlib(fig)

# -------------------- 7. MÔ HÌNH DỰ ĐOÁN --------------------
elif page == "Mô hình dự đoán":
    st.title("Mô hình dự đoán doanh thu")
    st.write("Mô hình Linear Regression sử dụng hai biến đầu vào: số lượng sản phẩm và giá bán mỗi sản phẩm.")

    if len(df) < 5:
        st.warning("Cần ít nhất 5 dòng dữ liệu hợp lệ để huấn luyện và kiểm tra mô hình.")
        st.stop()

    X = df[["Quantity", "Price per Unit"]]
    y = df["Total Amount"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    st.subheader("Thông tin huấn luyện")
    x1, x2 = st.columns(2)
    x1.metric("Số dòng Train", f"{len(X_train):,}")
    x2.metric("Số dòng Test", f"{len(X_test):,}")

    st.subheader("Các chỉ số đánh giá")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"{mae:,.2f}")
    m2.metric("MSE", f"{mse:,.2f}")
    m3.metric("RMSE", f"{rmse:,.2f}")
    m4.metric("R² Score", f"{r2:.4f}")

    st.subheader("Doanh thu thực tế và doanh thu dự đoán")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_test, y_pred, alpha=0.65)
    min_val = min(float(y_test.min()), float(np.min(y_pred)))
    max_val = max(float(y_test.max()), float(np.max(y_pred)))
    ax.plot([min_val, max_val], [min_val, max_val], linestyle="--")
    ax.set_xlabel("Doanh thu thực tế")
    ax.set_ylabel("Doanh thu dự đoán")
    ax.grid(alpha=0.3)
    show_matplotlib(fig)

    st.subheader("Thử dự đoán doanh thu")
    col1, col2 = st.columns(2)
    with col1:
        quantity = st.number_input("Số lượng sản phẩm", min_value=1, value=5, step=1)
    with col2:
        price = st.number_input("Giá mỗi sản phẩm", min_value=0.01, value=100.0, step=1.0)
    if st.button("🔮 Dự đoán doanh thu", type="primary"):
        predicted = model.predict(pd.DataFrame({
            "Quantity": [quantity],
            "Price per Unit": [price]
        }))[0]
        st.success(f"Doanh thu dự đoán: **{money(predicted)}**")
        st.caption("Kết quả được tính từ mô hình Linear Regression đã huấn luyện trên dữ liệu đang tải lên.")

    st.subheader("Hệ số mô hình")
    coef_df = pd.DataFrame({
        "Biến": X.columns,
        "Hệ số": model.coef_
    })
    st.dataframe(coef_df, use_container_width=True)
    st.write(f"Hệ số chặn (intercept): **{model.intercept_:,.4f}**")

# -------------------- TẢI DỮ LIỆU ĐÃ LÀM SẠCH --------------------
st.sidebar.divider()
csv_data = df.to_csv(index=False).encode("utf-8-sig")
st.sidebar.download_button(
    "⬇️ Tải dữ liệu đã làm sạch",
    data=csv_data,
    file_name="retail_sales_cleaned_2023.csv",
    mime="text/csv"
)
st.sidebar.caption(f"{len(df):,} dòng dữ liệu hợp lệ đang được phân tích.")
