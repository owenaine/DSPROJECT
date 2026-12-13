import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import date

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION - MUST BE THE FIRST STREAMLIT COMMAND
# ---------------------------------------------------------
st.set_page_config(
    page_title="Sales Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. CUSTOM DESIGN / COLOURS
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #f4f7fb 0%, #eef2ff 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101a35 0%, #182b50 100%);
}
[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 12px;
    border-radius: 9px;
}
h1, h2, h3 { color: #172554; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; }
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 18px 20px;
    border-radius: 15px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
}
div[data-testid="stMetricLabel"] { color: #64748b; }
div[data-testid="stMetricValue"] { color: #172554; }
.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: 0;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    color: white;
    border: 0;
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
}
div[data-testid="stForm"] {
    background: white;
    padding: 22px;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
}
div[data-testid="stAlert"] { border-radius: 12px; }
.hero {
    background: linear-gradient(110deg, #172554, #2563eb 60%, #7c3aed);
    padding: 28px 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 22px;
}
.hero h1 { color: white !important; margin: 0; }
.hero p { color: #dbeafe; margin: 8px 0 0 0; }
.section-note {
    color: #64748b;
    font-size: 0.92rem;
    margin-top: -8px;
}
.small-card {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 18px;
    border-radius: 15px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 3. FILE LOCATIONS AND DATA / MODEL LOADING
# Keep these three files in the SAME folder as app.py:
# app.py, best_sales_prediction_model.joblib, sales_data.csv
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_sales_prediction_model.joblib"
DATA_PATH = BASE_DIR / "sales_data.csv"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    if "Sale_Date" in data.columns:
        data["Sale_Date"] = pd.to_datetime(data["Sale_Date"], dayfirst=True, errors="coerce")
    for col in ["Sales_Amount", "Quantity_Sold", "Unit_Cost", "Unit_Price", "Discount"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the trained model. Check that {MODEL_PATH.name} is beside app.py.")
    st.exception(e)
    st.stop()

try:
    sales_df = load_data()
except Exception as e:
    st.error(f"Could not load the sales dataset. Check that {DATA_PATH.name} is beside app.py.")
    st.exception(e)
    st.stop()

# ---------------------------------------------------------
# 4. SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 📊 SALES IQ")
    st.caption("SMALL BUSINESS INTELLIGENCE")
    st.markdown("---")
    page = st.radio(
        "MAIN MENU",
        ["🏠  Dashboard Home", "🔮  Sales Prediction", "📈  Sales Analytics", "🏆  Model Performance", "🤖  Model Information"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("### 📌 Project")
    st.caption("Machine Learning powered sales forecasting")
    st.markdown("---")
    st.caption("© Sales Prediction System")

# ---------------------------------------------------------
# 5. HELPER FUNCTIONS AND MODEL EVALUATION RESULTS
# ---------------------------------------------------------
METRICS_PATH = BASE_DIR / "sales_model_metrics.csv"

@st.cache_data
def load_model_metrics():
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return pd.DataFrame()

model_metrics = load_model_metrics()

def money(value):
    return f"{value:,.2f}"

def make_prediction(product_id, sales_rep, region, quantity, category,
                    unit_cost, unit_price, customer_type, discount,
                    payment_method, sales_channel, sale_date):
    # IMPORTANT: These feature names and order match the saved model.
    input_data = pd.DataFrame({
        "Product_ID": [product_id],
        "Sales_Rep": [sales_rep],
        "Region": [region],
        "Quantity_Sold": [quantity],
        "Product_Category": [category],
        "Unit_Cost": [unit_cost],
        "Unit_Price": [unit_price],
        "Customer_Type": [customer_type],
        "Discount": [discount],
        "Payment_Method": [payment_method],
        "Sales_Channel": [sales_channel],
        "Sale_Year": [sale_date.year],
        "Sale_Month": [sale_date.month],
        "Sale_Day": [sale_date.day],
        "Sale_DayOfWeek": [sale_date.weekday()],
        "Sale_Quarter": [((sale_date.month - 1) // 3) + 1],
        "Is_Weekend": [1 if sale_date.weekday() >= 5 else 0]
    })
    return float(model.predict(input_data)[0])

# Use the actual category values found in the supplied dataset.
def options_for(column, fallback):
    if column in sales_df.columns:
        values = sales_df[column].dropna().astype(str).unique().tolist()
        if values:
            return sorted(values)
    return fallback

regions = options_for("Region", ["Central", "Eastern", "Western", "Northern"])
categories = options_for("Product_Category", ["Food"])
sales_reps = options_for("Sales_Rep", ["Alex"])
customer_types = options_for("Customer_Type", ["New", "Returning"])
payment_methods = options_for("Payment_Method", ["Cash", "Mobile Money", "Card"])
sales_channels = options_for("Sales_Channel", ["Online", "Retail"])

# ---------------------------------------------------------
# 6. DASHBOARD HOME
# ---------------------------------------------------------
if page == "🏠  Dashboard Home":
    st.markdown("""
    <div class="hero">
        <h1>Sales Intelligence Dashboard</h1>
        <p>Monitor business performance, explore sales trends and make smarter decisions with machine learning.</p>
    </div>
    """, unsafe_allow_html=True)

    total_sales = sales_df["Sales_Amount"].sum() if "Sales_Amount" in sales_df else 0
    total_transactions = len(sales_df)
    total_quantity = sales_df["Quantity_Sold"].sum() if "Quantity_Sold" in sales_df else 0
    average_sale = sales_df["Sales_Amount"].mean() if total_transactions and "Sales_Amount" in sales_df else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💰 Total Sales", money(total_sales))
    c2.metric("🧾 Transactions", f"{total_transactions:,}")
    c3.metric("📦 Units Sold", f"{total_quantity:,.0f}")
    c4.metric("🎯 Average Sale", money(average_sale))

    st.markdown("### Business Performance Overview")
    left, right = st.columns([1.5, 1])

    with left:
        st.markdown("#### Sales by Region")
        if {"Region", "Sales_Amount"}.issubset(sales_df.columns):
            region_sales = sales_df.groupby("Region")["Sales_Amount"].sum().sort_values(ascending=False)
            st.bar_chart(region_sales, color="#3B82F6")
        else:
            st.info("Region or Sales_Amount column is missing.")

    with right:
        st.markdown("#### Sales by Product Category")
        if {"Product_Category", "Sales_Amount"}.issubset(sales_df.columns):
            category_sales = sales_df.groupby("Product_Category")["Sales_Amount"].sum().sort_values(ascending=False)
            st.bar_chart(category_sales, color="#8B5CF6")
        else:
            st.info("Product_Category or Sales_Amount column is missing.")

    st.markdown("#### Recent Transactions")
    st.dataframe(sales_df.tail(10), use_container_width=True, hide_index=True)

    st.info("Use the menu on the left to make a sales prediction, explore analytics or view model information.")

# ---------------------------------------------------------
# 7. SALES PREDICTION PAGE
# ---------------------------------------------------------
elif page == "🔮  Sales Prediction":
    st.markdown("""
    <div class="hero">
        <h1>🔮 Sales Prediction Centre</h1>
        <p>Enter the transaction details below and let the trained machine learning model estimate sales.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Transaction Details")
    st.caption("Complete the fields, then click Predict Sales.")

    with st.form("sales_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            product_id = st.number_input("Product ID", min_value=1, value=1052, step=1)
            sales_rep = st.selectbox("Sales Representative", sales_reps)
            region = st.selectbox("Region", regions)
            quantity = st.number_input("Quantity Sold", min_value=1, value=10, step=1)

        with col2:
            category = st.selectbox("Product Category", categories)
            unit_cost = st.number_input("Unit Cost", min_value=0.0, value=1000.0, step=100.0)
            unit_price = st.number_input("Unit Price", min_value=0.0, value=1500.0, step=100.0)
            discount = st.number_input("Discount", min_value=0.0, max_value=1.0, value=0.05, step=0.01,
                                       help="Enter a decimal: 0.10 means 10%.")

        with col3:
            customer_type = st.selectbox("Customer Type", customer_types)
            payment_method = st.selectbox("Payment Method", payment_methods)
            sales_channel = st.selectbox("Sales Channel", sales_channels)
            sale_date = st.date_input("Sale Date", value=date.today())

        submitted = st.form_submit_button("🚀 Predict Sales", use_container_width=True)

    if submitted:
        if unit_price < unit_cost:
            st.warning("The unit price is lower than the unit cost. Check whether this is intentional.")
        try:
            predicted_sales = make_prediction(
                product_id, sales_rep, region, quantity, category,
                unit_cost, unit_price, customer_type, discount,
                payment_method, sales_channel, sale_date
            )
            estimated_cost = quantity * unit_cost
            estimated_profit = predicted_sales - estimated_cost

            st.success("Prediction completed successfully!")
            a, b, c = st.columns(3)
            a.metric("Predicted Sales Amount", money(predicted_sales))
            b.metric("Estimated Product Cost", money(estimated_cost))
            c.metric("Estimated Difference", money(estimated_profit))
            st.caption("The estimated difference is predicted sales minus quantity multiplied by unit cost. It is an estimate, not audited profit.")
        except Exception as e:
            st.error("The model could not process these inputs. Check that the input categories match the training data.")
            st.exception(e)

# ---------------------------------------------------------
# 8. SALES ANALYTICS PAGE
# ---------------------------------------------------------
elif page == "📈  Sales Analytics":
    st.markdown("""
    <div class="hero">
        <h1>📈 Sales Analytics</h1>
        <p>Explore historical sales performance using interactive filters and charts.</p>
    </div>
    """, unsafe_allow_html=True)

    filtered = sales_df.copy()
    f1, f2 = st.columns(2)

    with f1:
        selected_regions = st.multiselect("Filter by Region", regions, default=regions)
    with f2:
        selected_categories = st.multiselect("Filter by Product Category", categories, default=categories)

    if "Region" in filtered:
        filtered = filtered[filtered["Region"].astype(str).isin(selected_regions)]
    if "Product_Category" in filtered:
        filtered = filtered[filtered["Product_Category"].astype(str).isin(selected_categories)]

    if filtered.empty:
        st.warning("No transactions match the selected filters.")
    else:
        total_filtered_sales = filtered["Sales_Amount"].sum() if "Sales_Amount" in filtered else 0
        x1, x2, x3 = st.columns(3)
        x1.metric("Filtered Sales", money(total_filtered_sales))
        x2.metric("Filtered Transactions", f"{len(filtered):,}")
        x3.metric("Average Quantity", f"{filtered['Quantity_Sold'].mean():,.1f}" if "Quantity_Sold" in filtered else "N/A")

        lcol, rcol = st.columns(2)
        with lcol:
            st.markdown("#### Sales by Region")
            if {"Region", "Sales_Amount"}.issubset(filtered.columns):
                st.bar_chart(filtered.groupby("Region")["Sales_Amount"].sum(), color="#2563EB")
        with rcol:
            st.markdown("#### Sales by Category")
            if {"Product_Category", "Sales_Amount"}.issubset(filtered.columns):
                st.bar_chart(filtered.groupby("Product_Category")["Sales_Amount"].sum(), color="#7C3AED")

        st.markdown("#### Quantity Sold by Category")
        if {"Product_Category", "Quantity_Sold"}.issubset(filtered.columns):
            st.bar_chart(filtered.groupby("Product_Category")["Quantity_Sold"].sum(), color="#0D9488")

        if "Sale_Date" in filtered.columns and filtered["Sale_Date"].notna().any():
            st.markdown("#### Sales Trend Over Time")
            trend = (filtered.dropna(subset=["Sale_Date"])
                     .set_index("Sale_Date")
                     .resample("MS")["Sales_Amount"].sum())
            st.line_chart(trend, color="#F97316")

        with st.expander("View filtered transaction records"):
            st.dataframe(filtered, use_container_width=True, hide_index=True)

        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Filtered Data (CSV)", csv, "filtered_sales_data.csv", "text/csv")

# ---------------------------------------------------------
# 9. MODEL PERFORMANCE PAGE
# ---------------------------------------------------------
elif page == "🏆  Model Performance":
    st.markdown("""
    <div class="hero">
        <h1>🏆 Model Performance Centre</h1>
        <p>Compare the five trained regression models and review their learning curves.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Model Comparison")
    st.caption("MAE and RMSE should be lower. R² should be closer to 1.")

    if model_metrics.empty:
        st.warning("The evaluation file sales_model_metrics.csv was not found. Export your notebook's results_df to this filename and place it beside app.py.")
    else:
        metrics = model_metrics.copy()
        # Make column matching tolerant of small naming differences.
        column_lookup = {str(c).strip().lower().replace(" ", "_"): c for c in metrics.columns}
        model_col = column_lookup.get("model") or column_lookup.get("models")
        mae_col = column_lookup.get("mae")
        rmse_col = column_lookup.get("rmse")
        r2_col = column_lookup.get("r2") or column_lookup.get("r²")

        if not all([model_col, mae_col, rmse_col, r2_col]):
            st.error("The metrics CSV must contain columns named Model, MAE, RMSE and R2 (or R²).")
            st.write("Columns found:", list(metrics.columns))
        else:
            metrics = metrics.rename(columns={model_col: "Model", mae_col: "MAE", rmse_col: "RMSE", r2_col: "R2"})
            for col in ["MAE", "RMSE", "R2"]:
                metrics[col] = pd.to_numeric(metrics[col], errors="coerce")
            metrics = metrics.dropna(subset=["MAE", "RMSE", "R2"])
            if not metrics.empty:
                best_row = metrics.sort_values("MAE").iloc[0]
                m1, m2, m3 = st.columns(3)
                m1.metric("Best Model (by MAE)", str(best_row["Model"]))
                m2.metric("Best MAE", f"{best_row['MAE']:,.4f}")
                m3.metric("Best R²", f"{best_row['R2']:.4f}")

                st.dataframe(metrics.sort_values("MAE"), use_container_width=True, hide_index=True)
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("#### MAE Comparison")
                    st.bar_chart(metrics.set_index("Model")[["MAE"]], color="#2563EB")
                with c2:
                    st.markdown("#### RMSE Comparison")
                    st.bar_chart(metrics.set_index("Model")[["RMSE"]], color="#7C3AED")
                with c3:
                    st.markdown("#### R² Comparison")
                    st.bar_chart(metrics.set_index("Model")[["R2"]], color="#0D9488")

                st.download_button("⬇️ Download Model Metrics", metrics.to_csv(index=False).encode("utf-8"), "sales_model_metrics.csv", "text/csv")
            else:
                st.warning("The metrics file has no usable numeric evaluation results.")

    st.markdown("### Training / Learning Curves")
    st.caption("These plots show how model error changes as more training data is used. They are displayed from the PNG files exported by your Jupyter Notebook.")
    curve_files = sorted(BASE_DIR.glob("learning_curve_*.png"))
    if curve_files:
        for start in range(0, len(curve_files), 2):
            cols = st.columns(2)
            for col, image_path in zip(cols, curve_files[start:start + 2]):
                with col:
                    st.image(str(image_path), caption=image_path.stem.replace("learning_curve_", "").replace("_", " ").title(), use_container_width=True)
    else:
        st.info("No learning-curve images found. Export the learning_curve_<model>.png files from your notebook into the same folder as app.py.")

# ---------------------------------------------------------
# 10. MODEL INFORMATION PAGE
# ---------------------------------------------------------
elif page == "🤖  Model Information":
    st.markdown("""
    <div class="hero">
        <h1>🤖 Model Information</h1>
        <p>Details about the machine learning model powering this sales prediction system.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Trained Model")
    st.write(f"**Model object:** `{type(model).__name__}`")
    st.write(f"**Model file:** `{MODEL_PATH.name}`")

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None:
        st.write("**Input features expected by the model:**")
        st.dataframe(pd.DataFrame({"Feature": list(feature_names)}), use_container_width=True, hide_index=True)
    else:
        st.info("The saved model does not expose feature_names_in_.")

    st.markdown("### Dataset Summary")
    st.write(f"**Number of records:** {len(sales_df):,}")
    st.write(f"**Number of columns:** {len(sales_df.columns):,}")
    st.write("**Dataset columns:**")
    st.write(", ".join(sales_df.columns.astype(str)))

    st.markdown("### How to Use the System")
    st.markdown("""
    1. Open **Sales Prediction** from the left menu.
    2. Enter the product and transaction details.
    3. Click **Predict Sales**.
    4. Review the estimated sales amount and cost difference.
    5. Open **Sales Analytics** to explore historical performance.
    """)

    st.warning("Predictions are estimates based on patterns learned from historical data. They should support, not replace, business judgement.")
