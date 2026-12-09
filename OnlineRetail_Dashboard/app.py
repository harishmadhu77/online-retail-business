"""
Online Retail Sales Analytics Dashboard
Interactive Business Intelligence & Sales Performance Application
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Online Retail Sales Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = [
    "#1E3A8A",  # Deep Indigo
    "#2563EB",  # Royal Blue
    "#0EA5E9",  # Sky Blue
    
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#EF4444",  # Coral Red
    "#8B5CF6",  # Violet
    "#EC4899",  # Pink
    "#14B8A6",  # Teal
    "#64748B",  # Slate
]

st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }
        .dashboard-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.4rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
        }
        .dashboard-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .dashboard-subtitle {
            font-size: 0.98rem;
            margin: 0.25rem 0 0 0;
            color: #CBD5E1;
        }
        .dashboard-timestamp {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            padding: 0.55rem 1rem;
            border-radius: 10px;
            font-size: 0.88rem;
            font-weight: 500;
            color: #F8FAFC;
            text-align: right;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
            height: 100%;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #475569;
            margin-top: 0.3rem;
        }
        .section-heading {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0F172A;
            margin: 1.4rem 0 0.6rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid #E2E8F0;
        }
        div[data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# 2. DATA LOADING & VALIDATION
# ------------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent / "OnlineRetail_Cleaned.csv"

COLUMN_ALIASES = {
    "InvoiceNo": "invoice_no",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "UnitPrice": "unit_price",
    "CustomerID": "customer_id",
    "Country": "country",
    "Revenue": "revenue",
    "Year": "year",
    "Month": "month",
    "Day": "day",
    "Hour": "hour",
    "YearMonth": "year_month",
}

REQUIRED_BASE_COLS = {
    "invoice_no",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
    "country",
}


@st.cache_data(show_spinner="Loading Online Retail dataset...")
def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load, validate, and normalize OnlineRetail_Cleaned.csv."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Please place OnlineRetail_Cleaned.csv in the app directory."
        )

    df = pd.read_csv(
        csv_path,
        dtype={"invoice_no": str, "stock_code": str, "InvoiceNo": str, "StockCode": str},
        low_memory=False,
    )

    if df.empty:
        raise ValueError("The dataset file is empty.")

    # Normalize column names if PascalCase columns were provided
    rename_map = {col: COLUMN_ALIASES[col] for col in df.columns if col in COLUMN_ALIASES}
    if rename_map:
        df = df.rename(columns=rename_map)

    missing_cols = REQUIRED_BASE_COLS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    # Ensure proper dtypes and handle invalid values gracefully
    df["invoice_no"] = df["invoice_no"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip()
    df["description"] = df["description"].fillna("UNKNOWN PRODUCT").astype(str).str.strip()
    df["country"] = df["country"].fillna("Unspecified").astype(str).str.strip().astype("category")
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df = df.dropna(subset=["invoice_date"]).copy()

    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    df = df.dropna(subset=["quantity", "unit_price"]).copy()
    df["quantity"] = df["quantity"].astype("int64")
    df["unit_price"] = df["unit_price"].astype("float64")
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")

    if "year" not in df.columns:
        df["year"] = df["invoice_date"].dt.year.astype("int32")
    else:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(df["invoice_date"].dt.year).astype("int32")

    if "month" not in df.columns:
        df["month"] = df["invoice_date"].dt.month.astype("int32")
    else:
        df["month"] = pd.to_numeric(df["month"], errors="coerce").fillna(df["invoice_date"].dt.month).astype("int32")

    if "day" not in df.columns:
        df["day"] = df["invoice_date"].dt.day.astype("int32")

    if "hour" not in df.columns:
        df["hour"] = df["invoice_date"].dt.hour.astype("int32")

    if "year_month" not in df.columns:
        df["year_month"] = df["invoice_date"].dt.strftime("%Y-%m")
    df["year_month"] = df["year_month"].astype("category")

    if "revenue" not in df.columns:
        df["revenue"] = np.round(df["quantity"] * df["unit_price"], 4)
    else:
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(
            np.round(df["quantity"] * df["unit_price"], 4)
        )

    if "is_cancelled" not in df.columns:
        df["is_cancelled"] = df["invoice_no"].str.startswith("C")
    else:
        df["is_cancelled"] = df["is_cancelled"].astype(bool)

    if "transaction_type" not in df.columns:
        df["transaction_type"] = np.where(df["is_cancelled"], "Cancellation", "Sale")
    df["transaction_type"] = df["transaction_type"].astype("category")

    if "item_category" not in df.columns:
        service_codes = {"POST", "DOT", "M", "C2", "D", "S", "BANK CHARGES", "AMAZONFEE", "CRUK"}
        df["item_category"] = np.where(df["stock_code"].isin(service_codes), "Service/Fee", "Product")
    df["item_category"] = df["item_category"].astype("category")

    df["invoice_day"] = df["invoice_date"].dt.date
    return df


@st.cache_data
def get_filter_metadata(_df: pd.DataFrame) -> dict:
    """Precompute sidebar filter metadata once."""
    return {
        "countries": sorted(_df["country"].cat.categories.tolist()),
        "min_date": _df["invoice_date"].min().date(),
        "max_date": _df["invoice_date"].max().date(),
        "years": sorted(_df["year"].unique().tolist()),
        "months": sorted(_df["month"].unique().tolist()),
        "top_products": _df["description"].value_counts().head(200).index.sort_values().tolist(),
    }


@st.cache_data(max_entries=16, show_spinner=False)
def apply_filters(
    _df: pd.DataFrame,
    tx_scope: str,
    countries: tuple,
    start_dt,
    end_dt,
    years: tuple,
    months: tuple,
    product_search: str,
    selected_products: tuple,
    invoice_search: str,
) -> pd.DataFrame:
    """Filter dataset with caching so pagination and chart toggles are instantaneous."""
    mask = np.ones(len(_df), dtype=bool)

    if tx_scope == "Completed Sales Only":
        mask &= ~_df["is_cancelled"].to_numpy()
    elif tx_scope == "Cancellations Only":
        mask &= _df["is_cancelled"].to_numpy()

    if countries:
        mask &= _df["country"].isin(countries).to_numpy()

    if start_dt is not None and end_dt is not None:
        if start_dt > _df["invoice_date"].min().date() or end_dt < _df["invoice_date"].max().date():
            days = _df["invoice_day"].to_numpy()
            mask &= (days >= start_dt) & (days <= end_dt)

    if years:
        mask &= _df["year"].isin(years).to_numpy()

    if months:
        mask &= _df["month"].isin(months).to_numpy()

    if product_search:
        mask &= _df["description"].str.contains(product_search.upper(), case=False, na=False, regex=False).to_numpy()

    if selected_products:
        mask &= _df["description"].isin(selected_products).to_numpy()

    if invoice_search:
        inv_terms = [t.strip().upper() for t in invoice_search.split(",") if t.strip()]
        if len(inv_terms) == 1:
            mask &= _df["invoice_no"].str.upper().str.contains(inv_terms[0], na=False, regex=False).to_numpy()
        elif len(inv_terms) > 1:
            mask &= _df["invoice_no"].str.upper().isin(inv_terms).to_numpy()

    return _df.loc[mask]


@st.cache_data(max_entries=8, show_spinner=False)
def compute_aggregations(_df: pd.DataFrame, filter_key: tuple) -> dict:
    """Compute KPIs and chart aggregations once per filtered subset."""
    del filter_key  # used for Streamlit cache key discrimination
    total_revenue = float(_df["revenue"].sum())
    total_orders = int(_df["invoice_no"].nunique())
    total_customers = int(_df["customer_id"].nunique())
    total_products = int(_df["stock_code"].nunique())
    total_quantity = int(_df["quantity"].sum())
    avg_order_value = total_revenue / total_orders if total_orders > 0 else 0.0
    cancel_rows = int(_df["is_cancelled"].sum())
    sales_rows = len(_df) - cancel_rows

    country_rev = (
        _df.groupby("country", observed=True, as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
    )
    monthly_agg = (
        _df.groupby("year_month", observed=True, as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("invoice_no", "nunique"), units=("quantity", "sum"))
        .sort_values("year_month")
    )
    daily_agg = (
        _df.groupby("invoice_day", as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("invoice_no", "nunique"))
        .sort_values("invoice_day")
    )
    prod_mask = _df["item_category"] == "Product"
    prod_source = _df.loc[prod_mask] if prod_mask.any() else _df
    top_prods = prod_source.groupby("description", as_index=False).agg(
        quantity=("quantity", "sum"), revenue=("revenue", "sum")
    )

    identified_sales = _df.loc[
        (~_df["is_cancelled"]) & _df["customer_id"].notna(),
        ["customer_id", "invoice_no", "revenue"],
    ]
    customer_orders = identified_sales.groupby("customer_id")["invoice_no"].nunique()
    customer_frequency = (
        pd.cut(
            customer_orders,
            bins=[0, 1, 5, 10, np.inf],
            labels=["1 order", "2-5 orders", "6-10 orders", "11+ orders"],
        )
        .value_counts(sort=False)
        .rename_axis("purchase_frequency")
        .reset_index(name="customers")
    )
    repeat_customers = int(customer_orders.gt(1).sum())
    identified_customer_count = int(customer_orders.size)

    return {
        "total_revenue": total_revenue,
        "total_orders": total_orders,
        "total_customers": total_customers,
        "total_products": total_products,
        "total_quantity": total_quantity,
        "avg_order_value": avg_order_value,
        "sales_rows": sales_rows,
        "cancel_rows": cancel_rows,
        "country_rev": country_rev,
        "monthly_agg": monthly_agg,
        "daily_agg": daily_agg,
        "top_prods": top_prods,
        "identified_customer_count": identified_customer_count,
        "repeat_customers": repeat_customers,
        "repeat_customer_rate": (
            repeat_customers / identified_customer_count
            if identified_customer_count
            else 0.0
        ),
        "avg_orders_per_customer": (
            float(customer_orders.mean()) if identified_customer_count else 0.0
        ),
        "identified_customer_revenue": float(identified_sales["revenue"].sum()),
        "identified_sales_rows": len(identified_sales),
        "sales_rows_total": int((~_df["is_cancelled"]).sum()),
        "customer_frequency": customer_frequency,
    }


@st.cache_data(max_entries=2, show_spinner=False)
def get_raw_csv_bytes(csv_path: Path) -> bytes:
    """Read existing CSV bytes directly when unfiltered (avoids 70MB re-serialization)."""
    return csv_path.read_bytes()


@st.cache_data(max_entries=8, show_spinner=False)
def prepare_table_df(
    _df: pd.DataFrame,
    filter_key: tuple,
    table_search: str,
    sort_by: str,
    sort_dir: str,
) -> pd.DataFrame:
    """Search and sort table rows once per unique query/sort combination."""
    del filter_key
    tdf = _df
    if table_search:
        q = table_search.upper()
        search_mask = (
            tdf["invoice_no"].str.upper().str.contains(q, na=False, regex=False)
            | tdf["stock_code"].str.upper().str.contains(q, na=False, regex=False)
            | tdf["description"].str.contains(q, na=False, regex=False)
            | tdf["country"].astype(str).str.upper().str.contains(q, na=False, regex=False)
            | tdf["customer_id"].astype(str).str.contains(q, na=False, regex=False)
        )
        tdf = tdf.loc[search_mask]
    return tdf.sort_values(by=sort_by, ascending=(sort_dir == "Ascending"))


@st.cache_data(max_entries=4, show_spinner=False)
def compute_histogram_bins(_df: pd.DataFrame, filter_key: tuple, include_outliers: bool) -> dict:
    """Pre-bin quantity values in NumPy so Plotly receives ~50 bars instead of 500k+ raw points."""
    del filter_key
    if include_outliers:
        sub = _df
    else:
        sub = _df.loc[(_df["quantity"] >= -50) & (_df["quantity"] <= 100)]

    if sub.empty:
        return {"empty": True}

    q_min = float(sub["quantity"].min())
    q_max = float(sub["quantity"].max())
    if q_min == q_max:
        q_min -= 1
        q_max += 1
    edges = np.linspace(q_min, q_max, 51)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)

    sales_vals = sub.loc[sub["transaction_type"] == "Sale", "quantity"].to_numpy()
    cancel_vals = sub.loc[sub["transaction_type"] == "Cancellation", "quantity"].to_numpy()

    sales_counts, _ = np.histogram(sales_vals, bins=edges)
    cancel_counts, _ = np.histogram(cancel_vals, bins=edges)
    return {
        "empty": False,
        "centers": centers,
        "widths": widths,
        "sales_counts": sales_counts,
        "cancel_counts": cancel_counts,
    }


try:
    raw_df = load_dataset(DATA_PATH)
    meta = get_filter_metadata(raw_df)
except Exception as exc:
    st.error(f"Failed to load dataset: {exc}")
    st.info("Ensure `OnlineRetail_Cleaned.csv` is placed inside `OnlineRetail_Dashboard/` and restart the app.")
    st.stop()

# ------------------------------------------------------------------------------
# 3. HEADER SECTION
# ------------------------------------------------------------------------------
now_str = datetime.now().strftime("%a, %d %b %Y | %I:%M:%S %p")
st.markdown(
    f"""
    <div class="dashboard-header">
        <div>
            <h1 class="dashboard-title">Online Retail Sales Analytics Dashboard</h1>
            <p class="dashboard-subtitle">Business Intelligence and Sales Performance Analysis</p>
        </div>
        <div class="dashboard-timestamp">
            <div>Last Refreshed</div>
            <strong>{now_str}</strong>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# 4. SIDEBAR FILTERS
# ------------------------------------------------------------------------------
MONTH_NAMES = {
    1: "01 - January",
    2: "02 - February",
    3: "03 - March",
    4: "04 - April",
    5: "05 - May",
    6: "06 - June",
    7: "07 - July",
    8: "08 - August",
    9: "09 - September",
    10: "10 - October",
    11: "11 - November",
    12: "12 - December",
}

with st.sidebar:
    st.header("Filter Controls")
    st.caption("All KPIs, charts, and records update dynamically.")

    # Transaction Scope
    tx_scope = st.radio(
        "Transaction Scope",
        options=["All Transactions (Net)", "Completed Sales Only", "Cancellations Only"],
        index=0,
        help="Include both sales and 'C'-prefixed cancellations (net), or isolate either group.",
    )

    # Country Filter
    all_countries = meta["countries"]
    selected_countries = st.multiselect(
        "Country",
        options=all_countries,
        default=[],
        placeholder=f"All Countries ({len(all_countries)})",
    )

    # Date Range Filter
    min_date = meta["min_date"]
    max_date = meta["max_date"]
    selected_dates = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    # Year & Month Filters
    all_years = meta["years"]
    selected_years = st.multiselect(
        "Year",
        options=all_years,
        default=[],
        placeholder="All Years",
    )

    all_months = meta["months"]
    selected_months = st.multiselect(
        "Month",
        options=all_months,
        format_func=lambda m: MONTH_NAMES.get(m, str(m)),
        default=[],
        placeholder="All Months",
    )

    # Product Description Filter (search + optional exact multiselect)
    product_search = st.text_input(
        "Product Description (Keyword)",
        value="",
        placeholder="e.g. HEART, LANTERN, CAKE...",
    ).strip()

    top_products_list = meta["top_products"]
    selected_products = st.multiselect(
        "Product Description (Top 200 Quick Select)",
        options=top_products_list,
        default=[],
        placeholder="Select specific products...",
    )

    # Invoice Number Filter
    invoice_search = st.text_input(
        "Invoice Number",
        value="",
        placeholder="e.g. 536365 or C541433",
    ).strip()

    st.divider()
    st.caption(f"Loaded Dataset: **{len(raw_df):,}** cleaned rows")

# Apply cached filters
start_dt, end_dt = (None, None)
if isinstance(selected_dates, (list, tuple)):
    if len(selected_dates) == 2:
        start_dt, end_dt = selected_dates
    elif len(selected_dates) == 1:
        start_dt = end_dt = selected_dates[0]

filter_key = (
    tx_scope,
    tuple(sorted(selected_countries)),
    start_dt,
    end_dt,
    tuple(sorted(selected_years)),
    tuple(sorted(selected_months)),
    product_search.upper(),
    tuple(sorted(selected_products)),
    invoice_search.upper(),
)

filtered_df = apply_filters(
    raw_df,
    tx_scope,
    tuple(sorted(selected_countries)),
    start_dt,
    end_dt,
    tuple(sorted(selected_years)),
    tuple(sorted(selected_months)),
    product_search,
    tuple(sorted(selected_products)),
    invoice_search,
)

if filtered_df.empty:
    st.warning("No records match the selected filters. Adjust or clear one or more sidebar filters.")
    st.stop()

# ------------------------------------------------------------------------------
# 5. DYNAMIC KPI CARDS (CACHED AGGREGATIONS)
# ------------------------------------------------------------------------------
aggs = compute_aggregations(filtered_df, filter_key)
total_revenue = aggs["total_revenue"]
total_orders = aggs["total_orders"]
total_customers = aggs["total_customers"]
total_products = aggs["total_products"]
total_quantity = aggs["total_quantity"]
avg_order_value = aggs["avg_order_value"]
sales_rows = aggs["sales_rows"]
cancel_rows = aggs["cancel_rows"]

st.markdown('<div class="section-heading">Key Performance Indicators</div>', unsafe_allow_html=True)
kpi_cols = st.columns(6)

kpis = [
    ("Total Revenue", f"£{total_revenue:,.2f}", f"From {len(filtered_df):,} line items", "#1E3A8A"),
    ("Total Orders", f"{total_orders:,}", f"{sales_rows:,} sale / {cancel_rows:,} cancel lines", "#2563EB"),
    ("Total Customers", f"{total_customers:,}", "Unique identified CustomerIDs", "#0EA5E9"),
    ("Total Products", f"{total_products:,}", "Unique StockCodes", "#10B981"),
    ("Total Quantity Sold", f"{total_quantity:,}", "Net units across selection", "#F59E0B"),
    ("Average Order Value", f"£{avg_order_value:,.2f}", "Total Revenue / Total Orders", "#8B5CF6"),
]

for col, (label, val, sub, accent) in zip(kpi_cols, kpis):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-left-color: {accent};">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Helper for consistent Plotly styling
def style_fig(fig: go.Figure, height: int = 410) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=55, b=25),
        title_font=dict(size=15, color="#0F172A"),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF"),
    )
    return fig


# ------------------------------------------------------------------------------
# 6. EXECUTIVE SUMMARY
# ------------------------------------------------------------------------------
st.markdown('<div class="section-heading">Executive Summary</div>', unsafe_allow_html=True)
st.caption("Live summary of the records selected by the sidebar filters.")

monthly_agg = aggs["monthly_agg"]
growth_periods = None
if not monthly_agg.empty:
    latest_data_date = raw_df["invoice_date"].max().date()
    latest_complete_period = pd.Period(latest_data_date, freq="M")
    if latest_data_date.day < latest_complete_period.days_in_month:
        latest_complete_period -= 1

    monthly_revenue = {
        pd.Period(month, freq="M"): revenue
        for month, revenue in zip(monthly_agg["year_month"], monthly_agg["revenue"])
    }
    candidate_periods = sorted(
        (period for period in monthly_revenue if period <= latest_complete_period),
        reverse=True,
    )
    for current_period in candidate_periods:
        previous_period = current_period - 1
        if previous_period not in monthly_revenue:
            continue
        if start_dt is not None and start_dt > previous_period.start_time.date():
            continue
        if end_dt is not None and end_dt < current_period.end_time.date():
            continue
        growth_periods = (previous_period, current_period)
        break

growth_text = "N/A"
growth_detail = "Need two adjacent complete months in the selected range"
growth_value = None
if growth_periods is not None:
    previous_period, current_period = growth_periods
    previous_revenue = float(monthly_revenue[previous_period])
    current_revenue = float(monthly_revenue[current_period])
    if previous_revenue != 0:
        growth_value = (current_revenue - previous_revenue) / abs(previous_revenue)
        growth_text = f"{growth_value:+.1%}"
    else:
        growth_text = "N/A"
    growth_detail = (
        f"{current_period.strftime('%b %Y')} vs "
        f"{previous_period.strftime('%b %Y')} (complete months)"
    )

executive_kpis = [
    ("Selected Revenue", f"£{total_revenue:,.2f}", f"{len(filtered_df):,} filtered line items", "#1E3A8A"),
    ("Revenue Growth", growth_text, growth_detail, "#2563EB"),
    (
        "Identified Sales Customers",
        f"{aggs['identified_customer_count']:,}",
        "Customers with at least one identified sale",
        "#0EA5E9",
    ),
    (
        "Repeat Customer Rate",
        f"{aggs['repeat_customer_rate']:.1%}",
        f"{aggs['repeat_customers']:,} of {aggs['identified_customer_count']:,} identified customers",
        "#10B981",
    ),
]
exec_cols = st.columns(4)
for col, (label, val, sub, accent) in zip(exec_cols, executive_kpis):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-left-color: {accent};">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

summary_col1, summary_col2 = st.columns((1, 1.25))
with summary_col1:
    top5_countries = aggs["country_rev"].head(5).sort_values("revenue", ascending=True)
    if top5_countries.empty:
        st.info("No country revenue is available for this selection.")
    else:
        fig_exec_countries = px.bar(
            top5_countries,
            x="revenue",
            y="country",
            orientation="h",
            title="Top 5 Revenue-Generating Countries",
            labels={"revenue": "Revenue (£)", "country": "Country"},
            text=top5_countries["revenue"].map(lambda value: f"£{value:,.0f}"),
            color="revenue",
            color_continuous_scale=["#93C5FD", "#1E3A8A"],
        )
        fig_exec_countries.update_traces(
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Revenue: £%{x:,.2f}<extra></extra>",
        )
        fig_exec_countries.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_exec_countries), width="stretch")

with summary_col2:
    executive_product_metric = st.radio(
        "Rank products by:",
        options=["Quantity Sold", "Revenue (£)"],
        horizontal=True,
        key="executive_product_metric",
    )
    executive_products = aggs["top_prods"]
    product_sort_col = "quantity" if executive_product_metric == "Quantity Sold" else "revenue"
    top10_executive_products = (
        executive_products.sort_values(product_sort_col, ascending=False)
        .head(10)
        .sort_values(product_sort_col, ascending=True)
        .copy()
    )
    if top10_executive_products.empty:
        st.info("No product sales are available for this selection.")
    else:
        top10_executive_products["short_desc"] = top10_executive_products["description"].str.slice(0, 34)
        fig_exec_products = px.bar(
            top10_executive_products,
            x=product_sort_col,
            y="short_desc",
            orientation="h",
            title=f"Top 10 Best-Selling Products by {executive_product_metric}",
            labels={
                "short_desc": "Product",
                "quantity": "Units Sold",
                "revenue": "Revenue (£)",
            },
            custom_data=["description", "quantity", "revenue"],
            color=product_sort_col,
            color_continuous_scale=["#A7F3D0", "#059669"],
        )
        fig_exec_products.update_traces(
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Units Sold: %{customdata[1]:,}<br>"
                "Revenue: £%{customdata[2]:,.2f}<extra></extra>"
            )
        )
        fig_exec_products.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_exec_products), width="stretch")

if not monthly_agg.empty:
    fig_exec_monthly = px.line(
        monthly_agg,
        x="year_month",
        y="revenue",
        markers=True,
        title="Monthly Revenue Trend",
        labels={"year_month": "Month", "revenue": "Revenue (£)"},
        color_discrete_sequence=["#2563EB"],
    )
    fig_exec_monthly.update_traces(
        line=dict(width=3),
        marker=dict(size=7),
        fill="tozeroy",
        fillcolor="rgba(37, 99, 235, 0.10)",
        hovertemplate="<b>%{x}</b><br>Revenue: £%{y:,.2f}<extra></extra>",
    )
    st.plotly_chart(style_fig(fig_exec_monthly, height=380), width="stretch")

st.markdown('<div class="section-heading">Customer Purchasing Insights</div>', unsafe_allow_html=True)
customer_col1, customer_col2 = st.columns((1.1, 1))
with customer_col1:
    customer_frequency = aggs["customer_frequency"]
    if aggs["identified_customer_count"] == 0:
        st.info("No identified customers with completed sales are available for this selection.")
    else:
        fig_customer_frequency = px.bar(
            customer_frequency,
            x="purchase_frequency",
            y="customers",
            title="Identified Customers by Number of Orders",
            labels={"purchase_frequency": "Completed orders per customer", "customers": "Customers"},
            text="customers",
            color="purchase_frequency",
            color_discrete_sequence=PALETTE,
        )
        fig_customer_frequency.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Customers: %{y:,}<extra></extra>",
        )
        fig_customer_frequency.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_customer_frequency), width="stretch")

with customer_col2:
    st.metric(
        "Average Completed Orders per Identified Customer",
        f"{aggs['avg_orders_per_customer']:.2f}",
    )
    identified_share = (
        aggs["identified_sales_rows"] / aggs["sales_rows_total"]
        if aggs["sales_rows_total"]
        else 0.0
    )
    st.metric(
        "Sales Lines with Customer ID",
        f"{identified_share:.1%}",
        f"{aggs['identified_sales_rows']:,} of {aggs['sales_rows_total']:,} sale lines",
    )
    if aggs["identified_customer_count"]:
        avg_customer_revenue = (
            aggs["identified_customer_revenue"] / aggs["identified_customer_count"]
        )
        st.metric("Sales Revenue per Identified Customer", f"£{avg_customer_revenue:,.2f}")

with st.container(border=True):
    st.markdown("**Automatically Generated Business Findings**")
    findings = []
    if not aggs["country_rev"].empty:
        leading_country = aggs["country_rev"].iloc[0]
        country_share = (
            leading_country["revenue"] / total_revenue if total_revenue > 0 else None
        )
        share_detail = f" ({country_share:.1%} of selected revenue)" if country_share is not None else ""
        findings.append(
            f"**Leading market:** {leading_country['country']} generated "
            f"£{leading_country['revenue']:,.2f}{share_detail}."
        )
    if not aggs["top_prods"].empty:
        leading_product = aggs["top_prods"].sort_values("quantity", ascending=False).iloc[0]
        findings.append(
            f"**Best-selling product:** {leading_product['description']} led with "
            f"{leading_product['quantity']:,.0f} net units and £{leading_product['revenue']:,.2f} revenue."
        )
    if growth_periods is not None and growth_value is not None:
        trend_word = "increased" if growth_value >= 0 else "decreased"
        findings.append(
            f"**Revenue trend:** Net revenue {trend_word} by {abs(growth_value):.1%} from "
            f"{previous_period.strftime('%b %Y')} to {current_period.strftime('%b %Y')}."
        )
    if aggs["identified_customer_count"]:
        findings.append(
            f"**Customer loyalty:** {aggs['repeat_customer_rate']:.1%} of identified customers "
            f"placed more than one completed order in this selection."
        )
    if aggs["sales_rows_total"]:
        findings.append(
            f"**Customer data coverage:** {identified_share:.1%} of completed-sale lines "
            "are linked to a customer ID; customer behavior metrics exclude unidentified sales."
        )
    for finding in findings:
        st.markdown(f"- {finding}")

# ------------------------------------------------------------------------------
# 7. DATA VISUALIZATIONS (8 INTERACTIVE PLOTLY CHARTS)
# ------------------------------------------------------------------------------
st.markdown('<div class="section-heading">Geographic & Revenue Performance</div>', unsafe_allow_html=True)
row1_c1, row1_c2 = st.columns((1.15, 1))

# Chart 1: Bar Chart – Top 10 Countries by Revenue
country_rev = aggs["country_rev"]
top10_countries = country_rev.head(10).sort_values("revenue", ascending=True)

with row1_c1:
    fig_top_countries = px.bar(
        top10_countries,
        x="revenue",
        y="country",
        orientation="h",
        title="1. Top 10 Countries by Revenue",
        labels={"revenue": "Total Revenue (£)", "country": "Country"},
        text=top10_countries["revenue"].map(lambda v: f"£{v:,.0f}"),
        color="revenue",
        color_continuous_scale=["#93C5FD", "#1E3A8A"],
    )
    fig_top_countries.update_traces(
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Revenue: £%{x:,.2f}<extra></extra>",
    )
    fig_top_countries.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_fig(fig_top_countries), width="stretch")

# Chart 2: Pie Chart – Revenue Contribution by Country
with row1_c2:
    pos_country_rev = country_rev[country_rev["revenue"] > 0].copy()
    if len(pos_country_rev) > 7:
        top_slice = pos_country_rev.head(7)
        other_sum = pos_country_rev.iloc[7:]["revenue"].sum()
        pie_df = pd.concat(
            [top_slice, pd.DataFrame([{"country": "Other Countries", "revenue": other_sum}])],
            ignore_index=True,
        )
    else:
        pie_df = pos_country_rev

    if pie_df.empty:
        st.info("No positive country revenue in the current filter selection for the pie chart.")
    else:
        fig_pie = px.pie(
            pie_df,
            names="country",
            values="revenue",
            hole=0.45,
            title="2. Revenue Contribution by Country",
            color_discrete_sequence=PALETTE,
        )
        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hovertemplate="<b>%{label}</b><br>Revenue: £%{value:,.2f}<br>Share: %{percent}<extra></extra>",
        )
        fig_pie.update_layout(legend=dict(orientation="v", yanchor="middle", y=0.5))
        st.plotly_chart(style_fig(fig_pie), width="stretch")

st.markdown('<div class="section-heading">Time-Series Revenue & Order Trends</div>', unsafe_allow_html=True)
row2_c1, row2_c2 = st.columns(2)

# Chart 3: Line Chart – Monthly Revenue Trends
with row2_c1:
    fig_monthly_rev = px.line(
        monthly_agg,
        x="year_month",
        y="revenue",
        markers=True,
        title="3. Monthly Revenue Trends",
        labels={"year_month": "Month (YYYY-MM)", "revenue": "Revenue (£)"},
        color_discrete_sequence=["#2563EB"],
    )
    fig_monthly_rev.update_traces(
        line=dict(width=3),
        marker=dict(size=7),
        fill="tozeroy",
        fillcolor="rgba(37, 99, 235, 0.10)",
        hovertemplate="<b>%{x}</b><br>Revenue: £%{y:,.2f}<extra></extra>",
    )
    st.plotly_chart(style_fig(fig_monthly_rev), width="stretch")

# Chart 8: Bar Chart – Monthly Order Count
with row2_c2:
    fig_monthly_orders = px.bar(
        monthly_agg,
        x="year_month",
        y="orders",
        title="8. Monthly Order Count",
        labels={"year_month": "Month (YYYY-MM)", "orders": "Unique Orders"},
        text="orders",
        color="orders",
        color_continuous_scale=["#BAE6FD", "#0284C7"],
    )
    fig_monthly_orders.update_traces(
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra></extra>",
    )
    fig_monthly_orders.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_fig(fig_monthly_orders), width="stretch")

# Chart 7: Line Chart – Daily Sales Trends
daily_agg = aggs["daily_agg"]
fig_daily = px.line(
    daily_agg,
    x="invoice_day",
    y="revenue",
    title="7. Daily Sales Trends (Interactive Zoom & Range Slider)",
    labels={"invoice_day": "Date", "revenue": "Daily Revenue (£)"},
    color_discrete_sequence=["#10B981"],
)
fig_daily.update_traces(
    line=dict(width=2),
    hovertemplate="<b>%{x}</b><br>Revenue: £%{y:,.2f}<extra></extra>",
)
fig_daily.update_xaxes(rangeslider_visible=True)
st.plotly_chart(style_fig(fig_daily, height=430), width="stretch")

st.markdown('<div class="section-heading">Product & Pricing Distributions</div>', unsafe_allow_html=True)
row3_c1, row3_c2 = st.columns(2)

# Chart 6: Bar Chart – Top 10 Best-Selling Products
with row3_c1:
    prod_metric = st.radio(
        "Rank Top 10 Products By:",
        options=["Quantity Sold", "Revenue (£)"],
        horizontal=True,
        key="top_prod_metric",
    )
    top_prods = aggs["top_prods"]
    sort_col = "quantity" if prod_metric == "Quantity Sold" else "revenue"
    top10_prods = top_prods.sort_values(sort_col, ascending=False).head(10).sort_values(sort_col, ascending=True)
    top10_prods["short_desc"] = top10_prods["description"].str.slice(0, 34)

    fig_top_prods = px.bar(
        top10_prods,
        x=sort_col,
        y="short_desc",
        orientation="h",
        title=f"6. Top 10 Best-Selling Products by {prod_metric}",
        labels={"short_desc": "Product", "quantity": "Units Sold", "revenue": "Revenue (£)"},
        custom_data=["description", "quantity", "revenue"],
        color=sort_col,
        color_continuous_scale=["#A7F3D0", "#059669"],
    )
    fig_top_prods.update_traces(
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Units Sold: %{customdata[1]:,}<br>"
            "Revenue: £%{customdata[2]:,.2f}<extra></extra>"
        )
    )
    fig_top_prods.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_fig(fig_top_prods), width="stretch")

# Chart 4: Histogram – Quantity Distribution
with row3_c2:
    include_outliers = st.checkbox(
        "Include extreme quantity outliers in histogram",
        value=False,
        help="By default clips to [-50, 100] so the core order-size distribution is clearly visible.",
    )
    hist_title = (
        "4. Quantity Distribution (All Values)"
        if include_outliers
        else "4. Quantity Distribution (Core Range: -50 to 100)"
    )
    bins_data = compute_histogram_bins(filtered_df, filter_key, include_outliers)
    if bins_data["empty"]:
        st.info("No records fall within the selected histogram range.")
    else:
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Bar(
                x=bins_data["centers"],
                y=bins_data["sales_counts"],
                width=bins_data["widths"],
                name="Sale",
                marker_color="#2563EB",
                opacity=0.82,
                hovertemplate="Qty ~%{x:.1f}<br>Sale Lines: %{y:,}<extra></extra>",
            )
        )
        fig_hist.add_trace(
            go.Bar(
                x=bins_data["centers"],
                y=bins_data["cancel_counts"],
                width=bins_data["widths"],
                name="Cancellation",
                marker_color="#EF4444",
                opacity=0.82,
                hovertemplate="Qty ~%{x:.1f}<br>Cancellation Lines: %{y:,}<extra></extra>",
            )
        )
        fig_hist.update_layout(
            title=hist_title,
            barmode="overlay",
            xaxis_title="Quantity per Line Item",
            yaxis_title="Number of Line Items",
            legend_title="Type",
        )
        st.plotly_chart(style_fig(fig_hist), width="stretch")

# Chart 5: Scatter Plot – Quantity vs UnitPrice
st.markdown('<div class="section-heading">Unit Price vs Quantity Relationship</div>', unsafe_allow_html=True)
max_scatter_pts = 15000
if len(filtered_df) > max_scatter_pts:
    scatter_df = filtered_df.sample(n=max_scatter_pts, random_state=42)
    scatter_note = f" (showing stratified random sample of {max_scatter_pts:,} of {len(filtered_df):,} rows for smooth interactivity)"
else:
    scatter_df = filtered_df
    scatter_note = ""

fig_scatter = px.scatter(
    scatter_df,
    x="unit_price",
    y="quantity",
    color="transaction_type",
    title=f"5. Quantity vs UnitPrice{scatter_note}",
    labels={"unit_price": "Unit Price (£)", "quantity": "Quantity", "transaction_type": "Transaction Type"},
    hover_data={"description": True, "invoice_no": True, "country": True, "revenue": ":.2f"},
    color_discrete_map={"Sale": "#2563EB", "Cancellation": "#EF4444"},
    opacity=0.55,
    render_mode="webgl",
)
st.plotly_chart(style_fig(fig_scatter, height=440), width="stretch")

# ------------------------------------------------------------------------------
# 7. INTERACTIVE DATA TABLE (SEARCH, SORT, PAGINATION, CSV DOWNLOAD)
# ------------------------------------------------------------------------------
st.markdown('<div class="section-heading">Cleaned Dataset Explorer</div>', unsafe_allow_html=True)

tbl_col1, tbl_col2, tbl_col3, tbl_col4 = st.columns((2, 1.3, 1, 1))
with tbl_col1:
    table_search = st.text_input(
        "Search filtered records",
        value="",
        placeholder="Search by InvoiceNo, StockCode, Description, Country, or CustomerID...",
    ).strip()

sortable_cols = [
    "invoice_date",
    "revenue",
    "quantity",
    "unit_price",
    "invoice_no",
    "stock_code",
    "description",
    "country",
    "customer_id",
]
with tbl_col2:
    sort_by = st.selectbox("Sort By", options=sortable_cols, index=0)
with tbl_col3:
    sort_dir = st.selectbox("Order", options=["Descending", "Ascending"], index=0)
with tbl_col4:
    page_size = st.selectbox("Rows / Page", options=[25, 50, 100, 250], index=1)

table_df = prepare_table_df(filtered_df, filter_key, table_search, sort_by, sort_dir)

total_table_rows = len(table_df)
total_pages = max(1, (total_table_rows + page_size - 1) // page_size)

pag_c1, pag_c2, pag_c3 = st.columns((1.2, 2, 1.3))
with pag_c1:
    current_page = st.number_input(
        f"Page (1 – {total_pages:,})",
        min_value=1,
        max_value=total_pages,
        value=1,
        step=1,
    )
start_idx = (int(current_page) - 1) * page_size
end_idx = min(start_idx + page_size, total_table_rows)

with pag_c2:
    if total_table_rows > 0:
        st.info(f"Showing records **{start_idx + 1:,}–{end_idx:,}** of **{total_table_rows:,}** filtered rows")
    else:
        st.info("No matching records found for the table search.")

with pag_c3:
    is_unfiltered_table = len(table_df) == len(raw_df) and not table_search
    if is_unfiltered_table:
        st.download_button(
            label="Download Full Cleaned CSV",
            data=get_raw_csv_bytes(DATA_PATH),
            file_name="OnlineRetail_Cleaned.csv",
            mime="text/csv",
            width="stretch",
        )
    elif total_table_rows <= 50_000:
        csv_bytes = table_df.drop(columns=["invoice_day"], errors="ignore").to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered CSV",
            data=csv_bytes,
            file_name="OnlineRetail_Filtered.csv",
            mime="text/csv",
            width="stretch",
        )
    else:
        if st.button("Prepare Filtered CSV", width="stretch"):
            st.session_state["ready_csv_key"] = (filter_key, table_search)
        if st.session_state.get("ready_csv_key") == (filter_key, table_search):
            csv_bytes = table_df.drop(columns=["invoice_day"], errors="ignore").to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download CSV ({total_table_rows:,} rows)",
                data=csv_bytes,
                file_name="OnlineRetail_Filtered.csv",
                mime="text/csv",
                width="stretch",
            )

display_cols = [
    "invoice_no",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
    "country",
    "revenue",
    "year",
    "month",
    "hour",
    "transaction_type",
]
st.dataframe(
    table_df.iloc[start_idx:end_idx][display_cols],
    width="stretch",
    hide_index=True,
)
