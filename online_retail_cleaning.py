"""
Online Retail Dataset - Data Cleaning, Standardization, Transformation, and Validation
Role: Senior Data Analyst (5 Years of Experience)
Input : OnlineRetail.csv (raw dataset, kept unchanged)
Output: OnlineRetail_Cleaned.csv (cleaned & transformed dataset)
"""

import numpy as np
import pandas as pd

# ==============================================================================
# 0. LOAD ORIGINAL DATASET (KEEP RAW DATA UNCHANGED)
# ==============================================================================
RAW_FILE = "OnlineRetail.csv"
CLEANED_FILE = "OnlineRetail_Cleaned.csv"

# OnlineRetail.csv contains ISO-8859-1 characters (e.g., £ sign in gift vouchers)
raw_df = pd.read_csv(RAW_FILE, encoding="ISO-8859-1", dtype={"InvoiceNo": str, "StockCode": str})
df = raw_df.copy()

print("=" * 70)
print("0. ORIGINAL DATASET OVERVIEW")
print("=" * 70)
print(f"Original Shape: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns")
print("Columns & Raw Data Types:")
print(raw_df.dtypes)
print("\nFirst 5 rows:")
print(raw_df.head())

# ==============================================================================
# STEP 1: DATA CLEANING
# ==============================================================================

# ------------------------------------------------------------------------------
# 1A. Check Missing Values (Null Values)
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 1A: MISSING VALUES ANALYSIS & TREATMENT")
print("=" * 70)

missing_count = df.isna().sum()
missing_pct = (df.isna().mean() * 100).round(4)
missing_summary = pd.DataFrame({
    "Missing_Count": missing_count,
    "Missing_Percentage (%)": missing_pct,
})
print(missing_summary)
print(f"Total Missing Cells: {int(missing_count.sum()):,}")

# Business Treatment Decisions:
# 1) CustomerID (135,080 missing; ~24.93%):
#    RETAIN as missing (nullable Int64). These represent guest/unattributed orders.
#    Deleting ~25% of rows would severely distort total sales, product, and country
#    metrics. Customer-specific analyses (RFM/cohort) can filter customer_id.notna().
# 2) Description (1,454 missing; ~0.27%):
#    REMOVE after deduplication. Investigation shows 100% of rows with missing
#    Description also have UnitPrice == 0 and missing CustomerID (many are negative
#    warehouse stock adjustments). They carry zero monetary value and no customer ID.

# ------------------------------------------------------------------------------
# 1B. Check & Remove Duplicate Values
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 1B: DUPLICATE RECORDS ANALYSIS & REMOVAL")
print("=" * 70)

exact_dup_count = int(df.duplicated(keep="first").sum())
print(f"Total Exact Duplicate Rows (keep='first'): {exact_dup_count:,}")
if exact_dup_count > 0:
    print("\nSample Duplicate Rows:")
    print(df[df.duplicated(keep=False)].head(6))

df = df.drop_duplicates(keep="first").reset_index(drop=True)
remaining_dups = int(df.duplicated().sum())
print(f"Shape After Removing Exact Duplicates: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Verified Remaining Duplicates: {remaining_dups}")

# Apply missing-Description removal now that duplicates are handled
rows_before_desc = len(df)
df = df[df["Description"].notna() & (df["Description"].str.strip() != "")].copy()
removed_missing_desc = rows_before_desc - len(df)
print(f"\nRemoved {removed_missing_desc:,} rows with missing Description (all had UnitPrice == 0 & missing CustomerID).")
print(f"Shape After Missing Description Treatment: {df.shape[0]:,} rows x {df.shape[1]} columns")

# ------------------------------------------------------------------------------
# 1C. Check & Treat Invalid and Inconsistent Values
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 1C: INVALID & INCONSISTENT VALUES")
print("=" * 70)

inv_clean = df["InvoiceNo"].str.strip()
qty_neg_total = int((df["Quantity"] < 0).sum())
qty_zero_total = int((df["Quantity"] == 0).sum())
price_neg_total = int((df["UnitPrice"] < 0).sum())
price_zero_total = int((df["UnitPrice"] == 0).sum())
a_prefix_total = int(inv_clean.str.startswith("A").sum())
c_prefix_total = int(inv_clean.str.startswith("C").sum())
non_c_neg_qty = int(((df["Quantity"] < 0) & (~inv_clean.str.startswith("C"))).sum())

print(f"Negative Quantities (after dedup & desc filter): {qty_neg_total:,}")
print(f"  - Cancellation invoices ('C' prefix): {c_prefix_total:,}  -> RETAIN (valid customer returns/cancellations)")
print(f"  - Non-'C' negative quantities:        {non_c_neg_qty:,}  -> REMOVE (warehouse damage/check write-offs at £0)")
print(f"Zero Quantities: {qty_zero_total:,}")
print(f"Negative UnitPrice rows: {price_neg_total:,} (Accounting bad-debt adjustments 'A' prefix: {a_prefix_total:,})")
print(f"Zero UnitPrice rows (remaining): {price_zero_total:,}")

# 1) Remove 'A'-prefixed bad-debt ledger adjustments (includes both negative UnitPrice rows)
rows_before = len(df)
df = df[~df["InvoiceNo"].str.strip().str.startswith("A")].copy()
print(f"\nRemoved {rows_before - len(df):,} accounting bad-debt adjustment rows ('A' prefix).")

# 2) Remove non-cancellation negative quantities (warehouse write-offs at £0 with no CustomerID)
rows_before = len(df)
is_c_invoice = df["InvoiceNo"].str.strip().str.startswith("C")
df = df[is_c_invoice | (df["Quantity"] >= 0)].copy()
print(f"Removed {rows_before - len(df):,} non-cancellation negative-quantity warehouse adjustment rows.")

# 3) Remove remaining UnitPrice <= 0 rows (unpriced stock entries / freebies that distort UnitPrice & AOV)
rows_before = len(df)
df = df[df["UnitPrice"] > 0].copy()
print(f"Removed {rows_before - len(df):,} zero-unit-price rows (UnitPrice <= 0).")

print(f"Shape After Step 1 Cleaning: {df.shape[0]:,} rows x {df.shape[1]} columns")

# ==============================================================================
# STEP 2: DATA STANDARDIZATION
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 2: DATA STANDARDIZATION")
print("=" * 70)

# 1. Standardize column names to snake_case
df = df.rename(columns={
    "InvoiceNo": "invoice_no",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "UnitPrice": "unit_price",
    "CustomerID": "customer_id",
    "Country": "country",
})

# 2. Trim leading/trailing spaces across text columns
for col in ["invoice_no", "stock_code", "description", "country"]:
    df[col] = df[col].astype(str).str.strip()

# 3. Standardize StockCode casing (unifies e.g. '85123a' -> '85123A', 'm' -> 'M')
df["stock_code"] = df["stock_code"].str.upper()

# 4. Standardize product descriptions (collapse multiple internal spaces + uppercase)
df["description"] = (
    df["description"]
    .str.replace(r"\s+", " ", regex=True)
    .str.upper()
)

# 5. Standardize Country names
country_mapping = {
    "EIRE": "Ireland",
    "USA": "United States",
    "RSA": "South Africa",
}
df["country"] = df["country"].replace(country_mapping)

# 6. Convert InvoiceDate to datetime (format is DD-MM-YYYY HH:MM)
df["invoice_date"] = pd.to_datetime(df["invoice_date"], format="%d-%m-%Y %H:%M", errors="raise")

# 7. Ensure Quantity is integer, UnitPrice is float, CustomerID is nullable Int64
df["quantity"] = df["quantity"].astype("int64")
df["unit_price"] = df["unit_price"].astype("float64")
df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")

# Verify no new duplicates were introduced by text standardization
post_std_dups = int(df.duplicated().sum())
print(f"Duplicates after standardization: {post_std_dups}")
print("Standardized Columns & Data Types:")
print(df.dtypes)
print(f"\nUnique Countries ({df['country'].nunique()}):")
print(sorted(df["country"].unique()))

# ==============================================================================
# STEP 3: DATA TRANSFORMATION
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 3: DATA TRANSFORMATION")
print("=" * 70)

# Preserve all standardized original columns and add analytical features
df["year"] = df["invoice_date"].dt.year.astype("int64")
df["month"] = df["invoice_date"].dt.month.astype("int64")
df["day"] = df["invoice_date"].dt.day.astype("int64")
df["hour"] = df["invoice_date"].dt.hour.astype("int64")
df["year_month"] = df["invoice_date"].dt.strftime("%Y-%m")

# Revenue = Quantity * UnitPrice (rounded to 4 decimals to prevent float precision artifacts while preserving 3-decimal unit prices like £0.001)
df["revenue"] = np.round(df["quantity"] * df["unit_price"], 4)

# Identify cancelled invoices using InvoiceNo 'C' prefix
df["is_cancelled"] = df["invoice_no"].str.startswith("C")

# Verify alignment between negative quantity and 'C' cancellations
neg_qty_not_c = int(((df["quantity"] < 0) & (~df["is_cancelled"])).sum())
c_not_neg_qty = int((df["is_cancelled"] & (df["quantity"] >= 0)).sum())
print(f"Negative Quantity without 'C' prefix: {neg_qty_not_c}")
print(f"'C' prefix without Negative Quantity: {c_not_neg_qty}")

# Categorical columns that meaningfully support EDA
df["transaction_type"] = np.where(df["is_cancelled"], "Cancellation", "Sale")

service_fee_codes = {
    "POST", "DOT", "M", "C2", "D", "S", "BANK CHARGES", "AMAZONFEE", "CRUK"
}
df["item_category"] = np.where(
    df["stock_code"].isin(service_fee_codes), "Service/Fee", "Product"
)

df["transaction_type"] = df["transaction_type"].astype("category")
df["item_category"] = df["item_category"].astype("category")

print("\nTransaction Type Breakdown:")
print(df["transaction_type"].value_counts())
print("\nItem Category Breakdown:")
print(df["item_category"].value_counts())

# ==============================================================================
# STEP 4: DATA VALIDATION
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 4: DATA VALIDATION & BEFORE-AFTER COMPARISON")
print("="w * 70)

print("1. Missing Values Check:")
print(df.isna().sum())

print(f"\n2. Duplicate Records Check: {int(df.duplicated().sum())}")
print("\n3. Final Column Data Types:")
print(df.dtypes)

rev_diff = np.abs(df["revenue"] - np.round(df["quantity"] * df["unit_price"], 4)).max()
print(f"\n4. Revenue Formula Max Discrepancy: {rev_diff}")
print(f"5. Date Range: {df['invoice_date'].min()} to {df['invoice_date'].max()}")
print(f"6. Quantity Min/Max: {df['quantity'].min()} / {df['quantity'].max()}")
print(f"   UnitPrice Min/Max: {df['unit_price'].min()} / {df['unit_price'].max()}")
print(f"   Total Net Revenue: £{df['revenue'].sum():,.2f}")
print(f"   Gross Sales Revenue (Sales only): £{df.loc[~df['is_cancelled'], 'revenue'].sum():,.2f}")
print(f"   Cancelled Revenue (Cancellations): £{df.loc[df['is_cancelled'], 'revenue'].sum():,.2f}")

print("\n7. Row Count Comparison:")
print(f"   Original Rows : {raw_df.shape[0]:,}")
print(f"   Final Rows    : {df.shape[0]:,}")
print(f"   Rows Removed  : {raw_df.shape[0] - df.shape[0]:,} ({((raw_df.shape[0] - df.shape[0]) / raw_df.shape[0]) * 100:.2f}%)")
print(f"   Final Shape   : {df.shape[0]:,} rows x {df.shape[1]} columns")

# ==============================================================================
# STEP 5: EXPORT CLEANED DATASET
# ==============================================================================
df.to_csv(CLEANED_FILE, index=False, encoding="utf-8")
print(f"\nSuccessfully exported cleaned dataset to: {CLEANED_FILE}")
