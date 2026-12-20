"""
Data Cleaning & Dataset Preparation Script
===========================================
Source Dataset: Tableau Sample Superstore (public mirror)
URL: https://raw.githubusercontent.com/leonism/sample-superstore/master/data/superstore.csv

Transparency Note on Missing Fields:
- The original Sample Superstore dataset contains real order transactions with:
  Order Date, Product ID, Product Name, Category, Sub-Category, Quantity (Units Sold),
  Sales (Revenue), Discount, Profit, and Region.
- It does NOT contain an `Available Stock` / inventory quantity column, nor an explicit
  `Store ID` column (only `Region`).
- Therefore:
  1. `dataset/retail_sales.csv` contains ONLY cleaned real sales records plus
     transparently derived fields (`Unit Price = Sales / Quantity`,
     `List Price = Sales / (Quantity * (1 - Discount))`, and
     `Store ID` mapped deterministically from `Region`).
  2. `dataset/inventory_stock.csv` is created SEPARATELY as a modeled companion
     inventory table so the app can demonstrate stock tracking, low-stock alerts,
     and reorder recommendations without falsely claiming synthetic stock levels
     came from the original dataset.
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "dataset" / "superstore_raw.csv"
SALES_OUT = BASE_DIR / "dataset" / "retail_sales.csv"
INVENTORY_OUT = BASE_DIR / "dataset" / "inventory_stock.csv"

REGION_TO_STORE = {
    "East": "ST-EAST",
    "West": "ST-WEST",
    "Central": "ST-CENT",
    "South": "ST-SOUTH",
}


def prepare_datasets() -> None:
    print("=" * 65)
    print("STEP 1: Loading Raw Dataset")
    print("=" * 65)
    # Load raw CSV with proper UTF-8 handling (clean any non-breaking space mojibake)
    try:
        raw = pd.read_csv(RAW_PATH, encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = pd.read_csv(RAW_PATH, encoding="latin1")
    for col in raw.select_dtypes(include="object").columns:
        raw[col] = (
            raw[col]
            .astype("string")
            .str.replace("\u00c2\u00a0", " ", regex=False)
            .str.replace("\u00a0", " ", regex=False)
            .str.replace("\u00c2", "", regex=False)
            .str.replace("  ", " ", regex=False)
            .str.strip()
        )
    print(f"Raw shape: {raw.shape}")
    print(f"Raw missing Order Date rows: {raw['Order Date'].isna().sum()}")
    print(f"Raw exact duplicate rows: {raw.duplicated().sum()}")

    # Filter out appended People/Returns metadata rows lacking core transaction fields
    df = raw.dropna(subset=["Order Date", "Product ID", "Product Name", "Sales", "Quantity"]).copy()
    print(f"After dropping non-order/missing core rows: {df.shape}")

    # Remove any exact duplicate order records
    dups_before = df.duplicated().sum()
    df = df.drop_duplicates()
    print(f"Removed exact duplicates inside orders: {dups_before}")

    # Standardize types
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")
    df = df.dropna(subset=["Order Date"])

    # Impute the 11 known Burlington, Vermont missing postal codes cleanly
    missing_pc = df["Postal Code"].isna().sum()
    if missing_pc > 0:
        burlington_mask = df["Postal Code"].isna() & (df["City"] == "Burlington") & (df["State"] == "Vermont")
        df.loc[burlington_mask, "Postal Code"] = 5401.0
        df["Postal Code"] = df["Postal Code"].fillna(0).astype(int).astype(str).str.zfill(5)
    else:
        df["Postal Code"] = df["Postal Code"].astype(int).astype(str).str.zfill(5)
    print(f"Imputed {missing_pc} missing Postal Code values (Burlington, VT -> 05401)")

    # Clean numeric columns
    df["Quantity"] = df["Quantity"].astype(int)
    df["Sales"] = df["Sales"].astype(float).round(2)
    df["Discount"] = df["Discount"].astype(float).round(4)
    df["Profit"] = df["Profit"].astype(float).round(2)
    df = df[(df["Quantity"] > 0) & (df["Sales"] > 0)]

    # Standardize Product Name per Product ID (32 IDs have 2 name variants in source)
    canonical_names = (
        df.groupby("Product ID")["Product Name"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    df["Product Name"] = df["Product ID"].map(canonical_names)

    # Transparently derived fields
    df["Store ID"] = df["Region"].map(REGION_TO_STORE).fillna("ST-GEN")
    df["Unit Price"] = (df["Sales"] / df["Quantity"]).round(2)
    denom = (1.0 - df["Discount"]).clip(lower=0.05)
    df["List Price"] = (df["Sales"] / (df["Quantity"] * denom)).round(2)

    # Build clean retail_sales.csv aligned with project schema
    sales_clean = df.rename(
        columns={
            "Order Date": "Date",
            "Quantity": "Units Sold",
            "Sales": "Revenue",
        }
    )[
        [
            "Order ID",
            "Date",
            "Store ID",
            "Region",
            "City",
            "State",
            "Postal Code",
            "Product ID",
            "Product Name",
            "Category",
            "Sub-Category",
            "Units Sold",
            "Unit Price",
            "List Price",
            "Discount",
            "Revenue",
            "Profit",
            "Segment",
            "Ship Mode",
        ]
    ].sort_values(["Date", "Store ID", "Product ID"]).reset_index(drop=True)

    sales_clean["Date"] = sales_clean["Date"].dt.strftime("%Y-%m-%d")
    sales_clean.to_csv(SALES_OUT, index=False)
    print(f"\nSaved cleaned real sales dataset -> {SALES_OUT}")
    print(f"Final sales shape: {sales_clean.shape}")
    print(f"Date range: {sales_clean['Date'].min()} to {sales_clean['Date'].max()}")
    print(f"Unique Products: {sales_clean['Product ID'].nunique()}")
    print(f"Unique Stores (Regions): {sales_clean['Store ID'].nunique()}")
    print(f"Total Units Sold: {sales_clean['Units Sold'].sum():,}")
    print(f"Total Revenue: ${sales_clean['Revenue'].sum():,.2f}")

    # =================================================================
    # STEP 2: Create Separate Modeled Inventory Dataset
    # =================================================================
    # Note: Sample Superstore does NOT include stock-on-hand counts.
    # We transparently construct a realistic companion inventory file
    # seeded deterministically (seed=42) based on each product's actual
    # historical sales velocity so the app has meaningful low-stock,
    # critical/out-of-stock, and healthy stock scenarios.
    print("\n" + "=" * 65)
    print("STEP 2: Creating Separate Companion Inventory Dataset")
    print("=" * 65)

    rng = np.random.default_rng(42)
    prod_stats = (
        sales_clean.groupby(["Product ID", "Product Name", "Category", "Sub-Category"])
        .agg(
            total_units_sold=("Units Sold", "sum"),
            total_revenue=("Revenue", "sum"),
            order_count=("Order ID", "count"),
            avg_unit_price=("Unit Price", "mean"),
            avg_list_price=("List Price", "mean"),
            primary_store=("Store ID", lambda s: s.mode().iloc[0]),
            last_sale_date=("Date", "max"),
        )
        .reset_index()
    )

    # Calculate approximate monthly velocity across 48 months (2015-2018)
    prod_stats["avg_monthly_demand"] = (prod_stats["total_units_sold"] / 48.0).round(2)
    prod_stats["avg_daily_demand"] = (prod_stats["total_units_sold"] / 1460.0).round(4)

    # Realistic reorder level & lead time based on category + velocity
    lead_time_map = {"Office Supplies": 5, "Furniture": 10, "Technology": 7}
    prod_stats["lead_time_days"] = prod_stats["Category"].map(lead_time_map)
    prod_stats["reorder_level"] = np.maximum(
        8, np.ceil(prod_stats["avg_monthly_demand"] * 4.5 + rng.integers(3, 12, size=len(prod_stats)))
    ).astype(int)

    # Simulate varied current stock statuses: ~7% out of stock, ~18% low stock, ~75% healthy
    roll = rng.random(len(prod_stats))
    stock = np.empty(len(prod_stats), dtype=int)
    for i, (r, rol) in enumerate(zip(roll, prod_stats["reorder_level"].values)):
        if r < 0.05:
            stock[i] = 0  # Out of stock
        elif r < 0.20:
            stock[i] = int(rng.integers(1, max(2, int(rol))))  # Low stock
        else:
            stock[i] = int(rng.integers(int(rol) + 5, int(rol) * 4 + 25))  # Healthy stock

    prod_stats["available_stock"] = stock
    prod_stats["data_source_note"] = "MODELED_INVENTORY (not in original Superstore CSV)"
    prod_stats["unit_price"] = prod_stats["avg_list_price"].round(2)
    prod_stats["avg_selling_price"] = prod_stats["avg_unit_price"].round(2)

    inventory_df = prod_stats[
        [
            "Product ID",
            "Product Name",
            "Category",
            "Sub-Category",
            "primary_store",
            "unit_price",
            "avg_selling_price",
            "available_stock",
            "reorder_level",
            "lead_time_days",
            "total_units_sold",
            "total_revenue",
            "order_count",
            "avg_monthly_demand",
            "avg_daily_demand",
            "last_sale_date",
            "data_source_note",
        ]
    ].rename(
        columns={
            "primary_store": "Store ID",
            "unit_price": "Unit Price",
            "avg_selling_price": "Avg Selling Price",
            "available_stock": "Available Stock",
            "reorder_level": "Reorder Level",
            "lead_time_days": "Lead Time Days",
            "total_units_sold": "Historical Units Sold",
            "total_revenue": "Historical Revenue",
            "order_count": "Order Count",
            "avg_monthly_demand": "Avg Monthly Demand",
            "avg_daily_demand": "Avg Daily Demand",
            "last_sale_date": "Last Sale Date",
            "data_source_note": "Inventory Source Note",
        }
    ).sort_values(["Historical Units Sold", "Product ID"], ascending=[False, True]).reset_index(drop=True)

    inventory_df.to_csv(INVENTORY_OUT, index=False)
    print(f"Saved companion inventory dataset -> {INVENTORY_OUT}")
    print(f"Total Products: {len(inventory_df)}")
    print(f"Out of stock (0 units): {(inventory_df['Available Stock'] == 0).sum()}")
    print(f"Low stock (1..reorder_level): {((inventory_df['Available Stock'] > 0) & (inventory_df['Available Stock'] <= inventory_df['Reorder Level'])).sum()}")
    print(f"Healthy stock (>reorder_level): {(inventory_df['Available Stock'] > inventory_df['Reorder Level']).sum()}")


if __name__ == "__main__":
    prepare_datasets()
