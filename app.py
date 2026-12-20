"""
AI Powered Smart Inventory & Sales Prediction System
=====================================================
Full-Stack Flask Backend + SQLite Database + Scikit-Learn ML Integration

Author: AI/ML Final-Year Project
"""

from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

# ---------------------------------------------------------------------------
# App Configuration & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database.db"
SALES_CSV = BASE_DIR / "dataset" / "retail_sales.csv"
INVENTORY_CSV = BASE_DIR / "dataset" / "inventory_stock.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
ROOT_MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.secret_key = "smart-inventory-ai-secret-key-change-in-production"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=12)

# Global cache for loaded ML artifact
ML_BUNDLE = None


def load_ml_bundle():
    global ML_BUNDLE
    if ML_BUNDLE is not None:
        return ML_BUNDLE
    path = MODEL_PATH if MODEL_PATH.exists() else ROOT_MODEL_PATH
    if path.exists():
        ML_BUNDLE = joblib.load(path)
    return ML_BUNDLE


# ---------------------------------------------------------------------------
# Database Helpers & Auto-Initialization
# ---------------------------------------------------------------------------
def get_db() -> sqlite3.Connection:
    if "db" not in g:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        g.db = conn
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db_and_seed() -> None:
    """Create SQLite schema and seed real Superstore + companion inventory data on first run."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT DEFAULT 'manager',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id TEXT UNIQUE NOT NULL,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            sub_category TEXT NOT NULL,
            store_id TEXT NOT NULL DEFAULT 'ST-EAST',
            unit_price REAL NOT NULL DEFAULT 0.0,
            avg_selling_price REAL NOT NULL DEFAULT 0.0,
            available_stock INTEGER NOT NULL DEFAULT 0,
            reorder_level INTEGER NOT NULL DEFAULT 10,
            lead_time_days INTEGER NOT NULL DEFAULT 7,
            historical_units_sold INTEGER NOT NULL DEFAULT 0,
            historical_revenue REAL NOT NULL DEFAULT 0.0,
            avg_daily_demand REAL NOT NULL DEFAULT 0.0,
            source_note TEXT DEFAULT 'MODELED_INVENTORY',
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS sales (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id TEXT NOT NULL,
            sale_date TEXT NOT NULL,
            store_id TEXT NOT NULL,
            region TEXT NOT NULL,
            product_id TEXT NOT NULL,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            sub_category TEXT NOT NULL,
            units_sold INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            discount REAL NOT NULL DEFAULT 0.0,
            revenue REAL NOT NULL,
            profit REAL NOT NULL DEFAULT 0.0,
            segment TEXT DEFAULT 'Consumer',
            is_live_entry INTEGER NOT NULL DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS reorder_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id TEXT NOT NULL,
            product_name TEXT NOT NULL,
            quantity_added INTEGER NOT NULL,
            previous_stock INTEGER NOT NULL,
            new_stock INTEGER NOT NULL,
            restocked_by TEXT NOT NULL,
            restocked_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_sales_date ON sales(sale_date);
        CREATE INDEX IF NOT EXISTS idx_sales_product ON sales(product_id);
        CREATE INDEX IF NOT EXISTS idx_sales_category ON sales(category);
        CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
        CREATE INDEX IF NOT EXISTS idx_products_stock ON products(available_stock);
        """
    )

    # Seed default demo admin account if no users exist
    user_count = cur.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if user_count == 0:
        cur.execute(
            """
            INSERT INTO users (full_name, username, email, password_hash, role)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "System Administrator",
                "admin",
                "admin@smartinventory.ai",
                generate_password_hash("admin123"),
                "admin",
            ),
        )

    # Seed products from companion inventory CSV
    prod_count = cur.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    if prod_count == 0 and INVENTORY_CSV.exists():
        inv_df = pd.read_csv(INVENTORY_CSV)
        rows = [
            (
                str(r["Product ID"]),
                str(r["Product Name"]),
                str(r["Category"]),
                str(r["Sub-Category"]),
                str(r["Store ID"]),
                float(r["Unit Price"]),
                float(r["Avg Selling Price"]),
                int(r["Available Stock"]),
                int(r["Reorder Level"]),
                int(r["Lead Time Days"]),
                int(r["Historical Units Sold"]),
                float(r["Historical Revenue"]),
                float(r["Avg Daily Demand"]),
                str(r["Inventory Source Note"]),
            )
            for _, r in inv_df.iterrows()
        ]
        cur.executemany(
            """
            INSERT OR IGNORE INTO products (
                product_id, product_name, category, sub_category, store_id,
                unit_price, avg_selling_price, available_stock, reorder_level,
                lead_time_days, historical_units_sold, historical_revenue,
                avg_daily_demand, source_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    # Seed sales from cleaned real retail_sales.csv
    sales_count = cur.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
    if sales_count == 0 and SALES_CSV.exists():
        sdf = pd.read_csv(SALES_CSV)
        srows = [
            (
                str(r["Order ID"]),
                str(r["Date"]),
                str(r["Store ID"]),
                str(r["Region"]),
                str(r["Product ID"]),
                str(r["Product Name"]),
                str(r["Category"]),
                str(r["Sub-Category"]),
                int(r["Units Sold"]),
                float(r["Unit Price"]),
                float(r["Discount"]),
                float(r["Revenue"]),
                float(r["Profit"]),
                str(r["Segment"]),
                0,
            )
            for _, r in sdf.iterrows()
        ]
        cur.executemany(
            """
            INSERT INTO sales (
                order_id, sale_date, store_id, region, product_id, product_name,
                category, sub_category, units_sold, unit_price, discount,
                revenue, profit, segment, is_live_entry
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            srows,
        )

    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Auth Decorator & Global Template Context
# ---------------------------------------------------------------------------
def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access the dashboard.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


@app.context_processor
def inject_globals():
    bundle = load_ml_bundle()
    alert_count = 0
    if "user_id" in session:
        try:
            db = get_db()
            alert_count = db.execute(
                "SELECT COUNT(*) FROM products WHERE available_stock <= reorder_level"
            ).fetchone()[0]
        except Exception:
            alert_count = 0
    return {
        "current_user_name": session.get("full_name", "User"),
        "current_username": session.get("username", ""),
        "current_user_role": session.get("role", "manager"),
        "best_model_name": bundle["best_model_name"] if bundle else "Not Trained",
        "best_model_r2": bundle["best_metrics"]["r2"] if bundle else 0.0,
        "sidebar_alert_count": alert_count,
    }


# ---------------------------------------------------------------------------
# AI Forecasting Helper Functions (100% Real Model Output)
# ---------------------------------------------------------------------------
def compute_horizon_forecasts(horizon_days: int = 30) -> dict:
    """
    Convert the trained ML model's recursive weekly sub-category forecasts
    into daily and sub-category totals for 7-day or 30-day horizons.
    """
    bundle = load_ml_bundle()
    if not bundle:
        return {
            "horizon_days": horizon_days,
            "total_predicted_units": 0.0,
            "total_predicted_revenue": 0.0,
            "daily_series": [],
            "sub_category_totals": {},
            "category_totals": {},
            "last_data_date": "",
        }

    weekly_fc = pd.DataFrame(bundle["future_weekly_forecast"])
    dow_weights = bundle["dow_weights"]
    last_date = pd.to_datetime(bundle["last_data_date"]) + timedelta(days=7)

    # Map each sub-category week forecast to daily predictions using real category DoW weights
    daily_records = []
    sub_cat_totals = {}
    cat_totals = {}

    for week_idx, (period_str, grp) in enumerate(weekly_fc.groupby("period")):
        week_start = pd.to_datetime(period_str)
        for day_offset in range(7):
            current_day = week_start + timedelta(days=day_offset)
            global_day_idx = week_idx * 7 + day_offset
            if global_day_idx >= horizon_days:
                break
            day_units_total = 0.0
            day_rev_total = 0.0
            dow = current_day.dayofweek
            for _, row in grp.iterrows():
                cat = row["category"]
                sc = row["sub_category"]
                w = dow_weights.get(cat, [1 / 7] * 7)[dow]
                u = float(row["predicted_units"]) * w
                rev = u * float(row["avg_unit_price"])
                day_units_total += u
                day_rev_total += rev
                sub_cat_totals.setdefault(sc, {"units": 0.0, "revenue": 0.0, "category": cat, "avg_price": float(row["avg_unit_price"])})
                sub_cat_totals[sc]["units"] += u
                sub_cat_totals[sc]["revenue"] += rev
                cat_totals.setdefault(cat, {"units": 0.0, "revenue": 0.0})
                cat_totals[cat]["units"] += u
                cat_totals[cat]["revenue"] += rev
            daily_records.append({
                "date": current_day.strftime("%Y-%m-%d"),
                "label": current_day.strftime("%b %d"),
                "units": round(day_units_total, 1),
                "revenue": round(day_rev_total, 2),
            })

    total_units = round(sum(d["units"] for d in daily_records), 1)
    total_rev = round(sum(d["revenue"] for d in daily_records), 2)

    return {
        "horizon_days": horizon_days,
        "total_predicted_units": total_units,
        "total_predicted_revenue": total_rev,
        "daily_series": daily_records,
        "sub_category_totals": sub_cat_totals,
        "category_totals": cat_totals,
        "last_data_date": last_date.strftime("%Y-%m-%d"),
    }


def compute_product_forecasts(db: sqlite3.Connection, search: str = "", category: str = "", risk_filter: str = "") -> list[dict]:
    """
    Build product-wise 7-day & 30-day predicted demand and smart reorder suggestions
    using the trained ML model's sub-category forecasts + real historical product shares.
    """
    bundle = load_ml_bundle()
    fc7 = compute_horizon_forecasts(7)["sub_category_totals"]
    fc30 = compute_horizon_forecasts(30)["sub_category_totals"]
    shares = bundle["product_shares"] if bundle else {}

    query = "SELECT * FROM products WHERE 1=1"
    params = []
    if search:
        query += " AND (product_id LIKE ? OR product_name LIKE ? OR sub_category LIKE ?)"
        like = f"%{search}%"
        params.extend([like, like, like])
    if category:
        query += " AND category = ?"
        params.append(category)
    query += " ORDER BY historical_units_sold DESC"

    products = db.execute(query, params).fetchall()
    results = []

    for p in products:
        pid = p["product_id"]
        sc = p["sub_category"]
        stock = int(p["available_stock"])
        reorder_lvl = int(p["reorder_level"])
        lead_days = int(p["lead_time_days"])
        unit_price = float(p["avg_selling_price"] or p["unit_price"] or 0.0)

        share_info = shares.get(pid)
        if share_info:
            share = float(share_info["share"])
        else:
            # Newly added custom product: conservative share estimate based on sub-category average
            sc_count = max(1, sum(1 for v in shares.values() if v["Sub-Category"] == sc))
            share = 1.0 / sc_count

        pred_7d = round(max(0.05, fc7.get(sc, {}).get("units", 1.0) * share), 2)
        pred_30d = round(max(0.20, fc30.get(sc, {}).get("units", 4.0) * share), 2)
        est_30d_rev = round(pred_30d * unit_price, 2)

        daily_rate = max(pred_30d / 30.0, float(p["avg_daily_demand"] or 0.0), 0.01)
        days_until_stockout = int(round(stock / daily_rate)) if stock > 0 else 0

        # Safety stock covers lead time demand + 25% buffer
        safety_stock = math.ceil(daily_rate * lead_days * 1.25)
        target_stock = math.ceil(pred_30d + max(reorder_lvl, safety_stock))
        suggested_reorder = max(0, target_stock - stock) if (stock <= reorder_lvl or days_until_stockout <= 30) else 0

        if stock == 0:
            risk = "Out of Stock"
        elif stock <= reorder_lvl or days_until_stockout <= lead_days:
            risk = "Low Stock"
        elif days_until_stockout <= 30:
            risk = "Monitor"
        else:
            risk = "Healthy"

        if risk_filter and risk != risk_filter:
            continue

        results.append({
            "product_id": pid,
            "product_name": p["product_name"],
            "category": p["category"],
            "sub_category": sc,
            "store_id": p["store_id"],
            "unit_price": round(unit_price, 2),
            "available_stock": stock,
            "reorder_level": reorder_lvl,
            "lead_time_days": lead_days,
            "historical_units_sold": int(p["historical_units_sold"]),
            "pred_7d": pred_7d,
            "pred_30d": pred_30d,
            "est_30d_revenue": est_30d_rev,
            "days_until_stockout": min(days_until_stockout, 999),
            "suggested_reorder": suggested_reorder,
            "risk_status": risk,
        })

    return results


# ---------------------------------------------------------------------------
# Authentication Routes
# ---------------------------------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        db = get_db()
        user = db.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?", (username, username)
        ).fetchone()

        if user and check_password_hash(user["password_hash"], password):
            session.permanent = True
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["full_name"] = user["full_name"]
            session["role"] = user["role"]
            flash(f"Welcome back, {user['full_name']}!", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid username/email or password. Please try again.", "danger")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not all([full_name, username, email, password]):
            flash("All fields are required.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        else:
            db = get_db()
            existing = db.execute(
                "SELECT id FROM users WHERE username = ? OR email = ?", (username, email)
            ).fetchone()
            if existing:
                flash("Username or email is already registered.", "warning")
            else:
                db.execute(
                    """
                    INSERT INTO users (full_name, username, email, password_hash, role)
                    VALUES (?, ?, ?, ?, 'manager')
                    """,
                    (full_name, username, email, generate_password_hash(password)),
                )
                db.commit()
                flash("Account created successfully! Please sign in.", "success")
                return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out safely.", "info")
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Main Dashboard Route
# ---------------------------------------------------------------------------
@app.route("/")
@app.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    bundle = load_ml_bundle()

    # Core KPIs directly from SQLite
    prod_kpi = db.execute(
        """
        SELECT
            COUNT(*) AS total_products,
            COALESCE(SUM(available_stock), 0) AS total_stock,
            COALESCE(SUM(CASE WHEN available_stock = 0 THEN 1 ELSE 0 END), 0) AS out_of_stock,
            COALESCE(SUM(CASE WHEN available_stock > 0 AND available_stock <= reorder_level THEN 1 ELSE 0 END), 0) AS low_stock
        FROM products
        """
    ).fetchone()

    sales_kpi = db.execute(
        """
        SELECT
            COUNT(*) AS total_orders,
            COALESCE(SUM(units_sold), 0) AS total_units,
            COALESCE(SUM(revenue), 0) AS total_revenue,
            COALESCE(SUM(profit), 0) AS total_profit
        FROM sales
        """
    ).fetchone()

    fc30 = compute_horizon_forecasts(30)
    fc7 = compute_horizon_forecasts(7)

    # Best-selling products
    best_sellers = db.execute(
        """
        SELECT product_id, product_name, category, sub_category,
               SUM(units_sold) AS units, SUM(revenue) AS revenue
        FROM sales
        GROUP BY product_id
        ORDER BY units DESC
        LIMIT 6
        """
    ).fetchall()

    # Urgent stock alerts (out of stock & low stock sorted by historical demand)
    urgent_alerts = db.execute(
        """
        SELECT product_id, product_name, category, sub_category, available_stock,
               reorder_level, historical_units_sold, avg_daily_demand
        FROM products
        WHERE available_stock <= reorder_level
        ORDER BY CASE WHEN available_stock = 0 THEN 0 ELSE 1 END,
                 historical_units_sold DESC
        LIMIT 8
        """
    ).fetchall()

    return render_template(
        "dashboard.html",
        prod_kpi=prod_kpi,
        sales_kpi=sales_kpi,
        fc30=fc30,
        fc7=fc7,
        best_sellers=best_sellers,
        urgent_alerts=urgent_alerts,
        model_metrics=bundle["best_metrics"] if bundle else {},
    )


@app.route("/api/dashboard-charts")
@login_required
def api_dashboard_charts():
    """Return live Chart.js JSON datasets directly from SQLite + trained ML model."""
    db = get_db()
    bundle = load_ml_bundle()

    # 1. Daily sales (last 45 active dates)
    daily_rows = db.execute(
        """
        SELECT sale_date, SUM(units_sold) AS units, ROUND(SUM(revenue), 2) AS revenue
        FROM sales
        GROUP BY sale_date
        ORDER BY sale_date DESC
        LIMIT 45
        """
    ).fetchall()
    daily_rows = list(reversed(daily_rows))

    # 2. Monthly revenue (last 24 months or all)
    monthly_rows = db.execute(
        """
        SELECT SUBSTR(sale_date, 1, 7) AS ym, ROUND(SUM(revenue), 2) AS revenue, SUM(units_sold) AS units
        FROM sales
        GROUP BY ym
        ORDER BY ym ASC
        """
    ).fetchall()

    # 3. Sub-Category / product group sales (Top 10 by units)
    subcat_rows = db.execute(
        """
        SELECT sub_category, SUM(units_sold) AS units, ROUND(SUM(revenue), 2) AS revenue
        FROM sales
        GROUP BY sub_category
        ORDER BY units DESC
        LIMIT 10
        """
    ).fetchall()

    # 4. Inventory distribution by stock status
    inv_status = db.execute(
        """
        SELECT
            SUM(CASE WHEN available_stock > reorder_level THEN 1 ELSE 0 END) AS healthy,
            SUM(CASE WHEN available_stock > 0 AND available_stock <= reorder_level THEN 1 ELSE 0 END) AS low,
            SUM(CASE WHEN available_stock = 0 THEN 1 ELSE 0 END) AS out_of_stock
        FROM products
        """
    ).fetchone()

    # 5. Stock by Category
    cat_stock = db.execute(
        """
        SELECT category, SUM(available_stock) AS stock, COUNT(*) AS products
        FROM products
        GROUP BY category
        ORDER BY stock DESC
        """
    ).fetchall()

    actual_vs_pred = bundle["weekly_actual_vs_pred"] if bundle else []

    return jsonify({
        "daily": {
            "labels": [r["sale_date"] for r in daily_rows],
            "units": [int(r["units"]) for r in daily_rows],
            "revenue": [float(r["revenue"]) for r in daily_rows],
        },
        "monthly": {
            "labels": [r["ym"] for r in monthly_rows],
            "revenue": [float(r["revenue"]) for r in monthly_rows],
            "units": [int(r["units"]) for r in monthly_rows],
        },
        "subcategories": {
            "labels": [r["sub_category"] for r in subcat_rows],
            "units": [int(r["units"]) for r in subcat_rows],
            "revenue": [float(r["revenue"]) for r in subcat_rows],
        },
        "inventory_status": {
            "healthy": int(inv_status["healthy"] or 0),
            "low": int(inv_status["low"] or 0),
            "out_of_stock": int(inv_status["out_of_stock"] or 0),
        },
        "category_stock": {
            "labels": [r["category"] for r in cat_stock],
            "stock": [int(r["stock"]) for r in cat_stock],
            "products": [int(r["products"]) for r in cat_stock],
        },
        "actual_vs_pred": actual_vs_pred,
    })


# ---------------------------------------------------------------------------
# Inventory Management Routes (Full CRUD + Search + Filter + Restock)
# ---------------------------------------------------------------------------
@app.route("/inventory")
@login_required
def inventory():
    db = get_db()
    search = request.args.get("search", "").strip()
    category = request.args.get("category", "").strip()
    status = request.args.get("status", "").strip()
    page = max(1, int(request.args.get("page", 1)))
    per_page = 25

    where = "WHERE 1=1"
    params = []
    if search:
        where += " AND (product_id LIKE ? OR product_name LIKE ? OR sub_category LIKE ? OR store_id LIKE ?)"
        like = f"%{search}%"
        params.extend([like, like, like, like])
    if category:
        where += " AND category = ?"
        params.append(category)
    if status == "out":
        where += " AND available_stock = 0"
    elif status == "low":
        where += " AND available_stock > 0 AND available_stock <= reorder_level"
    elif status == "healthy":
        where += " AND available_stock > reorder_level"

    total = db.execute(f"SELECT COUNT(*) FROM products {where}", params).fetchone()[0]
    total_pages = max(1, math.ceil(total / per_page))
    page = min(page, total_pages)
    offset = (page - 1) * per_page

    products = db.execute(
        f"""
        SELECT * FROM products {where}
        ORDER BY CASE
            WHEN available_stock = 0 THEN 0
            WHEN available_stock <= reorder_level THEN 1
            ELSE 2 END,
            historical_units_sold DESC
        LIMIT ? OFFSET ?
        """,
        params + [per_page, offset],
    ).fetchall()

    categories = [r[0] for r in db.execute("SELECT DISTINCT category FROM products ORDER BY category").fetchall()]
    sub_categories = [r[0] for r in db.execute("SELECT DISTINCT sub_category FROM products ORDER BY sub_category").fetchall()]
    stores = [r[0] for r in db.execute("SELECT DISTINCT store_id FROM products ORDER BY store_id").fetchall()]

    summary = db.execute(
        """
        SELECT COUNT(*) AS total,
               SUM(available_stock) AS total_units,
               SUM(CASE WHEN available_stock = 0 THEN 1 ELSE 0 END) AS out_count,
               SUM(CASE WHEN available_stock > 0 AND available_stock <= reorder_level THEN 1 ELSE 0 END) AS low_count
        FROM products
        """
    ).fetchone()

    return render_template(
        "inventory.html",
        products=products,
        categories=categories,
        sub_categories=sub_categories,
        stores=stores,
        summary=summary,
        search=search,
        category=category,
        status=status,
        page=page,
        total_pages=total_pages,
        total=total,
    )


@app.route("/inventory/add", methods=["POST"])
@login_required
def add_product():
    db = get_db()
    product_id = request.form.get("product_id", "").strip().upper()
    product_name = request.form.get("product_name", "").strip()
    category = request.form.get("category", "").strip()
    sub_category = request.form.get("sub_category", "").strip()
    store_id = request.form.get("store_id", "ST-EAST").strip()
    unit_price = float(request.form.get("unit_price", 0) or 0)
    available_stock = int(request.form.get("available_stock", 0) or 0)
    reorder_level = int(request.form.get("reorder_level", 10) or 10)
    lead_time_days = int(request.form.get("lead_time_days", 7) or 7)

    if not all([product_id, product_name, category, sub_category]):
        flash("Product ID, Name, Category, and Sub-Category are required.", "danger")
        return redirect(url_for("inventory"))

    try:
        db.execute(
            """
            INSERT INTO products (
                product_id, product_name, category, sub_category, store_id,
                unit_price, avg_selling_price, available_stock, reorder_level,
                lead_time_days, source_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'USER_ADDED')
            """,
            (
                product_id,
                product_name,
                category,
                sub_category,
                store_id,
                unit_price,
                unit_price,
                max(0, available_stock),
                max(1, reorder_level),
                max(1, lead_time_days),
            ),
        )
        db.commit()
        flash(f"Product {product_id} added to inventory successfully.", "success")
    except sqlite3.IntegrityError:
        flash(f"Product ID {product_id} already exists.", "danger")

    return redirect(url_for("inventory"))


@app.route("/inventory/update/<product_id>", methods=["POST"])
@login_required
def update_product(product_id):
    db = get_db()
    product_name = request.form.get("product_name", "").strip()
    category = request.form.get("category", "").strip()
    sub_category = request.form.get("sub_category", "").strip()
    store_id = request.form.get("store_id", "ST-EAST").strip()
    unit_price = float(request.form.get("unit_price", 0) or 0)
    available_stock = int(request.form.get("available_stock", 0) or 0)
    reorder_level = int(request.form.get("reorder_level", 10) or 10)
    lead_time_days = int(request.form.get("lead_time_days", 7) or 7)

    db.execute(
        """
        UPDATE products
        SET product_name = ?, category = ?, sub_category = ?, store_id = ?,
            unit_price = ?, avg_selling_price = ?, available_stock = ?,
            reorder_level = ?, lead_time_days = ?, updated_at = CURRENT_TIMESTAMP
        WHERE product_id = ?
        """,
        (
            product_name,
            category,
            sub_category,
            store_id,
            unit_price,
            unit_price,
            max(0, available_stock),
            max(1, reorder_level),
            max(1, lead_time_days),
            product_id,
        ),
    )
    db.commit()
    flash(f"Updated product {product_id}.", "success")
    return redirect(request.referrer or url_for("inventory"))


@app.route("/inventory/restock/<product_id>", methods=["POST"])
@login_required
def restock_product(product_id):
    db = get_db()
    qty_add = int(request.form.get("quantity_add", 0) or 0)
    if qty_add <= 0:
        flash("Restock quantity must be greater than zero.", "danger")
        return redirect(request.referrer or url_for("inventory"))

    prod = db.execute("SELECT * FROM products WHERE product_id = ?", (product_id,)).fetchone()
    if not prod:
        flash("Product not found.", "danger")
        return redirect(url_for("inventory"))

    prev_stock = int(prod["available_stock"])
    new_stock = prev_stock + qty_add
    db.execute(
        "UPDATE products SET available_stock = ?, updated_at = CURRENT_TIMESTAMP WHERE product_id = ?",
        (new_stock, product_id),
    )
    db.execute(
        """
        INSERT INTO reorder_log (product_id, product_name, quantity_added, previous_stock, new_stock, restocked_by)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (product_id, prod["product_name"], qty_add, prev_stock, new_stock, session.get("username", "user")),
    )
    db.commit()
    flash(f"Restocked {qty_add} units of {product_id} (Stock: {prev_stock} → {new_stock}).", "success")
    return redirect(request.referrer or url_for("inventory"))


@app.route("/inventory/delete/<product_id>", methods=["POST"])
@login_required
def delete_product(product_id):
    db = get_db()
    db.execute("DELETE FROM products WHERE product_id = ?", (product_id,))
    db.commit()
    flash(f"Deleted product {product_id} from inventory.", "info")
    return redirect(url_for("inventory"))


# ---------------------------------------------------------------------------
# Sales Management Routes (Record Daily Sales + Stock Deduction + Reports)
# ---------------------------------------------------------------------------
@app.route("/sales")
@login_required
def sales():
    db = get_db()
    search = request.args.get("search", "").strip()
    category = request.args.get("category", "").strip()
    entry_type = request.args.get("type", "").strip()
    page = max(1, int(request.args.get("page", 1)))
    per_page = 25

    where = "WHERE 1=1"
    params = []
    if search:
        where += " AND (order_id LIKE ? OR product_id LIKE ? OR product_name LIKE ?)"
        like = f"%{search}%"
        params.extend([like, like, like])
    if category:
        where += " AND category = ?"
        params.append(category)
    if entry_type == "live":
        where += " AND is_live_entry = 1"
    elif entry_type == "historical":
        where += " AND is_live_entry = 0"

    total = db.execute(f"SELECT COUNT(*) FROM sales {where}", params).fetchone()[0]
    total_pages = max(1, math.ceil(total / per_page))
    page = min(page, total_pages)
    offset = (page - 1) * per_page

    sales_rows = db.execute(
        f"""
        SELECT * FROM sales {where}
        ORDER BY is_live_entry DESC, sale_date DESC, id DESC
        LIMIT ? OFFSET ?
        """,
        params + [per_page, offset],
    ).fetchall()

    kpi = db.execute(
        """
        SELECT COUNT(*) AS total_orders,
               COALESCE(SUM(units_sold), 0) AS total_units,
               COALESCE(SUM(revenue), 0) AS total_revenue,
               COALESCE(SUM(CASE WHEN is_live_entry = 1 THEN 1 ELSE 0 END), 0) AS live_entries
        FROM sales
        """
    ).fetchone()

    products_dropdown = db.execute(
        """
        SELECT product_id, product_name, category, sub_category, store_id,
               avg_selling_price, unit_price, available_stock
        FROM products
        ORDER BY available_stock > 0 DESC, historical_units_sold DESC
        LIMIT 300
        """
    ).fetchall()

    categories = [r[0] for r in db.execute("SELECT DISTINCT category FROM sales ORDER BY category").fetchall()]

    return render_template(
        "sales.html",
        sales_rows=sales_rows,
        kpi=kpi,
        products_dropdown=products_dropdown,
        categories=categories,
        search=search,
        category=category,
        entry_type=entry_type,
        page=page,
        total_pages=total_pages,
        total=total,
        today_date=datetime.now().strftime("%Y-%m-%d"),
    )


@app.route("/sales/record", methods=["POST"])
@login_required
def record_sale():
    db = get_db()
    product_id = request.form.get("product_id", "").strip()
    sale_date = request.form.get("sale_date", datetime.now().strftime("%Y-%m-%d")).strip()
    units_sold = int(request.form.get("units_sold", 0) or 0)
    discount_pct = float(request.form.get("discount", 0) or 0)
    store_id = request.form.get("store_id", "ST-EAST").strip()
    segment = request.form.get("segment", "Consumer").strip()

    if units_sold <= 0:
        flash("Units sold must be at least 1.", "danger")
        return redirect(url_for("sales"))

    prod = db.execute("SELECT * FROM products WHERE product_id = ?", (product_id,)).fetchone()
    if not prod:
        flash("Selected product does not exist.", "danger")
        return redirect(url_for("sales"))

    available = int(prod["available_stock"])
    if units_sold > available:
        flash(
            f"Insufficient stock for {product_id}! Available: {available} units, Requested: {units_sold}.",
            "danger",
        )
        return redirect(url_for("sales"))

    discount = min(max(discount_pct / 100.0, 0.0), 0.80)
    base_price = float(prod["unit_price"] or prod["avg_selling_price"] or 10.0)
    effective_unit_price = round(base_price * (1.0 - discount), 2)
    revenue = round(effective_unit_price * units_sold, 2)
    est_profit = round(revenue * (0.22 - discount * 0.5), 2)
    region_map = {"ST-EAST": "East", "ST-WEST": "West", "ST-CENT": "Central", "ST-SOUTH": "South"}
    region = region_map.get(store_id, "East")
    order_id = f"LIVE-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    db.execute(
        """
        INSERT INTO sales (
            order_id, sale_date, store_id, region, product_id, product_name,
            category, sub_category, units_sold, unit_price, discount,
            revenue, profit, segment, is_live_entry
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
        """,
        (
            order_id,
            sale_date,
            store_id,
            region,
            product_id,
            prod["product_name"],
            prod["category"],
            prod["sub_category"],
            units_sold,
            effective_unit_price,
            round(discount, 4),
            revenue,
            est_profit,
            segment,
        ),
    )

    new_stock = available - units_sold
    db.execute(
        """
        UPDATE products
        SET available_stock = ?,
            historical_units_sold = historical_units_sold + ?,
            historical_revenue = historical_revenue + ?,
            updated_at = CURRENT_TIMESTAMP
        WHERE product_id = ?
        """,
        (new_stock, units_sold, revenue, product_id),
    )
    db.commit()

    if new_stock == 0:
        flash(f"Sale recorded (${revenue:,.2f}). WARNING: {product_id} is now OUT OF STOCK!", "warning")
    elif new_stock <= int(prod["reorder_level"]):
        flash(
            f"Sale recorded (${revenue:,.2f}). LOW STOCK ALERT: {product_id} has only {new_stock} units left!",
            "warning",
        )
    else:
        flash(f"Sale recorded! Order {order_id}: {units_sold} × {product_id} = ${revenue:,.2f} (Stock left: {new_stock}).", "success")

    return redirect(url_for("sales"))


# ---------------------------------------------------------------------------
# AI Sales Prediction Routes (7-day & 30-day + Product-wise + Live Model API)
# ---------------------------------------------------------------------------
@app.route("/prediction")
@login_required
def prediction():
    db = get_db()
    bundle = load_ml_bundle()
    horizon = int(request.args.get("horizon", 30))
    if horizon not in (7, 30):
        horizon = 30
    search = request.args.get("search", "").strip()
    category = request.args.get("category", "").strip()
    risk_filter = request.args.get("risk", "").strip()
    selected_pid = request.args.get("product_id", "").strip()

    fc7 = compute_horizon_forecasts(7)
    fc30 = compute_horizon_forecasts(30)
    active_fc = fc7 if horizon == 7 else fc30

    prod_forecasts = compute_product_forecasts(db, search=search, category=category, risk_filter=risk_filter)
    at_risk_count = sum(1 for r in prod_forecasts if r["risk_status"] in ("Out of Stock", "Low Stock"))
    monitor_count = sum(1 for r in prod_forecasts if r["risk_status"] == "Monitor")
    total_reorder_units = sum(r["suggested_reorder"] for r in prod_forecasts)

    # Single product detail forecast curve
    selected_product = None
    selected_curve = []
    if selected_pid:
        selected_product = next((r for r in compute_product_forecasts(db) if r["product_id"] == selected_pid), None)
        if selected_product and bundle:
            sc = selected_product["sub_category"]
            share_info = bundle["product_shares"].get(selected_pid)
            share = float(share_info["share"]) if share_info else 0.05
            dow_weights = bundle["dow_weights"]
            weekly_fc = pd.DataFrame(bundle["future_weekly_forecast"])
            sub_fc = weekly_fc[weekly_fc["sub_category"] == sc].reset_index(drop=True)
            rem_stock = selected_product["available_stock"]
            for w_idx, row in sub_fc.iterrows():
                ws = pd.to_datetime(row["period"])
                for d_off in range(7):
                    if w_idx * 7 + d_off >= horizon:
                        break
                    cd = ws + timedelta(days=d_off)
                    w = dow_weights.get(row["category"], [1 / 7] * 7)[cd.dayofweek]
                    du = round(max(0.01, float(row["predicted_units"]) * w * share), 2)
                    rem_stock = max(0.0, rem_stock - du)
                    selected_curve.append({
                        "date": cd.strftime("%b %d"),
                        "demand": du,
                        "projected_stock": round(rem_stock, 1),
                    })

    categories = [r[0] for r in db.execute("SELECT DISTINCT category FROM products ORDER BY category").fetchall()]
    sub_categories = sorted(bundle["sub_cat_map"].keys()) if bundle else []

    return render_template(
        "prediction.html",
        horizon=horizon,
        fc7=fc7,
        fc30=fc30,
        active_fc=active_fc,
        prod_forecasts=prod_forecasts[:80],
        total_prod_matches=len(prod_forecasts),
        at_risk_count=at_risk_count,
        monitor_count=monitor_count,
        total_reorder_units=total_reorder_units,
        categories=categories,
        sub_categories=sub_categories,
        search=search,
        category=category,
        risk_filter=risk_filter,
        selected_product=selected_product,
        selected_curve=selected_curve,
        all_models_metrics=bundle["all_models_metrics"] if bundle else [],
        best_model_name=bundle["best_model_name"] if bundle else "",
        actual_vs_pred=bundle["weekly_actual_vs_pred"] if bundle else [],
        cutoff_date=bundle["cutoff_date"] if bundle else "",
    )


@app.route("/api/predict/custom", methods=["POST"])
@login_required
def api_predict_custom():
    """Live interactive ML inference endpoint using the saved best_model.pkl."""
    bundle = load_ml_bundle()
    if not bundle:
        return jsonify({"error": "Trained model not found. Run train_model.py first."}), 500

    data = request.get_json(force=True) or {}
    sub_cat = data.get("sub_category", "Binders")
    target_date_str = data.get("target_date", datetime.now().strftime("%Y-%m-%d"))
    price = float(data.get("unit_price", 50.0) or 50.0)
    discount_pct = float(data.get("discount", 10.0) or 0.0)
    lag_1 = float(data.get("lag_1", 15.0) or 0.0)
    lag_4 = float(data.get("lag_4", lag_1) or 0.0)

    target_date = pd.to_datetime(target_date_str)
    cat = bundle["sub_cat_map"].get(sub_cat, "Office Supplies")
    sub_mean = bundle["sub_train_mean"].get(sub_cat, 10.0)
    woy = int(target_date.isocalendar().week)
    month = int(target_date.month)
    quarter = int(target_date.quarter)

    feat_row = {
        "category_code": bundle["cat_to_code"][cat],
        "sub_category_code": bundle["sub_to_code"][sub_cat],
        "sub_cat_baseline": sub_mean,
        "day": target_date.day,
        "month": month,
        "quarter": quarter,
        "week_of_year": woy,
        "year": target_date.year,
        "is_q4_peak": 1 if quarter == 4 else 0,
        "sin_month": np.sin(2 * np.pi * month / 12.0),
        "cos_month": np.cos(2 * np.pi * month / 12.0),
        "sin_woy": np.sin(2 * np.pi * woy / 52.0),
        "cos_woy": np.cos(2 * np.pi * woy / 52.0),
        "lag_products": max(2.0, round(lag_1 * 0.45)),
        "lag_price": price,
        "lag_discount": min(max(discount_pct / 100.0, 0.0), 0.8),
        "lag_1": lag_1,
        "lag_2": (lag_1 + lag_4) / 2.0,
        "lag_4": lag_4,
        "lag_8": lag_4,
        "lag_52": sub_mean,
        "rolling_mean_4": (lag_1 + lag_4) / 2.0,
        "rolling_mean_12": (lag_1 + lag_4 + sub_mean) / 3.0,
        "rolling_std_4": abs(lag_1 - lag_4) * 0.5,
    }
    X = pd.DataFrame([feat_row])[bundle["feature_cols"]]
    pred_weekly = float(np.clip(bundle["best_model"].predict(X)[0], 0.5, None))
    pred_daily = pred_weekly / 7.0
    pred_monthly = pred_weekly * (30.0 / 7.0)

    return jsonify({
        "model": bundle["best_model_name"],
        "category": cat,
        "sub_category": sub_cat,
        "target_date": target_date.strftime("%Y-%m-%d"),
        "predicted_weekly_units": round(pred_weekly, 1),
        "predicted_7d_revenue": round(pred_weekly * price * (1 - discount_pct / 100.0), 2),
        "predicted_daily_avg": round(pred_daily, 2),
        "predicted_30d_units": round(pred_monthly, 1),
        "predicted_30d_revenue": round(pred_monthly * price * (1 - discount_pct / 100.0), 2),
    })


# ---------------------------------------------------------------------------
# Analytics & Reports Routes + CSV Exports
# ---------------------------------------------------------------------------
@app.route("/reports")
@login_required
def reports():
    db = get_db()
    bundle = load_ml_bundle()

    metrics_file = BASE_DIR / "models" / "model_metrics.json"
    metrics_json = {}
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics_json = json.load(f)

    reorder_logs = db.execute(
        "SELECT * FROM reorder_log ORDER BY restocked_at DESC LIMIT 15"
    ).fetchall()

    region_stats = db.execute(
        """
        SELECT store_id, region, COUNT(*) AS orders, SUM(units_sold) AS units,
               ROUND(SUM(revenue), 2) AS revenue, ROUND(SUM(profit), 2) AS profit
        FROM sales
        GROUP BY store_id, region
        ORDER BY revenue DESC
        """
    ).fetchall()

    return render_template(
        "reports.html",
        metrics_json=metrics_json,
        all_models_metrics=bundle["all_models_metrics"] if bundle else [],
        category_accuracy=bundle["category_accuracy"] if bundle else [],
        best_model_name=bundle["best_model_name"] if bundle else "",
        reorder_logs=reorder_logs,
        region_stats=region_stats,
    )


@app.route("/export/sales")
@login_required
def export_sales():
    db = get_db()
    rows = db.execute(
        """
        SELECT order_id, sale_date, store_id, region, product_id, product_name,
               category, sub_category, units_sold, unit_price, discount, revenue, profit, segment
        FROM sales ORDER BY sale_date DESC
        """
    ).fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Order ID", "Date", "Store ID", "Region", "Product ID", "Product Name",
                     "Category", "Sub-Category", "Units Sold", "Unit Price", "Discount", "Revenue", "Profit", "Segment"])
    for r in rows:
        writer.writerow(list(r))
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sales_report.csv"},
    )


@app.route("/export/inventory")
@login_required
def export_inventory():
    db = get_db()
    prod_forecasts = compute_product_forecasts(db)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Product ID", "Product Name", "Category", "Sub-Category", "Store ID",
        "Unit Price", "Available Stock", "Reorder Level", "Predicted 7D Demand",
        "Predicted 30D Demand", "Est 30D Revenue", "Days Until Stockout",
        "Suggested Reorder Qty", "Risk Status",
    ])
    for r in prod_forecasts:
        writer.writerow([
            r["product_id"], r["product_name"], r["category"], r["sub_category"], r["store_id"],
            r["unit_price"], r["available_stock"], r["reorder_level"], r["pred_7d"],
            r["pred_30d"], r["est_30d_revenue"], r["days_until_stockout"],
            r["suggested_reorder"], r["risk_status"],
        ])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=smart_inventory_reorder_report.csv"},
    )


@app.route("/export/forecast")
@login_required
def export_forecast():
    bundle = load_ml_bundle()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Week Start", "Category", "Sub-Category", "Predicted Units", "Avg Unit Price", "Predicted Revenue"])
    if bundle:
        for row in bundle["future_weekly_forecast"]:
            writer.writerow([
                row["period"], row["category"], row["sub_category"],
                row["predicted_units"], row["avg_unit_price"], row["predicted_revenue"],
            ])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=ai_sales_forecast.csv"},
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
with app.app_context():
    init_db_and_seed()
    load_ml_bundle()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
