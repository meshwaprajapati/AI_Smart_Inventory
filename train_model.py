"""
AI/ML Training & Evaluation Pipeline
=====================================
Project: AI Powered Smart Inventory & Sales Prediction System

Models Trained & Compared (Strict Time-Based 80/20 Split):
  1. Linear Regression (with StandardScaler pipeline)
  2. Decision Tree Regressor
  3. Random Forest Regressor

Outputs:
  - models/best_model.pkl     (Joblib bundle with best model, encoders, forecasts, metadata)
  - model.pkl                 (Copy of best model bundle at project root)
  - models/model_metrics.json (Full evaluation metrics for all 3 models + test series)
  - static/images/*.png       (5 Matplotlib/Seaborn EDA & ML evaluation plots)
"""

from pathlib import Path
import json
import shutil
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "retail_sales.csv"
MODELS_DIR = BASE_DIR / "models"
IMG_DIR = BASE_DIR / "static" / "images"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

# Visual styling (dark navy + royal blue + light blue palette)
NAVY = "#0b1e3b"
BLUE = "#1d4ed8"
SKY = "#3b82f6"
LIGHT_BLUE = "#93c5fd"
TEAL = "#0ea5e9"
AMBER = "#d97706"
RED = "#dc2626"
GREEN = "#059669"

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#cbd5e1",
    "axes.titlecolor": NAVY,
    "axes.labelcolor": "#334155",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfdff",
})


def load_and_build_features(csv_path: Path):
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])

    # Aggregate daily transactions into Weekly Sub-Category panel
    df["Period"] = df["Date"].dt.to_period("W").dt.start_time
    all_weeks = pd.date_range(df["Period"].min(), df["Period"].max(), freq="W-MON")

    sub_cat_map = df.groupby("Sub-Category")["Category"].agg(lambda s: s.mode().iloc[0]).to_dict()
    sub_cats = sorted(df["Sub-Category"].unique())
    cats = sorted(df["Category"].unique())

    weekly = (
        df.groupby(["Period", "Sub-Category"])
        .agg(
            units_sold=("Units Sold", "sum"),
            revenue=("Revenue", "sum"),
            avg_price=("Unit Price", "mean"),
            avg_discount=("Discount", "mean"),
            unique_products=("Product ID", "nunique"),
        )
        .reset_index()
    )

    full_idx = pd.MultiIndex.from_product([all_weeks, sub_cats], names=["Period", "Sub-Category"])
    panel = weekly.set_index(["Period", "Sub-Category"]).reindex(full_idx).reset_index()
    panel["Category"] = panel["Sub-Category"].map(sub_cat_map)

    panel["units_sold"] = panel["units_sold"].fillna(0.0)
    panel["revenue"] = panel["revenue"].fillna(0.0)
    panel["unique_products"] = panel["unique_products"].fillna(0.0)
    panel["avg_price"] = panel.groupby("Sub-Category")["avg_price"].transform(lambda s: s.ffill().bfill())
    panel["avg_discount"] = panel.groupby("Sub-Category")["avg_discount"].transform(lambda s: s.ffill().bfill())

    panel = panel.sort_values(["Sub-Category", "Period"]).reset_index(drop=True)

    # Strict leak-free lagged & rolling features (using shift(1) or earlier!)
    g_units = panel.groupby("Sub-Category")["units_sold"]
    panel["lag_1"] = g_units.shift(1)
    panel["lag_2"] = g_units.shift(2)
    panel["lag_4"] = g_units.shift(4)
    panel["lag_8"] = g_units.shift(8)
    panel["lag_52"] = g_units.shift(52)
    panel["rolling_mean_4"] = g_units.transform(lambda s: s.shift(1).rolling(4).mean())
    panel["rolling_mean_12"] = g_units.transform(lambda s: s.shift(1).rolling(12).mean())
    panel["rolling_std_4"] = g_units.transform(lambda s: s.shift(1).rolling(4).std()).fillna(0.0)
    panel["lag_products"] = panel.groupby("Sub-Category")["unique_products"].shift(1)
    panel["lag_price"] = panel.groupby("Sub-Category")["avg_price"].shift(1)
    panel["lag_discount"] = panel.groupby("Sub-Category")["avg_discount"].shift(1)

    # Calendar / date features (day, month, quarter, week, cyclical seasonality)
    panel["day"] = panel["Period"].dt.day
    panel["month"] = panel["Period"].dt.month
    panel["quarter"] = panel["Period"].dt.quarter
    panel["week_of_year"] = panel["Period"].dt.isocalendar().week.astype(int)
    panel["year"] = panel["Period"].dt.year
    panel["is_q4_peak"] = (panel["quarter"] == 4).astype(int)
    panel["sin_month"] = np.sin(2 * np.pi * panel["month"] / 12.0)
    panel["cos_month"] = np.cos(2 * np.pi * panel["month"] / 12.0)
    panel["sin_woy"] = np.sin(2 * np.pi * panel["week_of_year"] / 52.0)
    panel["cos_woy"] = np.cos(2 * np.pi * panel["week_of_year"] / 52.0)

    cat_to_code = {c: i for i, c in enumerate(cats)}
    sub_to_code = {s: i for i, s in enumerate(sub_cats)}
    panel["category_code"] = panel["Category"].map(cat_to_code)
    panel["sub_category_code"] = panel["Sub-Category"].map(sub_to_code)

    # Drop rows without complete lag history (first 52 weeks)
    model_df = panel.dropna().sort_values(["Period", "Sub-Category"]).reset_index(drop=True)

    # Chronological 80/20 split by date (NO random shuffling)
    unique_periods = sorted(model_df["Period"].unique())
    split_idx = int(len(unique_periods) * 0.80)
    cutoff_date = unique_periods[split_idx - 1]

    train_df = model_df[model_df["Period"] <= cutoff_date].copy()
    test_df = model_df[model_df["Period"] > cutoff_date].copy()

    # Sub-Category target mean computed strictly from training split (no leakage!)
    sub_train_mean = train_df.groupby("Sub-Category")["units_sold"].mean().to_dict()
    global_mean = float(train_df["units_sold"].mean())
    train_df["sub_cat_baseline"] = train_df["Sub-Category"].map(sub_train_mean).fillna(global_mean)
    test_df["sub_cat_baseline"] = test_df["Sub-Category"].map(sub_train_mean).fillna(global_mean)

    # Day-of-week distribution per category (for converting weekly forecast -> daily curves)
    dow_counts = df.groupby(["Category", df["Date"].dt.dayofweek])["Units Sold"].sum().unstack(fill_value=1)
    dow_weights = {}
    for cat in cats:
        row = dow_counts.loc[cat].values.astype(float)
        dow_weights[cat] = (row / row.sum()).tolist()

    # Product share within sub-category (for product-level disaggregation)
    prod_agg = (
        df.groupby(["Product ID", "Product Name", "Category", "Sub-Category"])
        .agg(units=("Units Sold", "sum"), revenue=("Revenue", "sum"), price=("Unit Price", "mean"))
        .reset_index()
    )
    sub_totals = prod_agg.groupby("Sub-Category")["units"].transform("sum").clip(lower=1)
    prod_agg["share"] = prod_agg["units"] / sub_totals
    product_shares = prod_agg.set_index("Product ID")[
        ["Sub-Category", "Category", "share", "price", "units", "revenue"]
    ].to_dict(orient="index")

    return (
        df,
        panel,
        model_df,
        train_df,
        test_df,
        cutoff_date,
        sub_cat_map,
        cat_to_code,
        sub_to_code,
        sub_train_mean,
        dow_weights,
        product_shares,
    )


def generate_eda_plots(df: pd.DataFrame, model_df: pd.DataFrame, feature_cols: list[str]) -> None:
    # 1. Monthly Revenue & Units Sold Trend
    monthly = (
        df.set_index("Date")
        .resample("MS")
        .agg(revenue=("Revenue", "sum"), units=("Units Sold", "sum"))
        .reset_index()
    )
    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    ax1.fill_between(monthly["Date"], monthly["revenue"], color=LIGHT_BLUE, alpha=0.35)
    ax1.plot(monthly["Date"], monthly["revenue"], color=NAVY, linewidth=2.4, marker="o", markersize=4, label="Monthly Revenue ($)")
    ax1.set_title("Monthly Retail Revenue & Units Sold Trend (2015–2018)", fontsize=13, fontweight="bold", pad=12)
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Revenue (USD)", color=NAVY, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1000:,.0f}k"))

    ax2 = ax1.twinx()
    ax2.plot(monthly["Date"], monthly["units"], color=TEAL, linewidth=2.0, linestyle="--", label="Units Sold")
    ax2.set_ylabel("Units Sold", color=TEAL, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=TEAL)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "eda_monthly_revenue.png", dpi=150)
    plt.close(fig)

    # 2. Sub-Category Revenue & Units Sold
    sub_agg = (
        df.groupby(["Sub-Category", "Category"])
        .agg(revenue=("Revenue", "sum"), units=("Units Sold", "sum"))
        .reset_index()
        .sort_values("revenue", ascending=True)
    )
    cat_palette = {"Office Supplies": SKY, "Furniture": NAVY, "Technology": BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    sns.barplot(data=sub_agg, y="Sub-Category", x="revenue", hue="Category", dodge=False, palette=cat_palette, ax=axes[0])
    axes[0].set_title("Total Revenue by Sub-Category", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Total Revenue (USD)")
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1000:,.0f}k"))
    axes[0].legend(title="Category", loc="lower right", fontsize=8)

    sub_units = sub_agg.sort_values("units", ascending=True)
    sns.barplot(data=sub_units, y="Sub-Category", x="units", hue="Category", dodge=False, palette=cat_palette, ax=axes[1])
    axes[1].set_title("Total Units Sold by Sub-Category", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Total Units Sold")
    axes[1].legend_.remove()
    fig.tight_layout()
    fig.savefig(IMG_DIR / "eda_category_sales.png", dpi=150)
    plt.close(fig)

    # 3. Correlation Heatmap (Seaborn)
    corr_cols = [
        "units_sold", "lag_1", "lag_2", "lag_4", "lag_52",
        "rolling_mean_4", "rolling_mean_12", "lag_products",
        "lag_price", "lag_discount", "month", "quarter", "is_q4_peak",
    ]
    corr = model_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        linewidths=0.6,
        linecolor="#e2e8f0",
        cbar_kws={"shrink": 0.82},
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Feature Correlation Heatmap (Weekly Sub-Category Demand)", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)


def generate_ml_plots(
    results: list[dict],
    best_model_name: str,
    best_model,
    feature_cols: list[str],
    test_eval_df: pd.DataFrame,
) -> None:
    # 4. Model Comparison Bar Chart (MAE, RMSE, R²)
    names = [r["name"] for r in results]
    maes = [r["mae"] for r in results]
    rmses = [r["rmse"] for r in results]
    r2s = [r["r2"] for r in results]
    colors = [NAVY if n == best_model_name else LIGHT_BLUE for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, vals, title, fmt in [
        (axes[0], maes, "MAE (Lower is Better)", "{:.2f}"),
        (axes[1], rmses, "RMSE (Lower is Better)", "{:.2f}"),
        (axes[2], r2s, "R² Score (Higher is Better)", "{:.4f}"),
    ]:
        bars = ax.bar(names, vals, color=colors, width=0.55, edgecolor=NAVY, linewidth=0.8)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.tick_params(axis="x", rotation=12, labelsize=9)
        ax.set_ylim(0, max(vals) * 1.24 if max(vals) > 0 else 1)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.03, fmt.format(v),
                    ha="center", va="bottom", fontweight="bold", fontsize=9, color=NAVY)
    fig.suptitle(f"ML Model Performance Comparison (Time-Based Test Set) — Best: {best_model_name}",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "ml_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Actual vs Predicted Weekly Total + Scatter
    weekly_cmp = (
        test_eval_df.groupby("Period")
        .agg(actual=("actual", "sum"), predicted=("predicted", "sum"))
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.55, 1]})
    axes[0].plot(weekly_cmp["Period"], weekly_cmp["actual"], color=NAVY, linewidth=2.2, marker="o", markersize=4, label="Actual Weekly Units")
    axes[0].plot(weekly_cmp["Period"], weekly_cmp["predicted"], color=BLUE, linewidth=2.0, linestyle="--", marker="s", markersize=3.5, label=f"Predicted ({best_model_name})")
    axes[0].fill_between(weekly_cmp["Period"], weekly_cmp["actual"], weekly_cmp["predicted"], color=LIGHT_BLUE, alpha=0.25)
    axes[0].set_title("Actual vs Predicted Total Weekly Demand (Test Period)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Week Start Date")
    axes[0].set_ylabel("Units Sold")
    axes[0].legend(frameon=True)
    axes[0].tick_params(axis="x", rotation=20)

    # Scatter plot of sub-category level predictions
    axes[1].scatter(test_eval_df["actual"], test_eval_df["predicted"], alpha=0.45, color=BLUE, edgecolors=NAVY, linewidths=0.3, s=28)
    max_val = max(test_eval_df["actual"].max(), test_eval_df["predicted"].max())
    axes[1].plot([0, max_val], [0, max_val], color=RED, linestyle="--", linewidth=1.6, label="Ideal Fit (y = x)")
    axes[1].set_title("Sub-Category Actual vs Predicted", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Actual Units Sold")
    axes[1].set_ylabel("Predicted Units Sold")
    axes[1].legend(frameon=True)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "ml_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 6. Feature Importance (if tree-based) or standardized coefficients
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        title = f"Top Feature Importances ({best_model_name})"
    else:
        lr = best_model.named_steps["model"]
        importances = np.abs(lr.coef_)
        title = f"Standardized Feature Influence ({best_model_name})"
    fi_df = pd.DataFrame({"feature": feature_cols, "importance": importances}).sort_values("importance", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.barh(fi_df["feature"], fi_df["importance"], color=BLUE, edgecolor=NAVY, linewidth=0.5)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Relative Importance")
    fig.tight_layout()
    fig.savefig(IMG_DIR / "ml_feature_importance.png", dpi=150)
    plt.close(fig)


def forecast_future_weeks(
    model,
    panel: pd.DataFrame,
    feature_cols: list[str],
    sub_cat_map: dict,
    cat_to_code: dict,
    sub_to_code: dict,
    sub_train_mean: dict,
    n_weeks: int = 6,
) -> pd.DataFrame:
    """Recursively forecast future weeks for every Sub-Category with zero leakage."""
    global_mean = float(np.mean(list(sub_train_mean.values())))
    last_date = panel["Period"].max()
    sub_cats = sorted(sub_cat_map.keys())

    # Maintain rolling history dictionary per Sub-Category
    history = {}
    meta = {}
    for sc in sub_cats:
        sub_df = panel[panel["Sub-Category"] == sc].sort_values("Period")
        history[sc] = sub_df["units_sold"].tolist()
        meta[sc] = {
            "avg_price": float(sub_df["avg_price"].tail(8).mean()),
            "avg_discount": float(sub_df["avg_discount"].tail(8).mean()),
            "unique_products": float(sub_df["unique_products"].tail(8).mean()),
        }

    rows = []
    for w in range(1, n_weeks + 1):
        target_date = last_date + pd.Timedelta(weeks=w)
        woy = int(target_date.isocalendar().week)
        month = int(target_date.month)
        quarter = int(target_date.quarter)

        batch = []
        for sc in sub_cats:
            hist = history[sc]
            cat = sub_cat_map[sc]
            lag_1 = hist[-1]
            lag_2 = hist[-2]
            lag_4 = hist[-4]
            lag_8 = hist[-8]
            lag_52 = hist[-52] if len(hist) >= 52 else float(np.mean(hist[-12:]))
            r4 = float(np.mean(hist[-4:]))
            r12 = float(np.mean(hist[-12:]))
            rstd4 = float(np.std(hist[-4:], ddof=1)) if len(hist) >= 4 else 0.0

            feat_row = {
                "category_code": cat_to_code[cat],
                "sub_category_code": sub_to_code[sc],
                "sub_cat_baseline": sub_train_mean.get(sc, global_mean),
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
                "lag_products": meta[sc]["unique_products"],
                "lag_price": meta[sc]["avg_price"],
                "lag_discount": meta[sc]["avg_discount"],
                "lag_1": lag_1,
                "lag_2": lag_2,
                "lag_4": lag_4,
                "lag_8": lag_8,
                "lag_52": lag_52,
                "rolling_mean_4": r4,
                "rolling_mean_12": r12,
                "rolling_std_4": rstd4,
            }
            batch.append((sc, cat, feat_row))

        X_future = pd.DataFrame([b[2] for b in batch])[feature_cols]
        preds = np.clip(model.predict(X_future), 0.5, None)

        for (sc, cat, _), pred_val in zip(batch, preds):
            pred_val = float(round(pred_val, 2))
            history[sc].append(pred_val)
            rows.append({
                "period": target_date.strftime("%Y-%m-%d"),
                "category": cat,
                "sub_category": sc,
                "predicted_units": pred_val,
                "avg_unit_price": round(meta[sc]["avg_price"], 2),
                "predicted_revenue": round(pred_val * meta[sc]["avg_price"], 2),
            })

    return pd.DataFrame(rows)


def main() -> None:
    print("=" * 68)
    print("AI POWERED SMART INVENTORY — ML TRAINING & EVALUATION PIPELINE")
    print("=" * 68)

    (
        df,
        panel,
        model_df,
        train_df,
        test_df,
        cutoff_date,
        sub_cat_map,
        cat_to_code,
        sub_to_code,
        sub_train_mean,
        dow_weights,
        product_shares,
    ) = load_and_build_features(DATA_PATH)

    feature_cols = [
        "category_code",
        "sub_category_code",
        "sub_cat_baseline",
        "day",
        "month",
        "quarter",
        "week_of_year",
        "year",
        "is_q4_peak",
        "sin_month",
        "cos_month",
        "sin_woy",
        "cos_woy",
        "lag_products",
        "lag_price",
        "lag_discount",
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_8",
        "lag_52",
        "rolling_mean_4",
        "rolling_mean_12",
        "rolling_std_4",
    ]
    target_col = "units_sold"

    print(f"Dataset shape (cleaned orders): {df.shape}")
    print(f"Weekly Sub-Category modeling rows (after lag creation): {len(model_df)}")
    print(f"Time-based split cutoff: Train <= {cutoff_date.strftime('%Y-%m-%d')} | Test > {cutoff_date.strftime('%Y-%m-%d')}")
    print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}")
    print(f"Features used ({len(feature_cols)}): {feature_cols}\n")

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=6, min_samples_leaf=8, random_state=42
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=250, max_depth=10, min_samples_leaf=4, random_state=42, n_jobs=-1
        ),
    }

    results = []
    trained_models = {}
    predictions_map = {}

    print("-" * 68)
    print(f"{'Model':<26} {'MAE':>8} {'MSE':>10} {'RMSE':>8} {'R² Score':>10}")
    print("-" * 68)

    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        preds = np.clip(mdl.predict(X_test), 0, None)
        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, preds))

        results.append({
            "name": name,
            "mae": round(mae, 4),
            "mse": round(mse, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
        })
        trained_models[name] = mdl
        predictions_map[name] = preds
        print(f"{name:<26} {mae:>8.2f} {mse:>10.2f} {rmse:>8.2f} {r2:>10.4f}")

    print("-" * 68)

    # Select best model strictly by highest R² (tie-broken by lowest RMSE)
    best_result = sorted(results, key=lambda r: (-r["r2"], r["rmse"]))[0]
    best_name = best_result["name"]
    best_model = trained_models[best_name]
    print(f"\nBEST MODEL SELECTED: {best_name} (R² = {best_result['r2']:.4f}, RMSE = {best_result['rmse']:.2f}, MAE = {best_result['mae']:.2f})")

    # Build Actual vs Predicted evaluation DataFrame for charts & web UI
    test_eval_df = test_df[["Period", "Category", "Sub-Category", "units_sold", "avg_price"]].copy()
    test_eval_df = test_eval_df.rename(columns={"units_sold": "actual"})
    test_eval_df["predicted"] = np.round(predictions_map[best_name], 2)

    weekly_actual_vs_pred = (
        test_eval_df.groupby("Period")
        .agg(actual=("actual", "sum"), predicted=("predicted", "sum"))
        .reset_index()
    )
    weekly_actual_vs_pred["period"] = weekly_actual_vs_pred["Period"].dt.strftime("%Y-%m-%d")
    weekly_actual_vs_pred_list = [
        {
            "period": row["period"],
            "actual": round(float(row["actual"]), 1),
            "predicted": round(float(row["predicted"]), 1),
        }
        for _, row in weekly_actual_vs_pred.iterrows()
    ]

    # Category-wise test accuracy summary
    cat_accuracy = []
    for cat in sorted(test_eval_df["Category"].unique()):
        cdf = test_eval_df[test_eval_df["Category"] == cat]
        cat_accuracy.append({
            "category": cat,
            "mae": round(float(mean_absolute_error(cdf["actual"], cdf["predicted"])), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(cdf["actual"], cdf["predicted"]))), 2),
            "r2": round(float(r2_score(cdf["actual"], cdf["predicted"])), 4),
        })

    # Forecast next 6 weeks (covers 7-day and 30-day horizons cleanly!)
    future_weekly_df = forecast_future_weeks(
        best_model, panel, feature_cols, sub_cat_map, cat_to_code, sub_to_code, sub_train_mean, n_weeks=6
    )

    # Generate Matplotlib / Seaborn plots
    print("\nGenerating Matplotlib & Seaborn EDA and ML evaluation plots...")
    generate_eda_plots(df, model_df, feature_cols)
    generate_ml_plots(results, best_name, best_model, feature_cols, test_eval_df)
    print(f"Saved 6 plots to {IMG_DIR}")

    # Save complete Joblib model bundle
    artifact = {
        "best_model_name": best_name,
        "best_model": best_model,
        "all_models_metrics": results,
        "best_metrics": best_result,
        "feature_cols": feature_cols,
        "sub_cat_map": sub_cat_map,
        "cat_to_code": cat_to_code,
        "sub_to_code": sub_to_code,
        "sub_train_mean": sub_train_mean,
        "dow_weights": dow_weights,
        "product_shares": product_shares,
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "last_data_date": panel["Period"].max().strftime("%Y-%m-%d"),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "weekly_actual_vs_pred": weekly_actual_vs_pred_list,
        "category_accuracy": cat_accuracy,
        "future_weekly_forecast": future_weekly_df.to_dict(orient="records"),
    }

    best_model_path = MODELS_DIR / "best_model.pkl"
    root_model_path = BASE_DIR / "model.pkl"
    joblib.dump(artifact, best_model_path)
    shutil.copy2(best_model_path, root_model_path)
    print(f"Saved model bundle -> {best_model_path}")
    print(f"Copied model bundle -> {root_model_path}")

    # Save JSON metrics summary for easy inspection & reporting
    metrics_json = {
        "dataset": {
            "source": "Tableau Sample Superstore (https://raw.githubusercontent.com/leonism/sample-superstore/master/data/superstore.csv)",
            "cleaned_orders": int(len(df)),
            "unique_products": int(df["Product ID"].nunique()),
            "date_min": df["Date"].min().strftime("%Y-%m-%d"),
            "date_max": df["Date"].max().strftime("%Y-%m-%d"),
            "total_units": int(df["Units Sold"].sum()),
            "total_revenue": round(float(df["Revenue"].sum()), 2),
        },
        "validation": {
            "method": "Chronological (Time-Based) 80/20 Split",
            "granularity": "Weekly Sub-Category Demand (17 Sub-Categories)",
            "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
            "train_samples": int(len(train_df)),
            "test_samples": int(len(test_df)),
            "num_features": len(feature_cols),
        },
        "best_model": best_name,
        "model_comparison": results,
        "category_accuracy": cat_accuracy,
    }
    metrics_path = MODELS_DIR / "model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2)
    print(f"Saved metrics report -> {metrics_path}")
    print("\nTraining pipeline completed successfully!")


if __name__ == "__main__":
    main()
