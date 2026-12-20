# AI Powered Smart Inventory & Sales Prediction System

A full-stack, data-driven web application built with **Python Flask**, **SQLite**, **Bootstrap 5**, **Chart.js**, **Matplotlib/Seaborn**, and **Scikit-Learn** that monitors retail inventory in real time, records daily sales with automatic stock deduction, predicts future demand using time-based validated machine learning models, and generates automated low-stock & reorder recommendations.

---

## 1. Key Features

- **User Authentication:** Registration, login, logout, session management, and secure salted password hashing via `Werkzeug`.
- **Inventory Management (Full CRUD):** Add, update, delete, search, filter (by category/stock status), paginate, and restock 1,862+ products with live audit logging (`reorder_log`).
- **Sales Management:** Record daily sales with stock-availability validation, automatic revenue/profit calculation, atomic inventory deduction, low-stock warning triggers, history filtering, and CSV exports.
- **AI Sales Prediction:**
  - Trained & compared **Linear Regression**, **Decision Tree Regressor**, and **Random Forest Regressor**.
  - Strict **chronological (time-based) 80/20 split** to prevent future data leakage.
  - Predicts demand for the **Next 7 Days** and **Next 30 Days**.
  - Product-wise demand forecasts, single-product demand vs. projected remaining stock curves, Actual vs. Predicted charts, and a **Live AI Demand Simulator**.
- **Smart Inventory Alerts:** Automatically detects out-of-stock and low-stock SKUs, estimates days until stockout, and computes AI-suggested reorder quantities based on predicted 30-day demand + lead-time safety stock.
- **Analytics & Reports Dashboard:** Interactive **Chart.js** charts, 6 high-resolution **Matplotlib & Seaborn** EDA/ML plots, regional store hub metrics, and one-click CSV report downloads.

---

## 2. Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | HTML5, CSS3, JavaScript (ES6), Bootstrap 5.3, Bootstrap Icons, Chart.js 4.4 |
| **Backend** | Python 3.x, Flask 3.x, Werkzeug |
| **Database** | SQLite (`database.db`) |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn (`LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`), Joblib |
| **Visualization** | Matplotlib, Seaborn, Chart.js |
| **IDE** | Visual Studio Code |

---

## 3. Dataset Source & Field Transparency

- **Real Sales Dataset:** **Tableau Sample Superstore** (public CSV mirror)
- **Source Link:** `https://raw.githubusercontent.com/leonism/sample-superstore/master/data/superstore.csv`
- **Raw File:** `dataset/superstore_raw.csv` (10,800 rows)
- **Cleaned Sales File:** `dataset/retail_sales.csv` (**9,994 valid retail order records**, **2015-01-03 to 2018-12-30**, **1,862 unique products**, **37,873 units sold**, **\$2,297,200.65 total revenue**).
  - Removed 806 appended non-order metadata rows (`People`/`Returns` sheets with null `Order Date`/sales/product fields).
  - Imputed 11 missing Burlington, Vermont postal codes (`05401`).
  - Standardized canonical product names for 32 Product IDs that had multiple name variants.

### Honest Field Provenance Table

| Required Field | Source Status | Exact Source / Derivation |
|---|---|---|
| `Product ID` | **Original Real Data** | From Sample Superstore CSV |
| `Product Name` | **Original Real Data** | From Sample Superstore CSV |
| `Date` | **Original Real Data** | `Order Date` column |
| `Category` / `Sub-Category` | **Original Real Data** | 3 Categories, 17 Sub-Categories |
| `Units Sold` | **Original Real Data** | `Quantity` column |
| `Revenue` | **Original Real Data** | `Sales` column |
| `Unit Price` | **Derived from Real Data** | Computed as `Sales / Quantity` (and `List Price = Sales / (Quantity * (1 - Discount))`) |
| `Store ID` | **Mapped from Real Data** | Deterministic hub codes mapped from `Region`: `ST-EAST`, `ST-WEST`, `ST-CENT`, `ST-SOUTH` |
| `Available Stock` / `Reorder Level` | **Modeled Separately** | **NOT present in the original Superstore CSV.** Stored separately in `dataset/inventory_stock.csv` (seeded deterministically from each product's historical demand velocity to demonstrate stock tracking & alerts). |

---

## 4. Machine Learning Evaluation Report

### Validation Strategy
- **Granularity:** Weekly Sub-Category Demand Panel (17 sub-categories across 3 categories)
- **Feature Engineering (24 leak-free features):**
  - **Historical sales lags:** `lag_1`, `lag_2`, `lag_4`, `lag_8`, `lag_52`
  - **Rolling trends:** `rolling_mean_4`, `rolling_mean_12`, `rolling_std_4`
  - **Product & pricing context:** `category_code`, `sub_category_code`, `sub_cat_baseline` (computed strictly on train split), `lag_products`, `lag_price`, `lag_discount`
  - **Calendar & seasonality:** `day`, `month`, `quarter`, `week_of_year`, `year`, `is_q4_peak`, `sin_month`, `cos_month`, `sin_woy`, `cos_woy`
- **Split Method:** Strict **Chronological (Time-Based) 80/20 Split** (NO random shuffling)
  - **Training Set:** Weeks `<= 2018-05-14` (`2,125` samples)
  - **Hold-out Test Set:** Weeks `> 2018-05-14` (`544` samples)

### Model Comparison (Unseen Future Test Period)

| Model | MAE | MSE | RMSE | R² Score | Status |
|---|---:|---:|---:|---:|---|
| **Random Forest Regressor** | **7.91** | **127.42** | **11.29** | **0.6088** | **Selected Best Model** |
| Linear Regression | 8.56 | 142.48 | 11.94 | 0.5626 | Evaluated |
| Decision Tree Regressor | 8.82 | 155.67 | 12.48 | 0.5221 | Evaluated |

> Model artifacts saved via Joblib to `models/best_model.pkl` (and copied to `model.pkl`). Metrics exported to `models/model_metrics.json`.

### Visualizations

![ML Model Comparison](static/images/ml_model_comparison.png)
![Actual vs Predicted](static/images/ml_actual_vs_predicted.png)
![Monthly Revenue Trend](static/images/eda_monthly_revenue.png)
![Category Sales](static/images/eda_category_sales.png)
![Correlation Heatmap](static/images/eda_correlation_heatmap.png)
![Feature Importance](static/images/ml_feature_importance.png)

---

## 5. Project Folder Structure

```text
AI_Smart_Inventory/
│
├── app.py                   # Flask backend, auth, CRUD, sales, forecasting & CSV APIs
├── prepare_dataset.py       # Data cleaning + separate companion inventory CSV generator
├── train_model.py           # Feature engineering, ML training, evaluation & plot generator
├── model.pkl                # Saved best model bundle (Joblib)
├── database.db              # SQLite database (auto-initialized & seeded)
├── requirements.txt         # Python dependencies
│
├── dataset/
│   ├── superstore_raw.csv   # Original downloaded real CSV
│   ├── retail_sales.csv     # Cleaned real retail sales (9,994 orders)
│   └── inventory_stock.csv  # Separate companion modeled inventory stock table
│
├── models/
│   ├── best_model.pkl       # Primary Joblib model artifact
│   └── model_metrics.json   # Evaluation metrics JSON summary
│
├── templates/
│   ├── base.html            # Shared dark-blue / white / light-blue admin layout
│   ├── login.html           # Login page
│   ├── register.html        # Registration page
│   ├── dashboard.html       # Executive dashboard & 5 Chart.js charts
│   ├── inventory.html       # Inventory CRUD, search, filter & restock modals
│   ├── sales.html           # Daily sales recording & history
│   ├── prediction.html      # 7D/30D AI forecast, product-wise table & live simulator
│   └── reports.html         # Analytics, Matplotlib/Seaborn plots & audit logs
│
├── static/
│   ├── css/style.css        # Custom responsive theme
│   ├── js/script.js         # Sidebar, alerts & Chart.js helpers
│   └── images/              # Generated EDA/ML plots & application screenshots
│
└── README.md
```

---

## 6. Installation & How to Run in VS Code

### Prerequisites
- Python 3.10+ installed
- Visual Studio Code (recommended)

### Step-by-Step Setup

1. **Open the project folder in VS Code:**
   ```bash
   cd AI_Smart_Inventory
   code .
   ```

2. **Create and activate a virtual environment (optional but recommended):**
   ```powershell
   # Windows PowerShell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   ```bash
   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional — already pre-run) Re-prepare dataset & re-train ML models:**
   ```bash
   python prepare_dataset.py
   python train_model.py
   ```

5. **Run the Flask web application:**
   ```bash
   python app.py
   ```

6. **Open in your browser:**
   ```text
   http://127.0.0.1:5000
   ```

### Default Demo Login Credentials
- **Username:** `admin`
- **Password:** `admin123`

*(You can also register any new manager account on the `/register` page.)*

---

## 7. Application Screenshots

| Page | Preview |
|---|---|
| **Login Page** | ![Login](static/images/screenshot_login.png) |
| **Executive Dashboard** | ![Dashboard](static/images/screenshot_dashboard.png) |
| **Inventory Management** | ![Inventory](static/images/screenshot_inventory.png) |
| **Sales Management** | ![Sales](static/images/screenshot_sales.png) |
| **AI Sales Prediction** | ![Prediction](static/images/screenshot_prediction.png) |
| **Analytics & Reports** | ![Reports](static/images/screenshot_reports.png) |
