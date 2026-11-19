# ChurnVision AI - Enterprise Customer Churn Prediction Engine

A professional, full-stack Machine Learning web application built with **Django**, **TailwindCSS**, **HTML5**, **JavaScript**, and **XGBoost**.

## 🌟 Key Features

1. **Excel & CSV Batch Prediction Engine**:
   - Drag-and-drop batch upload for customer files (`.xlsx`, `.xls`, `.csv`).
   - Automatically handles missing values and aligns features with the trained XGBoost model.
   - Preserves original customer identifiers (`customerID`) and billing information.

2. **Multi-Tab Excel Export Center**:
   - One-click export of an executive-grade Excel report (`Customer_Churn_Predictions_Report.xlsx`).
   - **Sheet 1**: Actionable list of customers predicted to churn, ordered by risk score descending.
   - **Sheet 2**: Full dataset with churn probabilities, risk levels, and predicted flags.
   - **Sheet 3**: Executive KPI Summary with revenue at risk metrics.
   - Beautiful openpyxl formatting: color-coded risk badges, currency formatting, and auto-sized columns.

3. **Executive Analytics Dashboard**:
   - **Executive KPI Cards**: Total Evaluated, Predicted Churn, Retention Safe, Monthly Revenue At Risk ($), High-Risk Tier.
   - **Interactive Visualizations (Chart.js)**:
     - Churn vs. Loyal distribution donut chart.
     - Churn breakdown across contract types (Month-to-month vs. 1-Year vs. 2-Year).
     - Customer risk tier distribution.
   - **Filterable & Searchable Customer Explorer**:
     - Instant search by Customer ID or service attributes.
     - Quick filter pills: `All`, `High Risk (≥70%)`, `Med Risk (40-70%)`, `Low Risk (<40%)`.

4. **Single-Customer "What-If" Simulator**:
   - Interactive sliders and controls to simulate customer lifecycle adjustments (tenure, contract upgrades, adding tech support, bundling security).
   - Real-time SVG probability gauge updated via asynchronous AJAX (`/api/predict-single/`).
   - Actionable AI retention recommendations to save high-risk accounts.

5. **Sample Excel Dataset Included**:
   - Comes with `sample_telco_customers.xlsx` preloaded with 26 realistic profiles so you can test batch upload immediately.

---

## 🚀 How to Run the Application

Open your terminal in this directory and execute:

```bash
python manage.py runserver 127.0.0.1:8000
```

*Or on Windows, simply double-click:* **`run_server.bat`**

Then open your browser and navigate to:
👉 **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)**

---

## 🛠️ Architecture & Files

- `churn_project/`: Django project configuration (`settings.py`, `urls.py`).
- `predictor/`:
  - `services.py`: Model loader, data preprocessing pipeline, inference engine, and Excel generator.
  - `views.py`: Dashboard, batch file handler, Excel export, and Simulator API.
  - `templates/predictor/`:
    - `base.html`: TailwindCSS CDN, Lucide icons, responsive navigation.
    - `dashboard.html`: Batch upload, KPI cards, Chart.js visual analytics, and searchable table.
    - `simulator.html`: Real-time What-If customer retention simulator.
- `churn_model.pkl`: Original trained XGBoost pipeline from Jupyter notebook.
- `churn_booster.json`: Deserialized native booster weights (guarantees cross-version compatibility).
- `sample_telco_customers.xlsx`: Ready-to-use sample dataset for testing.
