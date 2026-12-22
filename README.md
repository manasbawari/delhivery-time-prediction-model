# Delivery Time Prediction Pipeline (Delhivery Logistics)

End-to-end **Data Engineering + Machine Learning** pipeline predicting real-world delivery transit duration (`actual_time` in minutes) from operational logistics logs.

## Architecture Overview

1. **Bronze Layer (Raw Ingestion):** Loads ~144,867 segment-level rows from `data/raw/delhivery_data.csv` into PostgreSQL table `raw_trips`.
2. **Silver Layer (PostgreSQL ELT):** Filters invalid/null records, removes 14 leakage and high-cardinality columns, performs a two-step granularity collapse (leg-level `MAX` → trip-level `SUM`), extracts temporal & intra-state features (`creation_hour`, `is_weekend`, `is_same_state`, `avg_osrm_speed`), and saves the curated snapshot as `data/processed/trips_clean.parquet`.
3. **Exploratory Analysis:** Validates schema, checks distributions by `route_type`, and applies shared physical outlier filtering.
4. **ML Pipeline:** Splits train/test before preprocessing, wraps `ColumnTransformer` (imputation, scaling, one-hot encoding) with `Ridge`, `RandomForestRegressor`, and tuned `XGBRegressor`, and serializes the winning pipeline to `models/delivery_eta_pipeline.joblib`.
5. **Serving / Write-Back:** Generates batch predictions persisted back into PostgreSQL (`predicted_deliveries`) plus an interactive Streamlit demo (`app.py`).

## Project Structure

```text
delivery time prediction model/
├── .env                          # Local PostgreSQL credentials (gitignored)
├── .gitignore
├── implementation plan.md        # Architecture, 24-column audit & agent guardrails
├── requirements.txt
├── app.py                        # Optional Streamlit ETA demo UI
├── data/
│   ├── raw/delhivery_data.csv    # Original Kaggle dataset
│   └── processed/                # Curated Parquet output (trips_clean.parquet)
├── models/                       # Serialized pipeline (.joblib)
├── notebooks/
│   └── 01_eda_and_outliers.ipynb # Phase 4 EDA & outlier checks
├── sql/
│   ├── 01_create_raw_table.sql   # Bronze table DDL
│   └── 02_clean_and_aggregate.sql# Silver ELT query (2-step aggregation)
└── src/
    ├── __init__.py
    ├── config.py                 # Paths, fixed schema, and .env DB engine
    ├── utils.py                  # Shared outlier filter & regression metrics
    ├── 01_ingest_raw.py          # Phase 2: Load CSV -> PostgreSQL raw_trips
    ├── 02_transform_sql.py       # Phase 3: Run SQL ELT -> curated_trips + Parquet
    ├── 03_train_model.py         # Phase 5: Train, benchmark, tune & save .joblib
    └── 04_predict_batch.py       # Phase 6: Batch predict -> PostgreSQL predicted_deliveries
```

## Setup & Execution Order

1. Create a PostgreSQL database named `delhivery_db`.
2. Update `.env` with your PostgreSQL `DB_PASSWORD`.
3. Install dependencies: `pip install -r requirements.txt`
4. Run pipeline modules in order (or cell-by-cell in VS Code Interactive Window):
   1. `src/01_ingest_raw.py`
   2. `src/02_transform_sql.py`
   3. `notebooks/01_eda_and_outliers.ipynb`
   4. `src/03_train_model.py`
   5. `src/04_predict_batch.py`
   6. *(Optional)* Launch UI with `streamlit run app.py`

## Model Comparison (Populate After Phase 5)

| Model | MAE (mins) | RMSE (mins) | MAPE (%) | R² |
| :--- | :---: | :---: | :---: | :---: |
| Domain Baseline (Raw OSRM) | — | — | — | — |
| Ridge Regression | — | — | — | — |
| Random Forest | — | — | — | — |
| XGBoost (Tuned) | — | — | — | — |
