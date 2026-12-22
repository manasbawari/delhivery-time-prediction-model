# Delivery Time Prediction Pipeline (Delhivery Logistics)

End-to-end **Data Engineering + Machine Learning** pipeline predicting real-world delivery transit duration (`actual_time` in minutes) from operational logistics logs ([Kaggle Delhivery Dataset](https://www.kaggle.com/datasets/nayanack/delhivery-data)).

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
│   ├── 01_ingest_raw.ipynb        # Phase 2: Load CSV -> PostgreSQL raw_trips
│   ├── 02_transform_sql.ipynb     # Phase 3: Run SQL ELT -> curated_trips + Parquet
│   ├── 03_eda_and_outliers.ipynb  # Phase 4: EDA & outlier checks
│   ├── 04_train_model.ipynb       # Phase 5: Train, benchmark, tune & save .joblib
│   └── 05_predict_batch.ipynb     # Phase 6: Batch predict -> PostgreSQL predicted_deliveries
├── sql/
│   ├── 01_create_raw_table.sql    # Bronze table DDL
│   └── 02_clean_and_aggregate.sql # Silver ELT query (2-step aggregation)
└── src/
    ├── __init__.py
    ├── config.py                  # Paths, fixed schema, and .env DB engine
    └── utils.py                   # Shared outlier filter & regression metrics
```

## Setup & Execution Order

1. Create a PostgreSQL database named `delhivery_db`.
2. Update `.env` with your PostgreSQL `DB_PASSWORD`.
3. Install dependencies: `pip install -r requirements.txt`
4. Run the notebooks in order using your `.venv` (Python 3.12.10) kernel:
   1. `notebooks/01_ingest_raw.ipynb`
   2. `notebooks/02_transform_sql.ipynb`
   3. `notebooks/03_eda_and_outliers.ipynb`
   4. `notebooks/04_train_model.ipynb`
   5. `notebooks/05_predict_batch.ipynb`
   6. *(Optional)* Launch UI with `streamlit run app.py`

## Model Comparison & Results (Test Set)

| Model | MAE (mins) | RMSE (mins) | MAPE (%) | R² | Train 5-Fold CV MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Domain Baseline (Raw OSRM) | 196.51 | 359.02 | 53.03% | 0.5837 | — |
| Ridge Regression | 81.07 | 153.14 | 44.03% | 0.9243 | 79.99 |
| Random Forest | **62.43** | **122.90** | 30.89% | **0.9512** | **63.01** |
| XGBoost (Default) | 66.43 | 128.42 | 32.73% | 0.9467 | 66.07 |
| XGBoost (Tuned) | 63.61 | 126.04 | **30.61%** | 0.9487 | — |

### Key Pipeline Findings
* **Data Grain Normalization:** Collapsed **144,867** raw segment/checkpoint rows into **14,787** unique delivery trips (`8,906` Carting, `5,881` FTL) via two-step PostgreSQL CTE aggregation, leaving **14,785** trips after filtering 2 (`0.01%`) physical speed/duration outliers.
* **Error Reduction Over Map Routing:** Real-world mean delivery time (`356.3` mins) is >2.2× raw OSRM estimates (`161.7` mins). Tree ensembles cut average error by **~68%** (`196.51` → `62.43–63.61` mins MAE) and boosted R² from `0.5837` to `~0.95`.
* **Top Predictive Signals (Tuned XGBoost):** `osrm_distance` (`72.4%`), `osrm_time` (`18.8%`), and `actual_distance_to_destination` (`3.1%`) account for **~94.3%** of split importance, while `route_type`, `avg_osrm_speed`, `is_same_state`, `creation_hour`, and `is_weekend` contribute ~5.7% combined.
* **Why RMSE > MAE:** Trip durations are heavily right-skewed (median `148` mins vs. max `6,265` mins across `2,840` km), so rare multi-day freight delays amplify squared error (`RMSE`) relative to `MAE`.
