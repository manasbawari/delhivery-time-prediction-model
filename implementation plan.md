# Implementation Plan: Delivery Time Prediction Pipeline (Delhivery Logistics)

> **Document Purpose:** End-to-end engineering and modeling blueprint for an **intermediate-basic** Delivery Time Prediction system designed for a **Data Engineer portfolio (Capgemini 4.6 LPA placement alignment)**. This document serves as the single source of truth for both the developer and any AI coding agent assisting in implementation.
> **Constraint:** Pure architectural and functional specification (no code).

---

## 1. Project Brief

* **Project Name:** End-to-End Logistics Delivery Time Prediction Pipeline
* **Business Problem:** In logistics and supply chain operations, static map-routing tools (such as Open Source Routing Machine — OSRM) estimate theoretical travel times based solely on road distance and speed limits. Real-world deliveries routinely deviate from these estimates due to route type (local van carting vs. long-haul trucks), dispatch time, traffic congestion, and inter-state transit delays.
* **Project Objective:** Build an end-to-end data engineering and machine learning pipeline that ingests raw operational trip logs into a relational database, transforms and aggregates segment-level tracking records into clean trip-level data, trains a regression model to predict **actual delivery duration (in minutes)**, and benchmarks ML accuracy against raw OSRM estimates.
* **Target Profile Alignment (Data Engineer — 4.6 LPA):** Rather than treating this as a standalone notebook experiment, the project emphasizes core Data Engineering principles:
  * **ELT Architecture:** Raw CSV ingestion into PostgreSQL, SQL-based cleaning and multi-stage aggregation, and curated columnar storage (Parquet).
  * **Data Quality & Integrity:** Preventing data leakage, resolving segment-to-trip granularity mismatches, and maintaining consistent schemas between training and inference.
  * **Reproducible ML Pipeline:** Wrapping all transformations and estimators in a serialized pipeline artifact with batch write-back or lightweight serving.

---

## 2. Dataset Brief

* **Dataset Source:** Delhivery Logistics Dataset (Kaggle — public supply chain/feature engineering dataset).
* **Raw Scale & Dimensions:** Approximately **144,867 rows** and **24 columns**.
* **Critical Structural Characteristic (Data Grain):**
  * The raw file is **not** structured as one row per delivery. Instead, each delivery (`trip_uuid`) spans multiple rows representing individual route legs between warehouses/hubs (`source_center` to `destination_center`) and sequential operational cutoff checkpoints.
  * Certain columns (`actual_time`, `osrm_time`, `osrm_distance`, `actual_distance_to_destination`) accumulate cumulatively across checkpoints within a leg, whereas `segment_*` columns measure discrete increments for a single row.
* **Known Raw Data Quality Issues:**
  * Small volume of missing location text values in `source_name` (~293 rows) and `destination_name` (~261 rows).
  * Presence of operational mid-trip flags and post-trip ratio columns that cause severe **data leakage** if left in model inputs.
  * High-cardinality identifiers and warehouse center codes that add model complexity without helping a basic-to-intermediate baseline generalize.

---

## 3. Data Collection & Preprocessing Steps

### Phase A: Data Collection & Raw Ingestion
1. **Source Acquisition:** Download the Delhivery CSV dataset from Kaggle and place it in a dedicated raw data directory (excluded from version control).
2. **Schema Inspection:** Verify row counts, column names, timestamp formatting, and null counts before loading.
3. **Database Load (Bronze / Raw Layer):** Load the raw CSV intact into a PostgreSQL table (named `raw_trips`) without altering or dropping rows yet, preserving a clean audit trail.

### Phase B: SQL-Based Cleaning, Aggregation & Feature Engineering (PostgreSQL)
All structural cleaning and granularity conversion happens inside PostgreSQL to produce a clean Silver / Curated table (named `curated_trips`):
1. **Record Filtering:**
   * Exclude rows missing `source_name` or `destination_name`.
   * Exclude invalid/corrupted records where travel times or distances are zero or negative.
2. **Leakage & Complexity Exclusion:** Drop all post-trip, mid-trip cutoff, redundant segment, and high-cardinality center/schedule identifier columns from the curated selection.
3. **Two-Step Granularity Aggregation (Segment Logs → Trip Level):**
   * **Step 1 — Leg-Level Collapse (via Common Table Expression):** Group raw rows by `trip_uuid`, `source_center`, and `destination_center`. Because `actual_time`, `osrm_time`, `osrm_distance`, and `actual_distance_to_destination` accumulate within each leg, take the **maximum** cumulative value per leg while retaining the leg's earliest `trip_creation_time`, `route_type`, `source_name`, and `destination_name`.
   * **Step 2 — Trip-Level Collapse:** Group the leg-level records by `trip_uuid`. Sum the leg-level times and distances to obtain total trip metrics, retain the trip's initial `source_name` and final `destination_name`, and preserve `route_type` and initial `trip_creation_time`.
4. **SQL Feature Extraction:**
   * **Temporal Features:** Parse `trip_creation_time` into `creation_hour` (0–23) and `is_weekend` (Saturday/Sunday flagged as 1, weekdays as 0).
   * **Geographic Feature:** Parse state names out of the `source_name` and `destination_name` strings and compare them to create a single binary flag `is_same_state` (1 if intra-state, 0 if inter-state). This avoids exploding the feature space into dozens of sparse one-hot state/city columns.
   * **Domain Speed Feature:** Compute `avg_osrm_speed` by dividing aggregated `osrm_distance` by aggregated `osrm_time` (with zero-division protection).

### Phase C: Python-Side Curated Storage, Outlier Control & ML Preprocessing
1. **Curated Export:** Read `curated_trips` from PostgreSQL into Python and persist a local curated snapshot in **Parquet** format (`trips_clean.parquet`) to retain strict data types and enable fast reads.
2. **Uniqueness & Integrity Validation:** Confirm zero duplicate `trip_uuid` values remain, then drop `trip_uuid` before modeling.
3. **Statistical Outlier Filtering:** Inspect distributions of `actual_time`, `osrm_time`, and `osrm_distance`. Remove extreme logging errors or physically impossible speeds (using domain thresholds or interquartile/percentile bounds) while keeping legitimate long-haul truck trips.
4. **Leakage-Safe Train-Test Split:** Separate the 8 input features from the `actual_time` target and perform an 80/20 train-test split **before** fitting any scalers or encoders.
5. **Automated Scikit-Learn Preprocessing Pipeline:**
   * **Numeric Features:** Apply median imputation (safety fallback for future inference) followed by standard or robust scaling.
   * **Categorical Feature (`route_type`):** Apply most-frequent imputation followed by binary one-hot encoding (handling unknown categories safely).
   * **Binary Flags (`is_weekend`, `is_same_state`):** Pass through unchanged.

---

## 4. Complete Column Audit: Used vs. Dropped (All 24 Raw Columns)

### Table 1: Raw Dataset Column Decisions & Rationale

| # | Raw Column Name | Decision | Lifecycle Stage | Use Case / Reason for Keeping or Dropping |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `actual_time` | **Keep (Target)** | Aggregated in SQL → Separated as Target `y` | Represents real-world transit duration in minutes; this is the value the model learns to predict. |
| 2 | `route_type` | **Keep (Feature)** | Retained in SQL → Encoded in ML Pipeline | Captures vehicle/operations class (`Carting` vs. `FTL`), which strongly differentiates local vs. highway transit behavior. |
| 3 | `osrm_time` | **Keep (Feature)** | 2-Step Aggregated in SQL → Scaled in ML Pipeline | Theoretical shortest-path travel time from OSRM; serves as both the strongest predictive feature and the non-ML benchmark. |
| 4 | `osrm_distance` | **Keep (Feature)** | 2-Step Aggregated in SQL → Scaled in ML Pipeline | Road distance estimated by OSRM; captures route length and detours, and feeds `avg_osrm_speed`. |
| 5 | `actual_distance_to_destination` | **Keep (Feature)** | 2-Step Aggregated in SQL → Scaled in ML Pipeline | Real-world distance between origin and destination centers; complements road distance. |
| 6 | `trip_creation_time` | **Engineer & Drop Raw** | Parsed in SQL → Raw timestamp dropped | Used to extract `creation_hour` and `is_weekend` to capture rush-hour and weekend delay patterns; raw timestamp is dropped afterward. |
| 7 | `source_name` | **Engineer & Drop Raw** | Parsed in SQL → Raw text dropped | Used to extract origin state for `is_same_state`; raw text is dropped to avoid high-cardinality complexity. |
| 8 | `destination_name` | **Engineer & Drop Raw** | Parsed in SQL → Raw text dropped | Used to extract destination state for `is_same_state`; raw text is dropped to avoid high-cardinality complexity. |
| 9 | `trip_uuid` | **ETL Only (Drop Later)** | Used for `GROUP BY` in SQL → Dropped before training | Essential unique key to collapse multiple segment rows into one row per trip; dropped prior to modeling so IDs aren't memorized. |
| 10 | `source_center` | **ETL Only (Drop Later)** | Used in SQL Step-1 leg grouping → Dropped after SQL | Helps distinguish legs inside a trip during aggregation; dropped afterward to avoid encoding hundreds of warehouse IDs. |
| 11 | `destination_center` | **ETL Only (Drop Later)** | Used in SQL Step-1 leg grouping → Dropped after SQL | Helps distinguish legs inside a trip during aggregation; dropped afterward to keep the model intermediate-basic. |
| 12 | `data` | **Drop Completely** | Dropped in SQL / Split stage | Kaggle metadata tag (`training`/`test`); target values exist across both subsets, so dropping it and splitting cleanly post-aggregation avoids split skew. |
| 13 | `route_schedule_uuid` | **Drop Completely** | Excluded during SQL curation | Unique schedule identifier with very high cardinality and poor generalization to unseen routes. |
| 14 | `od_start_time` | **Drop Completely** | Excluded during SQL curation | Redundant dispatch timing information already represented more cleanly by `trip_creation_time`. |
| 15 | `od_end_time` | **Drop Completely** | Excluded during SQL curation | **Data Leakage:** Delivery end timestamp is unknown at prediction/dispatch time. |
| 16 | `start_scan_to_end_scan` | **Drop Completely** | Excluded during SQL curation | **Data Leakage:** Measures total actual scan-to-scan duration, directly revealing the delivery time. |
| 17 | `is_cutoff` | **Drop Completely** | Excluded during SQL curation | **Data Leakage / Mid-Trip Signal:** Operational cutoff flag logged dynamically during transit, unavailable pre-trip. |
| 18 | `cutoff_factor` | **Drop Completely** | Excluded during SQL curation | **Data Leakage / Mid-Trip Signal:** Cutoff multiplier recorded mid-journey, unavailable pre-trip. |
| 19 | `cutoff_timestamp` | **Drop Completely** | Excluded during SQL curation | **Data Leakage / Mid-Trip Signal:** Timestamp of mid-trip checkpoint cutoff, unavailable pre-trip. |
| 20 | `factor` | **Drop Completely** | Excluded during SQL curation | **Severe Data Leakage:** Ratio derived from actual time divided by OSRM time; leaks the answer directly. |
| 21 | `segment_factor` | **Drop Completely** | Excluded during SQL curation | **Severe Data Leakage:** Segment-level ratio derived using actual segment time vs. OSRM segment time. |
| 22 | `segment_actual_time` | **Drop Completely** | Excluded during SQL curation | **Data Leakage / Redundant:** Discrete version of the target (`actual_time`); excluded since two-step aggregation uses cumulative `actual_time`. |
| 23 | `segment_osrm_time` | **Drop Completely** | Excluded during SQL curation | Redundant with two-step aggregated `osrm_time`; dropping prevents duplicate collinear features. |
| 24 | `segment_osrm_distance` | **Drop Completely** | Excluded during SQL curation | Redundant with two-step aggregated `osrm_distance`; dropping prevents duplicate collinear features. |

---

### Table 2: Final Curated Model Schema (8 Input Features + 1 Target)

| Feature / Target | Role | Data Type | Derived From | Preprocessing in ML Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| `route_type` | Input (`X`) | Categorical | Raw `route_type` | Most-frequent imputation + One-Hot Encoding |
| `osrm_time` | Input (`X`) | Numeric (Continuous) | Sum of leg-max `osrm_time` | Median imputation + Scaling |
| `osrm_distance` | Input (`X`) | Numeric (Continuous) | Sum of leg-max `osrm_distance` | Median imputation + Scaling |
| `actual_distance_to_destination` | Input (`X`) | Numeric (Continuous) | Sum of leg-max distance | Median imputation + Scaling |
| `creation_hour` | Input (`X`) | Numeric (Discrete, 0–23) | Extracted from `trip_creation_time` | Median imputation + Scaling |
| `is_weekend` | Input (`X`) | Binary (0 or 1) | Extracted from `trip_creation_time` | Passthrough |
| `is_same_state` | Input (`X`) | Binary (0 or 1) | Comparing state in `source_name` vs `destination_name` | Passthrough |
| `avg_osrm_speed` | Input (`X`) | Numeric (Continuous) | `osrm_distance` / `osrm_time` | Median imputation + Scaling |
| **`actual_time`** | **Target (`y`)** | **Numeric (Minutes)** | **Sum of leg-max `actual_time`** | **Not transformed in inputs; separated pre-split** |

---

## 5. Step-by-Step Implementation Plan (Developer & AI Agent Roadmap)

### Phase 1: Project Setup & Repository Scaffolding
* **Actions:**
  * Initialize project workspace with modular folders (`sql/`, `data/raw/`, `data/processed/`, `src/`, `models/`, `notebooks/`).
  * Set up a clean Python virtual environment and pin core dependencies (database connector, Pandas, PyArrow for Parquet, Scikit-Learn, XGBoost, Joblib, Matplotlib/Seaborn, and optional Streamlit).
  * Configure `.gitignore` to exclude raw/large data files, virtual environments, and database credentials.
* **Done Criteria:** Clean directory tree and reproducible environment ready for ingestion.

### Phase 2: Database Setup & Raw Ingestion (Bronze Layer)
* **Actions:**
  * Create local PostgreSQL database and initialize the `raw_trips` table matching the 24-column raw CSV structure.
  * Write an ingestion module that reads the Kaggle CSV and loads all ~144,867 rows into `raw_trips`.
* **Done Criteria:** Row count in PostgreSQL `raw_trips` matches the raw CSV line count exactly, with zero truncated columns.

### Phase 3: SQL ELT Transformation & Aggregation (Silver Layer)
* **Actions:**
  * Author SQL transformation scripts to filter invalid/missing rows, parse timestamps (`creation_hour`, `is_weekend`), extract origin/destination state strings (`is_same_state`), execute the two-step leg-then-trip aggregation, compute `avg_osrm_speed`, and materialize the `curated_trips` table.
  * Export `curated_trips` via Python into `data/processed/trips_clean.parquet`.
* **Done Criteria:** `curated_trips` contains exactly one row per valid `trip_uuid`, contains only the 8 input features + `actual_time` + `trip_uuid`, has zero nulls in final columns, and zero leakage columns exist.

### Phase 4: Exploratory Data Analysis & Data Validation
* **Actions:**
  * Perform targeted EDA on `trips_clean.parquet` to verify value ranges, compare `Carting` vs. `FTL` distributions, check correlation between `osrm_time` and `actual_time`, and identify clear outlier anomalies.
  * Apply consistent outlier filtering rules (documenting exact thresholds and percentage of rows removed).
* **Done Criteria:** Outlier rules documented and validated; clean dataset finalized for splitting.

### Phase 5: Modeling, Benchmarking & Tuning
* **Actions:**
  * Drop `trip_uuid` and split the data into Train (80%) and Test (20%) sets.
  * Construct the Scikit-Learn `ColumnTransformer` preprocessing block.
  * Evaluate models in progressive stages using **MAE, RMSE, MAPE, and R²**:
    1. **Domain Benchmark (No ML):** Direct comparison of `osrm_time` vs. `actual_time`.
    2. **Linear Baseline:** Ridge / Linear Regression inside the preprocessing pipeline.
    3. **Intermediate Ensemble:** Random Forest Regressor inside the pipeline.
    4. **Final Model:** XGBoost Regressor evaluated via 5-fold cross-validation on the training set, followed by lightweight randomized hyperparameter search.
  * Run final evaluation once on the held-out test set and extract feature importance rankings.
* **Done Criteria:** Final model outperforms both the raw OSRM benchmark and linear baseline across MAE and RMSE on unseen test data; metrics comparison table recorded.

### Phase 6: Model Packaging & Serving Integration
* **Actions:**
  * Serialize the winning end-to-end pipeline (preprocessor + tuned estimator combined) into `models/delivery_eta_pipeline.joblib`.
  * Build a batch prediction module (`predict`) that loads sample/new trip records, runs inference via the saved pipeline, and writes predictions back into a PostgreSQL `predicted_deliveries` table.
  * *(Optional Demo Layer)* Build a single-page Streamlit interface taking the 7 raw user-friendly inputs (calculating `avg_osrm_speed` internally) and displaying estimated delivery duration vs. raw OSRM time.
* **Done Criteria:** Predictions run cleanly end-to-end from saved `.joblib` artifact without manual preprocessing steps, and outputs persist back to PostgreSQL.

### Phase 7: Documentation & Placement Packaging
* **Actions:**
  * Write a clear `README.md` containing the architecture flow, SQL ELT summary, column audit, before-vs-after metric comparison table (OSRM baseline vs. ML models), and setup instructions.
  * Prepare concise resume bullet points and interview talking points covering SQL aggregation, data leakage prevention, Parquet storage, and pipeline serialization.
* **Done Criteria:** Repository is clean, reproducible, well-documented, and interview-ready.

---

## 6. Explicit Guardrails for AI Agent Execution

When an AI coding agent implements phases from this document, it must strictly enforce these rules:
1. **No Leakage Columns:** Never include `od_end_time`, `start_scan_to_end_scan`, `factor`, `segment_factor`, `is_cutoff`, `cutoff_factor`, `cutoff_timestamp`, or `segment_actual_time` as model inputs.
2. **No Cumulative Double-Counting:** Never apply a simple sum directly to `actual_time`, `osrm_time`, `osrm_distance`, or `actual_distance_to_destination` across raw rows; always perform the 2-step leg-max-then-trip-sum aggregation.
3. **Split Before Fitting Transformers:** Never fit scalers, imputers, or encoders on the full dataset prior to train-test splitting.
4. **Keep Schema Fixed:** Every stage after Phase 3 must strictly preserve the 8-feature + 1-target schema defined in Table 2 without adding high-cardinality hub or city columns unless explicitly requested later.
5. **Modular Scripts Only:** Keep database ingestion, SQL queries, training, and inference separated into dedicated files rather than consolidating everything into one notebook.
