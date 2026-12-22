# %% [markdown]
# # Phase 3: SQL ELT Cleaning, Feature Engineering & Parquet Export
# Executes `sql/02_clean_and_aggregate.sql` in PostgreSQL to materialize `curated_trips`,
# validates uniqueness/nulls, and saves the curated snapshot as Parquet.

# %%
import sys
from pathlib import Path

PROJECT_ROOT = (
    Path(__file__).resolve().parent.parent
    if "__file__" in globals()
    else (Path.cwd().parent if Path.cwd().name in {"src", "notebooks"} else Path.cwd())
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sqlalchemy import text

from src.config import (
    DATA_PROCESSED_DIR,
    ELT_SQL_PATH,
    FEATURE_COLUMNS,
    PROCESSED_PARQUET_PATH,
    TARGET_COLUMN,
    get_db_engine,
)

# %%
# Cell 2: Execute PostgreSQL ELT script to build curated_trips
engine = get_db_engine()
elt_sql = ELT_SQL_PATH.read_text(encoding="utf-8")

with engine.begin() as conn:
    conn.execute(text(elt_sql))

print("curated_trips table created successfully in PostgreSQL.")

# %%
# Cell 3: Validate row uniqueness and zero nulls across curated columns
validation_query = """
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT trip_uuid) AS unique_trips,
    SUM(CASE WHEN route_type IS NULL THEN 1 ELSE 0 END) AS null_route_type,
    SUM(CASE WHEN osrm_time IS NULL THEN 1 ELSE 0 END) AS null_osrm_time,
    SUM(CASE WHEN osrm_distance IS NULL THEN 1 ELSE 0 END) AS null_osrm_distance,
    SUM(CASE WHEN is_same_state IS NULL THEN 1 ELSE 0 END) AS null_is_same_state,
    SUM(CASE WHEN actual_time IS NULL THEN 1 ELSE 0 END) AS null_actual_time
FROM curated_trips;
"""
df_validation = pd.read_sql(validation_query, engine)
print(df_validation.to_string(index=False))

# %%
# Cell 4: Read curated_trips into Pandas, enforce fixed schema, and save Parquet
df_curated = pd.read_sql("SELECT * FROM curated_trips;", engine)

expected_cols = ["trip_uuid"] + FEATURE_COLUMNS + [TARGET_COLUMN]
assert set(df_curated.columns) == set(expected_cols), (
    f"Schema mismatch! Got {list(df_curated.columns)}, expected {expected_cols}"
)
assert df_curated["trip_uuid"].is_unique, "Duplicate trip_uuid rows found!"

DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
df_curated[expected_cols].to_parquet(PROCESSED_PARQUET_PATH, index=False)

print(f"Saved curated Parquet file to: {PROCESSED_PARQUET_PATH}")
print(f"Curated shape: {df_curated.shape[0]:,} rows x {df_curated.shape[1]} columns")
df_curated.head()
