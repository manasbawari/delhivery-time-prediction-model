# %% [markdown]
# # Phase 2: Raw CSV Ingestion into PostgreSQL (`raw_trips`)
# Loads the raw Delhivery dataset (~144,867 segment rows) into the PostgreSQL Bronze layer.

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

from src.config import RAW_CSV_PATH, RAW_DDL_SQL_PATH, get_db_engine

# %%
# Cell 2: Connect to PostgreSQL and verify database availability
engine = get_db_engine()
with engine.connect() as conn:
    active_db = conn.execute(text("SELECT current_database();")).scalar()
    print(f"Connected to PostgreSQL database: {active_db}")

# %%
# Cell 3: Read raw Kaggle CSV and inspect dimensions
if not RAW_CSV_PATH.exists():
    raise FileNotFoundError(f"Raw CSV not found at: {RAW_CSV_PATH}")

df_raw = pd.read_csv(RAW_CSV_PATH)
print(f"Raw CSV shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
df_raw.head(3)

# %%
# Cell 4: Initialize raw_trips table via SQL DDL and load CSV chunks
ddl_sql = RAW_DDL_SQL_PATH.read_text(encoding="utf-8")
with engine.begin() as conn:
    conn.execute(text(ddl_sql))

df_raw.to_sql(
    name="raw_trips",
    con=engine,
    if_exists="append",
    index=False,
    chunksize=10000,
    method="multi",
)
print("Finished loading rows into raw_trips.")

# %%
# Cell 5: Verify exact row count parity between CSV and PostgreSQL
with engine.connect() as conn:
    db_row_count = conn.execute(text("SELECT COUNT(*) FROM raw_trips;")).scalar()

print(f"CSV rows: {len(df_raw):,} | PostgreSQL raw_trips rows: {db_row_count:,}")
assert db_row_count == len(df_raw), "Row count mismatch between CSV and raw_trips!"
