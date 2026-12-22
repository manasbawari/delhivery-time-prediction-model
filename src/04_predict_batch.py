# %% [markdown]
# # Phase 6: Batch Inference & PostgreSQL Write-Back
# Loads the saved `.joblib` pipeline, predicts delivery duration on curated trips,
# and persists results into the PostgreSQL `predicted_deliveries` table.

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

import joblib
import pandas as pd
from sqlalchemy import text

from src.config import (
    FEATURE_COLUMNS,
    MODEL_PATH,
    PROCESSED_PARQUET_PATH,
    TARGET_COLUMN,
    get_db_engine,
)
from src.utils import filter_outliers

# %%
# Cell 2: Load trained pipeline and curated trip records
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Trained pipeline not found at {MODEL_PATH}. Run 03_train_model.py first.")

pipeline = joblib.load(MODEL_PATH)
df_trips = filter_outliers(pd.read_parquet(PROCESSED_PARQUET_PATH))
print(f"Loaded {len(df_trips):,} trips for batch scoring.")

# %%
# Cell 3: Generate predicted delivery times
df_output = df_trips[["trip_uuid", "route_type", "osrm_time", TARGET_COLUMN]].copy()
df_output["predicted_time"] = pipeline.predict(df_trips[FEATURE_COLUMNS]).round(2)
df_output["absolute_error_mins"] = (df_output[TARGET_COLUMN] - df_output["predicted_time"]).abs().round(2)

df_output.head(10)

# %%
# Cell 4: Persist predictions to PostgreSQL predicted_deliveries table
engine = get_db_engine()
df_output.to_sql(
    name="predicted_deliveries",
    con=engine,
    if_exists="replace",
    index=False,
    chunksize=5000,
    method="multi",
)

with engine.connect() as conn:
    saved_count = conn.execute(text("SELECT COUNT(*) FROM predicted_deliveries;")).scalar()
print(f"Successfully wrote {saved_count:,} predictions to PostgreSQL table 'predicted_deliveries'.")
