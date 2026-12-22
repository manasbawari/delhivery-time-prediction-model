"""Central configuration, file paths, schema definitions, and PostgreSQL engine."""

import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

# Resolve project root regardless of whether scripts run from root, src/, or IDE cells
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load credentials from .env in project root
load_dotenv(PROJECT_ROOT / ".env")

# Directory & File Paths
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SQL_DIR = PROJECT_ROOT / "sql"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_CSV_PATH = DATA_RAW_DIR / "delhivery_data.csv"
RAW_DDL_SQL_PATH = SQL_DIR / "01_create_raw_table.sql"
ELT_SQL_PATH = SQL_DIR / "02_clean_and_aggregate.sql"
PROCESSED_PARQUET_PATH = DATA_PROCESSED_DIR / "trips_clean.parquet"
MODEL_PATH = MODELS_DIR / "delivery_eta_pipeline.joblib"

# Fixed Model Schema (matches Table 2 in implementation plan.md)
NUMERIC_FEATURES = [
    "osrm_time",
    "osrm_distance",
    "actual_distance_to_destination",
    "creation_hour",
    "avg_osrm_speed",
]
CATEGORICAL_FEATURES = ["route_type"]
BINARY_FEATURES = ["is_weekend", "is_same_state"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET_COLUMN = "actual_time"

RANDOM_STATE = 42


def get_db_engine() -> Engine:
    """Create a SQLAlchemy PostgreSQL engine using credentials loaded from .env."""
    db_user = os.getenv("DB_USER", "postgres")
    db_password = os.getenv("DB_PASSWORD", "")
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = os.getenv("DB_PORT", "5432")
    db_name = os.getenv("DB_NAME", "delhivery_db")

    if not db_password or db_password == "your_postgres_password_here":
        raise ValueError(
            "DB_PASSWORD is not configured in .env. Please update .env with your PostgreSQL password."
        )

    encoded_password = quote_plus(db_password)
    connection_url = (
        f"postgresql+psycopg2://{db_user}:{encoded_password}@{db_host}:{db_port}/{db_name}"
    )
    return create_engine(connection_url)
