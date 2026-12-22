"""Shared data validation, outlier filtering, and regression evaluation helpers."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)


def filter_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove invalid records and physically impossible speed/duration anomalies."""
    actual_speed_km_per_min = df["osrm_distance"] / df["actual_time"]
    valid_mask = (
        (df["actual_time"] > 0)
        & (df["actual_time"] <= 10080)  # Cap at 7 days (10,080 minutes)
        & (df["osrm_time"] > 0)
        & (df["osrm_distance"] > 0)
        & (df["actual_distance_to_destination"] > 0)
        & (df["avg_osrm_speed"] <= 2.5)  # Max ~150 km/h
        & (actual_speed_km_per_min <= 2.5)
    )
    return df.loc[valid_mask].copy()


def evaluate_regression(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    model_name: str,
) -> dict[str, float | str]:
    """Compute standard regression metrics for model comparison."""
    return {
        "Model": model_name,
        "MAE (mins)": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE (mins)": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAPE (%)": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }
