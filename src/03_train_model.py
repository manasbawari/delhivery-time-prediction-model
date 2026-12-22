# %% [markdown]
# # Phase 5: Model Training, Benchmarking, Tuning & Serialization
# Compares raw OSRM baseline vs. Ridge, Random Forest, and tuned XGBoost inside a
# leak-free Scikit-Learn Pipeline, then saves the final `.joblib` artifact.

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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    MODEL_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PROCESSED_PARQUET_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.utils import evaluate_regression, filter_outliers

# %%
# Cell 2: Load curated Parquet, filter outliers, and drop trip_uuid
df_raw_curated = pd.read_parquet(PROCESSED_PARQUET_PATH)
df_clean = filter_outliers(df_raw_curated)

removed = len(df_raw_curated) - len(df_clean)
print(
    f"Loaded {len(df_raw_curated):,} trips | Removed {removed:,} outliers "
    f"({removed / len(df_raw_curated) * 100:.2f}%) | Remaining: {len(df_clean):,}"
)

X = df_clean[FEATURE_COLUMNS].copy()
y = df_clean[TARGET_COLUMN].copy()

# %%
# Cell 3: Split BEFORE fitting any scalers or encoders (prevents data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train samples: {len(X_train):,} | Test samples: {len(X_test):,}")

# %%
# Cell 4: Build ColumnTransformer preprocessing block
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
    ]
)

# %%
# Cell 5: Benchmark OSRM baseline and compare regression models
results = [evaluate_regression(y_test, X_test["osrm_time"], "Domain Baseline (Raw OSRM)")]

candidate_models = {
    "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=15, n_jobs=-1, random_state=RANDOM_STATE
    ),
    "XGBoost (Default)": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}

for name, estimator in candidate_models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
    cv_mae = -cross_val_score(
        pipe, X_train, y_train, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1
    ).mean()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    metrics = evaluate_regression(y_test, preds, name)
    metrics["Train 5-Fold CV MAE"] = round(float(cv_mae), 2)
    results.append(metrics)

df_results = pd.DataFrame(results)
print(df_results.to_string(index=False))

# %%
# Cell 6: Lightweight hyperparameter tuning for XGBoost on training split only
xgb_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            XGBRegressor(objective="reg:squarederror", n_jobs=-1, random_state=RANDOM_STATE),
        ),
    ]
)

param_distributions = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [4, 6, 8],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__subsample": [0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.8, 1.0],
}

search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=param_distributions,
    n_iter=12,
    cv=5,
    scoring="neg_mean_absolute_error",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
)
search.fit(X_train, y_train)

best_pipeline = search.best_estimator_
print("Best XGBoost Parameters:", search.best_params_)

# %%
# Cell 7: Final evaluation on held-out test set, feature importance, and model saving
final_preds = best_pipeline.predict(X_test)
final_metrics = evaluate_regression(y_test, final_preds, "XGBoost (Tuned)")
print("\nFinal Tuned Model Test Metrics:")
print(pd.DataFrame([final_metrics]).to_string(index=False))

feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
importances = best_pipeline.named_steps["model"].feature_importances_
df_importance = (
    pd.DataFrame({"feature": feature_names, "importance": importances})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)
print("\nFeature Importances:")
print(df_importance.to_string(index=False))

MODELS_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(best_pipeline, MODEL_PATH)
print(f"\nSaved end-to-end pipeline to: {MODEL_PATH}")
