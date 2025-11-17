"""Train a financial health classification model from synthetic financial data.

This script:
1. Loads the supplied CSV dataset.
2. Engineers a binary financial health target derived from risk and profitability ratios.
3. Builds a preprocessing + gradient boosting pipeline.
4. Evaluates the model using a group-aware train/test split (grouped by company_id).
5. Persists the trained pipeline and metrics for later use (e.g., in a Streamlit app).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.features import (  # type: ignore[attr-defined]
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    derive_financial_health_label,
    engineer_features,
)

DATA_PATH = PROJECT_ROOT / "financial_data_filled.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_data(data_path: Path) -> pd.DataFrame:
    """Read the raw CSV dataset."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")
    df = pd.read_csv(data_path, parse_dates=["date"])
    return df


def build_pipeline(
    numeric_features: list[str], categorical_features: list[str]
) -> Pipeline:
    """Create a preprocessing + model pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    model = HistGradientBoostingClassifier(
        max_depth=None,
        learning_rate=0.1,
        max_iter=300,
        min_samples_leaf=20,
        l2_regularization=0.01,
        class_weight="balanced",
        random_state=42,
    )

    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    return pipeline


def train_and_evaluate(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
) -> Tuple[Pipeline, Dict[str, object]]:
    """Train the pipeline and compute evaluation metrics."""
    splitter = GroupShuffleSplit(test_size=0.2, random_state=42, n_splits=1)
    train_idx, test_idx = next(splitter.split(features, target, groups=groups))

    X_train, X_test = features.iloc[train_idx], features.iloc[test_idx]
    y_train, y_test = target.iloc[train_idx], target.iloc[test_idx]

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Probabilities may not be available for all estimators.
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_proba))
    else:
        y_proba = None
        roc_auc = None

    metrics: Dict[str, object] = {
        "roc_auc": roc_auc,
        "classification_report": classification_report(
            y_test, y_pred, target_names=["at_risk", "healthy"], output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "test_size": int(len(y_test)),
        "train_size": int(len(y_train)),
    }
    return pipeline, metrics


def save_artifacts(
    trained_pipeline: Pipeline,
    metrics: Dict[str, object],
    model_path: Path,
    metrics_path: Path,
) -> None:
    """Persist the trained pipeline and evaluation metrics."""
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    joblib.dump(trained_pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))


def main() -> None:
    df = load_data(DATA_PATH)
    df_engineered = engineer_features(df)
    target = pd.Series(derive_financial_health_label(df_engineered), name="financial_health")

    feature_cols = NUMERIC_FEATURES
    categorical_cols = CATEGORICAL_FEATURES

    X = df_engineered[feature_cols + categorical_cols]
    groups = df_engineered["company_id"]

    pipeline = build_pipeline(feature_cols, categorical_cols)
    trained_pipeline, metrics = train_and_evaluate(pipeline, X, target, groups)

    model_path = MODELS_DIR / "financial_health_model.joblib"
    metrics_path = REPORTS_DIR / "financial_health_metrics.json"
    save_artifacts(trained_pipeline, metrics, model_path, metrics_path)

    # Provide a readable console summary for quick inspection.
    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
    print("ROC-AUC:", metrics["roc_auc"])
    print("Confusion Matrix:", metrics["confusion_matrix"])


if __name__ == "__main__":
    main()


