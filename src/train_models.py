"""
Train individual ML models for CTR prediction.

Models: Logistic Regression, Random Forest, Gradient Boosting,
        XGBoost, LightGBM, CatBoost.

Includes data-preparation helpers (train/test split, class-imbalance
handling) and optional hyperparameter tuning.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE

from src.evaluation import compute_metrics
from src.utils import logger, save_model


# =====================================================================
# Data preparation
# =====================================================================

def prepare_data(
    df: pd.DataFrame,
    target: str = "click",
    test_size: float = 0.2,
    use_smote: bool = False,
    random_state: int = 42,
):
    """
    Split data and optionally apply SMOTE for class-imbalance handling.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_names
    """
    # Drop non-feature columns
    drop_cols = [target]
    if "id" in df.columns:
        drop_cols.append("id")

    X = df.drop(columns=drop_cols, errors="ignore")
    y = df[target]

    # Keep only numeric columns
    X = X.select_dtypes(include=[np.number])
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info("Train: %d | Test: %d", len(X_train), len(X_test))

    if use_smote:
        smote = SMOTE(random_state=random_state)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        logger.info("SMOTE applied → Train size now %d", len(X_train))

    return X_train, X_test, y_train, y_test, feature_names


# =====================================================================
# Model definitions
# =====================================================================

def get_models(random_state: int = 42) -> dict:
    """Return a dict of model_name → untrained estimator."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=random_state, solver="saga"
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced",
            random_state=random_state, n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, scale_pos_weight=5,
            use_label_encoder=False, eval_metric="logloss",
            random_state=random_state, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, is_unbalance=True,
            random_state=random_state, n_jobs=-1, verbose=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=200, depth=6, learning_rate=0.1,
            auto_class_weights="Balanced",
            random_state=random_state, verbose=0,
        ),
    }


# =====================================================================
# Training loop
# =====================================================================

def train_and_evaluate(
    X_train, X_test, y_train, y_test,
    models: dict | None = None,
    scale_for: tuple[str, ...] = ("LogisticRegression",),
) -> dict:
    """
    Train every model, compute metrics, save the best model.

    Parameters
    ----------
    scale_for : tuple of model names that need feature scaling.

    Returns
    -------
    dict of ``{model_name: {"model": fitted_model, "metrics": {...}, "y_prob": array}}``.
    """
    if models is None:
        models = get_models()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results: dict = {}

    for name, model in models.items():
        logger.info("Training %s …", name)

        Xtr = X_train_scaled if name in scale_for else X_train
        Xte = X_test_scaled if name in scale_for else X_test

        model.fit(Xtr, y_train)

        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_prob)
        results[name] = {"model": model, "metrics": metrics, "y_prob": y_prob}

        logger.info("  %s → AUC=%.4f  LogLoss=%.4f  F1=%.4f",
                     name, metrics["ROC-AUC"], metrics["Log Loss"], metrics["F1 Score"])

    # Identify and save the best model by ROC-AUC
    best_name = max(results, key=lambda n: results[n]["metrics"]["ROC-AUC"])
    logger.info("Best model: %s (AUC=%.4f)", best_name, results[best_name]["metrics"]["ROC-AUC"])
    save_model(results[best_name]["model"], f"best_model_{best_name}")

    return results


# =====================================================================
# Hyperparameter tuning
# =====================================================================

PARAM_GRIDS = {
    "XGBoost": {
        "n_estimators": [100, 300, 500],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9],
    },
    "LightGBM": {
        "n_estimators": [100, 300, 500],
        "max_depth": [6, 8, 10],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9],
    },
    "RandomForest": {
        "n_estimators": [100, 300, 500],
        "max_depth": [8, 12, 16],
    },
}


def tune_model(
    model_name: str,
    X_train, y_train,
    method: str = "random",
    n_iter: int = 20,
    cv: int = 3,
    random_state: int = 42,
):
    """
    Tune a model using GridSearchCV or RandomizedSearchCV.

    Parameters
    ----------
    model_name : str — key in ``get_models()`` AND ``PARAM_GRIDS``.
    method : "grid" | "random".

    Returns
    -------
    Best estimator and the search object.
    """
    models = get_models(random_state=random_state)
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")
    if model_name not in PARAM_GRIDS:
        raise ValueError(f"No parameter grid defined for {model_name}")

    base = models[model_name]
    params = PARAM_GRIDS[model_name]

    if method == "grid":
        search = GridSearchCV(
            base, params, scoring="roc_auc", cv=cv, n_jobs=-1, verbose=1
        )
    else:
        search = RandomizedSearchCV(
            base, params, n_iter=n_iter, scoring="roc_auc",
            cv=cv, n_jobs=-1, verbose=1, random_state=random_state,
        )

    logger.info("Tuning %s with %sSearchCV …", model_name, method.capitalize())
    search.fit(X_train, y_train)
    logger.info("Best params: %s  |  Best AUC: %.4f", search.best_params_, search.best_score_)

    save_model(search.best_estimator_, f"tuned_{model_name}")
    return search.best_estimator_, search


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data_loader import load_raw_data
    from src.preprocessing import preprocess
    from src.feature_engineering import engineer_features

    # Quick run with a small sample
    data = load_raw_data(nrows=50_000)
    data = preprocess(data)
    data = engineer_features(data)

    X_train, X_test, y_train, y_test, feat_names = prepare_data(data, use_smote=False)
    results = train_and_evaluate(X_train, X_test, y_train, y_test)
