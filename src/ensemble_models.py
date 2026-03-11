"""
Ensemble learning strategies for CTR prediction.

Implements Voting Classifier and Stacking Classifier using
RandomForest, XGBoost, and LightGBM as base learners.
"""

from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.evaluation import compute_metrics
from src.utils import logger, save_model


# =====================================================================
# Base estimators shared by both ensemble methods
# =====================================================================

def _base_estimators(random_state: int = 42) -> list[tuple[str, object]]:
    """Return named base estimators for ensemble methods."""
    return [
        ("rf", RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced",
            random_state=random_state, n_jobs=-1,
        )),
        ("xgb", XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, scale_pos_weight=5,
            use_label_encoder=False, eval_metric="logloss",
            random_state=random_state, n_jobs=-1,
        )),
        ("lgbm", LGBMClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, is_unbalance=True,
            random_state=random_state, n_jobs=-1, verbose=-1,
        )),
    ]


# =====================================================================
# Voting Classifier
# =====================================================================

def build_voting_classifier(random_state: int = 42) -> VotingClassifier:
    """
    Soft-voting ensemble of RandomForest, XGBoost, and LightGBM.
    """
    estimators = _base_estimators(random_state)
    clf = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)
    logger.info("Built VotingClassifier (soft) with %d base models.", len(estimators))
    return clf


# =====================================================================
# Stacking Classifier
# =====================================================================

def build_stacking_classifier(random_state: int = 42) -> StackingClassifier:
    """
    Stacking ensemble: base models → Logistic Regression meta-learner.
    """
    estimators = _base_estimators(random_state)
    meta = LogisticRegression(max_iter=500, random_state=random_state)
    clf = StackingClassifier(
        estimators=estimators,
        final_estimator=meta,
        cv=5,
        stack_method="predict_proba",
        n_jobs=-1,
    )
    logger.info("Built StackingClassifier with %d base models + LR meta-learner.",
                len(estimators))
    return clf


# =====================================================================
# Train & evaluate ensembles
# =====================================================================

def train_ensembles(X_train, X_test, y_train, y_test) -> dict:
    """
    Train both ensemble classifiers and return evaluation results.

    Returns
    -------
    dict of ``{name: {"model": fitted, "metrics": {...}, "y_prob": array}}``.
    """
    ensembles = {
        "VotingClassifier": build_voting_classifier(),
        "StackingClassifier": build_stacking_classifier(),
    }

    results: dict = {}
    for name, clf in ensembles.items():
        logger.info("Training %s …", name)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_prob)
        results[name] = {"model": clf, "metrics": metrics, "y_prob": y_prob}

        logger.info("  %s → AUC=%.4f  LogLoss=%.4f  F1=%.4f",
                     name, metrics["ROC-AUC"], metrics["Log Loss"], metrics["F1 Score"])

    # Save best ensemble
    best = max(results, key=lambda n: results[n]["metrics"]["ROC-AUC"])
    save_model(results[best]["model"], f"best_ensemble_{best}")
    logger.info("Best ensemble: %s", best)

    return results


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data_loader import load_raw_data
    from src.preprocessing import preprocess
    from src.feature_engineering import engineer_features
    from src.train_models import prepare_data

    data = load_raw_data(nrows=50_000)
    data = preprocess(data)
    data = engineer_features(data)

    X_train, X_test, y_train, y_test, _ = prepare_data(data, use_smote=False)
    results = train_ensembles(X_train, X_test, y_train, y_test)
