"""
Model evaluation utilities for CTR prediction.

Provides metrics computation, comparison tables, and visualisations
(ROC curve, feature importance).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    roc_curve,
)
from src.utils import logger


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Compute classification metrics.

    Parameters
    ----------
    y_true : array-like — ground-truth labels.
    y_pred : array-like — predicted binary labels.
    y_prob : array-like or None — predicted probabilities for the positive class.

    Returns
    -------
    dict of metric_name → value.
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
        metrics["Log Loss"] = log_loss(y_true, y_prob)
    return metrics


def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """
    Build a comparison DataFrame from a ``{model_name: metrics_dict}`` mapping.
    """
    df = pd.DataFrame(results).T
    df.index.name = "Model"
    df = df.sort_values("ROC-AUC", ascending=False)
    logger.info("Model comparison:\n%s", df.to_string())
    return df


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_roc_curves(results: dict[str, tuple], save_path: str | None = None) -> None:
    """
    Plot ROC curves for multiple models.

    Parameters
    ----------
    results : dict
        ``{model_name: (y_true, y_prob)}``.
    save_path : str or None
        If given, save the figure to this path.
    """
    plt.figure(figsize=(10, 7))
    for name, (y_true, y_prob) in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Model Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        logger.info("ROC curve saved → %s", save_path)
    plt.show()


def plot_feature_importance(
    model,
    feature_names: list[str],
    top_n: int = 20,
    save_path: str | None = None,
) -> None:
    """
    Plot feature importance for tree-based models.

    Supports models with ``feature_importances_`` attribute.
    """
    if not hasattr(model, "feature_importances_"):
        logger.warning("Model does not expose feature_importances_.")
        return

    importance = model.feature_importances_
    idx = np.argsort(importance)[-top_n:]

    plt.figure(figsize=(10, 8))
    plt.barh(range(len(idx)), importance[idx])
    plt.yticks(range(len(idx)), [feature_names[i] for i in idx])
    plt.xlabel("Importance")
    plt.title(f"Top-{top_n} Feature Importances")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        logger.info("Feature importance plot saved → %s", save_path)
    plt.show()
