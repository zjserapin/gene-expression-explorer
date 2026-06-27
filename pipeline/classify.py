"""
classify.py — Does expression *predict* a sample label?

Differential expression is descriptive ("these genes differ on average").
A classifier is a stronger claim: given a tumor's expression alone, can we
predict its subtype on samples the model never saw? Cross-validated ROC-AUC
answers that, and the model's coefficients tell us which genes carry the signal.

Leakage note: the only feature selection here is keeping the top-variance genes,
which is *unsupervised* (it never looks at the labels). Doing it once before
cross-validation is therefore leakage-safe — no label information crosses the
train/test boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.preprocess import filter_low_variance


@dataclass
class ClassificationResult:
    """Cross-validated performance plus the genes driving the prediction."""

    auc: float
    auc_per_fold: list[float]
    confusion: list[list[int]]
    report: dict
    roc: dict                 # {"fpr": [...], "tpr": [...]}
    top_features: pd.DataFrame  # gene, symbol(optional), coefficient
    n_features: int
    n_pos: int
    n_neg: int
    summary: dict


def _build_pipeline() -> Pipeline:
    """Standardize, then L2-regularized logistic regression with class weights
    to counter group-size imbalance."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]
    )


def evaluate_classifier(
    matrix: pd.DataFrame,
    labels: list[bool] | list[int] | np.ndarray,
    n_top_genes: int = 500,
    n_splits: int = 5,
    random_state: int = 42,
) -> ClassificationResult:
    """Predict a binary label from expression with stratified k-fold CV.

    `matrix` is genes x samples; `labels` is one boolean/int per sample, aligned
    to the matrix columns. Returns out-of-fold AUC, a confusion matrix built
    from out-of-fold predictions, per-fold AUCs (a stability read), and the
    most influential genes from a model fit on all data.
    """
    top = filter_low_variance(matrix, n_top_genes)
    X = top.transpose().to_numpy()  # samples x genes
    y = np.asarray(labels).astype(int)

    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos < 2 or n_neg < 2:
        raise ValueError("Each class needs at least 2 samples to classify.")
    n_splits = min(n_splits, n_pos, n_neg)  # can't have more folds than minority

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Out-of-fold probabilities give an honest (non-overfit) ROC and confusion.
    proba = cross_val_predict(
        _build_pipeline(), X, y, cv=skf, method="predict_proba"
    )[:, 1]
    auc = float(roc_auc_score(y, proba))
    fpr, tpr, _ = roc_curve(y, proba)
    preds = (proba >= 0.5).astype(int)
    cm = confusion_matrix(y, preds).tolist()
    report = classification_report(y, preds, output_dict=True, zero_division=0)

    # Per-fold AUC: is performance stable, or driven by one lucky split?
    auc_per_fold = []
    for train_idx, test_idx in skf.split(X, y):
        fitted = _build_pipeline().fit(X[train_idx], y[train_idx])
        fold_proba = fitted.predict_proba(X[test_idx])[:, 1]
        auc_per_fold.append(float(roc_auc_score(y[test_idx], fold_proba)))

    # Fit on everything for interpretable coefficients -> which genes matter.
    full = _build_pipeline().fit(X, y)
    coefs = full.named_steps["clf"].coef_[0]
    top_features = pd.DataFrame({"gene": top.index.astype(str), "coefficient": coefs})
    top_features = (
        top_features.reindex(top_features["coefficient"].abs().sort_values(ascending=False).index)
        .reset_index(drop=True)
    )

    summary = {
        "model": "logistic regression (L2, balanced class weights)",
        "n_features": int(top.shape[0]),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "cv_folds": n_splits,
        "roc_auc": round(auc, 4),
        "roc_auc_per_fold": [round(a, 4) for a in auc_per_fold],
        "roc_auc_mean": round(float(np.mean(auc_per_fold)), 4),
        "roc_auc_std": round(float(np.std(auc_per_fold)), 4),
        "precision_positive": round(report["1"]["precision"], 4),
        "recall_positive": round(report["1"]["recall"], 4),
        "f1_positive": round(report["1"]["f1-score"], 4),
    }

    return ClassificationResult(
        auc=auc,
        auc_per_fold=auc_per_fold,
        confusion=cm,
        report=report,
        roc={"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        top_features=top_features,
        n_features=int(top.shape[0]),
        n_pos=n_pos,
        n_neg=n_neg,
        summary=summary,
    )
