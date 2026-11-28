"""Train the TalentGuard attrition classifier and save it to models/.

Run from the TalentGuard folder:

    python -m src.train_model

Steps:
1. Stratified 80/20 train/test split.
2. Compare candidate models with 5-fold cross-validation on the training
   split (ROC AUC), keep the best one.
3. Pick the alert threshold that maximises F1 on the out-of-fold
   predictions, so the test split stays untouched until the final check.
4. Fit the winner on the full training split, evaluate once on the test
   split and save everything the app needs into one joblib bundle.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    DATA_PATH,
    FEATURES,
    PROJECT_ROOT,
    build_preprocessor,
    load_data,
    split_features_target,
)

MODEL_PATH = PROJECT_ROOT / "models" / "attrition_model.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


def candidate_models() -> dict[str, object]:
    """Classifiers compared during training (probabilities left uncalibrated
    to the class balance, so a predicted 30% reads as roughly a 30% chance)."""
    return {
        "Logistic regression": LogisticRegression(max_iter=5000, C=0.5),
        "Random forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
        ),
    }


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])


def classification_metrics(y_true, scores, threshold: float) -> dict[str, float]:
    """Standard metrics for probability `scores` cut at `threshold`."""
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "average_precision": average_precision_score(y_true, scores),
    }


def best_f1_threshold(y_true, scores) -> float:
    """Threshold in [0.05, 0.80] that maximises F1."""
    grid = np.round(np.arange(0.05, 0.81, 0.01), 2)
    f1s = [f1_score(y_true, (scores >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def cross_validate(X: pd.DataFrame, y: pd.Series) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Out-of-fold ROC AUC for each candidate, plus their OOF probabilities."""
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results, oof_scores = [], {}
    for name, estimator in candidate_models().items():
        oof = np.zeros(len(y))
        fold_aucs = []
        for train_idx, valid_idx in folds.split(X, y):
            pipe = make_pipeline(clone(estimator))
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            oof[valid_idx] = pipe.predict_proba(X.iloc[valid_idx])[:, 1]
            fold_aucs.append(roc_auc_score(y.iloc[valid_idx], oof[valid_idx]))
        oof_scores[name] = oof
        results.append(
            {
                "model": name,
                "roc_auc_mean": float(np.mean(fold_aucs)),
                "roc_auc_std": float(np.std(fold_aucs)),
                "average_precision": float(average_precision_score(y, oof)),
            }
        )
    results.sort(key=lambda r: r["roc_auc_mean"], reverse=True)
    return results, oof_scores


def train(df: pd.DataFrame, verbose: bool = False) -> dict:
    """Train, select and evaluate the model. Returns the bundle the app loads."""
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv_results, oof_scores = cross_validate(X_train, y_train)
    best_name = cv_results[0]["model"]
    threshold = best_f1_threshold(y_train.to_numpy(), oof_scores[best_name])
    if verbose:
        for r in cv_results:
            print(f"  {r['model']:<20} CV ROC AUC {r['roc_auc_mean']:.3f} +/- {r['roc_auc_std']:.3f}")
        print(f"Selected: {best_name} (alert threshold {threshold:.2f})")

    pipeline = make_pipeline(candidate_models()[best_name])
    pipeline.fit(X_train, y_train)
    test_scores = pipeline.predict_proba(X_test)[:, 1]

    importance = permutation_importance(
        pipeline, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=RANDOM_STATE
    )
    feature_importance = sorted(
        (
            {"feature": f, "importance": float(m), "std": float(s)}
            for f, m, s in zip(FEATURES, importance.importances_mean, importance.importances_std)
        ),
        key=lambda r: r["importance"],
        reverse=True,
    )

    return {
        "pipeline": pipeline,
        "model_name": best_name,
        "features": list(FEATURES),
        "threshold": threshold,
        "base_rate": float(y.mean()),
        "metrics": classification_metrics(y_test, test_scores, threshold),
        "cv_results": cv_results,
        "test_labels": y_test.to_numpy(),
        "test_scores": test_scores,
        "feature_importance": feature_importance,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }


def save_model(bundle: dict, path: str | Path = MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the TalentGuard attrition model.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="CSV with employee data")
    parser.add_argument("--output", type=Path, default=MODEL_PATH, help="Where to save the model")
    args = parser.parse_args()

    print(f"Training on {args.data}")
    bundle = train(load_data(args.data), verbose=True)
    path = save_model(bundle, args.output)

    m = bundle["metrics"]
    print(
        f"Test set ({bundle['n_test']} employees): ROC AUC {m['roc_auc']:.3f} | "
        f"precision {m['precision']:.2f} | recall {m['recall']:.2f} | F1 {m['f1']:.2f}"
    )
    print(f"Saved model to {path}")


if __name__ == "__main__":
    main()
