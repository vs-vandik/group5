"""Load the trained model and score employees.

Risk levels
-----------
* High   - probability at or above the model's alert threshold
* Medium - above the company's average attrition rate, below the threshold
* Low    - at or below the company's average attrition rate
"""
from __future__ import annotations

import sys
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import display_name, display_value, load_data, validate_columns
from src.train_model import MODEL_PATH, save_model, train

IS_BROWSER = sys.platform == "emscripten"


class AttritionModelUnavailable(RuntimeError):
    """The browser could not load the original attrition artifact."""


# Factors HR can influence, with a conversation starter for each.
RETENTION_ACTIONS = {
    "OverTime": "Review workload and regular overtime.",
    "MonthlyIncome": "Benchmark pay against peers in the same role and level.",
    "PercentSalaryHike": "Check whether the last salary increase was competitive.",
    "StockOptionLevel": "Consider a stock option or other long-term retention grant.",
    "JobSatisfaction": "Hold a career conversation about role fit and growth.",
    "EnvironmentSatisfaction": "Ask about team climate and working environment.",
    "RelationshipSatisfaction": "Check relationships with manager and colleagues.",
    "WorkLifeBalance": "Discuss flexibility, schedule and workload.",
    "JobInvolvement": "Give more ownership or visible projects.",
    "YearsSinceLastPromotion": "Review promotion readiness and next career step.",
    "BusinessTravel": "Look at reducing business travel.",
    "TrainingTimesLastYear": "Offer training or development opportunities.",
    "DistanceFromHome": "Explore hybrid or remote working options.",
}


@lru_cache(maxsize=2)
def _load_bundle(path: str, modified: float) -> dict:
    # `modified` is part of the cache key so a retrained file is picked up.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sklearn version notices; we retrain on failure
        return joblib.load(path)


def load_model(path: str | Path = MODEL_PATH, train_if_missing: bool = True) -> dict:
    """Return the model bundle saved by train_model.py.

    If the file is missing or cannot be loaded (e.g. it was created with an
    incompatible scikit-learn version), native Python can retrain from
    data/employee_attrition.csv. Browser sessions require the original artifact.
    """
    path = Path(path)
    if IS_BROWSER:
        try:
            return _load_bundle(str(path), path.stat().st_mtime)
        except Exception as exc:
            raise AttritionModelUnavailable(
                "The browser could not load the original attrition model. "
                "Please contact the TalentGuard team so they can check the deployed model file and browser dependencies."
            ) from exc

    if path.exists():
        try:
            return _load_bundle(str(path), path.stat().st_mtime)
        except Exception:
            if not train_if_missing:
                raise
    elif not train_if_missing:
        raise FileNotFoundError(f"No trained model at {path}. Run: python -m src.train_model")

    save_model(train(load_data()), path)
    return _load_bundle(str(path), path.stat().st_mtime)


def retrain_model(path: str | Path = MODEL_PATH) -> dict:
    """Retrain from the current data file, overwrite the saved model, return it."""
    if IS_BROWSER:
        raise RuntimeError("Retraining is unavailable in the browser version of TalentGuard.")
    path = Path(path)
    save_model(train(load_data()), path)
    return _load_bundle(str(path), path.stat().st_mtime)


def predict_proba(bundle: dict, employees: pd.DataFrame) -> np.ndarray:
    """Probability of leaving for each row of `employees`."""
    validate_columns(employees, require_target=False)
    return bundle["pipeline"].predict_proba(employees[bundle["features"]])[:, 1]


def risk_level(probability: float, bundle: dict) -> str:
    if probability >= bundle["threshold"]:
        return "High"
    if probability > bundle["base_rate"]:
        return "Medium"
    return "Low"


def score_employees(bundle: dict, employees: pd.DataFrame) -> pd.DataFrame:
    """Copy of `employees` with AttritionRisk (probability) and RiskLevel."""
    out = employees.copy()
    out["AttritionRisk"] = predict_proba(bundle, out)
    out["RiskLevel"] = [risk_level(p, bundle) for p in out["AttritionRisk"]]
    return out


def explain_prediction(bundle: dict, employee: dict, reference: dict) -> pd.DataFrame:
    """What-if attribution of one prediction.

    For every feature where the employee differs from `reference` (a
    typical employee), the value is swapped for the reference value and the
    prediction recomputed. Contribution = original probability minus the
    swapped probability, so a positive number means "this factor raises the
    risk compared with a typical employee". Works with any classifier.
    """
    features = bundle["features"]
    row = pd.DataFrame([employee])[features]
    base = predict_proba(bundle, row)[0]

    changed = [f for f in features if employee[f] != reference[f]]
    contributions = dict.fromkeys(features, 0.0)
    if changed:
        variants = pd.concat([row] * len(changed), ignore_index=True)
        for i, feature in enumerate(changed):
            variants.loc[i, feature] = reference[feature]
        swapped = predict_proba(bundle, variants)
        contributions.update({f: base - p for f, p in zip(changed, swapped)})

    out = pd.DataFrame(
        {
            "feature": features,
            "Factor": [f"{display_name(f)}: {display_value(f, employee[f])}" for f in features],
            "EmployeeValue": [display_value(f, employee[f]) for f in features],
            "TypicalValue": [display_value(f, reference[f]) for f in features],
            "Contribution": [contributions[f] for f in features],
        }
    )
    order = out["Contribution"].abs().sort_values(ascending=False).index
    return out.loc[order].reset_index(drop=True)


def retention_levers(drivers: pd.DataFrame, min_effect: float = 0.01) -> list[tuple[str, str, float]]:
    """Actionable factors that raise risk by at least `min_effect`.

    Returns (factor label, suggested action, contribution) tuples.
    """
    rising = drivers[(drivers["Contribution"] >= min_effect) & drivers["feature"].isin(RETENTION_ACTIONS)]
    return [
        (row.Factor, RETENTION_ACTIONS[row.feature], row.Contribution)
        for row in rising.itertuples()
    ]
