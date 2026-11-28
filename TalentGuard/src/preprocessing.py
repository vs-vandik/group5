"""Data loading, cleaning and feature preparation for TalentGuard.

This module has no web-framework dependency so it can be used from the
Shiny app, from the training script and from notebooks alike.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "employee_attrition.csv"

TARGET = "Attrition"
POSITIVE_CLASS = "Yes"

# Columns of the raw IBM file that carry no information: three are constant
# for every employee and EmployeeNumber is only an identifier.
RAW_ONLY_COLUMNS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]

AGE_BINS = [17, 25, 35, 45, 55, 60]
AGE_LABELS = ["18-25", "26-35", "36-45", "46-55", "56-60"]

TENURE_BINS = [-1, 2, 5, 10, np.inf]
TENURE_LABELS = ["0-2 yrs", "3-5 yrs", "6-10 yrs", "11+ yrs"]

INCOME_BINS = [0, 3000, 5000, 10000, np.inf]
INCOME_LABELS = ["< 3k", "3k-5k", "5k-10k", "10k+"]

CATEGORICAL_FEATURES = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

NUMERIC_FEATURES = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

# Model inputs. AgeGroup and the analysis bands are derived columns for
# reporting only; the model uses the underlying raw values instead.
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Numeric columns that are genuinely continuous (as opposed to survey scales).
CONTINUOUS_FEATURES = [
    "MonthlyIncome",
    "Age",
    "TotalWorkingYears",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
    "DistanceFromHome",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "TrainingTimesLastYear",
    "DailyRate",
    "HourlyRate",
    "MonthlyRate",
]

# Codebook of the IBM HR Analytics dataset.
_FOUR_LEVEL = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
SCALE_LABELS: dict[str, dict[int, str]] = {
    "Education": {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"},
    "EnvironmentSatisfaction": _FOUR_LEVEL,
    "JobInvolvement": _FOUR_LEVEL,
    "JobSatisfaction": _FOUR_LEVEL,
    "RelationshipSatisfaction": _FOUR_LEVEL,
    "PerformanceRating": {1: "Low", 2: "Good", 3: "Excellent", 4: "Outstanding"},
    "WorkLifeBalance": {1: "Bad", 2: "Good", 3: "Better", 4: "Best"},
}

# Natural order for categories that have one (everything else is nominal).
CATEGORY_ORDER: dict[str, list[str]] = {
    "AgeGroup": AGE_LABELS,
    "TenureBand": TENURE_LABELS,
    "IncomeBand": INCOME_LABELS,
    "BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
    "OverTime": ["No", "Yes"],
}

FILTER_COLUMNS = ["Department", "JobRole", "AgeGroup", "Gender", "MaritalStatus"]

# Dimensions offered for "attrition rate by ..." breakdowns.
BREAKDOWN_COLUMNS = [
    "OverTime",
    "JobRole",
    "Department",
    "BusinessTravel",
    "MaritalStatus",
    "Gender",
    "EducationField",
    "Education",
    "AgeGroup",
    "TenureBand",
    "IncomeBand",
    "JobLevel",
    "StockOptionLevel",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
    "JobInvolvement",
    "WorkLifeBalance",
    "PerformanceRating",
]

_DISPLAY_NAMES = {
    "OverTime": "Overtime",
    "AgeGroup": "Age group",
    "TenureBand": "Tenure",
    "IncomeBand": "Monthly income band",
    "NumCompaniesWorked": "Companies worked for",
    "PercentSalaryHike": "Salary hike (%)",
    "TrainingTimesLastYear": "Trainings last year",
    "YearsWithCurrManager": "Years with current manager",
    "TotalWorkingYears": "Total working years",
    "WorkLifeBalance": "Work-life balance",
}


# --------------------------------------------------------------------------
# Loading & cleaning
# --------------------------------------------------------------------------
def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Add the AgeGroup band used throughout the HR reporting."""
    out = df.copy()
    out["AgeGroup"] = pd.cut(out["Age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    return out


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw IBM HR file into the cleaned TalentGuard table.

    Drops the constant / identifier columns and adds AgeGroup. Applied to
    the raw Kaggle file (WA_Fn-UseC_-HR-Employee-Attrition.csv, not kept in
    the repo) this reproduces data/employee_attrition.csv exactly.
    """
    out = df.drop(columns=[c for c in RAW_ONLY_COLUMNS if c in df.columns])
    return add_age_group(out)


def add_analysis_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Add tenure and income bands used by the reporting pages."""
    out = df.copy()
    out["TenureBand"] = pd.cut(out["YearsAtCompany"], TENURE_BINS, labels=TENURE_LABELS).astype(str)
    out["IncomeBand"] = pd.cut(out["MonthlyIncome"], INCOME_BINS, labels=INCOME_LABELS).astype(str)
    return out


def validate_columns(df: pd.DataFrame, require_target: bool = True) -> None:
    """Raise a readable error if the table is missing model columns."""
    required = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Data is missing required columns: {', '.join(missing)}")


@lru_cache(maxsize=4)
def _read_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    if any(c in df.columns for c in RAW_ONLY_COLUMNS) or "AgeGroup" not in df.columns:
        df = clean_raw_data(df)
    validate_columns(df)
    return add_analysis_bands(df)


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the employee table (cleaned file or the raw IBM export).

    The file is read once per process; every call returns a fresh copy so
    callers can modify their frame safely.
    """
    return _read_dataset(str(Path(path).resolve())).copy()


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model inputs X and the binary target y (1 = employee left)."""
    validate_columns(df)
    X = df[FEATURES].copy()
    y = df[TARGET].eq(POSITIVE_CLASS).astype(int).rename("left")
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric inputs and one-hot encode categorical ones."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


# --------------------------------------------------------------------------
# Analysis helpers
# --------------------------------------------------------------------------
def attrition_rate(df: pd.DataFrame) -> float:
    """Share of employees in `df` who left (0 for an empty frame)."""
    return float(df[TARGET].eq(POSITIVE_CLASS).mean()) if len(df) else 0.0


def is_ordered(column: str) -> bool:
    """True when the values of `column` have a natural order."""
    return column in CATEGORY_ORDER or column in NUMERIC_FEATURES


def ordered_values(df: pd.DataFrame, column: str) -> list:
    """Distinct values of `column` in natural order (alphabetical if nominal)."""
    present = df[column].dropna().unique().tolist()
    if column in CATEGORY_ORDER:
        order = CATEGORY_ORDER[column]
        return [v for v in order if v in present] + sorted(v for v in present if v not in order)
    return sorted(present)


def attrition_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Headcount, leavers and attrition rate for each value of `by`.

    Rows come back in the column's natural order with a human-readable
    `Label` column for charts and tables.
    """
    left = df[TARGET].eq(POSITIVE_CLASS)
    out = (
        left.groupby(df[by])
        .agg(Headcount="size", Leavers="sum")
        .reindex(ordered_values(df, by))
        .dropna()
        .astype(int)
        .reset_index()
    )
    out["AttritionRate"] = out["Leavers"] / out["Headcount"]
    out["Label"] = [display_value(by, v) for v in out[by]]
    return out


def apply_filters(df: pd.DataFrame, selections: dict[str, list]) -> pd.DataFrame:
    """Keep rows matching every non-empty selection (empty list = no filter)."""
    mask = pd.Series(True, index=df.index)
    for column, values in selections.items():
        if values:
            mask &= df[column].isin(values)
    return df[mask]


def typical_profile(df: pd.DataFrame) -> dict:
    """A representative employee: median for numbers, most common category.

    JobRole is taken from within the most common department so the profile
    is a combination that actually exists in the data.
    """
    profile: dict = {}
    for column in NUMERIC_FEATURES:
        profile[column] = int(round(df[column].median()))
    for column in CATEGORICAL_FEATURES:
        profile[column] = df[column].mode().iloc[0]
    in_department = df[df["Department"] == profile["Department"]]
    profile["JobRole"] = in_department["JobRole"].mode().iloc[0]
    return profile


# --------------------------------------------------------------------------
# Display formatting
# --------------------------------------------------------------------------
def display_name(column: str) -> str:
    """Human-readable column name, e.g. YearsAtCompany -> 'Years at company'."""
    if column in _DISPLAY_NAMES:
        return _DISPLAY_NAMES[column]
    words = re.sub(r"(?<!^)(?=[A-Z])", " ", column).split()
    return " ".join([words[0]] + [w.lower() for w in words[1:]])


def display_value(column: str, value) -> str:
    """Human-readable value, e.g. JobSatisfaction 4 -> 'Very High'."""
    if column in SCALE_LABELS:
        try:
            return SCALE_LABELS[column][int(value)]
        except (KeyError, ValueError, TypeError):
            return str(value)
    if isinstance(value, str):
        return value.replace("_", " ")
    if column == "MonthlyIncome":
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)
