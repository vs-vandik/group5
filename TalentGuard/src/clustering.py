"""Prediction-only inference with the original fitted clustering parameters."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import load_data

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "talentguard_clustering.json"
CLUSTER_IDS = (0, 1, 2, 3)
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProfileStats:
    employees: int
    share: float
    attrition_rate: float | None

    @property
    def diameter_percent(self) -> float:
        return 100 * np.sqrt(self.share)


def transform(params: dict, rows: pd.DataFrame) -> np.ndarray:
    """Apply the fitted imputers, standardizer and dense one-hot encoder."""
    numeric = rows.loc[:, params["numeric"]].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    numeric = np.where(np.isnan(numeric), params["num_impute"], numeric)
    if not np.isfinite(numeric).all():
        raise ValueError("Clustering inputs must be finite after imputation.")
    numeric -= params["mean"]
    numeric /= params["scale"]

    blocks = [numeric]
    for name, fill, categories in zip(params["categorical"], params["cat_impute"], params["categories"]):
        values = rows[name].to_numpy(dtype=object)
        if any(value is pd.NA for value in values):
            raise TypeError("Categorical clustering inputs use NaN for missing values.")
        # The fitted imputer replaces NaN. Other unknown values encode as all zeros.
        values = [fill if isinstance(v, (float, np.floating)) and np.isnan(v) else v for v in values]
        blocks.append(np.column_stack([
            [isinstance(v, str) and v == category for v in values] for category in categories
        ]).astype(np.float64))
    return np.concatenate(blocks, axis=1)


def weight(params: dict, encoded: np.ndarray) -> np.ndarray:
    """Give a categorical mismatch one variable's weight across its two one-hot entries."""
    weights = params["weights"]
    factors = [np.sqrt(weights.get(name, 1.0)) for name in params["numeric"]]
    for name, categories in zip(params["categorical"], params["categories"]):
        factors.extend([np.sqrt(weights.get(name, 1.0) / 2.0)] * len(categories))
    return encoded * factors


def squared_distances(params: dict, weighted: np.ndarray) -> np.ndarray:
    delta = weighted[:, None, :] - np.asarray(params["centers"])[None, :, :]
    return np.einsum("nkd,nkd->nk", delta, delta)


def nearest_cluster(params: dict, weighted: np.ndarray) -> np.ndarray:
    # argmin selects the first (lowest ID) at an exact computed tie. Differences
    # in rounding can give the original estimator a different ID at a boundary.
    return squared_distances(params, weighted).argmin(axis=1)


@lru_cache(maxsize=1)
def load_parameters() -> dict:
    with MODEL_PATH.open(encoding="utf-8") as source:
        params = json.load(source)
    encoded = [f"num__{name}" for name in params["numeric"]]
    for name, categories in zip(params["categorical"], params["categories"], strict=True):
        encoded.extend(f"cat__{name}_{category}" for category in categories)
    if (
        params["schema_version"] != 1
        or params["features"] != params["numeric"] + params["categorical"]
        or params["encoded"] != encoded
        or set(params["profiles"]) != {str(i) for i in CLUSTER_IDS}
        or np.asarray(params["centers"]).shape != (len(CLUSTER_IDS), len(encoded))
        or not np.isfinite(params["centers"]).all()
        or any(len(params[field]) != len(params["numeric"]) for field in ("num_impute", "mean", "scale"))
        or not np.isfinite([params["num_impute"], params["mean"], params["scale"]]).all()
        or any(scale <= 0 for scale in params["scale"])
        or len(params["cat_impute"]) != len(params["categorical"])
        or any(fill not in categories for fill, categories in zip(params["cat_impute"], params["categories"]))
        or any(not np.isfinite(value) or value <= 0 for value in params["weights"].values())
    ):
        raise ValueError("Invalid portable clustering parameters.")
    return params


def assign_workforce(rows: pd.DataFrame) -> pd.Series:
    params = load_parameters()
    selected = rows.loc[:, params["features"]]
    ids = nearest_cluster(params, weight(params, transform(params, selected)))
    return pd.Series(ids, index=rows.index, name="Cluster")


def assign_employee(employee: dict) -> int | None:
    try:
        return int(assign_workforce(pd.DataFrame([employee])).iloc[0])
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        _LOG.warning("Employee clustering unavailable: %s", exc)
        return None


@lru_cache(maxsize=1)
def workforce_assignments() -> pd.Series | None:
    """Cache one assignment per row of the app's workforce dataset."""
    try:
        return assign_workforce(load_data())
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        _LOG.warning("Workforce clustering unavailable: %s", exc)
        return None


def profile_statistics(rows: pd.DataFrame, assignments: pd.Series) -> dict[int, ProfileStats]:
    """Summarize assigned employees in the current dashboard selection."""
    ids = assignments.loc[rows.index]
    left = rows["Attrition"].eq("Yes")
    result = {}
    for cluster_id in CLUSTER_IDS:
        members = ids.eq(cluster_id)
        count = int(members.sum())
        result[cluster_id] = ProfileStats(
            count, count / len(rows) if len(rows) else 0.0,
            float(left[members].mean()) if count else None,
        )
    return result
