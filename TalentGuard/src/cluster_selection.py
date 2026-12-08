"""Why TalentGuard uses four employee profiles: separation and stability evidence.

The comparison of 3, 4 and 5 clusters repeats the original notebook procedure on
its 70% training split (stratified, random_state=42) with the research weights:
K-Means with n_init=20, silhouette on all training employees, and 30 refits on
random 80% samples compared with the full solution by the Adjusted Rand Index.
That takes 90 K-Means fits, so the results are stored below. Recompute and print
them with ``python -m src.cluster_selection`` from the TalentGuard directory.

The silhouette of the deployed four-profile model is computed live from the
saved parameters in ``models/talentguard_clustering.json``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from src import clustering
from src.preprocessing import load_data

RANDOM_STATE = 42
TEST_SIZE = 0.30
STABILITY_RUNS = 30
STABILITY_SAMPLE_FRACTION = 0.80
CHOSEN_K = 4
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    k: int
    silhouette: float
    ari: tuple[float, ...]
    separates: str

    @property
    def ari_mean(self) -> float:
        return float(np.mean(self.ari))

    @property
    def ari_worst(self) -> float:
        return float(np.min(self.ari))


CANDIDATES = {
    3: Candidate(
        3,
        0.1708,
        (
            0.9826, 0.9681, 0.9686, 0.9618, 0.9744, 0.9636, 0.9432, 0.9667, 0.9591, 0.9636,
            0.9463, 0.9681, 0.9618, 0.9618, 0.9649, 0.9573, 0.9871, 0.9744, 0.9555, 0.9650,
            0.9840, 0.9667, 0.9731, 0.9618, 0.9871, 0.9890, 0.9673, 0.9903, 0.9744, 0.9713,
        ),
        "Tenure, seniority and training. Average job satisfaction is 2.6–2.7 in every cluster.",
    ),
    4: Candidate(
        4,
        0.1280,
        (
            0.3862, 0.3988, 0.9586, 0.9869, 0.9980, 0.9959, 0.9706, 0.3953, 0.9960, 0.4005,
            0.9887, 0.3969, 0.9980, 0.3958, 0.9907, 0.9927, 0.9741, 0.9928, 0.9779, 0.9857,
            0.9849, 0.3815, 0.3883, 0.3923, 0.9948, 0.9922, 0.3852, 0.9881, 0.9980, 0.9915,
        ),
        "Adds a split by job satisfaction: 1.4 vs 3.5 out of 4.",
    ),
    5: Candidate(
        5,
        0.1229,
        (
            0.7701, 0.5741, 0.9335, 0.9436, 0.8128, 0.9519, 0.5577, 0.9426, 0.9798, 0.9775,
            0.8085, 0.7232, 0.7876, 0.9527, 0.5595, 0.5820, 0.5536, 0.9557, 0.8114, 0.5721,
            0.8408, 0.4629, 0.9695, 0.9836, 0.9699, 0.9855, 0.4629, 0.9526, 0.9754, 0.9717,
        ),
        "Lowest separation of the three candidates.",
    ),
}


def training_rows() -> pd.DataFrame:
    """The 70% training split the clustering model was fitted on."""
    from sklearn.model_selection import train_test_split

    rows = load_data()
    train, _ = train_test_split(
        rows, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=rows["Attrition"].eq("Yes")
    )
    return train


def _weighted_training_matrix() -> np.ndarray:
    params = clustering.load_parameters()
    return clustering.weight(params, clustering.transform(params, training_rows().loc[:, params["features"]]))


@lru_cache(maxsize=1)
def silhouette_values() -> pd.DataFrame | None:
    """Per-employee silhouette of the deployed model on its training employees."""
    from sklearn.metrics import silhouette_samples

    try:
        weighted = _weighted_training_matrix()
        labels = clustering.nearest_cluster(clustering.load_parameters(), weighted)
        return pd.DataFrame({"Cluster": labels, "Silhouette": silhouette_samples(weighted, labels)})
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        _LOG.warning("Silhouette diagram unavailable: %s", exc)
        return None


def recompute() -> dict[int, Candidate]:
    """Repeat the full 3/4/5-cluster comparison (slow: 90 K-Means fits)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    weighted = _weighted_training_matrix()
    results = {}
    for k, stored in CANDIDATES.items():
        labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20).fit_predict(weighted)
        ari = []
        for run in range(STABILITY_RUNS):
            sample = np.random.default_rng(1000 + run).choice(
                len(weighted), size=int(STABILITY_SAMPLE_FRACTION * len(weighted)), replace=False
            )
            refit = KMeans(n_clusters=k, random_state=1000 + run, n_init=20).fit(weighted[sample])
            ari.append(round(float(adjusted_rand_score(labels, refit.predict(weighted))), 4))
        silhouette = round(float(silhouette_score(weighted, labels)), 4)
        results[k] = Candidate(k, silhouette, tuple(ari), stored.separates)
    return results


if __name__ == "__main__":
    for k, result in recompute().items():
        print(f"k={k}: silhouette={result.silhouette:.4f} mean ARI={result.ari_mean:.3f} worst={result.ari_worst:.3f}")
        print("    ARI:", ", ".join(f"{value:.4f}" for value in result.ari))
