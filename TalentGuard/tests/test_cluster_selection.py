"""Run from TalentGuard with python -m unittest discover -s tests."""
import unittest

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src import cluster_selection as selection
from src.retention_research import PROFILES, TRAINING_SAMPLE_SIZE
from src.visualizations import silhouette_chart, stability_chart


class ClusterSelectionTests(unittest.TestCase):
    def test_live_silhouette_matches_stored_four_cluster_result(self):
        values = selection.silhouette_values()
        self.assertEqual(len(values), TRAINING_SAMPLE_SIZE)
        counts = values["Cluster"].value_counts().sort_index().tolist()
        self.assertEqual(counts, [p.training_employees for p in PROFILES.values()])
        self.assertAlmostEqual(values["Silhouette"].mean(), selection.CANDIDATES[selection.CHOSEN_K].silhouette, places=4)
        self.assertAlmostEqual((values["Silhouette"] < 0).mean(), 47 / 1029)

    def test_stored_comparison_values(self):
        weighted = selection._weighted_training_matrix()
        for k in (3, 5):
            labels = KMeans(n_clusters=k, random_state=selection.RANDOM_STATE, n_init=20).fit_predict(weighted)
            self.assertAlmostEqual(silhouette_score(weighted, labels), selection.CANDIDATES[k].silhouette, places=4)
        for candidate in selection.CANDIDATES.values():
            self.assertEqual(len(candidate.ari), selection.STABILITY_RUNS)
        # The figures quoted in the presentation.
        summary = {k: (round(c.ari_mean, 2), round(c.ari_worst, 2)) for k, c in selection.CANDIDATES.items()}
        self.assertEqual(summary, {3: (0.97, 0.94), 4: (0.79, 0.38), 5: (0.81, 0.46)})

    def test_charts_build(self):
        names = {i: p.name for i, p in PROFILES.items()}
        silhouette_chart(selection.silhouette_values(), names).to_dict()
        runs = pd.DataFrame(
            [{"Clusters": k, "Run": r, "ARI": a} for k, c in selection.CANDIDATES.items() for r, a in enumerate(c.ari, 1)]
        )
        stability_chart(runs, selection.CHOSEN_K).to_dict()
        self.assertTrue(np.isfinite(runs["ARI"]).all())


if __name__ == "__main__":
    unittest.main()
