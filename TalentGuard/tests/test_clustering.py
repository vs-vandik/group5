"""Run from TalentGuard with python -m unittest discover -s tests."""
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import train_test_split

from src import clustering
from src.preprocessing import load_data
from src.retention_research import PROFILES, TRAINING_SAMPLE_SIZE


class ClusteringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_data()
        cls.params = clustering.load_parameters()
        cls.ids = clustering.assign_workforce(cls.rows)

    def test_saved_workforce_assignments_and_holdout_counts(self):
        # Fingerprint from the original estimator under scikit-learn 1.6.1.
        digest = hashlib.sha256(self.ids.to_numpy(dtype="<i4").tobytes()).hexdigest()
        self.assertEqual(digest, "1631deeb9944af275dd170d4f6fd3251022f40297e70d851c87548127636e6e7")
        train, holdout = train_test_split(
            self.rows, test_size=0.30, random_state=42, stratify=self.rows["Attrition"].eq("Yes")
        )
        for selection, counts in (
            (train, [(284, 60), (426, 61), (154, 19), (165, 26)]),
            (holdout, [(110, 25), (167, 25), (66, 9), (98, 12)]),
        ):
            stats = clustering.profile_statistics(selection, self.ids)
            for cluster_id, (employees, leavers) in enumerate(counts):
                self.assertEqual(stats[cluster_id].employees, employees)
                self.assertAlmostEqual(stats[cluster_id].attrition_rate, leavers / employees)

    def test_named_profiles_and_individual_predictions(self):
        self.assertEqual(self.params["profiles"], {str(i): profile.name for i, profile in PROFILES.items()})
        self.assertEqual(sum(profile.training_employees for profile in PROFILES.values()), TRAINING_SAMPLE_SIZE)
        for row, cluster_id in ((1, 0), (0, 1), (9, 2), (10, 3)):
            self.assertEqual(clustering.assign_employee(self.rows.iloc[row].to_dict()), cluster_id)

    def test_filter_statistics_and_bubble_area(self):
        sample = self.rows.iloc[[0, 1, 2]]
        stats = clustering.profile_statistics(sample, self.ids)
        self.assertEqual(sum(s.employees for s in stats.values()), len(sample))
        for stat in stats.values():
            self.assertAlmostEqual((stat.diameter_percent / 100) ** 2, stat.share)
        self.assertIsNone(stats[3].attrition_rate)
        self.assertEqual(stats[3].diameter_percent, 0)
        empty = clustering.profile_statistics(sample.iloc[:0], self.ids)
        self.assertEqual(set(empty), set(PROFILES))
        self.assertTrue(all(s.employees == 0 and s.attrition_rate is None for s in empty.values()))

    def test_missing_and_unknown_categories(self):
        sample = self.rows.iloc[[0]].copy()
        sample["YearsAtCompany"] = np.nan
        sample["JobRole"] = np.nan
        expected = self.rows.iloc[[0]].copy()
        expected["YearsAtCompany"] = 5
        expected["JobRole"] = "Sales Executive"
        np.testing.assert_array_equal(
            clustering.transform(self.params, sample), clustering.transform(self.params, expected)
        )
        sample["JobRole"] = "Unknown role"
        encoded = clustering.transform(self.params, sample)[0]
        role_block = [i for i, name in enumerate(self.params["encoded"]) if name.startswith("cat__JobRole_")]
        self.assertTrue(np.all(encoded[role_block] == 0))

    def test_boundary_tie_and_small_perturbations(self):
        centers = np.asarray(self.params["centers"])
        delta = centers[2] - centers[0]
        midpoint = (centers[0] + centers[2]) / 2
        # The original runtime chose 2 at this synthetic midpoint. Portable
        # inference uses the lowest ID on an exact computed tie.
        points = [midpoint - 1e-12 * delta, midpoint, midpoint + 1e-12 * delta]
        np.testing.assert_array_equal(clustering.nearest_cluster(self.params, np.asarray(points)), [0, 0, 2])

    def test_unavailable_model_does_not_raise_in_employee_path(self):
        with patch.object(clustering, "load_parameters", side_effect=FileNotFoundError("missing parameters")):
            with self.assertLogs("src.clustering", level="WARNING"):
                self.assertIsNone(clustering.assign_employee(self.rows.iloc[0].to_dict()))

    def test_export_contains_only_portable_metadata_and_parameters(self):
        exported = json.loads(clustering.MODEL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(exported["source_sha256"], "c263afb28ea5684c3e46cda4d1e364cd61614fdcbe9eec8ed6e7af891b59344c")
        self.assertEqual(np.asarray(exported["centers"]).shape, (4, 22))
