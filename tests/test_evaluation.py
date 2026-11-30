"""Checks for evaluation conditions and unbiased sample retention."""

import unittest

import numpy as np

from mosi_mvp.evaluation import condition_summary, evaluate_predictions, make_conditions, metrics, summarize_runs


class MissingnessTests(unittest.TestCase):
    def test_masks_are_reproducible_nested_and_retain_all_missing(self):
        conditions = make_conditions(1000, seed=4)
        repeat = make_conditions(1000, seed=4)
        self.assertEqual(len(conditions), 8)
        for key, mask in conditions.items():
            self.assertEqual(mask.shape, (1000, 3))
            self.assertEqual(mask.dtype, np.bool_)
            np.testing.assert_array_equal(mask, repeat[key])
        self.assertTrue(conditions["complete"].all())
        for column, name in enumerate(("text", "audio", "vision")):
            expected = np.ones((1000, 3), dtype=bool)
            expected[:, column] = False
            np.testing.assert_array_equal(conditions[f"missing_{name}"], expected)
        for low, high in zip((0.1, 0.3, 0.5), (0.3, 0.5, 0.7)):
            self.assertTrue(np.all(conditions[f"random_{high:.1f}"] <= conditions[f"random_{low:.1f}"]))
        summary = condition_summary(conditions)
        self.assertGreater(summary["random_0.7"]["all_missing_count"], 0)
        self.assertEqual(summary["complete"]["missing_rate"], 0)
        self.assertEqual(summary["missing_text"]["available_text"], 0)

    def test_boundary_rates_and_bad_masks(self):
        masks = make_conditions(4, rates=(0, 1))
        self.assertTrue(masks["random_0.0"].all())
        self.assertFalse(masks["random_1.0"].any())
        with self.assertRaises(ValueError):
            make_conditions(0)
        with self.assertRaises(ValueError):
            make_conditions(5, rates=(1.1,))
        with self.assertRaises(ValueError):
            make_conditions(5, rates=(0.11, 0.12))
        with self.assertRaises(ValueError):
            condition_summary({"bad": np.ones((3, 3))})


class MetricTests(unittest.TestCase):
    def test_known_metrics(self):
        result = metrics(np.array([-1, 0, 1]), np.array([-2, 0, 2]))
        self.assertAlmostEqual(result["mae"], 2 / 3)
        self.assertAlmostEqual(result["rmse"], np.sqrt(2 / 3))
        self.assertAlmostEqual(result["pearson"], 1)
        self.assertEqual(result["n"], 3)
        self.assertIsNone(metrics(np.array([1, 2]), np.array([0, 0]))["pearson"])
        self.assertIsNone(metrics(np.array([1]), np.array([1]))["pearson"])
        self.assertIsNone(metrics(np.arange(686), np.full(686, 0.143443))["pearson"])

    def test_invalid_inputs_fail_without_silent_sample_removal(self):
        with self.assertRaises(ValueError):
            metrics(np.array([1, 2]), np.array([1]))
        with self.assertRaises(ValueError):
            metrics(np.array([1, 2]), np.array([1, np.nan]))
        with self.assertRaises(ValueError):
            metrics(np.array([]), np.array([]))

    def test_prediction_tables_and_seed_aggregation(self):
        masks = make_conditions(3, rates=(0.5,))
        targets = np.array([-1, 0, 1])
        predictions = {"model": {name: targets.copy() for name in masks}}
        rows = evaluate_predictions(targets, predictions, masks)
        self.assertEqual(len(rows), len(masks))
        self.assertTrue(all(row["n"] == 3 and row["mae"] == 0 for row in rows))
        summary = summarize_runs(rows + rows)
        self.assertTrue(all(row["runs"] == 2 and row["mae_std"] == 0 for row in summary))
        with self.assertRaises(ValueError):
            evaluate_predictions(targets[:2], predictions, masks)
        with self.assertRaises(ValueError):
            evaluate_predictions(targets, {"bad": {"complete": targets}}, masks)


if __name__ == "__main__":
    unittest.main()
