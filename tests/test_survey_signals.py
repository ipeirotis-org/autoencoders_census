"""Diagnostics must not depend on a model, a cloud client, or respondent labels."""

import json
import unittest

import numpy as np
import pandas as pd

from survey_signals import analyze_signals


def _ratings():
    """Four distinct traits with six questions each, two reverse keyed."""
    rng = np.random.default_rng(61)
    latent = rng.normal(3, 1.2, (420, 4))
    items = np.repeat(latent, 6, axis=1) + rng.normal(0, 0.38, (420, 24))
    items = np.clip(np.rint(items), 1, 5)
    items[:, ::3] = 6 - items[:, ::3]
    items[-60:] = rng.integers(1, 6, size=(60, 24))
    return pd.DataFrame(items)


class SurveySignalsTest(unittest.TestCase):
    def test_signed_groups_and_separation(self):
        data = _ratings()
        data.index = pd.Index([100 + i // 2 for i in range(len(data))], name="duplicated")
        original = data.copy()
        summary, rows = analyze_signals(data)
        json.dumps(summary, allow_nan=False)
        pd.testing.assert_frame_equal(data, original)
        pd.testing.assert_index_equal(rows.index, data.index)
        self.assertEqual(list(rows.columns), ["straightlined", "auto_rpr"])
        self.assertEqual(summary["dependency"]["level"], "strong")
        auto = summary["auto_rpr"]
        self.assertTrue(auto["available"])
        self.assertEqual((auto["groups"], auto["items"], auto["resamples"]), (4, 24, 32))
        self.assertEqual(auto["scored_rows"], rows.auto_rpr.notna().sum())
        self.assertGreater(auto["scored_rows"], 400)
        self.assertTrue(rows.auto_rpr.dropna().between(-1, 1).all())
        self.assertGreater(rows.auto_rpr.iloc[:-60].median(), 0.9)
        self.assertLess(rows.auto_rpr.iloc[-60:].median(), 0.5)
        again, repeated = analyze_signals(data)
        self.assertEqual(summary, again)
        pd.testing.assert_frame_equal(rows, repeated)

    def test_high_cardinality_and_missing(self):
        data = _ratings()
        data.iloc[0] = 4
        data.iloc[1] = 4
        data.iloc[1, 5] = np.nan
        data.iloc[2, :] = np.nan
        data.iloc[3, :12] = np.nan
        data.iloc[4, 1] = np.nan
        data["id"] = np.arange(len(data))
        data["constant"] = "test"
        data["empty"] = np.nan
        summary, rows = analyze_signals(data)
        self.assertEqual(summary["dependency"]["columns_used"], 24)
        self.assertEqual(summary["straightlining"]["flagged_rows"], 1)
        self.assertTrue(rows.straightlined.iloc[0])
        self.assertTrue(rows.auto_rpr.iloc[:4].isna().all())
        self.assertTrue(np.isfinite(rows.auto_rpr.iloc[4]))
        # Missing values can cause a mixture of text such as "4" and "4.0".
        data[0] = data[0].astype("Int64")
        as_text, text_rows = analyze_signals(data.astype("string"))
        self.assertEqual(summary["straightlining"], as_text["straightlining"])
        pd.testing.assert_frame_equal(rows, text_rows)

    def test_no_reliability_for_unordered_or_disjoint_codes(self):
        for values in (["red", "green", "blue", "pink", "grey"], [1, 3, 5, 7, 9]):
            mapping = dict(enumerate(values, start=1))
            data = _ratings().apply(lambda col: col.map(mapping))
            summary, rows = analyze_signals(data)
            self.assertEqual(summary["dependency"]["level"], "strong")
            self.assertFalse(summary["auto_rpr"]["available"])
            self.assertTrue(rows.auto_rpr.isna().all())

    def test_independence_and_insufficient_structure(self):
        noise = pd.DataFrame(np.random.default_rng(4).integers(1, 6, (500, 30)))
        summary, rows = analyze_signals(noise)
        self.assertEqual(summary["dependency"]["level"], "weak")
        self.assertFalse(summary["auto_rpr"]["available"])
        self.assertTrue(rows.auto_rpr.isna().all())
        result, _ = analyze_signals(_ratings().iloc[:, :12])
        self.assertEqual(result["auto_rpr"]["groups"], 2)
        self.assertFalse(result["auto_rpr"]["available"])

    def test_abstains_on_insufficient_or_sparse_data(self):
        sparse = pd.DataFrame(np.full((300, 12), np.nan))
        sparse.iloc[:20] = _ratings().iloc[:20, :12]
        for data in (pd.DataFrame(), _ratings().iloc[:80], sparse, _ratings().iloc[:, :1]):
            summary, rows = analyze_signals(data)
            json.dumps(summary, allow_nan=False)
            self.assertEqual(summary["dependency"]["level"], "limited")
            self.assertIsNone(summary["dependency"]["score"])
            self.assertFalse(summary["auto_rpr"]["available"])
            self.assertTrue(rows.auto_rpr.isna().all())
            self.assertFalse(rows.straightlined.any())

    def test_complete_straightlining_compares_labels(self):
        data = pd.DataFrame([["yes"] * 10, ["no"] * 10, ["yes", "no"] * 5, [None] * 10])
        # Keep the first two rows, with other rows establishing both options.
        summary, rows = analyze_signals(data)
        self.assertEqual(rows.straightlined.tolist(), [True, True, False, False])
        self.assertTrue(summary["straightlining"]["available"])
        summary, rows = analyze_signals(data.iloc[:, :9])
        self.assertFalse(summary["straightlining"]["available"])
        self.assertFalse(rows.straightlined.any())
        # Equal per-column factor codes do not imply equal answers.
        data[8] = data[8].map({"yes": "Y", "no": "N"})
        self.assertFalse(analyze_signals(data)[1].straightlined.any())

    def test_bounds_do_not_limit_straightlining(self):
        data = pd.DataFrame(np.random.default_rng(11).integers(0, 2, (4150, 99)))
        data.iloc[-2] = 1
        data.iloc[-1] = 1
        data.iloc[-1, -1] = 0
        summary, rows = analyze_signals(data)
        self.assertEqual(summary["dependency"]["rows_used"], 4096)
        self.assertEqual(summary["dependency"]["columns_used"], 96)
        self.assertEqual(summary["straightlining"]["items"], 99)
        self.assertEqual(rows.straightlined.iloc[-2:].tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
