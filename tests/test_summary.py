"""Regression tests for the offline examples and archive safeguards."""

import unittest
from unittest.mock import patch

import summarize
import verify_package


class SummaryTests(unittest.TestCase):
    def test_agreements_and_hindsight(self):
        self.assertEqual(summarize.original_opportunity(), (1383, 1413, 273, 290))

    def test_success_counts_and_interval(self):
        counts, n, gain, low, high, projects = summarize.deep_swe()
        self.assertEqual((n, projects), (1926, 86))
        self.assertEqual(counts, {"named": 932, "anonymous": 925, "global": 958})
        self.assertAlmostEqual(gain, 7 / 1926, places=12)
        self.assertAlmostEqual(low, -0.010882016036655, places=12)
        self.assertAlmostEqual(high, 0.018903658096814, places=12)

    def test_terminal_pair_comparisons(self):
        targeting, deployment, reversals, pairs = summarize.terminal_pairs()
        self.assertEqual((reversals, pairs), (238, 406))
        self.assertAlmostEqual(targeting, 0.012892033534599, places=12)
        self.assertAlmostEqual(deployment, -0.008508515675717, places=12)

    def test_invalid_success_rates(self):
        for rate in ("-1", "1.1", "0.5", "nan"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                summarize.successes(rate, 3)

    def test_duplicate_issue(self):
        unit = next(summarize.records("scores/units_greedy_complete.csv"))
        with patch.object(summarize, "records", return_value=[unit, unit]):
            with self.assertRaisesRegex(ValueError, "Duplicate decision"):
                summarize.original_opportunity()

    def test_missing_pair(self):
        pairs = list(summarize.records("extension/checks/reversals.csv", "hub_tb"))
        with patch.object(summarize, "records", return_value=pairs[1:]):
            with self.assertRaisesRegex(ValueError, "Missing or repeated"):
                summarize.terminal_pairs()

    def test_published_results_are_pinned(self):
        released = verify_package.expected_hashes(results_only=True)
        current = verify_package.expected_hashes(results_only=False)
        self.assertIn("extension/tables/intervals.csv", released)
        self.assertIn("extension/checks/pair_concentration.csv", released)
        self.assertIn("extension/Pair-explorer.html", released)
        self.assertEqual(len(released), 113)
        for filename, digest in released.items():
            self.assertEqual(current[filename], digest)


if __name__ == "__main__":
    unittest.main()
