#!/usr/bin/env python3
"""Stdlib-only tests for HF dataset publish target logic (past-24h daily)."""
import sys, unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hf_dataset_publish import daily_targets


class DailyTargets(unittest.TestCase):
    def test_past_24h_only_yesterday(self):
        # Published through Jan 2, run on Jan 3 SGT -> only Jan 2 is already
        # in; run on Jan 4 -> only Jan 3 (past 24h), never a range.
        self.assertEqual(
            daily_targets(date(2027, 1, 2), date(2027, 1, 3)),
            [date(2027, 1, 3)])

    def test_already_published_noop(self):
        self.assertEqual(daily_targets(date(2027, 1, 2), date(2027, 1, 2)), [])
        self.assertEqual(daily_targets(date(2027, 1, 3), date(2027, 1, 2)), [])

    def test_older_gap_fails_closed(self):
        with self.assertRaises(ValueError):
            daily_targets(date(2027, 1, 2), date(2027, 1, 5))

    def test_explicit_single_date_backfill(self):
        self.assertEqual(
            daily_targets(date(2027, 1, 5), date(2027, 1, 5),
                          explicit=date(2027, 1, 3)),
            [date(2027, 1, 3)])

    def test_explicit_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            daily_targets(date(2027, 1, 2), date(2027, 1, 2),
                          explicit=date(2026, 12, 31))
        with self.assertRaises(ValueError):
            daily_targets(date(2027, 1, 2), date(2027, 1, 2),
                          explicit=date(2027, 1, 3))


if __name__ == "__main__":
    unittest.main()
