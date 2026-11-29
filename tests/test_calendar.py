"""Focused regression tests for timestamp and feature leakage errors."""

import unittest

import numpy as np
import pandas as pd

from src.model import design


class CalendarTest(unittest.TestCase):
    def sample(self):
        dates = pd.date_range("2010-01-01", periods=30)
        return pd.DataFrame(
            {"kwh": np.arange(30.0), "weekpart": "Weekday", "season": "Winter"}, index=dates
        )

    def test_today_cannot_change_own_inputs(self):
        days = self.sample()
        before = design(days)
        when = days.index[15]
        days.loc[when, "kwh"] = 999
        after = design(days)
        for feature in ["lag1", "lag7", "mean7"]:
            self.assertEqual(before.at[when, feature], after.at[when, feature])

    def test_missing_day_cannot_become_zero_or_shorten_lag(self):
        days = self.sample().drop(pd.Timestamp("2010-01-10"))
        clean = design(days)
        self.assertNotIn(pd.Timestamp("2010-01-17"), clean.index)
        self.assertEqual(clean.at["2010-01-18", "lag7"], 10.0)
