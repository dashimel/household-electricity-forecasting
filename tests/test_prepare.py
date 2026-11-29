"""Exercise the ingestion boundary with small, known meter archives."""

import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from src.prepare import prepare


class MeterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def process(self, dates, power, chunk_size=360):
        """Build a tiny copy of the raw file layout and run the real pipeline."""
        frame = pd.DataFrame(
            {
                "Date": dates.strftime("%d/%m/%Y"),
                "Time": dates.strftime("%H:%M:%S"),
                "Global_active_power": power,
            }
        )
        archive = self.root / "meter.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("household_power_consumption.txt", frame.to_csv(sep=";", index=False))
        return prepare(archive, self.root, chunk_size)

    def test_one_kw_for_a_day_produces_24_kwh(self):
        audit = self.process(pd.date_range("2010-01-01", periods=1440, freq="min"), 1.0)
        daily = pd.read_csv(self.root / "data/daily.csv")
        self.assertEqual(audit["complete_days"], 1)
        self.assertAlmostEqual(daily.at[0, "kwh"], 24.0)
        self.assertAlmostEqual(daily.at[0, "evening"], 6.0)

    def test_partial_archive_retains_all_period_columns_and_no_target(self):
        audit = self.process(pd.date_range("2010-01-01", periods=3, freq="min"), ["?", -1, 2])
        day = pd.read_csv(self.root / "data/daily.csv").iloc[0]
        self.assertEqual(audit["missing_readings"], 1)
        self.assertEqual(audit["negative_readings"], 1)
        self.assertEqual(day.valid_minutes, 1)
        self.assertTrue(day[["night", "morning", "afternoon", "evening", "kwh"]].isna().all())

    def test_duplicate_at_chunk_boundary_is_rejected(self):
        dates = pd.DatetimeIndex(["2010-01-01 00:00", "2010-01-01 00:01", "2010-01-01 00:01"])
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.process(dates, 1.0, chunk_size=2)
