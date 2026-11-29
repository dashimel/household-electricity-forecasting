"""Stream the original UCI meter file and retain auditable calendar-day totals."""

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
PERIODS = ["night", "morning", "afternoon", "evening"]


def prepare(archive: Path, output_dir: Path = ROOT, chunk_size: int = 150_000):
    """Validate minute keys across chunks. Only complete days receive targets."""
    parts = []
    last = None
    rows = gaps = missing = negative = 0
    with zipfile.ZipFile(archive) as z, z.open("household_power_consumption.txt") as stream:
        for chunk in pd.read_csv(
            stream,
            sep=";",
            usecols=["Date", "Time", "Global_active_power"],
            na_values=["?"],
            chunksize=chunk_size,
        ):
            times = pd.to_datetime(chunk.Date + " " + chunk.Time, format="%d/%m/%Y %H:%M:%S")
            delta = times.diff().dt.total_seconds().copy()
            if last is not None:
                delta.iloc[0] = (times.iloc[0] - last).total_seconds()
            if (delta.dropna() <= 0).any() or (delta.dropna() % 60 != 0).any():
                raise ValueError("Meter file contains repeated, unordered or irregular time keys.")
            gaps += int(((delta.dropna() / 60) - 1).sum())
            last = times.iloc[-1]
            power = pd.to_numeric(chunk.Global_active_power, errors="coerce")
            missing += int(power.isna().sum())
            negative += int((power < 0).sum())
            rows += len(chunk)
            frame = pd.DataFrame(
                {
                    "date": times.dt.normalize(),
                    "period": times.dt.hour // 6,
                    "kwh": power.where(power >= 0) / 60,
                }
            )
            parts.append(frame.groupby(["date", "period"]).kwh.agg(["sum", "count", "size"]))
    blocks = pd.concat(parts).groupby(level=[0, 1]).sum()
    complete = blocks["sum"].where(blocks["count"].eq(360)).unstack().reindex(columns=range(4))
    complete.columns = PERIODS
    totals = blocks.groupby(level=0)[["count", "size"]].sum()
    days = (
        totals.join(complete)
        .asfreq("D")
        .rename(columns={"count": "valid_minutes", "size": "recorded_minutes"})
    )
    days["kwh"] = days[PERIODS].sum(axis=1, min_count=4)
    days["weekpart"] = days.index.dayofweek.map(lambda i: "Weekend" if i >= 5 else "Weekday")
    days["season"] = days.index.month.map(
        lambda m: ["Winter", "Spring", "Summer", "Autumn"][(m % 12) // 3]
    )
    days.index.name = "date"
    for folder in ["data", "results"]:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
    days.to_csv(output_dir / "data/daily.csv", float_format="%.8f")
    audit = dict(
        rows=rows,
        missing_readings=missing,
        negative_readings=negative,
        absent_minutes_inside_range=gaps,
        duplicate_timestamps=0,
        calendar_days=len(days),
        complete_days=int(days.kwh.notna().sum()),
        incomplete_days=int(days.kwh.isna().sum()),
        first_date=str(days.index.min().date()),
        last_date=str(days.index.max().date()),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    )
    (output_dir / "results/audit.json").write_text(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/raw/power.zip")
    args = parser.parse_args()
    if not args.archive.exists():
        args.archive.parent.mkdir(exist_ok=True, parents=True)
        temp = args.archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, temp)
        temp.replace(args.archive)
    print(prepare(args.archive))
