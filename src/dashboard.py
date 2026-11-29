"""Build the standalone dashboard from the same scored rows used in the report."""

import json
from pathlib import Path

import pandas as pd

from src.model import CLS, REG

ROOT = Path(__file__).resolve().parents[1]


def build():
    p = pd.read_csv(ROOT / "results/predictions.csv")
    selection = json.loads((ROOT / "results/selection.json").read_text())
    data = dict(
        rows=json.loads(p.to_json(orient="records", double_precision=5)),
        reg=REG,
        cls=CLS,
        selection=selection,
    )
    template = (ROOT / "dashboard/template.html").read_text()
    (ROOT / "Dashboard.html").write_text(
        template.replace("/*DATA*/", json.dumps(data)), encoding="utf-8"
    )


if __name__ == "__main__":
    build()
