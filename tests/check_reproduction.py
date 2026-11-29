"""Rebuild model results in an isolated folder and compare them with the release."""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import model  # noqa: E402


def verify():
    """Compare all numerical exports with a small cross-platform tolerance."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "data").mkdir()
        (root / "results").mkdir()
        shutil.copy(ROOT / "data/daily.csv", root / "data/daily.csv")
        with patch.object(model, "ROOT", root):
            actual = model.run()
        assert actual == json.loads((ROOT / "results/selection.json").read_text())
        for name in ["metrics", "predictions", "validation", "subgroups"]:
            expected = pd.read_csv(ROOT / f"results/{name}.csv")
            result = pd.read_csv(root / f"results/{name}.csv")
            pd.testing.assert_frame_equal(expected, result, rtol=1e-6, atol=1e-7)
    print("Verified selection, holdout predictions, fold metrics and subgroup scores.")


if __name__ == "__main__":
    verify()
