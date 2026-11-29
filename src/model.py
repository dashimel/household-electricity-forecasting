"""Fit day-ahead forecasts, compare rolling validation folds and score a locked test."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["lag1", "lag7", "mean7", "weekend", "annual_sin", "annual_cos"]
REG = [
    "Yesterday",
    "Same weekday last week",
    "7-day mean",
    "Linear (one feature)",
    "Linear (multiple)",
    "Random forest",
]
CLS = ["Training majority", "Logistic (one feature)", "Logistic (multiple)"]
CUTS = pd.to_datetime(["2009-07-01", "2009-10-01", "2010-01-01", "2010-04-01"])
TEST = CUTS[-1]


def design(days):
    """Lag on a complete calendar index before filtering eligible forecast dates."""
    d = days.asfreq("D").copy()
    d["lag1"] = d.kwh.shift(1)
    d["lag7"] = d.kwh.shift(7)
    d["mean7"] = d.lag1.rolling(7, min_periods=7).mean()
    d["weekend"] = (d.index.dayofweek >= 5).astype(int)
    angle = 2 * np.pi * (d.index.dayofyear - 1) / 365.25
    d["annual_sin"], d["annual_cos"] = np.sin(angle), np.cos(angle)
    return d.dropna(subset=["kwh"] + FEATURES)


def predict(train, future, threshold):
    """Fit on earlier complete examples, then predict each date using known lags."""
    p = future[["kwh", "weekpart", "season"]].copy()
    p["high"] = (p.kwh >= threshold).astype(int)
    for name, feature in zip(REG[:3], ["lag1", "lag7", "mean7"]):
        p[name] = future[feature]
    for name, cols, model in [
        (REG[3], ["lag1"], LinearRegression()),
        (REG[4], FEATURES, LinearRegression()),
        (
            REG[5],
            FEATURES,
            RandomForestRegressor(n_estimators=200, min_samples_leaf=6, random_state=42, n_jobs=1),
        ),
    ]:
        model.fit(train[cols], train.kwh)
        p[name] = model.predict(future[cols])
    label = train.kwh.ge(threshold).astype(int)
    p[CLS[0]] = float(label.mean())
    for name, cols in zip(CLS[1:], [["lag1"], FEATURES]):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500))
        model.fit(train[cols], label)
        p[name] = model.predict_proba(future[cols])[:, 1]
    return p


def scores(p):
    """Use shared dates, kWh errors and class metrics at probability 0.5."""
    rows = []
    for name in REG:
        rows.append(
            dict(
                task="regression",
                model=name,
                n=len(p),
                MAE=mean_absolute_error(p.kwh, p[name]),
                RMSE=mean_squared_error(p.kwh, p[name]) ** 0.5,
                R2=r2_score(p.kwh, p[name]),
            )
        )
    for name in CLS:
        pred = (p[name] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(p.high, pred, labels=[0, 1]).ravel()
        rows.append(
            dict(
                task="classification",
                model=name,
                n=len(p),
                accuracy=accuracy_score(p.high, pred),
                balanced_accuracy=balanced_accuracy_score(p.high, pred),
                precision=precision_score(p.high, pred, zero_division=0),
                recall=recall_score(p.high, pred, zero_division=0),
                F1=f1_score(p.high, pred, zero_division=0),
                AUC=roc_auc_score(p.high, p[name]) if p.high.nunique() == 2 else np.nan,
                TN=tn,
                FP=fp,
                FN=fn,
                TP=tp,
            )
        )
    return pd.DataFrame(rows)


def run():
    """Select with expanding-window validation, refit once before the final holdout."""
    days = pd.read_csv(ROOT / "data/daily.csv", parse_dates=["date"], index_col="date")
    d = design(days)
    threshold = float(d.loc[d.index < CUTS[0], "kwh"].quantile(0.75))
    valid = []
    for start, end in zip(CUTS[:-1], CUTS[1:]):
        rows = scores(
            predict(d[d.index < start], d[(d.index >= start) & (d.index < end)], threshold)
        )
        valid.append(rows.assign(start=str(start.date()), end_exclusive=str(end.date())))
    validation = pd.concat(valid, ignore_index=True)
    result = ROOT / "results"
    validation.to_csv(result / "validation.csv", index=False)
    reg = validation.groupby("model").MAE.mean().idxmin()
    clf = validation.groupby("model").F1.mean().idxmax()
    p = predict(d[d.index < TEST], d[d.index >= TEST], threshold)
    p.to_csv(result / "predictions.csv", index_label="date")
    scores(p).to_csv(result / "metrics.csv", index=False)
    groups = []
    for col in ["season", "weekpart"]:
        for val, grp in p.groupby(col):
            selected = scores(grp)
            groups.append(selected[selected.model.isin([reg, clf])].assign(group=col, level=val))
    pd.concat(groups).to_csv(result / "subgroups.csv", index=False)
    summary = dict(
        selected_regressor=reg,
        selected_classifier=clf,
        high_threshold_kwh=threshold,
        eligible=len(d),
        train_days=int((d.index < TEST).sum()),
        test_days=len(p),
        test_start=str(TEST.date()),
        test_first_observed=str(p.index.min().date()),
        test_last_observed=str(p.index.max().date()),
    )
    (result / "selection.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(run())
