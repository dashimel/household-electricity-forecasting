# Forecasting household electricity use
Individual project · Das Himel

**Question.** Can a day-ahead forecast beat simple household usage rules, and can we flag unusually high days? The study covers one meter in Sceaux, France. A one-day-ahead forecast uses measurements through the previous calendar day.

## Open the project
1. Unzip the entire submission. Open **Project_Report.pdf** for the three-page findings brief.
2. Open **Dashboard.html** in a modern browser. Everything runs offline. Switch from Daily energy to High-use alert. Compare the selected model with a weekly average or majority baseline, then filter by month or weekday/weekend. The scored-day count and metrics update together. Expand daily values to download the filtered predictions.
3. Open **Electricity_Forecasting.ipynb** in Jupyter or VS Code. It contains the executed analysis, figures and all 14 adapted sample exercises. All paths are relative to the project root.

## Reproduce (Python 3.12)
Run from the folder containing this README. The archive includes the original zipped data and a compact daily CSV. The notebook can run using the daily CSV without the raw pipeline.
~~~
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/prepare.py
python -m src.model
python -m unittest discover -s tests
python -m jupyter lab Electricity_Forecasting.ipynb
~~~
Use **Restart Kernel and Run All Cells**, then save the notebook. This refreshes all analysis figures and model outputs. Finish with:
~~~
python -m src.dashboard
python -m src.report
~~~
The random forest has a fixed seed and runs single-threaded. The source records dates in local clock time. We use its published sequence and calendar dates, without inferring timezone offsets. Percentages and errors in the PDF refer to this dataset and evaluation protocol.

## Deliverables against the rubric

| Rubric | Evidence |
|---|---|
| Data engineering · 30% | src/prepare.py reads three necessary raw columns in chunks, parses numeric/time keys, validates timestamp order across chunks, counts missing or invalid observations, standardizes six-hour and daily units, preserves gaps and exports data/daily.csv and results/audit.json. It fails on ambiguous duplicate times. There is one household, so there are no mismatched country entities. |
| Analytical depth · 30% | Executed notebook, 3 expanding validation folds and later holdout, 6 continuous forecasts and 3 high-day classifiers, chronological feature construction, correlation, subgroup error and confusion matrix. Full results are in results/. |
| Dashboard · 20% | Standalone HTML with task switch, model/month/day-type filters, date-level chart, recalculated model comparisons, accessible tabular values and CSV export. |
| Code quality and collaboration · 20% | Distinct feature branches, explicit merge commits, documented functions, pinned analytical dependencies, leakage and calendar-gap tests. Individual work is recorded with a single build identity. |

## Sample notebook crosswalk

| Original exercise | Electricity equivalent |
|---|---|
| Initial inspection and preparation | Preview rows, column names, types, summary statistics, units, missing-value handling, derived groups and audit counts |
| 1–2. Group percentages and category counts | Weekday/weekend shares, grouped counts by season, bar chart |
| 3–4. Finish-time and split histograms | Daily kWh by day type and four six-hour energy distributions |
| 5–6. Grouped finish and split boxplots | Seasonal weekday/weekend boxplots for daily and block totals |
| 7–8. Scatterplots and Pearson correlation | Yesterday and trailing week versus the next day, plus correlation matrix |
| 9–10. Univariate and multivariate linear models | Yesterday alone versus six lag/calendar features |
| 11. Subgroup predictability | Holdout error by season and weekday/weekend |
| 12–13. Univariate and multivariate logistic models | High-use classification from yesterday alone versus six predictors |
| 14. Classification predictability by subset | Subgroup recall, F1, true positives and misses |

## Evaluation details
- Pre-test exploratory plots use dates before 1 April 2010. Every scored target and its previous seven days require complete readings. Missing intervals never become zero energy.
- Three validation windows span Jul–Sep 2009, Oct–Dec 2009 and Jan–Mar 2010. Fit expands at each cutoff. Regression selection minimizes mean fold MAE; classification selection maximizes mean fold F1. Candidate settings are fixed.
- The final models fit all eligible dates through March 2010. Predictions on later dates use only that date's available lagged values and known calendar features. A target-day six-hour block must never be used as a predictor.
- High-use threshold: upper quartile of eligible days before July 2009. Labels at or above 31.9 kWh are positive. A fitted probability of 0.5 triggers an alert. No threshold tuning on the test set.
- CV metrics weight each fold equally. Test metrics weight scored days equally. MAE and RMSE are kWh/day. R², F1 and ROC AUC are unitless. ROC AUC is unavailable for a group containing just one class. Review counts before interpreting small subgroup metrics.

## Files and history
- data/raw/power.zip: original, attributed UCI archive, included in the submission ZIP. data/daily.csv: cleaned calendar-day table with validity counts, period totals, daily kWh, day type and season.
- results/: audit and model selection JSON; fold scores, final scores, day-level predictions and subgroup scores in CSV. Classifier columns in predictions.csv contain probabilities.
- dashboard/template.html and src/dashboard.py: source template and offline builder. src/report.py: results brief builder. figures/: notebook chart outputs.
- repository.bundle: portable full Git branches and merge history. To inspect or continue: run `git clone repository.bundle electricity-history`, then `git -C electricity-history log --all --graph --oneline --decorate`. Copy data/raw/power.zip into the clone, or let prepare.py download it. The release ZIP includes raw data separately to keep the Git history small.

## Data and attribution
Georges Hebrail and Alice Berard (2006), *Individual Household Electric Power Consumption*. UCI Machine Learning Repository. [Dataset and documentation](https://doi.org/10.24432/C58K54) · [Kaggle mirror](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This build uses the original UCI ZIP. SHA-256 is recorded in results/audit.json. Changes include aggregation, derived features, figures and statistical models. The sample London marathon notebook supplied the teaching structure. Its race data are outside this project.

## Code review and quality evidence
See [CONTRIBUTING.md](CONTRIBUTING.md) for branch history, local checks and the review workflow. The automated suite covers meter units, partial data, duplicate timestamps across chunks, calendar gaps and future-data leakage. The reproduction check compares a fresh model run against the published outputs.
