"""Produce the printable results brief from the checked-in analysis outputs."""

from pathlib import Path

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
styles = getSampleStyleSheet()
for name, size, lead, col in [
    ("TitlePower", 30, 34, "#123C42"),
    ("SectionPower", 18, 22, "#12676B"),
    ("TagPower", 10, 14, "#487576"),
    ("BodyPower", 11, 16, "#244144"),
]:
    styles.add(
        ParagraphStyle(
            name,
            fontName="Helvetica-Bold" if name in ("TitlePower", "SectionPower") else "Helvetica",
            fontSize=size,
            leading=lead,
            textColor=HexColor(col),
            spaceAfter=9,
        )
    )


def build():
    """Lay out three pages covering data quality, regression and high-use alerts."""
    story = []

    def add(t, style="BodyPower"):
        story.append(Paragraph(t, styles[style]))

    def table(rows):
        t = Table(rows, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), HexColor("#164B51")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#FFFFFF")),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [HexColor("#EAF3EF"), HexColor("#FFFFFF")],
                    ),
                    ("FONTSIZE", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        story.extend([t, Spacer(1, 10)])

    def figure(file, w):
        im = Image(str(ROOT / "figures" / file))
        im.drawHeight = im.drawHeight * w / im.drawWidth
        im.drawWidth = w
        story.append(im)

    metrics = pd.read_csv(ROOT / "results/metrics.csv")
    add("INDIVIDUAL DATA ANALYSIS PROJECT   /   DAS HIMEL", "TagPower")
    add("Forecasting household electricity use", "TitlePower")
    add(
        "Can past consumption predict tomorrow’s total, and how reliably can we flag unusually high days?"
    )
    add("The meter record", "SectionPower")
    add(
        "The source covers one home in Sceaux, France, from December 2006 to November 2010. The pipeline streams 2,075,259 timestamped records, converts minute-average kW to kWh and aggregates them into four six-hour periods. It found 25,979 missing readings and zero duplicate timestamps."
    )
    table(
        [
            ["Coverage stage", "Days"],
            ["Calendar dates", "1,442"],
            ["Complete measured daily totals", "1,358"],
            ["Complete day and previous seven days", "909"],
            ["Earlier dates for final model fitting", "742"],
            ["Untouched forecast evaluation", "167"],
        ]
    )
    add("What changes with the calendar?", "SectionPower")
    add(
        "Before the test period, median daily use was 29.76 kWh on weekends and 25.23 on weekdays. Weekend afternoon use was higher (9.11 versus 4.64 kWh), while morning use was lower (6.37 versus 8.53). Median daily use ranged from 17.67 kWh in summer to 32.92 in winter. These patterns motivate calendar features."
    )
    add("Source and scope", "SectionPower")
    add(
        "Georges Hebrail and Alice Berard, Individual Household Electric Power Consumption, UCI Machine Learning Repository (CC BY 4.0). DOI: 10.24432/C58K54. Kaggle also distributes the dataset. Conclusions apply to this meter and period."
    )
    story.append(PageBreak())
    add("DAY-AHEAD FORECAST", "TagPower")
    add("The weekly average was hard to beat", "TitlePower")
    add(
        "Three expanding-window validation folds selected the multiple linear model by mean fold MAE (4.911 kWh, versus 4.914 for random forest). Features used yesterday, the same weekday last week, the previous seven-day mean, day type and annual seasonality. The seven-day mean had the strongest Pearson correlation among the usage features with target demand (r = 0.69 on eligible development days)."
    )
    reg = metrics[metrics.task == "regression"].sort_values("MAE")
    table(
        [["Holdout model", "MAE (kWh)", "RMSE (kWh)", "R²"]]
        + [[r.model, f"{r.MAE:.2f}", f"{r.RMSE:.2f}", f"{r.R2:.2f}"] for r in reg.itertuples()]
    )
    figure("test_forecasts.png", 460)
    add(
        "The preselected model beat yesterday’s reading by 0.48 kWh/day on average. The seven-day mean beat the selected model by 0.22 kWh/day. Weekend errors for the selected model averaged 5.04 kWh, versus 3.45 on weekdays."
    )
    story.append(PageBreak())
    add("HIGH-USE ALERTS", "TagPower")
    add("Accuracy hides missed high days", "TitlePower")
    add(
        "High use means at least 31.90 kWh, the 75th percentile among eligible days before July 2009. We froze this definition before validation and used a 0.5 alert threshold. Multivariable logistic regression won validation by mean F1."
    )
    cls = metrics[metrics.task == "classification"]
    table(
        [["Holdout model", "Accuracy", "Recall", "F1", "ROC AUC"]]
        + [
            [r.model, f"{r.accuracy:.1%}", f"{r.recall:.1%}", f"{r.F1:.2f}", f"{r.AUC:.2f}"]
            for r in cls.itertuples()
        ]
    )
    figure("high_use_alerts.png", 270)
    add(
        "Three of six alerts were correct. Fifteen high-use days passed without an alert. The majority baseline achieved the same accuracy by predicting usual use every day. A different alert threshold could trade false alarms for better recall; it would need a separate validation exercise."
    )
    add("Limits and interpretation", "SectionPower")
    add(
        "Only 167 dates in the April-to-November holdout met the completeness rules, with 18 high-use days and no winter dates. Excluding days around outages may change the mix of dates scored. Historical lags become available one day at a time. These results do not establish generalization to other households or a multi-day horizon."
    )
    doc = SimpleDocTemplate(
        str(ROOT / "Project_Report.pdf"),
        pagesize=A4,
        leftMargin=19 * mm,
        rightMargin=19 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="Forecasting household electricity use",
    )
    doc.build(story)


if __name__ == "__main__":
    build()
