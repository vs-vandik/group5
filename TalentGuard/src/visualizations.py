"""Altair charts for TalentGuard.

This module has no web-framework dependency: every function returns an
Altair chart, and the Shiny pages display it with shinywidgets'
``@render_altair``. Pass each chart through :func:`finalize` before
returning it so it fills its card and uses the app's fonts and colours.

One colour vocabulary is used across the whole app:

* blue   - employees who stayed (and single-series model charts)
* orange - employees who left, and attrition rates
* green / amber / red - Low / Medium / High risk, always shown together
  with an icon and a text label so colour never carries meaning alone
* red vs. blue - factors that raise vs. lower an individual's risk
* red / amber / teal / navy - the four employee profiles, always labelled
  by name in the chart
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from src.preprocessing import (
    POSITIVE_CLASS,
    TARGET,
    attrition_summary,
    display_name,
    display_value,
    is_ordered,
    ordered_values,
)

_COLORS = {
    "series1": "#257de0",
    "stayed": "#257de0",
    "left": "#f47230",
    "increase": "#ec4647",
    "decrease": "#257de0",
    "ink": "#191919",
    "muted": "#666666",
    "axis": "#c2c2c2",
    "track": "#e7e7e7",
    "surface": "#ffffff",
    "ramp": ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
    "text_on_strong": "#ffffff",
    "text_on_weak": "#191919",
}

# Same stack as the app's Bootstrap theme (pages/common.py).
CHART_FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

STATUS_COLORS = {"Low": "#0aac23", "Medium": "#fbb315", "High": "#dc3c3d"}

# Employee profiles (cluster IDs), matching the colours in the project presentation.
PROFILE_COLORS = {0: "#dc3c3d", 1: "#e9a31b", 2: "#2a9d8f", 3: "#1f3a5f"}

_STATUS_DOMAIN = ["Stayed", "Left"]


def palette() -> dict:
    """Colour tokens shared by every chart."""
    return _COLORS


def _status_scale(c: dict) -> alt.Scale:
    return alt.Scale(domain=_STATUS_DOMAIN, range=[c["stayed"], c["left"]])


def _with_status(df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.where(df[TARGET].eq(POSITIVE_CLASS), "Left", "Stayed"), index=df.index)


def _band_axis() -> alt.Axis:
    return alt.Axis(labelLimit=220, ticks=False, domain=False)


# --------------------------------------------------------------------------
# Workforce charts
# --------------------------------------------------------------------------
def attrition_rate_bars(df: pd.DataFrame, column: str, company_rate: float | None = None) -> alt.LayerChart:
    """Attrition rate per value of `column`.

    Nominal categories are ranked by rate; ordered ones (age bands, survey
    scales...) keep their natural order. The highest bar is labelled and a
    thin rule marks the company-wide rate.
    """
    c = palette()
    data = attrition_summary(df, column)
    order = data["Label"].tolist()
    if not is_ordered(column):
        order = data.sort_values("AttritionRate", ascending=False)["Label"].tolist()

    x_max = max(data["AttritionRate"].max(), company_rate or 0, 0.05) * 1.2
    y = alt.Y("Label:N", sort=order, title=None, scale=alt.Scale(paddingInner=0.35), axis=_band_axis())
    x = alt.X(
        "AttritionRate:Q",
        title="Attrition rate",
        scale=alt.Scale(domain=[0, x_max], nice=False),
        axis=alt.Axis(format="%", tickCount=4),
    )
    tooltip = [
        alt.Tooltip("Label:N", title=display_name(column)),
        alt.Tooltip("AttritionRate:Q", title="Attrition rate", format=".1%"),
        alt.Tooltip("Leavers:Q", title="Leavers"),
        alt.Tooltip("Headcount:Q", title="Headcount"),
    ]
    bars = alt.Chart(data).mark_bar(color=c["left"], cornerRadiusEnd=4).encode(y=y, x=x, tooltip=tooltip)
    top_label = (
        alt.Chart(data.nlargest(1, "AttritionRate"))
        .mark_text(align="left", dx=6, color=c["ink"], fontWeight="bold")
        .encode(y=y, x=x, text=alt.Text("AttritionRate:Q", format=".1%"))
    )
    layers = [bars, top_label]
    if company_rate is not None:
        reference = pd.DataFrame({"AttritionRate": [company_rate], "Label": ["Company average"]})
        layers.append(
            alt.Chart(reference)
            .mark_rule(color=c["ink"], strokeWidth=1.5)
            .encode(
                x=x,
                tooltip=[
                    alt.Tooltip("Label:N", title="Reference"),
                    alt.Tooltip("AttritionRate:Q", title="Attrition rate", format=".1%"),
                ],
            )
        )
    return alt.layer(*layers).properties(height=max(60, 28 * len(data)))


def headcount_bars(df: pd.DataFrame, column: str) -> alt.Chart:
    """Stacked headcount of stayers and leavers per value of `column`."""
    c = palette()
    counts = (
        df.assign(Status=_with_status(df))
        .groupby([column, "Status"])
        .size()
        .reset_index(name="Employees")
    )
    counts["Label"] = [display_value(column, v) for v in counts[column]]
    counts["StackOrder"] = counts["Status"].map({"Stayed": 0, "Left": 1})
    if is_ordered(column):
        order = [display_value(column, v) for v in ordered_values(df, column)]
    else:
        order = counts.groupby("Label")["Employees"].sum().sort_values(ascending=False).index.tolist()

    return (
        alt.Chart(counts)
        .mark_bar(stroke=c["surface"], strokeWidth=2)
        .encode(
            y=alt.Y("Label:N", sort=order, title=None, scale=alt.Scale(paddingInner=0.35), axis=_band_axis()),
            x=alt.X("Employees:Q", title="Employees", stack="zero"),
            color=alt.Color("Status:N", scale=_status_scale(c), legend=alt.Legend(orient="top", title=None)),
            order=alt.Order("StackOrder:Q"),
            tooltip=[
                alt.Tooltip("Label:N", title=display_name(column)),
                alt.Tooltip("Status:N"),
                alt.Tooltip("Employees:Q"),
            ],
        )
        .properties(height=max(60, 28 * len(order)))
    )


def leavers_vs_stayers_box(df: pd.DataFrame, column: str) -> alt.Chart:
    """Distribution of a numeric column for stayers vs. leavers."""
    c = palette()
    data = pd.DataFrame({column: df[column], "Status": _with_status(df)})
    return (
        alt.Chart(data)
        .mark_boxplot(
            size=26,
            extent=1.5,
            median={"color": c["surface"], "strokeWidth": 2},
            outliers={"size": 16, "opacity": 0.5},
            ticks=False,
        )
        .encode(
            x=alt.X(f"{column}:Q", title=display_name(column)),
            y=alt.Y("Status:N", sort=_STATUS_DOMAIN, title=None, axis=_band_axis()),
            color=alt.Color("Status:N", scale=_status_scale(c), legend=None),
        )
        .properties(height=140)
    )


def attrition_heatmap(df: pd.DataFrame, row: str, column: str, min_count: int = 10) -> alt.LayerChart:
    """Attrition rate for every combination of two dimensions.

    The dimension with more values goes on the rows so column labels stay
    readable. Cells with fewer than `min_count` employees are faded because
    their rate is too noisy to act on.
    """
    c = palette()
    if df[column].nunique() > df[row].nunique():
        row, column = column, row
    left = df[TARGET].eq(POSITIVE_CLASS)
    cells = left.groupby([df[row], df[column]]).agg(Headcount="size", Leavers="sum").reset_index()
    cells["AttritionRate"] = cells["Leavers"] / cells["Headcount"]
    cells["RowLabel"] = [display_value(row, v) for v in cells[row]]
    cells["ColLabel"] = [display_value(column, v) for v in cells[column]]
    cells["Reliable"] = cells["Headcount"] >= min_count

    def axis_order(dim: str) -> list[str]:
        if is_ordered(dim):
            return [display_value(dim, v) for v in ordered_values(df, dim)]
        ranked = attrition_summary(df, dim).sort_values("AttritionRate", ascending=False)
        return ranked["Label"].tolist()

    col_order, row_order = axis_order(column), axis_order(row)
    plot_height = max(120, 40 * len(row_order))
    # Plain Python float: numpy 2 scalars would be written into the Vega
    # expression below as "np.float64(...)", which the browser cannot parse.
    max_rate = float(max(cells["AttritionRate"].max(), 0.05))
    base = alt.Chart(cells).encode(
        x=alt.X(
            "ColLabel:N",
            sort=col_order,
            title=display_name(column),
            axis=alt.Axis(orient="top", labelAngle=0 if len(col_order) <= 5 else -35, labelLimit=140, ticks=False, domain=False),
        ),
        y=alt.Y("RowLabel:N", sort=row_order, title=display_name(row), axis=_band_axis()),
    )
    rect = base.mark_rect(stroke=c["surface"], strokeWidth=2, cornerRadius=3).encode(
        color=alt.Color(
            "AttritionRate:Q",
            title="Attrition rate",
            scale=alt.Scale(domain=[0, max_rate], range=c["ramp"]),
            # Keep the colour bar within the plot height so its labels are not clipped.
            legend=alt.Legend(format="%", orient="right", gradientLength=plot_height - 30),
        ),
        opacity=alt.condition(alt.datum.Reliable, alt.value(1.0), alt.value(0.35)),
        tooltip=[
            alt.Tooltip("RowLabel:N", title=display_name(row)),
            alt.Tooltip("ColLabel:N", title=display_name(column)),
            alt.Tooltip("AttritionRate:Q", title="Attrition rate", format=".1%"),
            alt.Tooltip("Leavers:Q", title="Leavers"),
            alt.Tooltip("Headcount:Q", title="Headcount"),
        ],
    )
    labels = base.mark_text(fontSize=12).encode(
        text=alt.Text("AttritionRate:Q", format=".0%"),
        color=alt.condition(
            alt.datum.AttritionRate > max_rate * 0.55,
            alt.value(c["text_on_strong"]),
            alt.value(c["text_on_weak"]),
        ),
    )
    return alt.layer(rect, labels).properties(height=plot_height)


# --------------------------------------------------------------------------
# Individual risk charts
# --------------------------------------------------------------------------
def risk_meter(probability: float, threshold: float, base_rate: float, level: str) -> alt.LayerChart:
    """0-100% meter with the alert threshold (labelled above) and the company
    average (labelled below) marked, so the two labels can never collide."""
    c = palette()
    x = alt.X("start:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=None)
    track = alt.Chart(pd.DataFrame({"start": [0.0], "end": [1.0]})).mark_bar(
        color=c["track"], cornerRadius=6, height=18
    ).encode(x=x, x2="end:Q")
    fill = alt.Chart(
        pd.DataFrame({"start": [0.0], "end": [probability], "Risk": [probability]})
    ).mark_bar(color=STATUS_COLORS[level], cornerRadius=6, height=18).encode(
        x=x, x2="end:Q", tooltip=[alt.Tooltip("Risk:Q", title="Probability of leaving", format=".1%")]
    )
    marks = pd.DataFrame(
        {
            "start": [base_rate, threshold],
            "label": [f"Company avg {base_rate:.0%}", f"Alert threshold {threshold:.0%}"],
        }
    )
    # The bar is centred vertically (y 24-42 of 66 px); rules extend towards their label.
    avg_rule = alt.Chart(marks.iloc[[0]]).mark_rule(strokeWidth=2, color=c["muted"]).encode(
        x=x, y=alt.value(24), y2=alt.value(54)
    )
    threshold_rule = alt.Chart(marks.iloc[[1]]).mark_rule(strokeWidth=2, color=c["ink"]).encode(
        x=x, y=alt.value(12), y2=alt.value(42)
    )
    threshold_label = alt.Chart(marks.iloc[[1]]).mark_text(
        align="left", dx=4, baseline="middle", color=c["ink"], fontSize=12
    ).encode(x=x, y=alt.value(8), text="label:N")
    avg_label = alt.Chart(marks.iloc[[0]]).mark_text(
        align="left", dx=4, baseline="middle", color=c["muted"], fontSize=12
    ).encode(x=x, y=alt.value(58), text="label:N")
    edge_labels = [
        alt.Chart(pd.DataFrame({"start": [value], "label": [text]}))
        .mark_text(align=align, baseline="middle", color=c["muted"], fontSize=11)
        .encode(x=x, y=alt.value(58), text="label:N")
        for value, text, align in [(0.0, "0%", "left"), (1.0, "100%", "right")]
    ]
    return alt.layer(
        track, fill, avg_rule, threshold_rule, threshold_label, avg_label, *edge_labels
    ).properties(height=66)


def driver_bars(drivers: pd.DataFrame, top_n: int = 10) -> alt.LayerChart | None:
    """Diverging bars: which factors raise (red) or lower (blue) this risk."""
    c = palette()
    data = drivers[drivers["Contribution"].abs() >= 0.001].head(top_n).copy()
    if data.empty:
        return None
    data["Effect"] = np.where(data["Contribution"] > 0, "Raises risk", "Lowers risk")
    low, high = min(data["Contribution"].min(), 0.0), max(data["Contribution"].max(), 0.0)
    pad = max(high - low, 0.04) * 0.08
    x = alt.X(
        "Contribution:Q",
        title="Change in probability of leaving (percentage points)",
        scale=alt.Scale(domain=[low - pad, high + pad], nice=False),
        axis=alt.Axis(format="+.0%", tickCount=5),
    )
    bars = alt.Chart(data).mark_bar(cornerRadius=3).encode(
        y=alt.Y("Factor:N", sort=data["Factor"].tolist(), title=None, scale=alt.Scale(paddingInner=0.3), axis=alt.Axis(labelLimit=280, ticks=False, domain=False)),
        x=x,
        color=alt.Color(
            "Effect:N",
            scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[c["increase"], c["decrease"]]),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=[
            alt.Tooltip("Factor:N"),
            alt.Tooltip("EmployeeValue:N", title="This employee"),
            alt.Tooltip("TypicalValue:N", title="Typical employee"),
            alt.Tooltip("Contribution:Q", title="Effect on probability", format="+.1%"),
        ],
    )
    zero = alt.Chart(pd.DataFrame({"Contribution": [0.0]})).mark_rule(color=c["axis"]).encode(x=x)
    return alt.layer(bars, zero).properties(height=max(120, 30 * len(data)))


def risk_histogram(scores: pd.Series, threshold: float) -> alt.LayerChart:
    """Distribution of predicted risk with the alert threshold marked."""
    c = palette()
    x_bin = alt.Bin(step=0.05, extent=[0, 1])
    bars = alt.Chart(pd.DataFrame({"Risk": scores})).mark_bar(
        color=c["series1"], cornerRadiusEnd=3, binSpacing=2
    ).encode(
        x=alt.X("Risk:Q", bin=x_bin, title="Predicted probability of leaving", axis=alt.Axis(format="%")),
        y=alt.Y("count():Q", title="Employees"),
        tooltip=[
            alt.Tooltip("Risk:Q", bin=x_bin, title="Probability range", format=".0%"),
            alt.Tooltip("count():Q", title="Employees"),
        ],
    )
    marker = pd.DataFrame({"Risk": [threshold], "label": [f"Alert threshold {threshold:.0%}"]})
    rule = alt.Chart(marker).mark_rule(color=c["ink"], strokeWidth=2).encode(x="Risk:Q")
    label = alt.Chart(marker).mark_text(align="left", dx=5, baseline="top", color=c["ink"]).encode(
        x="Risk:Q", y=alt.value(2), text="label:N"
    )
    return alt.layer(bars, rule, label).properties(height=240)


# --------------------------------------------------------------------------
# Model evaluation charts
# --------------------------------------------------------------------------
def silhouette_chart(values: pd.DataFrame, names: dict[int, str]) -> alt.LayerChart:
    """Silhouette diagram: one horizontal line per employee, sorted within each profile.

    ``values`` has one row per employee with columns Cluster and Silhouette.
    Profiles are labelled in the chart, so colour never carries meaning alone.
    """
    c = palette()
    gap = 30
    bands, labels, start = [], [], 0
    for cluster_id, name in names.items():
        scores = np.sort(values.loc[values["Cluster"].eq(cluster_id), "Silhouette"].to_numpy())[::-1]
        bands.append(pd.DataFrame({"Profile": name, "Position": start + np.arange(len(scores)), "Silhouette": scores}))
        labels.append(
            {
                "Profile": name,
                "Position": start + len(scores) / 2,
                "Detail": f"n = {len(scores):,} · mean {scores.mean():.2f}",
                "Employees": len(scores),
                "Mean": scores.mean(),
                "Negative": (scores < 0).mean(),
            }
        )
        start += len(scores) + gap
    data, label_data = pd.concat(bands, ignore_index=True), pd.DataFrame(labels)
    average = float(values["Silhouette"].mean())

    color = alt.Color(
        "Profile:N",
        scale=alt.Scale(domain=list(names.values()), range=[PROFILE_COLORS[i] for i in names]),
        legend=None,
    )
    x = alt.X(
        "Silhouette:Q",
        stack=None,
        title="Silhouette coefficient",
        scale=alt.Scale(domain=[-0.2, 1], nice=False),
        axis=alt.Axis(values=[-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0], format=".1f"),
    )
    y = alt.Y("Position:Q", axis=None, scale=alt.Scale(domain=[-2 * gap, start - gap / 2], reverse=True, nice=False, zero=False))
    area = alt.Chart(data).mark_area(orient="horizontal", opacity=0.85).encode(x=x, y=y, color=color)

    label_tooltip = [
        alt.Tooltip("Profile:N"),
        alt.Tooltip("Employees:Q", format=","),
        alt.Tooltip("Mean:Q", title="Mean silhouette", format=".3f"),
        alt.Tooltip("Negative:Q", title="Closer to another profile", format=".1%"),
    ]
    label_x = alt.X("x:Q", scale=alt.Scale(domain=[-0.2, 1], nice=False))
    label_base = alt.Chart(label_data).transform_calculate(x="0.45").encode(x=label_x, y=y, tooltip=label_tooltip)
    name_text = label_base.mark_text(align="left", dy=-8, fontWeight="bold", color=c["ink"]).encode(text="Profile:N")
    detail_text = label_base.mark_text(align="left", dy=9, color=c["muted"]).encode(text="Detail:N")

    zero = alt.Chart(pd.DataFrame({"Silhouette": [0.0]})).mark_rule(color=c["axis"]).encode(x=x)
    mean_data = pd.DataFrame({"Silhouette": [average], "Label": [f"Average {average:.2f}"]})
    mean_rule = alt.Chart(mean_data).mark_rule(color=c["ink"], strokeDash=[5, 4], strokeWidth=1.5).encode(
        x=x, tooltip=[alt.Tooltip("Silhouette:Q", title="Average silhouette", format=".3f")]
    )
    mean_text = alt.Chart(mean_data).mark_text(align="left", dx=5, baseline="top", color=c["ink"]).encode(
        x=x, y=alt.value(2), text="Label:N"
    )
    return alt.layer(area, zero, mean_rule, mean_text, name_text, detail_text).properties(height=380)


def stability_chart(runs: pd.DataFrame, chosen_k: int) -> alt.LayerChart:
    """Adjusted Rand Index of each refit, by number of clusters, with the mean marked.

    ``runs`` has one row per refit with columns Clusters (int), Run and ARI.
    """
    c = palette()
    data = runs.copy()
    rng = np.random.default_rng(0)  # fixed jitter, so the chart is the same on every visit
    data["x"] = data["Clusters"] + rng.uniform(-0.18, 0.18, len(data))
    data["Group"] = np.where(data["Clusters"].eq(chosen_k), "Chosen", "Other")
    means = data.groupby("Clusters", as_index=False)["ARI"].mean()
    means["lo"], means["hi"] = means["Clusters"] - 0.25, means["Clusters"] + 0.25
    means["Label"] = [f"mean {v:.2f}" for v in means["ARI"]]

    ks = sorted(data["Clusters"].unique().tolist())
    x_scale = alt.Scale(domain=[ks[0] - 0.5, ks[-1] + 0.75], nice=False, zero=False)
    x = alt.X(
        "x:Q",
        title="Number of clusters",
        scale=x_scale,
        axis=alt.Axis(values=ks, grid=False, labelExpr=f"datum.value == {chosen_k} ? '{chosen_k} (chosen)' : datum.value"),
    )
    y = alt.Y("ARI:Q", title="Agreement with the full solution (ARI)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".1f"))
    dots = alt.Chart(data).mark_circle(size=55, opacity=0.8).encode(
        x=x,
        y=y,
        color=alt.Color("Group:N", scale=alt.Scale(domain=["Chosen", "Other"], range=[PROFILE_COLORS[3], "#9aa5b4"]), legend=None),
        tooltip=[alt.Tooltip("Clusters:Q", title="Clusters"), alt.Tooltip("Run:Q", title="Refit"), alt.Tooltip("ARI:Q", format=".3f")],
    )
    mean_bars = alt.Chart(means).mark_rule(color=c["ink"], strokeWidth=3).encode(
        x=alt.X("lo:Q", scale=x_scale), x2="hi:Q", y="ARI:Q",
        tooltip=[alt.Tooltip("Clusters:Q", title="Clusters"), alt.Tooltip("ARI:Q", title="Mean ARI", format=".3f")],
    )
    mean_text = alt.Chart(means).mark_text(align="left", dx=5, baseline="middle", color=c["ink"], fontWeight="bold").encode(
        x=alt.X("hi:Q", scale=x_scale), y="ARI:Q", text="Label:N"
    )
    return alt.layer(dots, mean_bars, mean_text).properties(height=380)


def confusion_matrix_chart(tn: int, fp: int, fn: int, tp: int) -> alt.LayerChart:
    """2x2 confusion matrix with plain-language outcome labels."""
    c = palette()
    data = pd.DataFrame(
        {
            "Actual": ["Stayed", "Stayed", "Left", "Left"],
            "Predicted": ["Not flagged", "Flagged", "Not flagged", "Flagged"],
            "Employees": [tn, fp, fn, tp],
            "Outcome": ["Correctly not flagged", "False alarm", "Missed leaver", "Leaver caught"],
        }
    )
    peak = int(max(data["Employees"].max(), 1))  # plain int, see attrition_heatmap
    base = alt.Chart(data).encode(
        x=alt.X("Predicted:N", sort=["Not flagged", "Flagged"], title="Model prediction", axis=alt.Axis(orient="top", labelAngle=0, ticks=False, domain=False)),
        y=alt.Y("Actual:N", sort=["Stayed", "Left"], title="What actually happened", axis=_band_axis()),
    )
    rect = base.mark_rect(stroke=c["surface"], strokeWidth=2, cornerRadius=4).encode(
        color=alt.Color(
            "Employees:Q",
            scale=alt.Scale(domain=[0, peak], range=c["ramp"]),
            legend=None,
        ),
        tooltip=[alt.Tooltip("Outcome:N"), alt.Tooltip("Employees:Q")],
    )
    text_color = alt.condition(
        alt.datum.Employees > peak * 0.55, alt.value(c["text_on_strong"]), alt.value(c["text_on_weak"])
    )
    count = base.mark_text(fontSize=22, fontWeight="bold", dy=-8).encode(text="Employees:Q", color=text_color)
    outcome = base.mark_text(fontSize=12, dy=14).encode(text="Outcome:N", color=text_color)
    return alt.layer(rect, count, outcome).properties(height=260)


def importance_bars(importance: list[dict], top_n: int = 15) -> alt.LayerChart:
    """Permutation importance with +/- 1 standard deviation whiskers."""
    c = palette()
    data = pd.DataFrame(importance).head(top_n)
    data["Feature"] = [display_name(f) for f in data["feature"]]
    data["low"] = data["importance"] - data["std"]
    data["high"] = data["importance"] + data["std"]
    y = alt.Y("Feature:N", sort=data["Feature"].tolist(), title=None, scale=alt.Scale(paddingInner=0.35), axis=_band_axis())
    x = alt.X("importance:Q", title="Drop in ROC AUC when the feature is shuffled")
    bars = alt.Chart(data).mark_bar(color=c["series1"], cornerRadiusEnd=4).encode(
        y=y,
        x=x,
        tooltip=[
            alt.Tooltip("Feature:N"),
            alt.Tooltip("importance:Q", title="Importance", format=".3f"),
            alt.Tooltip("std:Q", title="Std. dev.", format=".3f"),
        ],
    )
    whiskers = alt.Chart(data).mark_rule(color=c["muted"], strokeWidth=1.5).encode(y=y, x="low:Q", x2="high:Q")
    return alt.layer(bars, whiskers).properties(height=max(120, 28 * len(data)))


# --------------------------------------------------------------------------
# Final styling, applied once per chart before it is displayed
# --------------------------------------------------------------------------
def finalize(chart):
    """Make a chart fill its container's width and apply the app's styling.

    The height set on each chart is the plot area; axes and legends are
    added on top, so short bar charts never get squeezed.
    """
    c = palette()
    return (
        chart.properties(
            width="container",
            autosize=alt.AutoSizeParams(type="fit-x", contains="padding"),
        )
        .configure(font=CHART_FONT, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=c["muted"],
            titleColor=c["muted"],
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight="normal",
            gridColor=c["track"],
            domainColor=c["axis"],
            tickColor=c["axis"],
        )
        .configure_legend(labelColor=c["ink"], labelFontSize=12, titleColor=c["muted"])
    )
