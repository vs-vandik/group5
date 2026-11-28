"""Workforce Insights - explore drivers, compare leavers with stayers, find employees to watch."""
from __future__ import annotations

import pandas as pd
from faicons import icon_svg
from shiny import module, reactive, render, req, ui
from shinywidgets import render_altair

from pages.common import (
    RISK_ICONS,
    callout,
    caption,
    chart_output,
    html_table,
    kpi,
    kpi_row,
    no_data_note,
    page_header,
)
from src.predict import explain_prediction, score_employees
from src.preprocessing import (
    BREAKDOWN_COLUMNS,
    CONTINUOUS_FEATURES,
    FEATURES,
    attrition_summary,
    display_name,
    load_data,
    typical_profile,
)
from src.visualizations import (
    attrition_heatmap,
    attrition_rate_bars,
    finalize,
    leavers_vs_stayers_box,
    risk_histogram,
)

TYPICAL = typical_profile(load_data())
BREAKDOWN_CHOICES = {c: display_name(c) for c in BREAKDOWN_COLUMNS}
NUMERIC_CHOICES = {c: display_name(c) for c in CONTINUOUS_FEATURES}


@module.ui
def insights_ui():
    drivers_tab = ui.nav_panel(
        "Attrition drivers",
        ui.input_select("dimension", "Break attrition down by", BREAKDOWN_CHOICES),
        ui.layout_columns(
            ui.div(chart_output("dimension_chart"), ui.output_ui("dimension_note")),
            ui.output_ui("dimension_facts"),
            col_widths={"sm": 12, "lg": [7, 5]},
        ),
    )
    compare_tab = ui.nav_panel(
        "Leavers vs. stayers",
        ui.input_select("numeric", "Compare", NUMERIC_CHOICES),
        chart_output("compare_chart"),
        caption(
            "Boxes span the middle 50% of employees, the white line is the median and dots are outliers. "
            "Hover for exact values."
        ),
        ui.output_ui("compare_medians"),
    )
    hotspot_tab = ui.nav_panel(
        "Hot spots",
        ui.layout_columns(
            ui.input_select("heat_rows", "Compare", BREAKDOWN_CHOICES, selected="JobRole"),
            ui.input_select("heat_cols", "with", BREAKDOWN_CHOICES, selected="OverTime"),
            col_widths={"sm": 12, "md": 6},
        ),
        ui.output_ui("heat_note"),
        chart_output("heatmap"),
        caption(
            "Each cell shows the attrition rate for that combination; the stronger the colour, the higher "
            "the attrition. Wine borders mark cells with fewer than 10 employees, so interpret those rates "
            "with caution. The "
            "dimension with more values is shown as rows."
        ),
    )
    watch_tab = ui.nav_panel(
        "Employees to watch",
        ui.output_ui("watch_counts"),
        ui.h5("Risk distribution of current employees", class_="tg-section"),
        chart_output("watch_histogram"),
        ui.h5("Highest-risk current employees", class_="tg-section"),
        ui.layout_columns(
            ui.input_slider("top_n", "Employees to list", min=5, max=50, value=15, step=5),
            ui.div(
                ui.download_button(
                    "download_risk", "Download risk list (CSV)", icon=icon_svg("download"), class_="btn-outline-primary"
                ),
                class_="d-flex align-items-end h-100 pb-3",
            ),
            col_widths={"sm": 12, "md": [6, 6]},
        ),
        ui.output_data_frame("watch_table"),
        caption(
            "Employee numbers match the Attrition Predictor, where you can open any of them. These employees "
            "are part of the data the model learned from, so use the list to prioritise conversations, not as "
            "a forecast."
        ),
    )
    return ui.div(
        page_header(
            "Workforce Insights",
            "Dig into what separates leavers from stayers. The filters on the left apply to every tab.",
        ),
        ui.output_ui("empty_note"),
        ui.navset_card_underline(drivers_tab, compare_tab, hotspot_tab, watch_tab),
    )


@module.server
def insights_server(input, output, session, view: reactive.Calc_, bundle: reactive.Value, company_rate: float):
    @reactive.calc
    def rows() -> pd.DataFrame:
        df = view()
        req(len(df) > 0)
        return df

    @render.ui
    def empty_note():
        return no_data_note() if view().empty else None

    # --- Attrition drivers ---------------------------------------------------
    @reactive.calc
    def summary() -> pd.DataFrame:
        return attrition_summary(rows(), input.dimension())

    @render_altair
    def dimension_chart():
        return finalize(attrition_rate_bars(rows(), input.dimension(), company_rate))

    @render.ui
    def dimension_note():
        rows()
        return caption(f"Vertical line: company-wide attrition rate ({company_rate:.1%}).")

    @render.ui
    def dimension_facts():
        data, dimension = summary(), input.dimension()
        highest = data.loc[data["AttritionRate"].idxmax()]
        lowest = data.loc[data["AttritionRate"].idxmin()]
        small = data[data["Headcount"] < 20]
        table = data[["Label", "Headcount", "Leavers", "AttritionRate"]].rename(
            columns={"Label": display_name(dimension), "AttritionRate": "Attrition rate"}
        )
        return ui.div(
            kpi_row(
                kpi(
                    f"Highest: {highest['Label']}",
                    f"{highest['AttritionRate']:.1%}",
                    note=f"{highest['Leavers']} of {highest['Headcount']} employees left",
                ),
                kpi(
                    f"Lowest: {lowest['Label']}",
                    f"{lowest['AttritionRate']:.1%}",
                    note=f"{lowest['Leavers']} of {lowest['Headcount']} employees left",
                ),
            ),
            caption(
                "Treat groups with fewer than 20 employees with care: "
                + ", ".join(small["Label"].astype(str))
                + "."
            )
            if not small.empty
            else None,
            html_table(table, percent=("Attrition rate",)),
        )

    # --- Leavers vs. stayers -------------------------------------------------
    @render_altair
    def compare_chart():
        return finalize(leavers_vs_stayers_box(rows(), input.numeric()))

    @render.ui
    def compare_medians():
        medians = rows().groupby("Attrition")[input.numeric()].median()
        stayed, left = medians.get("No"), medians.get("Yes")
        boxes = [
            kpi("Median, stayed", f"{stayed:,.0f}" if stayed is not None else "-"),
            kpi("Median, left", f"{left:,.0f}" if left is not None else "-"),
        ]
        if stayed is not None and left is not None:
            boxes.append(kpi("Difference (left - stayed)", f"{left - stayed:+,.0f}"))
        return kpi_row(*boxes)

    # --- Hot spots -----------------------------------------------------------
    @render.ui
    def heat_note():
        if input.heat_rows() == input.heat_cols():
            return callout("Pick two different dimensions to compare.")
        return None

    @render_altair
    def heatmap():
        req(input.heat_rows() != input.heat_cols())
        return finalize(attrition_heatmap(rows(), input.heat_rows(), input.heat_cols()))

    # --- Employees to watch --------------------------------------------------
    @reactive.calc
    def scored() -> pd.DataFrame:
        current = rows()[rows()["Attrition"] == "No"]
        req(len(current) > 0)
        return score_employees(bundle(), current)

    @render.ui
    def watch_counts():
        if rows()["Attrition"].eq("No").sum() == 0:
            return callout("No current employees in this selection.")
        b = bundle()
        counts = scored()["RiskLevel"].value_counts()
        level_help = {
            "High": f"Predicted probability at or above the alert threshold ({b['threshold']:.0%}).",
            "Medium": f"Above the company average ({b['base_rate']:.0%}) but below the alert threshold.",
            "Low": f"At or below the company average ({b['base_rate']:.0%}).",
        }
        return kpi_row(
            *[
                kpi(f"{level} risk", f"{int(counts.get(level, 0)):,}", help=level_help[level], icon=RISK_ICONS[level])
                for level in ["High", "Medium", "Low"]
            ]
        )

    @render_altair
    def watch_histogram():
        return finalize(risk_histogram(scored()["AttritionRisk"], bundle()["threshold"]))

    @render.data_frame
    def watch_table():
        top = scored().nlargest(input.top_n(), "AttritionRisk")
        main_drivers = []
        for _, employee in top.iterrows():
            drivers = explain_prediction(bundle(), employee[FEATURES].to_dict(), TYPICAL)
            rising = drivers[drivers["Contribution"] > 0.005]["Factor"].head(2)
            main_drivers.append(", ".join(rising) if not rising.empty else "-")
        table = pd.DataFrame(
            {
                "Employee": top.index + 1,
                "Job role": top["JobRole"],
                "Department": top["Department"],
                "Age": top["Age"],
                "Years at company": top["YearsAtCompany"],
                "Monthly income": top["MonthlyIncome"].map(lambda v: f"{v:,}"),
                "Probability of leaving": top["AttritionRisk"].map(lambda v: f"{v:.0%}"),
                "Risk level": top["RiskLevel"],
                "Main risk drivers": main_drivers,
            }
        )
        return render.DataGrid(table, width="100%")

    @render.download_button(filename="talentguard_risk_list.csv")
    def download_risk():
        yield (
            scored()
            .sort_values("AttritionRisk", ascending=False)
            .assign(Employee=lambda d: d.index + 1)
            .to_csv(index=False)
        )
