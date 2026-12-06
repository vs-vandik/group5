"""Workforce Overview - workforce KPIs, profiles and observed attrition."""
from __future__ import annotations

from shiny import module, reactive, render, req, ui
from shinywidgets import render_altair

from pages.common import caption, chart_card, html_table, kpi, kpi_row, no_data_note
from src.clustering import profile_statistics, workforce_assignments
from src.preprocessing import attrition_rate, attrition_summary, display_name
from src.retention_research import PROFILES, TRAINING_SAMPLE_SIZE
from src.visualizations import attrition_rate_bars, finalize, headcount_bars

TABLE_COLUMNS = ["Department", "JobRole", "AgeGroup", "OverTime", "BusinessTravel", "MaritalStatus"]


def _profile_button(cluster_id: int):
    return ui.input_action_button(
        f"profile_{cluster_id}",
        ui.span(
            ui.output_ui(f"profile_size_{cluster_id}", inline=True),
            ui.span(PROFILES[cluster_id].name, class_="tg-profile-name"),
            ui.output_ui(f"profile_share_{cluster_id}", inline=True),
        ),
        class_="tg-profile-button",
    )


@module.ui
def overview_ui():
    return ui.div(
        ui.output_ui("empty_note"),
        ui.output_ui("kpis"),
        ui.card(
            ui.card_header("Employee profiles"),
            caption("Bubble area represents share of the current selection. Select a profile to see its characteristics."),
            ui.output_ui("profile_note"),
            ui.div(*[_profile_button(cluster_id) for cluster_id in PROFILES], class_="tg-profiles"),
        ),
        ui.output_ui("reference_note"),
        ui.layout_columns(
            chart_card("Attrition rate by department", "department_rate"),
            chart_card("Headcount by department", "department_headcount"),
            col_widths={"sm": 12, "lg": 6},
        ),
        ui.layout_columns(
            chart_card("Attrition rate by job role", "role_rate"),
            chart_card("Attrition rate by age group", "age_rate"),
            col_widths={"sm": 12, "lg": 6},
        ),
        ui.h4("Working conditions", class_="tg-section"),
        ui.layout_columns(
            chart_card(display_name("OverTime"), "overtime_rate"),
            chart_card(display_name("BusinessTravel"), "travel_rate"),
            chart_card(display_name("MaritalStatus"), "marital_rate"),
            col_widths={"sm": 12, "lg": 4},
        ),
        ui.accordion(
            ui.accordion_panel(
                "Show the numbers behind these charts",
                ui.navset_underline(
                    *[ui.nav_panel(display_name(c), ui.output_ui(f"table_{c}")) for c in TABLE_COLUMNS]
                ),
            ),
            open=False,
            class_="mt-3",
        ),
    )


@module.server
def overview_server(input, output, session, view: reactive.Calc_, company_rate: float, n_total: int):
    @reactive.calc
    def profile_stats():
        assignments = workforce_assignments()
        return None if assignments is None else profile_statistics(view(), assignments)

    @render.ui
    def profile_note():
        if profile_stats() is None:
            return caption("Current profile statistics are unavailable. You can still open the training-sample summaries.")

    def register_profile(cluster_id: int):
        @output(id=f"profile_size_{cluster_id}")
        @render.ui
        def profile_size():
            summary = profile_stats()
            size = 0 if summary is None else summary[cluster_id].diameter_percent
            return ui.span(
                ui.span(class_="tg-profile-bubble", style=f"--tg-bubble-size: {size:.8f}%"),
                class_="tg-profile-plot",
                aria_hidden="true",
            )

        @output(id=f"profile_share_{cluster_id}")
        @render.ui
        def profile_share():
            summary = profile_stats()
            if summary is None:
                return ui.span("Statistics unavailable", class_="tg-profile-share")
            current = summary[cluster_id]
            share = f"{current.share:.1%}" if len(view()) else "—"
            return ui.span(f"{current.employees:,} employees · {share}", class_="tg-profile-share")

        @reactive.effect
        @reactive.event(input[f"profile_{cluster_id}"])
        def show_profile():
            profile = PROFILES[cluster_id]
            summary = profile_stats()
            if summary is None:
                selection = caption("Current profile statistics are unavailable.")
            else:
                current = summary[cluster_id]
                rate = "—" if current.attrition_rate is None else f"{current.attrition_rate:.1%}"
                share = f"{current.share:.1%}" if len(view()) else "—"
                selection = caption(
                    f"{current.employees:,} employees · {share} of selection · {rate} observed attrition"
                )
            ui.modal_show(ui.modal(
                ui.p(profile.description),
                ui.h5("Original training sample"),
                caption(
                    f"{profile.training_employees:,} of {TRAINING_SAMPLE_SIZE:,} employees "
                    f"({profile.training_employees / TRAINING_SAMPLE_SIZE:.1%}) · "
                    f"{profile.training_leavers / profile.training_employees:.1%} observed attrition"
                ),
                ui.tags.ul(*[ui.tags.li(item) for item in profile.characteristics]),
                ui.h5("Current dashboard selection"),
                selection,
                title=profile.name,
                easy_close=True,
                footer=ui.modal_button("Close"),
            ))

    for cluster_id in PROFILES:
        register_profile(cluster_id)

    @reactive.calc
    def rows():
        df = view()
        req(len(df) > 0)
        return df

    @render.ui
    def empty_note():
        return no_data_note() if view().empty else None

    @render.ui
    def kpis():
        df = rows()
        rate = attrition_rate(df)
        vs_company = None
        if len(df) < n_total:
            diff = (rate - company_rate) * 100
            vs_company = ui.span(f"{diff:+.1f} pts vs. company", class_="text-danger" if diff > 0 else "text-success")
        return kpi_row(
            kpi("Headcount", f"{len(df):,}"),
            kpi("Employees who left", f"{int(df['Attrition'].eq('Yes').sum()):,}"),
            kpi("Attrition rate", f"{rate:.1%}", note=vs_company),
            kpi("Median monthly income", f"{df['MonthlyIncome'].median():,.0f}"),
            kpi("Working overtime", f"{df['OverTime'].eq('Yes').mean():.0%}"),
        )

    @render.ui
    def reference_note():
        rows()
        return caption(
            f"The thin vertical line in each rate chart marks the company-wide attrition rate of "
            f"{company_rate:.1%}; hover over any bar for headcounts."
        )

    @render_altair
    def department_rate():
        return finalize(attrition_rate_bars(rows(), "Department", company_rate))

    @render_altair
    def department_headcount():
        return finalize(headcount_bars(rows(), "Department"))

    @render_altair
    def role_rate():
        return finalize(attrition_rate_bars(rows(), "JobRole", company_rate))

    @render_altair
    def age_rate():
        return finalize(attrition_rate_bars(rows(), "AgeGroup", company_rate))

    @render_altair
    def overtime_rate():
        return finalize(attrition_rate_bars(rows(), "OverTime", company_rate))

    @render_altair
    def travel_rate():
        return finalize(attrition_rate_bars(rows(), "BusinessTravel", company_rate))

    @render_altair
    def marital_rate():
        return finalize(attrition_rate_bars(rows(), "MaritalStatus", company_rate))

    def summary_table(column: str) -> None:
        @output(id=f"table_{column}")
        @render.ui
        def _table():
            table = attrition_summary(rows(), column)[["Label", "Headcount", "Leavers", "AttritionRate"]]
            table = table.rename(columns={"Label": display_name(column), "AttritionRate": "Attrition rate"})
            return html_table(table, percent=("Attrition rate",))

    for column in TABLE_COLUMNS:
        summary_table(column)
