"""Home - what TalentGuard does, headline numbers and the way into each page."""
from __future__ import annotations

from typing import Callable

from faicons import icon_svg
from shiny import module, reactive, render, ui

from pages.common import caption, kpi, kpi_row
from src.preprocessing import FEATURES, attrition_rate, load_data

DATA = load_data()

# (page value, title, icon, description)
FEATURES_OVERVIEW = [
    (
        "overview",
        "HR Overview",
        "chart-column",
        "Headline KPIs and attrition by department, role, age group and overtime.",
    ),
    (
        "predictor",
        "Attrition Predictor",
        "user-check",
        "Estimate one employee's risk of leaving and see which factors drive it.",
    ),
    (
        "insights",
        "Workforce Insights",
        "magnifying-glass-chart",
        "Explore drivers, compare leavers with stayers and list employees to watch.",
    ),
    (
        "performance",
        "Model Performance",
        "gauge-high",
        "How accurate the model is, what it relies on, and how to tune the alert threshold.",
    ),
]


def _feature_card(value: str, title: str, icon: str, text: str):
    return ui.card(
        ui.div(icon_svg(icon), class_="tg-feature-icon"),
        ui.h5(title),
        caption(text),
        ui.input_action_link(f"go_{value}", ui.span(f"Open {title} ", icon_svg("arrow-right"))),
        class_="tg-feature",
    )


@module.ui
def home_ui():
    return ui.div(
        ui.div(
            ui.h1("Spot attrition risk early and understand what drives it"),
            ui.p(
                "TalentGuard combines workforce analytics with a machine-learning model that "
                "estimates how likely each employee is to leave, so HR can focus retention "
                "conversations where they matter most.",
                class_="lead",
            ),
            ui.input_action_button(
                "cta", "Estimate an employee's risk", icon=icon_svg("arrow-right"), class_="btn-light btn-lg"
            ),
            class_="tg-hero",
        ),
        ui.output_ui("kpis"),
        ui.h4("What you can do", class_="tg-section"),
        ui.layout_column_wrap(*[_feature_card(*f) for f in FEATURES_OVERVIEW], width="240px", fill=False),
        ui.accordion(
            ui.accordion_panel("About the data and the model", ui.output_ui("about"), icon=icon_svg("circle-info")),
            open=False,
            class_="mt-4",
        ),
    )


@module.server
def home_server(input, output, session, bundle: reactive.Value, go_to: Callable[[str], None]):
    @reactive.effect
    @reactive.event(input.cta)
    def _open_predictor():
        go_to("predictor")

    def link_to(page: str) -> None:
        @reactive.effect
        @reactive.event(input[f"go_{page}"])
        def _open_page():
            go_to(page)

    for page, *_ in FEATURES_OVERVIEW:
        link_to(page)

    @render.ui
    def kpis():
        leavers = int(DATA["Attrition"].eq("Yes").sum())
        return kpi_row(
            kpi("Employees in dataset", f"{len(DATA):,}", icon="users"),
            kpi("Employees who left", f"{leavers:,}", icon="person-walking-arrow-right"),
            kpi("Attrition rate", f"{attrition_rate(DATA):.1%}", icon="percent"),
            kpi(
                "Model ROC AUC (test set)",
                f"{bundle()['metrics']['roc_auc']:.2f}",
                help="1.0 = perfect ranking of leavers above stayers, 0.5 = random guessing.",
                icon="gauge-high",
            ),
        )

    @render.ui
    def about():
        b = bundle()
        return ui.markdown(
            f"""
- **Data:** IBM HR Analytics Employee Attrition sample ({len(DATA):,} employees,
  {len(FEATURES)} employee attributes used by the model). It is a fictional dataset created
  by IBM data scientists, so findings illustrate the method rather than describe a real company.
- **Cleaning:** constant columns (`EmployeeCount`, `Over18`, `StandardHours`) and the
  `EmployeeNumber` identifier were removed and an `AgeGroup` band was added.
- **Model:** {b['model_name'].lower()}, selected from several candidates by 5-fold
  cross-validation and evaluated on a held-out test set of {b['n_test']} employees.
  Employees with a predicted probability of at least **{b['threshold']:.0%}** are
  flagged as high risk.
- **Use responsibly:** predictions are a prompt for a conversation, not a decision.
  Never use them on their own for hiring, firing or pay decisions.
"""
        )
