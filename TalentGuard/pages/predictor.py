"""Attrition Predictor - estimate one employee's risk of leaving and explain it."""
from __future__ import annotations

import pandas as pd
from faicons import icon_svg
from shiny import module, reactive, render, req, ui
from shinywidgets import render_altair

from pages.common import callout, caption, chart_output, html_table, page_header, risk_badge
from src.predict import explain_prediction, predict_proba, retention_levers, risk_level
from src.preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURES,
    SCALE_LABELS,
    display_name,
    display_value,
    load_data,
    ordered_values,
    typical_profile,
)
from src.visualizations import driver_bars, finalize, risk_meter

DATA = load_data()
TYPICAL = typical_profile(DATA)

FIELD_GROUPS = {
    "Personal": ["Age", "Gender", "MaritalStatus", "Education", "EducationField", "DistanceFromHome"],
    "Role": ["Department", "JobRole", "JobLevel", "BusinessTravel", "OverTime", "PerformanceRating"],
    "Pay": ["MonthlyIncome", "PercentSalaryHike", "StockOptionLevel", "DailyRate", "HourlyRate", "MonthlyRate"],
    "Engagement": [
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "RelationshipSatisfaction",
        "JobInvolvement",
        "WorkLifeBalance",
        "TrainingTimesLastYear",
    ],
    "Experience": [
        "TotalWorkingYears",
        "NumCompaniesWorked",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsSinceLastPromotion",
        "YearsWithCurrManager",
    ],
}
assert sorted(sum(FIELD_GROUPS.values(), [])) == sorted(FEATURES), "Every model feature needs an input"

SELECT_FEATURES = set(CATEGORICAL_FEATURES) | set(SCALE_LABELS)  # dropdowns with readable labels
SLIDER_FEATURES = {"JobLevel", "StockOptionLevel"}  # short numeric scales
STEPS = {"MonthlyIncome": 100, "MonthlyRate": 100, "DailyRate": 10}
TYPICAL_MODE, EXISTING_MODE = "typical", "existing"


def _native(value):
    return value.item() if hasattr(value, "item") else value


def _bounds(feature: str) -> tuple[int, int]:
    return int(DATA[feature].min()), int(DATA[feature].max())


def _employee_label(index: int) -> str:
    row = DATA.loc[index]
    return f"Employee {index + 1} · {row['JobRole']}, {row['Department']} · age {row['Age']}"


EMPLOYEE_CHOICES = {str(i): _employee_label(i) for i in DATA.index}


def _input(feature: str):
    label, value = display_name(feature), _native(TYPICAL[feature])
    if feature in SELECT_FEATURES:
        choices = {str(v): display_value(feature, v) for v in ordered_values(DATA, feature)}
        return ui.input_select(feature, label, choices, selected=str(value))
    low, high = _bounds(feature)
    if feature in SLIDER_FEATURES:
        return ui.input_slider(feature, label, min=low, max=high, value=int(value), step=1, ticks=True)
    return ui.input_numeric(feature, label, value=int(value), min=low, max=high, step=STEPS.get(feature, 1))


def _to_model_value(feature: str, raw):
    """Convert a widget value back to the type the model was trained on."""
    if feature in CATEGORICAL_FEATURES:
        return str(raw)
    low, high = _bounds(feature)
    return min(max(int(round(float(raw))), low), high)


def _update_input(feature: str, value) -> None:
    value = _native(value)
    if feature in SELECT_FEATURES:
        ui.update_select(feature, selected=str(value))
    elif feature in SLIDER_FEATURES:
        ui.update_slider(feature, value=int(value))
    else:
        ui.update_numeric(feature, value=int(value))


def _consistency_issues(employee: dict) -> list[str]:
    issues = []
    for field in ["YearsInCurrentRole", "YearsWithCurrManager", "YearsSinceLastPromotion"]:
        if employee[field] > employee["YearsAtCompany"]:
            issues.append(f"{display_name(field)} is higher than years at company.")
    if employee["YearsAtCompany"] > employee["TotalWorkingYears"]:
        issues.append("Years at company is higher than total working years.")
    exists = ((DATA["Department"] == employee["Department"]) & (DATA["JobRole"] == employee["JobRole"])).any()
    if not exists:
        issues.append(
            f"No {employee['JobRole']} works in {employee['Department']} in the data, "
            "so this estimate is less reliable."
        )
    return issues


@module.ui
def predictor_ui():
    tabs = [
        ui.nav_panel(
            group, ui.layout_columns(*[_input(f) for f in fields], col_widths={"sm": 12, "md": 6}, fill=False)
        )
        for group, fields in FIELD_GROUPS.items()
    ]
    return ui.div(
        page_header(
            "Attrition Predictor",
            "Describe an employee to estimate how likely they are to leave. Every change updates the "
            "estimate instantly, so you can test what-if scenarios.",
        ),
        ui.card(
            ui.layout_columns(
                ui.input_radio_buttons(
                    "template_mode",
                    "Start from",
                    {TYPICAL_MODE: "Typical employee", EXISTING_MODE: "Existing employee"},
                    inline=True,
                ),
                ui.panel_conditional(
                    f"input.template_mode === '{EXISTING_MODE}'",
                    ui.input_selectize("template_employee", "Employee", EMPLOYEE_CHOICES, width="100%"),
                ),
                ui.input_action_button(
                    "reset", "Reset fields", icon=icon_svg("rotate-left"), class_="btn-outline-primary w-100"
                ),
                col_widths={"sm": 12, "md": [4, 6, 2]},
                class_="align-items-end",
            ),
            ui.output_ui("template_note"),
        ),
        ui.layout_columns(
            ui.navset_card_underline(*tabs, title="Employee profile"),
            ui.div(
                ui.card(
                    ui.div("Estimated probability of leaving", class_="tg-kpi-label"),
                    ui.output_ui("estimate"),
                    chart_output("meter"),
                    ui.output_ui("level_text"),
                ),
                ui.output_ui("issues"),
            ),
            col_widths={"sm": 12, "lg": [7, 5]},
        ),
        ui.layout_columns(
            ui.card(
                ui.card_header("What drives this estimate"),
                ui.output_ui("drivers_note"),
                chart_output("drivers_chart"),
                caption(
                    "Each bar compares this employee with a typical one (median or most common value in "
                    "the workforce): how much higher (red) or lower (blue) the probability is because of "
                    "that factor. These are associations the model learned, not proven causes."
                ),
                full_screen=True,
            ),
            ui.card(
                ui.card_header("Retention levers to discuss"),
                ui.output_ui("levers"),
                ui.accordion(
                    ui.accordion_panel("All factors as a table", ui.output_ui("drivers_table")),
                    open=False,
                ),
            ),
            col_widths={"sm": 12, "lg": [7, 5]},
        ),
    )


@module.server
def predictor_server(input, output, session, bundle: reactive.Value):
    @reactive.effect
    @reactive.event(input.template_mode, input.template_employee, input.reset, ignore_init=True)
    def _apply_template():
        """Fill every input from the chosen starting profile."""
        if input.template_mode() == EXISTING_MODE:
            profile = DATA.loc[int(input.template_employee())]
        else:
            profile = TYPICAL
        for feature in FEATURES:
            _update_input(feature, profile[feature])

    @reactive.calc
    def employee() -> dict:
        values = {}
        for feature in FEATURES:
            raw = input[feature]()
            req(raw is not None and raw != "")
            values[feature] = _to_model_value(feature, raw)
        return values

    @reactive.calc
    def probability() -> float:
        return float(predict_proba(bundle(), pd.DataFrame([employee()]))[0])

    @reactive.calc
    def level() -> str:
        return risk_level(probability(), bundle())

    @reactive.calc
    def drivers() -> pd.DataFrame:
        return explain_prediction(bundle(), employee(), TYPICAL)

    @render.ui
    def template_note():
        if input.template_mode() != EXISTING_MODE:
            return None
        outcome = "left" if DATA.loc[int(input.template_employee()), "Attrition"] == "Yes" else "stayed"
        return caption(
            "In the historical data this employee ",
            ui.strong(outcome),
            ". They are part of the data the model learned from, so the estimate is an in-sample illustration.",
        )

    @render.ui
    def estimate():
        p, base_rate = probability(), bundle()["base_rate"]
        diff = (p - base_rate) * 100
        return ui.div(
            ui.div(f"{p:.0%}", class_="tg-big-number"),
            ui.div(
                risk_badge(level()),
                ui.span(
                    f"{diff:+.0f} pts vs. company average",
                    class_="tg-delta " + ("text-danger" if diff > 0 else "text-success"),
                ),
                class_="d-flex flex-wrap align-items-center gap-2 mt-2",
            ),
        )

    @render_altair
    def meter():
        b = bundle()
        return finalize(risk_meter(probability(), b["threshold"], b["base_rate"], level()))

    @render.ui
    def level_text():
        threshold, base_rate = bundle()["threshold"], bundle()["base_rate"]
        text = {
            "High": f"At or above the alert threshold of {threshold:.0%}: the model flags this employee as likely to leave.",
            "Medium": f"Above the company average of {base_rate:.0%}, but below the alert threshold of {threshold:.0%}.",
            "Low": f"At or below the company-average attrition rate of {base_rate:.0%}.",
        }
        return caption(text[level()])

    @render.ui
    def issues():
        found = _consistency_issues(employee())
        return ui.div(*[callout(issue, kind="warning", icon="circle-info") for issue in found]) if found else None

    @render.ui
    def drivers_note():
        if driver_bars(drivers()) is None:
            return callout(
                "This profile matches the typical employee. Change some fields to see how each one moves the risk."
            )
        return None

    @render_altair
    def drivers_chart():
        chart = driver_bars(drivers())
        req(chart is not None)
        return finalize(chart)

    @render.ui
    def levers():
        found = retention_levers(drivers())
        if not found:
            return caption("None of the factors HR can directly influence raises this employee's risk noticeably.")
        return ui.tags.ul(
            *[
                ui.tags.li(ui.strong(factor), f" (+{effect * 100:.0f} pts): {action}")
                for factor, action, effect in found[:5]
            ],
            class_="tg-levers",
        )

    @render.ui
    def drivers_table():
        table = drivers()[["Factor", "TypicalValue", "Contribution"]].rename(
            columns={"TypicalValue": "Typical employee", "Contribution": "Effect on probability"}
        )
        return html_table(table, percent=("Effect on probability",))
