"""TalentGuard - employee attrition analytics for HR teams, built with Shiny for Python.

Start the app from the repository root with:

    shiny run --reload --launch-browser TalentGuard/app.py

Each page lives in its own module in pages/. This file builds the navigation
bar, the shared filter sidebar and the state the pages share (the trained
model and the filtered employee table).
"""
from __future__ import annotations

from faicons import icon_svg
from shiny import App, reactive, render, ui

from pages import home, insights, overview, performance, predictor
from pages.common import APP_DIR, FONT_LINK, NAVY, THEME, callout, caption, page_header
from src.predict import AttritionModelUnavailable, load_model
from src.preprocessing import (
    FILTER_COLUMNS,
    apply_filters,
    attrition_rate,
    display_name,
    display_value,
    load_data,
    ordered_values,
)

DATA = load_data()
COMPANY_RATE = attrition_rate(DATA)

# Both Workforce Overview tabs share the sidebar; it collapses on other pages.
FILTER_PAGE = "overview"
_ON_FILTER_PAGE = f"input.nav === '{FILTER_PAGE}'"


def filter_sidebar():
    inputs = [
        ui.input_selectize(
            f"filter_{column}",
            display_name(column),
            {str(v): display_value(column, v) for v in ordered_values(DATA, column)},
            multiple=True,
            remove_button=True,
            options={"placeholder": "All"},
        )
        for column in FILTER_COLUMNS
    ]
    return ui.sidebar(
        ui.panel_conditional(
            _ON_FILTER_PAGE,
            *inputs,
            ui.input_action_button(
                "reset_filters", "Reset filters", icon=icon_svg("rotate-left"), class_="btn-outline-secondary w-100"
            ),
            ui.output_ui("filter_status"),
        ),
        ui.panel_conditional(
            f"!({_ON_FILTER_PAGE})",
            caption("Filters apply to both tabs in Workforce Overview."),
        ),
        id="filters",
        title="Filters",
        open="closed",
        width=280,
    )


def _app_ui(default_threshold: float):
    return ui.page_navbar(
        ui.nav_panel("Home", home.home_ui("home"), value="home", icon=icon_svg("house")),
        ui.nav_panel(
            "Workforce Overview",
            page_header(
                "Workforce Overview",
                "Explore the workforce and observed attrition. Use the filters on the left to focus on a group.",
            ),
            ui.navset_pill(
                ui.nav_panel(
                    "Overview",
                    ui.div(overview.overview_ui("overview"), class_="mt-3"),
                    value="dashboard",
                    icon=icon_svg("chart-column"),
                ),
                ui.nav_panel(
                    "Workforce Insights",
                    ui.div(insights.insights_ui("insights"), class_="mt-3"),
                    value="insights",
                    icon=icon_svg("magnifying-glass-chart"),
                ),
                id="workforce_tab",
            ),
            value="overview",
            icon=icon_svg("chart-column"),
        ),
        ui.nav_panel(
            "Investigate", predictor.predictor_ui("predictor"), value="predictor", icon=icon_svg("user-check")
        ),
        ui.nav_panel(
            "Model Performance",
            performance.performance_ui("performance", default_threshold=default_threshold),
            value="performance",
            icon=icon_svg("gauge-high"),
        ),
        title=ui.span(icon_svg("shield-halved"), " TalentGuard", class_="tg-brand"),
        id="nav",
        sidebar=filter_sidebar(),
        fillable=False,
        theme=THEME,
        window_title="TalentGuard",
        navbar_options=ui.navbar_options(bg=NAVY, theme="dark"),
        header=ui.TagList(
            ui.head_content(
                ui.tags.link(rel="icon", type="image/svg+xml", href="favicon.svg"),
                ui.tags.link(rel="preconnect", href="https://fonts.googleapis.com"),
                ui.tags.link(rel="stylesheet", href=FONT_LINK),
            ),
            ui.include_css(APP_DIR / "www" / "styles.css"),
        ),
        footer=ui.div(
            "TalentGuard · Group 5 · Business Analytics & Data Science Applications, University of St.Gallen · "
            "Data: IBM HR Analytics (fictional)",
            class_="tg-footer",
        ),
    )


def server(input, output, session):
    # The trained model, shared by every page. Replaced when the model is retrained.
    bundle = reactive.value(load_model())

    @reactive.calc
    def view():
        """Employees matching the sidebar filters."""
        selections = {column: list(input[f"filter_{column}"]() or []) for column in FILTER_COLUMNS}
        return apply_filters(DATA, selections)

    @render.ui
    def filter_status():
        return caption(ui.strong(f"{len(view()):,}"), f" of {len(DATA):,} employees shown")

    @reactive.effect
    @reactive.event(input.reset_filters)
    def _reset_filters():
        for column in FILTER_COLUMNS:
            ui.update_selectize(f"filter_{column}", selected=[])

    @reactive.effect
    @reactive.event(input.nav)
    def _toggle_sidebar():
        ui.update_sidebar("filters", show=input.nav() == FILTER_PAGE)

    def go_to(page: str) -> None:
        # Pass the top-level session so the id is not prefixed with a module namespace.
        ui.update_navset("nav", selected=page, session=session)

    home.home_server("home", bundle=bundle, go_to=go_to)
    overview.overview_server("overview", view=view, company_rate=COMPANY_RATE, n_total=len(DATA))
    predictor.predictor_server("predictor", bundle=bundle)
    insights.insights_server("insights", view=view, bundle=bundle, company_rate=COMPANY_RATE)
    performance.performance_server("performance", bundle=bundle)


# www/ is served at the site root (favicon.svg).
try:
    app_ui = _app_ui(load_model()["threshold"])
except AttritionModelUnavailable as exc:
    app = App(ui.page_fluid(
        ui.h2("TalentGuard could not start"),
        callout(str(exc), kind="danger", icon="circle-exclamation"),
        title="TalentGuard",
        theme=THEME,
    ), server=None)
else:
    app = App(app_ui, server, static_assets=APP_DIR / "www")
