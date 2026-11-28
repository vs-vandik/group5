"""Theme and small UI building blocks shared by every TalentGuard page."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from faicons import icon_svg
from htmltools import Tag, TagChild
from shiny import ui
from shinywidgets import output_widget

from src.visualizations import CHART_FONT

APP_DIR = Path(__file__).resolve().parents[1]

# Brand colours from the project proposal.
NAVY = "#1F3A5F"
TEAL = "#2A9D8F"

THEME = ui.Theme("shiny").add_defaults(
    primary=NAVY,
    info=TEAL,
    # Risk levels use the same colours as the charts (src/visualizations.py).
    success="#0aac23",
    warning="#fbb315",
    danger="#dc3c3d",
    font_family_sans_serif=CHART_FONT.replace("'", '"'),
    headings_font_weight=600,
    border_radius="0.5rem",
)

FONT_LINK = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"

RISK_ICONS = {"Low": "circle-check", "Medium": "triangle-exclamation", "High": "circle-exclamation"}
RISK_CLASSES = {"Low": "success", "Medium": "warning", "High": "danger"}


def page_header(title: str, subtitle: str) -> Tag:
    return ui.div(ui.h2(title, class_="tg-title"), ui.p(subtitle, class_="tg-subtitle"), class_="tg-page-header")


def caption(*children: TagChild) -> Tag:
    return ui.p(*children, class_="tg-caption")


def help_icon(text: str) -> Tag:
    """Small (i) icon that shows `text` on hover."""
    return ui.tooltip(ui.span(icon_svg("circle-info"), class_="tg-help"), text)


def kpi(title: str, value: TagChild, *, note: TagChild = None, help: str | None = None, icon: str | None = None) -> Tag:
    """A KPI tile: label, big number, optional note and hover help."""
    label = ui.span(title, " ", help_icon(help)) if help else title
    extra = [ui.p(note, class_="tg-kpi-note")] if note else []
    return ui.value_box(
        label,
        value,
        *extra,
        showcase=ui.span(icon_svg(icon), class_="tg-kpi-icon") if icon else None,
        showcase_layout="left center",
        class_="tg-kpi",
    )


def kpi_row(*boxes: Tag) -> Tag:
    return ui.layout_column_wrap(*boxes, width="180px", fill=False, class_="tg-kpi-row")


def chart_output(output_id: str) -> Tag:
    """Placeholder for an Altair chart rendered with @render_altair.

    height="auto" lets the chart decide its own height; the shinywidgets
    default is a fixed 400px box that leaves empty space under short charts.
    """
    return output_widget(output_id, height="auto")


def chart_card(title: TagChild, output_id: str, *notes: TagChild) -> Tag:
    """Card holding one Altair chart (rendered with @render_altair)."""
    return ui.card(
        ui.card_header(title),
        chart_output(output_id),
        *[caption(n) for n in notes],
        full_screen=True,
    )


def callout(*children: TagChild, kind: str = "info", icon: str = "lightbulb") -> Tag:
    """Bootstrap alert with an icon; kind is info, warning, success or danger."""
    return ui.div(
        ui.span(icon_svg(icon), class_="tg-callout-icon"),
        ui.div(*children),
        class_=f"alert alert-{kind} tg-callout",
        role="alert",
    )


def risk_badge(level: str) -> Tag:
    """Risk level shown as icon + label + colour, so colour never stands alone."""
    return ui.span(
        icon_svg(RISK_ICONS[level]),
        f" {level} risk",
        class_=f"badge rounded-pill text-bg-{RISK_CLASSES[level]} tg-badge",
    )


def no_data_note() -> Tag:
    return callout(
        "No employees match the current filters. Widen or reset the filters in the sidebar.",
        kind="warning",
        icon="filter",
    )


def html_table(df: pd.DataFrame, percent: tuple[str, ...] = ()) -> Tag:
    """Small, static Bootstrap table. Columns in `percent` are shown as 12.3%."""
    shown = df.copy()
    for column in percent:
        shown[column] = shown[column].map(lambda v: f"{v:.1%}")
    html = shown.to_html(index=False, border=0, classes="table table-sm table-hover tg-table")
    return ui.div(ui.HTML(html), class_="table-responsive")
